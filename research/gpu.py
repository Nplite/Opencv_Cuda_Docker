import cv2
import torch
from ultralytics import YOLO
import os
import time
import numpy as np
from collections import deque

os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

 
def realtime_rtsp_tensorrt_maxspeed():
    """
    MAXIMUM SPEED VERSION - GPU-accelerated with BGR format (stable) + ByteTrack
    """
    print("\n" + "="*60)
    print("MAXIMUM SPEED: GPU Pipeline with TensorRT + ByteTrack")
    print("="*60)
    
    RTSP_URL = "rtsp://192.168.1.167:8080/h264_ulaw.sdp"
    DISPLAY_ENABLED = True  # DISABLE for max speed
    SKIP_FRAMES = 1
    CONF_THRESHOLD = 0.25
    BATCH_SIZE = 1  # Process frames individually for low latency
    
    print(f"\n[Config]:")
    print(f"  RTSP URL: {RTSP_URL}")
    print(f"  Display: {'Enabled' if DISPLAY_ENABLED else 'DISABLED (Max Speed)'}")
    print(f"  Frame Skip: {SKIP_FRAMES}")
    print(f"  Confidence: {CONF_THRESHOLD}")
    
    # Load TensorRT model
    print("\n[1/3] Loading TensorRT model...")
    model = YOLO("yolov8n.engine", task='detect')
    print("  ✓ Loaded")
    
    # Warm up
    print("\n[2/3] Warming up...")
    dummy = torch.zeros((1, 3, 640, 640), device='cuda', dtype=torch.float32)
    for _ in range(5):
        _ = model.predict(source=dummy, device=0, verbose=False)
    del dummy
    torch.cuda.synchronize()
    print("  ✓ Warmed up")
    
    print("\n[3/3] Starting processing...")
    print("="*60 + "\n")
    
    try:
        # Initialize GPU decoder - Use BGR (most stable)
        params = cv2.cudacodec.VideoReaderInitParams()
        params.targetSz = (640, 640)
        params.minNumDecodeSurfaces = 1
        params.allowFrameDrop = True
        params.udpSource = True
        
        reader = cv2.cudacodec.createVideoReader(RTSP_URL, [], params)
        reader.set(cv2.cudacodec.COLOR_FORMAT_BGR)  # Use BGR - most stable
        
        fps_queue = deque(maxlen=30)
        inference_times = deque(maxlen=30)
        download_times = deque(maxlen=30)
        convert_times = deque(maxlen=30)
        
        frame_count = 0
        processed_count = 0
        detection_count = 0
        total_detections = 0
        
        # Tracking variables
        tracked_person_ids = set()  # Keep track of all person IDs ever seen
        person_detected_frames = set()  # Track frames where person was detected
        
        start_time = time.time()
        last_print_time = start_time
        
        while True:
            loop_start = time.time()
            
            # Read frame from GPU
            ret, gpu_frame = reader.nextFrame()
            if not ret:
                print("⚠ Stream ended")
                break
            
            frame_count += 1
            if frame_count % SKIP_FRAMES != 0:
                continue
            
            processed_count += 1
            
            try:
                # Download from GPU (unavoidable with current ultralytics API)
                dl_start = time.time()
                cpu_frame = gpu_frame.download()
                download_times.append((time.time() - dl_start) * 1000)
                
                # Convert BGR to RGB
                conv_start = time.time()
                cpu_frame_rgb = cv2.cvtColor(cpu_frame, cv2.COLOR_BGR2RGB)
                convert_times.append((time.time() - conv_start) * 1000)
                
                # Inference with tracking
                inference_start = time.time()
                with torch.no_grad():
                    results = model.track(  # Changed from predict to track
                        source=cpu_frame_rgb,
                        device=0,
                        verbose=False,
                        conf=CONF_THRESHOLD,
                        iou=0.45,
                        imgsz=640,
                        persist=True,  # Enable persistent tracking
                        tracker="bytetrack.yaml"  # Use ByteTrack
                    )
                inference_times.append((time.time() - inference_start) * 1000)
                
                # Count detections and check for person class
                detections = len(results[0].boxes)
                total_detections += detections
                if detections > 0:
                    detection_count += 1
                
                # Check for person detections (class 0 in COCO)
                person_detected_this_frame = False
                if results[0].boxes.id is not None:  # Check if tracking IDs exist
                    for i, box in enumerate(results[0].boxes):
                        class_id = int(box.cls[0])
                        track_id = int(box.id[0])
                        
                        if class_id == 0:  # Person class
                            person_detected_this_frame = True
                            
                            # New person detected
                            if track_id not in tracked_person_ids:
                                tracked_person_ids.add(track_id)
                                print(f"\n🚶 NEW PERSON DETECTED! ID: {track_id} | Frame: {processed_count}")
                                # Here you can send your signal/notification
                                # send_notification(track_id)
                
                if person_detected_this_frame:
                    person_detected_frames.add(processed_count)
                
                # Calculate FPS
                loop_time = time.time() - loop_start
                fps = 1.0 / loop_time if loop_time > 0 else 0
                fps_queue.append(fps)
                
                # Print stats every second
                current_time = time.time()
                if current_time - last_print_time >= 1.0:
                    avg_fps = sum(fps_queue) / len(fps_queue) if fps_queue else 0
                    avg_inf = sum(inference_times) / len(inference_times) if inference_times else 0
                    avg_dl = sum(download_times) / len(download_times) if download_times else 0
                    avg_conv = sum(convert_times) / len(convert_times) if convert_times else 0
                    
                    print(f"[{processed_count:4d}] FPS: {avg_fps:5.1f} | "
                          f"Inf: {avg_inf:4.1f}ms | DL: {avg_dl:4.1f}ms | Conv: {avg_conv:4.1f}ms | "
                          f"Det: {detection_count:3d} ({detection_count/processed_count*100:4.1f}%) | "
                          f"Persons: {len(tracked_person_ids)}")
                    last_print_time = current_time
                
                # Optional: Show frame if display enabled with red dots
                if DISPLAY_ENABLED:
                    annotated = results[0].plot()
                    
                    # Draw red dots at center of bounding boxes
                    if results[0].boxes.id is not None:
                        for i, box in enumerate(results[0].boxes):
                            # Get bounding box coordinates
                            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                            
                            # Calculate center
                            center_x = int((x1 + x2) / 2)
                            center_y = int((y1 + y2) / 2)
                            
                            # Draw red dot (circle) at center
                            cv2.circle(annotated, (center_x, center_y), 5, (0, 0, 255), -1)
                            
                            # Optional: Draw a small white border for better visibility
                            cv2.circle(annotated, (center_x, center_y), 6, (255, 255, 255), 1)
                    
                    cv2.imshow("Detection + Tracking", annotated)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                
            except Exception as e:
                print(f"⚠ Frame {processed_count} error: {e}")
                continue
        
        # Final statistics
        total_time = time.time() - start_time
        avg_fps = sum(fps_queue) / len(fps_queue) if fps_queue else 0
        avg_inf = sum(inference_times) / len(inference_times) if inference_times else 0
        avg_dl = sum(download_times) / len(download_times) if download_times else 0
        avg_conv = sum(convert_times) / len(convert_times) if convert_times else 0
        
        print(f"\n{'='*60}")
        print(f"FINAL STATISTICS:")
        print(f"{'='*60}")
        print(f"Frames received:      {frame_count}")
        print(f"Frames processed:     {processed_count}")
        print(f"Frames w/ detections: {detection_count} ({detection_count/processed_count*100:.1f}%)")
        print(f"Total detections:     {total_detections}")
        print(f"\nTRACKING:")
        print(f"  Unique persons:     {len(tracked_person_ids)}")
        print(f"  Frames w/ persons:  {len(person_detected_frames)} ({len(person_detected_frames)/processed_count*100:.1f}%)")
        print(f"\nTIMING:")
        print(f"  Average FPS:        {avg_fps:.1f}")
        print(f"  Inference time:     {avg_inf:.1f}ms")
        print(f"  Download time:      {avg_dl:.1f}ms")
        print(f"  Conversion time:    {avg_conv:.1f}ms")
        print(f"  Total per frame:    {avg_inf + avg_dl + avg_conv:.1f}ms")
        print(f"\nTHROUGHPUT:")
        print(f"  Overall:            {processed_count / total_time:.1f} fps")
        print(f"  Runtime:            {total_time:.1f}s")
        print(f"{'='*60}\n")
        
        # Identify bottleneck
        print("BOTTLENECK ANALYSIS:")
        bottlenecks = [
            ("Inference", avg_inf),
            ("GPU→CPU Download", avg_dl),
            ("BGR→RGB Conversion", avg_conv),
        ]
        bottlenecks.sort(key=lambda x: x[1], reverse=True)
        for i, (name, time_ms) in enumerate(bottlenecks, 1):
            print(f"  {i}. {name:20s}: {time_ms:5.1f}ms ({time_ms/(avg_inf+avg_dl+avg_conv)*100:4.1f}%)")
        
        if DISPLAY_ENABLED:
            cv2.destroyAllWindows()
        del reader
        torch.cuda.empty_cache()
        
    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()



if __name__ == "__main__":
    realtime_rtsp_tensorrt_maxspeed()