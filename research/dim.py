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
    RTSP_URL = "rtsp://192.168.1.167:8080/h264_ulaw.sdp"
    DISPLAY_ENABLED = True  # DISABLE for max speed
    SKIP_FRAMES = 1
    CONF_THRESHOLD = 0.25
    model = YOLO("yolov8n.engine", task='detect')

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

        download_times = deque(maxlen=30)
        convert_times = deque(maxlen=30)
        
        frame_count = 0
        processed_count = 0
        detection_count = 0
        total_detections = 0
        
        # Tracking variables
        tracked_person_ids = set()  # Keep track of all person IDs ever seen
        person_detected_frames = set()  # Track frames where person was detected
        
        while True:
            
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

        # Cleanup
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