import cv2
import os
import torch
from ultralytics import YOLO
from pypylon import pylon
import time
import numpy as np
from collections import deque

def realtime_basler_yolo_tracking(use_gpu=True):
    """
    Basler Camera with YOLOv8 Detection + ByteTrack
    Supports both GPU (TensorRT/CUDA) and CPU modes
    """
    print("\n" + "="*60)
    print(f"Basler Camera with YOLOv8 + ByteTrack ({'GPU' if use_gpu else 'CPU'} mode)")
    print("="*60)
    
    DISPLAY_ENABLED = True
    SKIP_FRAMES = 1
    CONF_THRESHOLD = 0.25
    
    print(f"\n[Config]:")
    print(f"  Mode: {'GPU (TensorRT)' if use_gpu else 'CPU'}")
    print(f"  Display: {'Enabled' if DISPLAY_ENABLED else 'DISABLED'}")
    print(f"  Frame Skip: {SKIP_FRAMES}")
    print(f"  Confidence: {CONF_THRESHOLD}")
    
    # Check CUDA availability
    cuda_available = torch.cuda.is_available()
    print(f"  CUDA Available: {cuda_available}")
    
    if use_gpu and not cuda_available:
        print("\n⚠ GPU requested but CUDA not available. Switching to CPU mode.")
        use_gpu = False
    
    # Load model
    print(f"\n[1/4] Loading YOLOv8 model...")
    try:
        if use_gpu:
            TENSORRT_MODEL = "yolov8n.engine"
            print("\n[1/4] Loading TensorRT model...")
            
            if os.path.exists(TENSORRT_MODEL):
                print(f"  → Loading existing TensorRT engine: {TENSORRT_MODEL}")
                model = YOLO(TENSORRT_MODEL, task='detect')
                print("  ✓ TensorRT model loaded")
            else:
                print(f"  → TensorRT engine not found. Exporting from PT model...")
                EXPORT_FROM_PT = "yolov8n.pt"
                model_pt = YOLO(EXPORT_FROM_PT)
                
                # Export to TensorRT with optimizations
                model_pt.export(
                    format='engine',
                    imgsz=640,
                    half=True,
                    workspace=4,
                    simplify=True,
                    dynamic=False,
                )
                
                exported_name = EXPORT_FROM_PT.replace('.pt', '.engine')
                print(f"  ✓ Exported to: {exported_name}")
                model = YOLO(exported_name, task='detect')
                print("  ✓ TensorRT model loaded")
            
        else:
            # CPU mode
            model = YOLO("yolov8n.pt")
            print("  ✓ Loaded PyTorch CPU model")
    except Exception as e:
        print(f"  ✗ Model loading failed: {e}")
        print("  → Please ensure yolov8n.pt is available")
        return
    
    # Warm up
    if use_gpu and cuda_available:
        print("\n[2/4] Warming up GPU...")
        device = 0
        dummy = torch.zeros((1, 3, 640, 640), device='cuda', dtype=torch.float32)
        for _ in range(5):
            _ = model.predict(source=dummy, device=device, verbose=False)
        del dummy
        torch.cuda.synchronize()
        print("  ✓ GPU warmed up")
    else:
        print("\n[2/4] Warming up CPU...")
        device = 'cpu'
        dummy_frame = np.zeros((640, 640, 3), dtype=np.uint8)
        for _ in range(2):
            _ = model.predict(source=dummy_frame, device=device, verbose=False)
        print("  ✓ CPU warmed up")
    
    # Initialize Basler Camera
    print("\n[3/4] Connecting to Basler camera...")
    try:
        camera = pylon.InstantCamera(pylon.TlFactory.GetInstance().CreateFirstDevice())
        camera.Open()
        print(f"  ✓ Using camera: {camera.GetDeviceInfo().GetModelName()}")
    except Exception as e:
        print(f"  ✗ Camera connection failed: {e}")
        return
    
    # Set camera parameters
    camera.PixelFormat = "BGR8"
    
    # Create image format converter
    converter = pylon.ImageFormatConverter()
    converter.OutputPixelFormat = pylon.PixelType_BGR8packed
    converter.OutputBitAlignment = pylon.OutputBitAlignment_MsbAligned
    
    # Start grabbing
    camera.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)
    
    print("\n[4/4] Starting processing...")
    print("="*60 + "\n")
    
    try:
        fps_queue = deque(maxlen=30)
        inference_times = deque(maxlen=30)
        capture_times = deque(maxlen=30)
        convert_times = deque(maxlen=30)
        
        frame_count = 0
        processed_count = 0
        detection_count = 0
        total_detections = 0
        
        # Tracking variables
        tracked_person_ids = set()
        person_detected_frames = set()
        
        start_time = time.time()
        last_print_time = start_time
        
        while camera.IsGrabbing():
            loop_start = time.time()
            
            # Capture frame from Basler camera
            capture_start = time.time()
            grab_result = camera.RetrieveResult(5000, pylon.TimeoutHandling_ThrowException)
            
            if not grab_result.GrabSucceeded():
                grab_result.Release()
                continue
            
            # Convert to OpenCV image
            image = converter.Convert(grab_result)
            cpu_frame = image.GetArray()
            grab_result.Release()
            capture_times.append((time.time() - capture_start) * 1000)
            
            frame_count += 1
            if frame_count % SKIP_FRAMES != 0:
                continue
            
            processed_count += 1
            
            try:
                # Resize to 640x640 for YOLO
                resized_frame = cv2.resize(cpu_frame, (640, 640), interpolation=cv2.INTER_LINEAR)
                
                # Convert BGR to RGB
                conv_start = time.time()
                cpu_frame_rgb = cv2.cvtColor(resized_frame, cv2.COLOR_BGR2RGB)
                convert_times.append((time.time() - conv_start) * 1000)
                
                # Inference with tracking
                inference_start = time.time()
                with torch.no_grad():
                    results = model.track(
                        source=cpu_frame_rgb,
                        device=device,
                        verbose=False,
                        conf=CONF_THRESHOLD,
                        iou=0.45,
                        imgsz=640,
                        persist=True,
                        tracker="bytetrack.yaml"
                    )
                inference_times.append((time.time() - inference_start) * 1000)
                
                # Count detections
                detections = len(results[0].boxes)
                total_detections += detections
                if detections > 0:
                    detection_count += 1
                
                # Check for person detections (class 0 in COCO)
                person_detected_this_frame = False
                if results[0].boxes.id is not None:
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
                    avg_cap = sum(capture_times) / len(capture_times) if capture_times else 0
                    avg_conv = sum(convert_times) / len(convert_times) if convert_times else 0
                    
                    print(f"[{processed_count:4d}] FPS: {avg_fps:5.1f} | "
                          f"Inf: {avg_inf:4.1f}ms | Cap: {avg_cap:4.1f}ms | Conv: {avg_conv:4.1f}ms | "
                          f"Det: {detection_count:3d} ({detection_count/processed_count*100:4.1f}%) | "
                          f"Persons: {len(tracked_person_ids)}")
                    last_print_time = current_time
                
                # Display frame with annotations
                if DISPLAY_ENABLED:
                    annotated = results[0].plot()
                    
                    # Draw red dots at center of bounding boxes
                    if results[0].boxes.id is not None:
                        for i, box in enumerate(results[0].boxes):
                            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                            center_x = int((x1 + x2) / 2)
                            center_y = int((y1 + y2) / 2)
                            
                            # Draw red dot with white border
                            cv2.circle(annotated, (center_x, center_y), 5, (0, 0, 255), -1)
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
        avg_cap = sum(capture_times) / len(capture_times) if capture_times else 0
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
        print(f"  Capture time:       {avg_cap:.1f}ms")
        print(f"  Conversion time:    {avg_conv:.1f}ms")
        print(f"  Total per frame:    {avg_inf + avg_cap + avg_conv:.1f}ms")
        print(f"\nTHROUGHPUT:")
        print(f"  Overall:            {processed_count / total_time:.1f} fps")
        print(f"  Runtime:            {total_time:.1f}s")
        print(f"{'='*60}\n")
        
        # Identify bottleneck
        print("BOTTLENECK ANALYSIS:")
        bottlenecks = [
            ("Inference", avg_inf),
            ("Camera Capture", avg_cap),
            ("BGR→RGB Conversion", avg_conv),
        ]
        bottlenecks.sort(key=lambda x: x[1], reverse=True)
        for i, (name, time_ms) in enumerate(bottlenecks, 1):
            print(f"  {i}. {name:20s}: {time_ms:5.1f}ms ({time_ms/(avg_inf+avg_cap+avg_conv)*100:4.1f}%)")
        
        # Release resources
        if DISPLAY_ENABLED:
            cv2.destroyAllWindows()
        camera.StopGrabbing()
        camera.Close()
        if use_gpu:
            torch.cuda.empty_cache()
        
    except KeyboardInterrupt:
        print("\n\n⚠ Interrupted by user")
    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Cleanup
        try:
            if camera.IsGrabbing():
                camera.StopGrabbing()
            camera.Close()
            if DISPLAY_ENABLED:
                cv2.destroyAllWindows()
        except:
            pass


if __name__ == "__main__":
    # Set use_gpu=False to run on CPU, or use_gpu=True for GPU
    # The script will auto-detect and fallback to CPU if GPU unavailable
    realtime_basler_yolo_tracking(use_gpu=True)

