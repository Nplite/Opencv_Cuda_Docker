import cv2
from pypylon import pylon

def main():
    # Create an instant camera object with the first available camera
    camera = pylon.InstantCamera(pylon.TlFactory.GetInstance().CreateFirstDevice())

    # Open the camera
    camera.Open()
    print("Using camera:", camera.GetDeviceInfo().GetModelName())

    # Set some parameters if needed
    camera.PixelFormat = "BGR8"  # OpenCV expects BGR format

    # Start grabbing images
    camera.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)

    # Create a Pylon image format converter
    converter = pylon.ImageFormatConverter()
    converter.OutputPixelFormat = pylon.PixelType_BGR8packed
    converter.OutputBitAlignment = pylon.OutputBitAlignment_MsbAligned

    while camera.IsGrabbing():
        grab_result = camera.RetrieveResult(5000, pylon.TimeoutHandling_ThrowException)

        if grab_result.GrabSucceeded():
            # Convert to OpenCV image
            image = converter.Convert(grab_result)
            img = image.GetArray()
            img = cv2.resize(img, (1080, 720), interpolation=cv2.INTER_AREA)

            # Display image
            cv2.imshow("Basler Camera", img)

            # Break on 'q' key
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        grab_result.Release()

    # Release resources
    camera.StopGrabbing()
    camera.Close()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()


# import cv2
# import torch
# from ultralytics import YOLO
# import os
# import time
# import numpy as np
# from collections import deque

# try:
#     from pypylon import pylon
#     PYPYLON_AVAILABLE = True
# except ImportError:
#     PYPYLON_AVAILABLE = False
#     print("⚠ pypylon not installed. Install with: pip install pypylon")

# os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
# os.environ['CUDA_VISIBLE_DEVICES'] = '0'

# # Check CUDA availability
# def get_device():
#     if torch.cuda.is_available():
#         print("  ✓ CUDA available - Using GPU")
#         return 0
#     else:
#         print("  ⚠ CUDA not available - Using CPU")
#         return 'cpu'

 
# def realtime_basler_tensorrt_maxspeed():
#     """
#     MAXIMUM SPEED VERSION - GPU-accelerated with Basler Camera + ByteTrack
#     """
#     print("\n" + "="*60)
#     print("MAXIMUM SPEED: Basler Camera Pipeline with TensorRT + ByteTrack")
#     print("="*60)
    
#     if not PYPYLON_AVAILABLE:
#         print("✗ pypylon is required. Install it: pip install pypylon")
#         return
    
#     DISPLAY_ENABLED = True  # DISABLE for max speed
#     SKIP_FRAMES = 1
#     CONF_THRESHOLD = 0.25
#     BATCH_SIZE = 1  # Process frames individually for low latency
    
#     print(f"\n[Config]:")
#     print(f"  Camera: Basler (Pylon SDK)")
#     print(f"  Display: {'Enabled' if DISPLAY_ENABLED else 'DISABLED (Max Speed)'}")
#     print(f"  Frame Skip: {SKIP_FRAMES}")
#     print(f"  Confidence: {CONF_THRESHOLD}")
    
#     # Load TensorRT model
#     print("\n[1/4] Loading TensorRT model...")
#     model = YOLO("yolov8n.engine", task='detect')
#     print("  ✓ Loaded")
    
#     # Warm up
#     print("\n[2/4] Warming up...")
#     dummy = torch.zeros((1, 3, 640, 640), device='cuda', dtype=torch.float32)
#     for _ in range(5):
#         _ = model.predict(source=dummy, device=0, verbose=False)
#     del dummy
#     torch.cuda.synchronize()
#     print("  ✓ Warmed up")
    
#     print("\n[3/4] Initializing Basler camera...")
    
#     # Create camera object
#     try:
#         tlf = pylon.TlFactory.GetInstance()
#         devices = tlf.EnumerateDevices()
        
#         if len(devices) == 0:
#             print("✗ No Basler camera found!")
#             return
        
#         # Use first camera
#         camera = pylon.InstantCamera(tlf.CreateDevice(devices[0]))
#         camera.Open()
        
#         print(f"  ✓ Camera opened: {camera.GetDeviceInfo().GetModelName()}")
        
#         # Optimize camera settings for speed
#         camera.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)
        
#         # Set exposure and gain for faster processing
#         if camera.IsGrabbing():
#             camera.ExposureAuto.SetValue("Off")
#             camera.ExposureTime.SetValue(5000)  # 5ms exposure
#             camera.GainAuto.SetValue("Off")
#             camera.Gain.SetValue(0)
            
#             # Set frame rate (adjust based on your camera)
#             camera.AcquisitionFrameRateEnable.SetValue(True)
#             camera.AcquisitionFrameRate.SetValue(30)  # 30 FPS
            
#             print("  ✓ Camera configured")
        
#     except Exception as e:
#         print(f"✗ Error initializing camera: {e}")
#         import traceback
#         traceback.print_exc()
#         return
    
#     print("\n[4/4] Starting processing...")
#     print("="*60 + "\n")
    
#     try:
#         fps_queue = deque(maxlen=30)
#         inference_times = deque(maxlen=30)
#         download_times = deque(maxlen=30)
#         convert_times = deque(maxlen=30)
        
#         frame_count = 0
#         processed_count = 0
#         detection_count = 0
#         total_detections = 0
        
#         # Tracking variables
#         tracked_person_ids = set()
#         person_detected_frames = set()
        
#         start_time = time.time()
#         last_print_time = start_time
        
#         while camera.IsGrabbing():
#             loop_start = time.time()
            
#             # Grab frame from camera
#             grab_result = camera.RetrieveResult(5000, pylon.TimeoutHandling_ThrowException)
            
#             if grab_result.GrabSucceeded():
#                 frame_count += 1
#                 if frame_count % SKIP_FRAMES != 0:
#                     grab_result.Release()
#                     continue
                
#                 processed_count += 1
                
#                 try:
#                     # Convert to OpenCV format (BGR)
#                     dl_start = time.time()
#                     image = grab_result.GetArray()
#                     download_times.append((time.time() - dl_start) * 1000)
                    
#                     # Handle different image formats
#                     if len(image.shape) == 2:  # Grayscale
#                         cpu_frame = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
#                     else:  # Already color
#                         cpu_frame = image
                    
#                     # Convert BGR to RGB
#                     conv_start = time.time()
#                     cpu_frame_rgb = cv2.cvtColor(cpu_frame, cv2.COLOR_BGR2RGB)
#                     convert_times.append((time.time() - conv_start) * 1000)
                    
#                     # Inference with tracking
#                     inference_start = time.time()
#                     with torch.no_grad():
#                         results = model.track(
#                             source=cpu_frame_rgb,
#                             device=0,
#                             verbose=False,
#                             conf=CONF_THRESHOLD,
#                             iou=0.45,
#                             imgsz=640,
#                             persist=True,
#                             tracker="bytetrack.yaml"
#                         )
#                     inference_times.append((time.time() - inference_start) * 1000)
                    
#                     # Count detections and check for person class
#                     detections = len(results[0].boxes)
#                     total_detections += detections
#                     if detections > 0:
#                         detection_count += 1
                    
#                     # Check for person detections (class 0 in COCO)
#                     person_detected_this_frame = False
#                     if results[0].boxes.id is not None:
#                         for i, box in enumerate(results[0].boxes):
#                             class_id = int(box.cls[0])
#                             track_id = int(box.id[0])
                            
#                             if class_id == 0:  # Person class
#                                 person_detected_this_frame = True
                                
#                                 if track_id not in tracked_person_ids:
#                                     tracked_person_ids.add(track_id)
#                                     print(f"\n🚶 NEW PERSON DETECTED! ID: {track_id} | Frame: {processed_count}")
                    
#                     if person_detected_this_frame:
#                         person_detected_frames.add(processed_count)
                    
#                     # Calculate FPS
#                     loop_time = time.time() - loop_start
#                     fps = 1.0 / loop_time if loop_time > 0 else 0
#                     fps_queue.append(fps)
                    
#                     # Print stats every second
#                     current_time = time.time()
#                     if current_time - last_print_time >= 1.0:
#                         avg_fps = sum(fps_queue) / len(fps_queue) if fps_queue else 0
#                         avg_inf = sum(inference_times) / len(inference_times) if inference_times else 0
#                         avg_dl = sum(download_times) / len(download_times) if download_times else 0
#                         avg_conv = sum(convert_times) / len(convert_times) if convert_times else 0
                        
#                         print(f"[{processed_count:4d}] FPS: {avg_fps:5.1f} | "
#                               f"Inf: {avg_inf:4.1f}ms | DL: {avg_dl:4.1f}ms | Conv: {avg_conv:4.1f}ms | "
#                               f"Det: {detection_count:3d} ({detection_count/processed_count*100:4.1f}%) | "
#                               f"Persons: {len(tracked_person_ids)}")
#                         last_print_time = current_time
                    
#                     # Optional: Show frame if display enabled with red dots
#                     if DISPLAY_ENABLED:
#                         annotated = results[0].plot()
                        
#                         if results[0].boxes.id is not None:
#                             for i, box in enumerate(results[0].boxes):
#                                 x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
#                                 center_x = int((x1 + x2) / 2)
#                                 center_y = int((y1 + y2) / 2)
                                
#                                 cv2.circle(annotated, (center_x, center_y), 5, (0, 0, 255), -1)
#                                 cv2.circle(annotated, (center_x, center_y), 6, (255, 255, 255), 1)
                        
#                         cv2.imshow("Basler Detection + Tracking", annotated)
#                         if cv2.waitKey(1) & 0xFF == ord('q'):
#                             break
                    
#                     grab_result.Release()
                    
#                 except Exception as e:
#                     print(f"⚠ Frame {processed_count} error: {e}")
#                     grab_result.Release()
#                     continue
            
#         # Final statistics
#         total_time = time.time() - start_time
#         avg_fps = sum(fps_queue) / len(fps_queue) if fps_queue else 0
#         avg_inf = sum(inference_times) / len(inference_times) if inference_times else 0
#         avg_dl = sum(download_times) / len(download_times) if download_times else 0
#         avg_conv = sum(convert_times) / len(convert_times) if convert_times else 0
        
#         print(f"\n{'='*60}")
#         print(f"FINAL STATISTICS:")
#         print(f"{'='*60}")
#         print(f"Frames received:      {frame_count}")
#         print(f"Frames processed:     {processed_count}")
#         print(f"Frames w/ detections: {detection_count} ({detection_count/processed_count*100:.1f}%)")
#         print(f"Total detections:     {total_detections}")
#         print(f"\nTRACKING:")
#         print(f"  Unique persons:     {len(tracked_person_ids)}")
#         print(f"  Frames w/ persons:  {len(person_detected_frames)} ({len(person_detected_frames)/processed_count*100:.1f}%)")
#         print(f"\nTIMING:")
#         print(f"  Average FPS:        {avg_fps:.1f}")
#         print(f"  Inference time:     {avg_inf:.1f}ms")
#         print(f"  Download time:      {avg_dl:.1f}ms")
#         print(f"  Conversion time:    {avg_conv:.1f}ms")
#         print(f"  Total per frame:    {avg_inf + avg_dl + avg_conv:.1f}ms")
#         print(f"\nTHROUGHPUT:")
#         print(f"  Overall:            {processed_count / total_time:.1f} fps")
#         print(f"  Runtime:            {total_time:.1f}s")
#         print(f"{'='*60}\n")
        
#         # Identify bottleneck
#         print("BOTTLENECK ANALYSIS:")
#         bottlenecks = [
#             ("Inference", avg_inf),
#             ("GPU→CPU Download", avg_dl),
#             ("BGR→RGB Conversion", avg_conv),
#         ]
#         bottlenecks.sort(key=lambda x: x[1], reverse=True)
#         for i, (name, time_ms) in enumerate(bottlenecks, 1):
#             print(f"  {i}. {name:20s}: {time_ms:5.1f}ms ({time_ms/(avg_inf+avg_dl+avg_conv)*100:4.1f}%)")
        
#         if DISPLAY_ENABLED:
#             cv2.destroyAllWindows()
        
#         camera.StopGrabbing()
#         camera.Close()
#         torch.cuda.empty_cache()
        
#     except Exception as e:
#         print(f"✗ Error: {e}")
#         import traceback
#         traceback.print_exc()
#         if camera.IsOpen():
#             camera.StopGrabbing()
#             camera.Close()



# if __name__ == "__main__":
#     realtime_basler_tensorrt_maxspeed()