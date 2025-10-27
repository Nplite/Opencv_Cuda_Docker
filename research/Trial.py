import cv2
import torch
from ultralytics import YOLO
import os
import time
from collections import deque

os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

def realtime_rtsp_processing():
    print("\n" + "="*60)
    print("Real-time RTSP Video Processing with GPU")
    print("="*60)
    
    # RTSP URL Configuration
    RTSP_URL = "rtsp://192.168.1.178:8080/h264_ulaw.sdp"
    
    print(f"\n[RTSP URL]: {RTSP_URL}")
    
    # Load YOLO model
    print("\n[1/3] Loading YOLO model...")
    model_path = "yolov8n.pt"
    
    if not os.path.exists(model_path):
        print(f"  Downloading {model_path}...")
        model = YOLO("yolov8n.pt")
    else:
        model = YOLO(model_path)
    
    print(f"  ✓ Model loaded")
    
    # Warm up model
    print("\n[2/3] Warming up model...")
    dummy = torch.zeros((1, 3, 640, 640), device='cuda', dtype=torch.float32)
    with torch.no_grad():
        _ = model.predict(source=dummy, device=0, verbose=False)
    del dummy
    torch.cuda.synchronize()
    print("  ✓ Model warmed up")
    
    # Open RTSP stream
    print("\n[3/3] Opening RTSP stream...")
    cap = cv2.VideoCapture(RTSP_URL)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Minimize latency
    
    if not cap.isOpened():
        print("  ✗ Failed to open RTSP stream")
        return
    
    print("  ✓ RTSP stream opened")
    
    # Skip first few frames (often corrupted)
    print("  Skipping initial frames...")
    for _ in range(5):
        cap.read()
    
    print("\n" + "="*60)
    print("Starting real-time processing...")
    print("Press 'q' to quit, 's' to save frame")
    print("="*60 + "\n")
    
    # Performance tracking
    fps_queue = deque(maxlen=30)
    frame_count = 0
    saved_count = 0
    
    try:
        while True:
            start_time = time.time()
            
            # Read frame
            ret, frame = cap.read()
            if not ret:
                print("⚠ Failed to read frame, reconnecting...")
                cap.release()
                time.sleep(1)
                cap = cv2.VideoCapture(RTSP_URL)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                continue
            
            frame_count += 1
            
            # Resize for inference
            frame_resized = cv2.resize(frame, (640, 640))
            
            # Run detection on GPU
            with torch.no_grad():
                results = model.predict(
                    source=frame_resized,
                    device=0,
                    verbose=False,
                    conf=0.25,
                    iou=0.45
                )
            
            # Get annotated frame
            annotated_frame = results[0].plot()
            
            # Calculate FPS
            end_time = time.time()
            inference_time = (end_time - start_time) * 1000
            fps = 1.0 / (end_time - start_time)
            fps_queue.append(fps)
            avg_fps = sum(fps_queue) / len(fps_queue)
            
            # Add performance overlay
            overlay_text = [
                f"FPS: {avg_fps:.1f}",
                f"Inference: {inference_time:.1f}ms",
                f"Objects: {len(results[0].boxes)}",
                f"Frame: {frame_count}"
            ]
            
            y_offset = 30
            for text in overlay_text:
                cv2.putText(annotated_frame, text, (10, y_offset),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                y_offset += 30
            
            # Display
            cv2.imshow("Real-time RTSP Detection", annotated_frame)
            
            # Print stats every 30 frames
            if frame_count % 30 == 0:
                mem = torch.cuda.memory_allocated(0) / 1024**2
                print(f"Frame {frame_count} | FPS: {avg_fps:.1f} | "
                      f"Inference: {inference_time:.1f}ms | "
                      f"Objects: {len(results[0].boxes)} | "
                      f"GPU: {mem:.0f}MB")
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("\n⚠ Quit requested")
                break
            elif key == ord('s'):
                saved_count += 1
                filename = f"rtsp_capture_{saved_count}.jpg"
                cv2.imwrite(filename, annotated_frame)
                print(f"  💾 Saved: {filename}")
    
    except KeyboardInterrupt:
        print("\n⚠ Interrupted by user")
    
    finally:
        # Cleanup
        print("\nCleaning up...")
        cap.release()
        cv2.destroyAllWindows()
        torch.cuda.empty_cache()
        
        # Final stats
        print("\n" + "="*60)
        print(f"Session Summary:")
        print(f"  Total frames: {frame_count}")
        print(f"  Average FPS: {avg_fps:.1f}")
        print(f"  Saved frames: {saved_count}")
        print("="*60 + "\n")


def realtime_rtsp_gpu_decoder():
    """
    Real-time processing with GPU decoder (fastest method)
    Requires: OpenCV built with CUDA support
    """
    print("\n" + "="*60)
    print("Real-time RTSP with GPU Decoder")
    print("="*60)
    
    RTSP_URL = "rtsp://192.168.1.178:8080/h264_ulaw.sdp"
    
    print(f"\n[RTSP URL]: {RTSP_URL}")
    
    # Load model
    print("\n[1/3] Loading YOLO model...")
    model = YOLO("yolov8n.pt")
    print("  ✓ Model loaded")
    
    # Warm up
    print("\n[2/3] Warming up model...")
    dummy = torch.zeros((1, 3, 640, 640), device='cuda', dtype=torch.float32)
    with torch.no_grad():
        _ = model.predict(source=dummy, device=0, verbose=False)
    del dummy
    torch.cuda.synchronize()
    print("  ✓ Model warmed up")
    
    # Initialize GPU decoder
    print("\n[3/3] Initializing GPU decoder...")
    try:
        params = cv2.cudacodec.VideoReaderInitParams()
        params.targetSz = (640, 640)
        params.minNumDecodeSurfaces = 2
        params.allowFrameDrop = True
        
        reader = cv2.cudacodec.createVideoReader(RTSP_URL, [], params)
        reader.set(cv2.cudacodec.COLOR_FORMAT_BGR)
        print("  ✓ GPU decoder initialized")
        
        print("\n" + "="*60)
        print("Starting real-time GPU processing...")
        print("Press 'q' to quit")
        print("="*60 + "\n")
        
        # Performance tracking
        fps_queue = deque(maxlen=30)
        frame_count = 0
        
        # Import GPU tensor converter
        from utils.memory_repr_pytorch import opencv_gpu_mat_as_pytorch_tensor
        
        while True:
            start_time = time.time()
            
            # Read frame from GPU
            ret, gpu_frame = reader.nextFrame()
            if not ret:
                print("⚠ No more frames")
                break
            
            frame_count += 1
            
            # Convert GPU frame to PyTorch tensor (zero-copy)
            tensor_frame = opencv_gpu_mat_as_pytorch_tensor(gpu_frame)
            tensor_frame = tensor_frame.to(device="cuda", dtype=torch.float32) / 255.0
            tensor_frame = tensor_frame.permute(2, 0, 1).unsqueeze(0).contiguous()
            
            # Run detection
            with torch.no_grad():
                results = model.predict(
                    source=tensor_frame,
                    device=0,
                    verbose=False,
                    conf=0.25,
                    iou=0.45
                )
            
            # Get annotated frame
            annotated_frame = results[0].plot()
            
            # Calculate FPS
            end_time = time.time()
            inference_time = (end_time - start_time) * 1000
            fps = 1.0 / (end_time - start_time)
            fps_queue.append(fps)
            avg_fps = sum(fps_queue) / len(fps_queue)
            
            # Add overlay
            cv2.putText(annotated_frame, f"FPS: {avg_fps:.1f} (GPU Decoder)",
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(annotated_frame, f"Inference: {inference_time:.1f}ms",
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Display
            cv2.imshow("GPU Decoder Real-time", annotated_frame)
            
            # Stats
            if frame_count % 30 == 0:
                mem = torch.cuda.memory_allocated(0) / 1024**2
                print(f"Frame {frame_count} | FPS: {avg_fps:.1f} | "
                      f"Inference: {inference_time:.1f}ms | GPU: {mem:.0f}MB")
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # Cleanup
        del reader
        cv2.destroyAllWindows()
        torch.cuda.empty_cache()
        
        print(f"\n✓ Processed {frame_count} frames at {avg_fps:.1f} FPS")
        
    except Exception as e:
        print(f"  ✗ GPU decoder failed: {e}")
        print("  Falling back to CPU method...")
        realtime_rtsp_processing()
    
    print("\n" + "="*60)
    print("Completed")
    print("="*60 + "\n")


if __name__ == "__main__":
    print("\nChoose processing mode:")
    print("1. CPU-based RTSP (standard, reliable)")
    print("2. GPU decoder RTSP (fastest, requires CUDA OpenCV)")
    
    choice = input("\nEnter choice (1 or 2): ").strip()
    
    if choice == "2":
        realtime_rtsp_gpu_decoder()
    else:
        realtime_rtsp_processing()