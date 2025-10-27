import cv2
import torch
from ultralytics import YOLO
import os
import time
from utils.memory_repr_pytorch import opencv_gpu_mat_as_pytorch_tensor
from collections import deque
import threading
import queue

os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

 
def realtime_rtsp_gpu_decoder_optimized():
    """
    Optimized real-time processing - BOTTLENECKS REMOVED
    """
    print("\n" + "="*60)
    print("OPTIMIZED Real-time RTSP with GPU Decoder")
    print("="*60)
    
    RTSP_URL = "rtsp://192.168.1.173:8080/h264_ulaw.sdp"
    DISPLAY_ENABLED = False  # Set to True to enable display (adds bottleneck)
    SKIP_FRAMES = 2  # Process every Nth frame for max throughput
    
    print(f"\n[RTSP URL]: {RTSP_URL}")
    print(f"[Display]: {'Enabled' if DISPLAY_ENABLED else 'Disabled (Max Speed)'}")
    print(f"[Frame Skip]: Process 1 every {SKIP_FRAMES} frames")
    
    # Load model
    print("\n[1/3] Loading YOLO model...")
    model = YOLO("yolov8n.pt")
    model.fuse()  # Fuse Conv2D + BatchNorm for speed
    print("  ✓ Model loaded and fused")
    
    # Warm up
    print("\n[2/3] Warming up model...")
    dummy = torch.zeros((1, 3, 640, 640), device='cuda', dtype=torch.float32)
    with torch.no_grad():
        for _ in range(3):  # Multiple warmup iterations
            _ = model.predict(source=dummy, device=0, verbose=False)
    del dummy
    torch.cuda.synchronize()
    print("  ✓ Model warmed up")
    
    # Initialize GPU decoder with optimized params
    print("\n[3/3] Initializing GPU decoder...")
    try:
        params = cv2.cudacodec.VideoReaderInitParams()
        params.targetSz = (640, 640)  # Already resized on GPU
        params.minNumDecodeSurfaces = 1  # Reduce to 1 for lower latency
        params.allowFrameDrop = True  # Critical for real-time
        params.udpSource = True  # Optimize for network streams
        
        reader = cv2.cudacodec.createVideoReader(RTSP_URL, [], params)
        reader.set(cv2.cudacodec.COLOR_FORMAT_BGR)
        print("  ✓ GPU decoder initialized")
        
        print("\n" + "="*60)
        print("Starting OPTIMIZED GPU processing...")
        print("Press 'q' to quit (if display enabled)")
        print("="*60 + "\n")
        
        # Performance tracking
        fps_queue = deque(maxlen=30)
        frame_count = 0
        processed_count = 0
        

        
        # Create CUDA stream for async operations
        stream = torch.cuda.Stream()
        
        while True:
            loop_start = time.time()
            
            # Read frame from GPU
            ret, gpu_frame = reader.nextFrame()
            if not ret:
                print("⚠ No more frames")
                break
            
            frame_count += 1
            
            # OPTIMIZATION: Skip frames for max throughput
            if frame_count % SKIP_FRAMES != 0:
                continue
            
            processed_count += 1
            
            with torch.cuda.stream(stream):
                # OPTIMIZATION: Zero-copy GPU tensor conversion
                tensor_frame = opencv_gpu_mat_as_pytorch_tensor(gpu_frame)
                
                # OPTIMIZATION: All ops on GPU, minimize transfers
                tensor_frame = tensor_frame.float().div_(255.0)  # In-place division
                tensor_frame = tensor_frame.permute(2, 0, 1).unsqueeze(0)
                
                # Run detection (already on GPU)
                with torch.no_grad():
                    results = model.predict(
                        source=tensor_frame,
                        device=0,
                        verbose=False,
                        conf=0.25,
                        iou=0.45,
                        half=True  # Use FP16 for 2x speed
                    )
            
            # BOTTLENECK REMOVED: Skip visualization unless needed
            if DISPLAY_ENABLED:
                annotated_frame = results[0].plot()
                
                # Calculate FPS
                loop_time = time.time() - loop_start
                fps = 1.0 / loop_time
                fps_queue.append(fps)
                avg_fps = sum(fps_queue) / len(fps_queue)
                
                cv2.putText(annotated_frame, f"FPS: {avg_fps:.1f}",
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.imshow("Optimized GPU", annotated_frame)
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            else:
                # Just log detections without visualization
                loop_time = time.time() - loop_start
                fps = 1.0 / loop_time
                fps_queue.append(fps)
                avg_fps = sum(fps_queue) / len(fps_queue)
            
            # Stats (reduced frequency)
            if processed_count % 100 == 0:
                mem = torch.cuda.memory_allocated(0) / 1024**2
                detections = len(results[0].boxes)
                print(f"Processed {processed_count} | FPS: {avg_fps:.1f} | "
                      f"Detections: {detections} | GPU: {mem:.0f}MB")
        
        # Cleanup
        stream.synchronize()
        del reader, stream
        if DISPLAY_ENABLED:
            cv2.destroyAllWindows()
        torch.cuda.empty_cache()
        
        print(f"\n✓ Processed {processed_count}/{frame_count} frames at {avg_fps:.1f} FPS")
        print(f"✓ Throughput: {processed_count / (time.time() - loop_start):.1f} frames/sec")
        
    except Exception as e:
        print(f"  ✗ GPU decoder failed: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "="*60)
    print("Completed")
    print("="*60 + "\n")


if __name__ == "__main__":
    realtime_rtsp_gpu_decoder_optimized()