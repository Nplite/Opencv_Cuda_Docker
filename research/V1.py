import cv2
import torch
from ultralytics import YOLO
import os
import time
import numpy as np
    
from utils.memory_repr_pytorch import opencv_gpu_mat_as_pytorch_tensor
from collections import deque

os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

 
def realtime_rtsp_gpu_decoder_tensorrt():
    """
    Optimized real-time processing with TensorRT engine - FIXED DETECTION
    """
    print("\n" + "="*60)
    print("OPTIMIZED Real-time RTSP with GPU Decoder + TensorRT")
    print("="*60)
    
    RTSP_URL = "rtsp://192.168.1.167:8080/h264_ulaw.sdp"
    DISPLAY_ENABLED = True  # Set to True to enable display
    SKIP_FRAMES = 1  # Changed to 1 - process every frame for better detection
    CONF_THRESHOLD = 0.25  # Lower if needed
    
    # TensorRT model path
    TENSORRT_MODEL = "yolov8n.engine"
    
    print(f"\n[RTSP URL]: {RTSP_URL}")
    print(f"[Display]: {'Enabled' if DISPLAY_ENABLED else 'Disabled (Max Speed)'}")
    print(f"[Frame Skip]: Process 1 every {SKIP_FRAMES} frames")
    print(f"[Confidence Threshold]: {CONF_THRESHOLD}")
    
    # Load TensorRT model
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
    
    # Warm up with proper input format
    print("\n[2/4] Warming up TensorRT engine...")
    dummy = torch.zeros((1, 3, 640, 640), device='cuda', dtype=torch.float32)
    with torch.no_grad():
        for _ in range(5):
            _ = model.predict(source=dummy, device=0, verbose=False)
    del dummy
    torch.cuda.synchronize()
    print("  ✓ TensorRT engine warmed up")
    
    # Initialize GPU decoder with optimized params
    print("\n[3/4] Initializing GPU decoder...")
    try:
        params = cv2.cudacodec.VideoReaderInitParams()
        params.targetSz = (640, 640)  # Already resized on GPU
        params.minNumDecodeSurfaces = 2  # Increased to 2 for stability
        params.allowFrameDrop = True
        params.udpSource = True
        
        reader = cv2.cudacodec.createVideoReader(RTSP_URL, [], params)
        reader.set(cv2.cudacodec.COLOR_FORMAT_BGR)
        print("  ✓ GPU decoder initialized")
        
        print("\n[4/4] Starting OPTIMIZED GPU + TensorRT processing...")
        print("Press 'q' to quit (if display enabled)")
        print("="*60 + "\n")
        
        # Performance tracking
        fps_queue = deque(maxlen=30)
        inference_times = deque(maxlen=30)
        frame_count = 0
        processed_count = 0
        detection_count = 0
        
        # Create CUDA stream for async operations
        stream = torch.cuda.Stream()
        
        start_time = time.time()
        
        while True:
            loop_start = time.time()
            
            # Read frame from GPU
            ret, gpu_frame = reader.nextFrame()
            if not ret:
                print("⚠ No more frames")
                break
            
            frame_count += 1
            
            # OPTIMIZATION: Skip frames if needed
            if frame_count % SKIP_FRAMES != 0:
                continue
            
            processed_count += 1
            
            # ============ FIXED: Proper preprocessing for TensorRT ============
            try:
                inference_start = time.time()
                
                # Download GPU frame to CPU (REQUIRED for proper conversion)
                cpu_frame = gpu_frame.download()
                
                # Convert BGR to RGB (YOLO expects RGB)
                cpu_frame_rgb = cv2.cvtColor(cpu_frame, cv2.COLOR_BGR2RGB)
                
                # Run detection with TensorRT
                with torch.no_grad():
                    results = model.predict(
                        source=cpu_frame_rgb,  # Pass numpy array directly
                        device=0,
                        verbose=False,
                        conf=CONF_THRESHOLD,
                        iou=0.45,
                        imgsz=640,
                    )
                
                inference_time = time.time() - inference_start
                inference_times.append(inference_time * 1000)  # Convert to ms
                
                # Count detections
                detections = len(results[0].boxes)
                if detections > 0:
                    detection_count += 1
                
                # Visualization
                if DISPLAY_ENABLED:
                    # Annotate frame
                    annotated_frame = results[0].plot()
                    
                    # Calculate FPS
                    loop_time = time.time() - loop_start
                    fps = 1.0 / loop_time if loop_time > 0 else 0
                    fps_queue.append(fps)
                    avg_fps = sum(fps_queue) / len(fps_queue) if fps_queue else 0
                    avg_inference = sum(inference_times) / len(inference_times) if inference_times else 0
                    
                    # Add comprehensive stats
                    cv2.putText(annotated_frame, f"FPS: {avg_fps:.1f} | Inference: {avg_inference:.1f}ms",
                               (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    cv2.putText(annotated_frame, f"Detections: {detections}",
                               (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    
                    cv2.imshow("TensorRT GPU", annotated_frame)
                    
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                else:
                    loop_time = time.time() - loop_start
                    fps = 1.0 / loop_time if loop_time > 0 else 0
                    fps_queue.append(fps)
                    avg_fps = sum(fps_queue) / len(fps_queue) if fps_queue else 0
                
                # Stats (more frequent for debugging)
                if processed_count % 50 == 0:
                    mem = torch.cuda.memory_allocated(0) / 1024**2
                    avg_inference = sum(inference_times) / len(inference_times) if inference_times else 0
                    print(f"Processed {processed_count} | FPS: {avg_fps:.1f} | "
                          f"Inference: {avg_inference:.1f}ms | Detections: {detections} | "
                          f"GPU: {mem:.0f}MB | Frames with detections: {detection_count}")
            
            except Exception as e:
                print(f"⚠ Error processing frame {processed_count}: {e}")
                continue
        
        # Cleanup
        total_time = time.time() - start_time
        del reader, stream
        if DISPLAY_ENABLED:
            cv2.destroyAllWindows()
        torch.cuda.empty_cache()
        
        avg_fps = sum(fps_queue) / len(fps_queue) if fps_queue else 0
        avg_inference = sum(inference_times) / len(inference_times) if inference_times else 0
        
        print(f"\n{'='*60}")
        print(f"SUMMARY:")
        print(f"{'='*60}")
        print(f"✓ Total frames received: {frame_count}")
        print(f"✓ Frames processed: {processed_count}")
        print(f"✓ Frames with detections: {detection_count} ({detection_count/processed_count*100:.1f}%)")
        print(f"✓ Average FPS: {avg_fps:.1f}")
        print(f"✓ Average inference time: {avg_inference:.1f}ms")
        print(f"✓ Total throughput: {processed_count / total_time:.1f} frames/sec")
        print(f"✓ Total time: {total_time:.1f} seconds")
        
    except Exception as e:
        print(f"  ✗ GPU decoder failed: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "="*60)
    print("Completed")
    print("="*60 + "\n")


if __name__ == "__main__":
    realtime_rtsp_gpu_decoder_tensorrt()