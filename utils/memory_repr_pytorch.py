import cv2
import os
import torch
import torchvision.transforms.functional as TF
from ultralytics import YOLO
from pypylon import pylon
import time
from plc import test_m0_trigger
import numpy as np
from collections import deque

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"  Using device: {DEVICE}")
DISPLAY_ENABLED = True
CONF_THRESHOLD = 0.25
PLC_LAST_TRIGGER = 0
PLC_TRIGGER_COOLDOWN = 2  # seconds

# Line crossing configuration
LINE_Y_POSITION = 420  # Y-coordinate of horizontal line (center of 640px frame)
LINE_COLOR_DEFAULT = (0, 255, 0)  # Green
LINE_COLOR_CROSSED = (0, 0, 255)  # Red
LINE_THICKNESS = 3
LINE_ALERT_DURATION = 2.0  # Seconds to keep line red after crossing


# Zero-copy GPU memory interface
OPENCV_TO_NUMPY_TYPE_MAP = {
    cv2.CV_8U: '|u1',
    cv2.CV_8S: '|i1',
    cv2.CV_16U: '<u2',
    cv2.CV_16S: '<i2',
    cv2.CV_32S: '<i4',
    cv2.CV_32F: '<f4',
    cv2.CV_64F: '<f8',
}

class OpenCVGpuMatCudaArrayInterface:
    """OpenCV GpuMat __cuda_array_interface__."""
    def __init__(self, gpu_mat: cv2.cuda.GpuMat):
        width, height = gpu_mat.size()
        channels = gpu_mat.channels()
        type_str = OPENCV_TO_NUMPY_TYPE_MAP.get(gpu_mat.depth())
        assert type_str is not None, 'Unsupported OpenCV GpuMat type.'
        self.__cuda_array_interface__ = {
            'version': 3,
            'shape': (height, width, channels) if channels > 1 else (height, width),
            'data': (gpu_mat.cudaPtr(), False),
            'typestr': type_str,
            'descr': [('', type_str)],
            'strides': (
                (gpu_mat.step, gpu_mat.elemSize(), gpu_mat.elemSize1())
                if channels > 1
                else (gpu_mat.step, gpu_mat.elemSize())
            ),
        }

def opencv_gpu_mat_as_pytorch_tensor(gpu_mat: cv2.cuda.GpuMat) -> torch.Tensor:
    """Returns PyTorch tensor in HWC format for the given OpenCV GpuMat (zero-copy)."""
    return torch.as_tensor(OpenCVGpuMatCudaArrayInterface(gpu_mat), device='cuda')


class LineCrossingDetector:
    
    def __init__(self, line_y, frame_width=640):
        self.line_y = line_y
        self.frame_width = frame_width
        self.track_positions = {}  # {track_id: deque of (x, y) positions}
        self.crossed_tracks = set()  # Track IDs that have crossed
        self.last_crossing_time = 0
        self.position_history_size = 10
        
    def update(self, track_id, center_x, center_y):

        # Initialize tracking for new ID
        if track_id not in self.track_positions:
            self.track_positions[track_id] = deque(maxlen=self.position_history_size)
        
        position_history = self.track_positions[track_id]
        position_history.append((center_x, center_y))
        
        # Need at least 2 positions to detect crossing
        if len(position_history) < 2:
            return False
        
        # Check if already crossed
        if track_id in self.crossed_tracks:
            return False
        
        # Get previous and current positions
        prev_x, prev_y = position_history[-2]
        curr_x, curr_y = position_history[-1]
        
        # Detect crossing: previous position was above line, current is below line
        # AND moving downward (y increasing)
        crossed_line = prev_y < self.line_y and curr_y >= self.line_y
        moving_downward = curr_y > prev_y
        
        if crossed_line and moving_downward:
            self.crossed_tracks.add(track_id)
            self.last_crossing_time = time.time()
            return True
        
        return False
    
    def cleanup_old_tracks(self, active_track_ids):
        """Remove tracking data for objects no longer in frame"""
        all_track_ids = set(self.track_positions.keys())
        inactive_ids = all_track_ids - active_track_ids
        
        for track_id in inactive_ids:
            del self.track_positions[track_id]
            self.crossed_tracks.discard(track_id)
    
    def is_line_alert_active(self):
        """Check if line should be displayed in alert color"""
        return (time.time() - self.last_crossing_time) < LINE_ALERT_DURATION
    
    def get_line_color(self):
        """Get current line color based on alert state"""
        return LINE_COLOR_CROSSED if self.is_line_alert_active() else LINE_COLOR_DEFAULT



def send_crossing_signal(track_id, center_x, center_y):
    global PLC_LAST_TRIGGER
    now = time.time()
    if now - PLC_LAST_TRIGGER < PLC_TRIGGER_COOLDOWN:
        return  # skip to avoid spamming PLC
    PLC_LAST_TRIGGER = now

    print(f"\n🚨 LINE CROSSED! brass ID: {track_id} at position ({center_x}, {center_y})")

    test_m0_trigger()
    print("🚨 Signal sent to PLC!\n")



# def preprocess_frame_gpu(frame_np, target_size=640):
#     gpu_frame = cv2.cuda.GpuMat()
#     gpu_frame.upload(frame_np)
#     gpu_resized = cv2.cuda.resize(gpu_frame, (target_size, target_size), interpolation=cv2.INTER_LINEAR)
    
#     # BGR to RGB on GPU
#     gpu_rgb = cv2.cuda.cvtColor(gpu_resized, cv2.COLOR_BGR2RGB)
    
#     # Zero-copy conversion to PyTorch tensor (HWC format, uint8)
#     tensor_hwc = opencv_gpu_mat_as_pytorch_tensor(gpu_rgb)
    
#     # Convert to float32 and normalize to [0, 1]
#     tensor_hwc = tensor_hwc.float() / 255.0
    
#     # Convert HWC to CHW format
#     tensor_chw = tensor_hwc.permute(2, 0, 1)
    
#     # Add batch dimension: CHW -> BCHW
#     tensor_bchw = tensor_chw.unsqueeze(0)
    
#     return tensor_bchw


def preprocess_frame_gpu(frame_np, target_size=640):
    gpu_frame = cv2.cuda.GpuMat()
    gpu_frame.upload(frame_np)

    gpu_resized = cv2.cuda.resize(gpu_frame, (target_size, target_size), interpolation=cv2.INTER_LINEAR)
    gpu_rgb = cv2.cuda.cvtColor(gpu_resized, cv2.COLOR_BGR2RGB)

    # Convert to float32 directly in OpenCV GPU
    gpu_rgb_f32 = cv2.cuda_GpuMat()
    gpu_rgb.convertTo(gpu_rgb_f32, cv2.CV_32F, 1.0 / 255.0)

    # Convert to PyTorch tensor (HWC -> BCHW)
    tensor_hwc = opencv_gpu_mat_as_pytorch_tensor(gpu_rgb_f32)  # now float32
    tensor_bchw = tensor_hwc.permute(2, 0, 1).unsqueeze(0)  # BCHW
    return tensor_bchw


def realtime_basler_yolo_tracking():
    cuda_available = torch.cuda.is_available()
    print(f"  CUDA Available: {cuda_available}")
    
    # Load model
    print(f"\n[1/4] Loading YOLOv8 model...")
    try:
        TENSORRT_MODEL = "models/best.engine"
    
        if os.path.exists(TENSORRT_MODEL):
            print(f"  → Loading existing TensorRT engine: {TENSORRT_MODEL}")
            model = YOLO(TENSORRT_MODEL, task='detect')
            print("  ✓ TensorRT model loaded")
        else:
            print(f"  → TensorRT engine not found. Exporting from PT model...")
            EXPORT_FROM_PT = "models/best.pt"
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
        
    except Exception as e:
        print(f"  ✗ Model loading failed: {e}")
        return

    # Initialize Basler Camera
    print("\n[2/4] Connecting to Basler camera...")
    try:
        camera = pylon.InstantCamera(pylon.TlFactory.GetInstance().CreateFirstDevice())
        camera.Open()
        print(f"  ✓ Using camera: {camera.GetDeviceInfo().GetModelName()}")
    except Exception as e:
        print(f"  ✗ Camera connection failed: {e}")
        return
    
    # Set camera parameters
    camera.PixelFormat.Value = "BGR8"
    
    # Create image format converter
    converter = pylon.ImageFormatConverter()
    converter.OutputPixelFormat = pylon.PixelType_BGR8packed
    converter.OutputBitAlignment = pylon.OutputBitAlignment_MsbAligned
    
    # Start grabbing
    camera.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)
    
    # Initialize line crossing detector
    line_detector = LineCrossingDetector(LINE_Y_POSITION, frame_width=640)
    
    print(f"\n[3/4] Line crossing detection configured:")
    print(f"  Line position: y = {LINE_Y_POSITION}")
    print(f"  Detection mode: Top to Bottom crossing")
    print(f"  GPU preprocessing: ENABLED (Zero-Copy)")
    
    print("\n[4/4] Starting processing...")
    print("="*60 + "\n")
    
    try:
        inference_times = deque(maxlen=30)
        capture_times = deque(maxlen=30)
        preprocess_times = deque(maxlen=30)
        
        frame_count = 0
        detection_count = 0
        total_detections = 0
        total_crossings = 0
        
        # Tracking variables
        tracked_brass_ids = set()
        brass_detected_frames = set()
        
        while camera.IsGrabbing():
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
            
            try:
                # GPU-accelerated preprocessing (zero-copy after upload)
                preprocess_start = time.time()
                processed_tensor = preprocess_frame_gpu(cpu_frame, target_size=640)
                preprocess_times.append((time.time() - preprocess_start) * 1000)
                
                # Inference with tracking
                inference_start = time.time()
                with torch.no_grad():
                    results = model.track(
                        source=processed_tensor,
                        device=DEVICE,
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
                
                # Track active brass IDs for cleanup
                active_brass_ids = set()
                
                # Check for brass detections and line crossings
                brass_detected_this_frame = False
                if results[0].boxes.id is not None:
                    for i, box in enumerate(results[0].boxes):
                        class_id = int(box.cls[0])
                        track_id = int(box.id[0])
                        
                        if class_id == 0:  # brass class
                            brass_detected_this_frame = True
                            active_brass_ids.add(track_id)
                            
                            # Calculate center point
                            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                            center_x = int((x1 + x2) / 2)
                            center_y = int((y1 + y2) / 2)
                            
                            # New brass detected
                            if track_id not in tracked_brass_ids:
                                tracked_brass_ids.add(track_id)
                                print(f"\n🚶 NEW brass DETECTED! ID: {track_id}")
                            
                            # Check for line crossing
                            if line_detector.update(track_id, center_x, center_y):
                                total_crossings += 1
                                send_crossing_signal(track_id, center_x, center_y)
                
                if brass_detected_this_frame:
                    brass_detected_frames.add(frame_count)
                
                # Cleanup old tracks
                line_detector.cleanup_old_tracks(active_brass_ids)
                
                # Display frame with annotations (only every 2nd frame to reduce overhead)
                if DISPLAY_ENABLED and frame_count % 2 == 0:
                    annotated = results[0].plot()
                    
                    # Draw horizontal line with dynamic color (parallel to X-axis)
                    line_color = line_detector.get_line_color()
                    cv2.line(annotated, 
                            (0, LINE_Y_POSITION), 
                            (annotated.shape[1], LINE_Y_POSITION), 
                            line_color, 
                            LINE_THICKNESS)
                    
                    # Add line label
                    cv2.putText(annotated, "CROSSING LINE", 
                               (10, LINE_Y_POSITION - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, line_color, 2)
                    
                    # Draw red dots at center of bounding boxes
                    if results[0].boxes.id is not None:
                        for i, box in enumerate(results[0].boxes):
                            class_id = int(box.cls[0])
                            if class_id == 0:  # Only for brasss
                                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                                center_x = int((x1 + x2) / 2)
                                center_y = int((y1 + y2) / 2)
                                
                                # Draw red dot with white border
                                cv2.circle(annotated, (center_x, center_y), 5, (0, 0, 255), -1)
                                cv2.circle(annotated, (center_x, center_y), 6, (255, 255, 255), 1)
                    
                    # Display statistics and performance metrics
                    stats_text = f"Crossings: {total_crossings} | Tracked: {len(tracked_brass_ids)}"
                    cv2.putText(annotated, stats_text, (10, annotated.shape[0] - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    
                    # Show FPS
                    if len(inference_times) > 0:
                        avg_total_time = (np.mean(capture_times) + np.mean(preprocess_times) + 
                                        np.mean(inference_times))
                        fps = 1000 / avg_total_time if avg_total_time > 0 else 0
                        fps_text = f"FPS: {fps:.1f} | Preproc: {np.mean(preprocess_times):.1f}ms"
                        cv2.putText(annotated, fps_text, (10, 30),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    
                    cv2.imshow("Detection + Tracking", annotated)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                
            except Exception as e:
                print(f"⚠ Frame {frame_count} error: {e}")
                import traceback
                traceback.print_exc()
                continue
        
        # Final statistics
        print("\n" + "="*60)
        print("FINAL STATISTICS")
        print("="*60)
        print(f"Total frames captured: {frame_count}")
        print(f"Unique brasss tracked: {len(tracked_brass_ids)}")
        print(f"Total line crossings: {total_crossings}")
        print(f"Total detections: {total_detections}")
        if len(preprocess_times) > 0:
            print(f"Avg preprocessing time: {np.mean(preprocess_times):.2f}ms")
        if len(inference_times) > 0:
            print(f"Avg inference time: {np.mean(inference_times):.2f}ms")
        if len(capture_times) > 0:
            print(f"Avg capture time: {np.mean(capture_times):.2f}ms")
        print("="*60)

        # Release resources
        if DISPLAY_ENABLED:
            cv2.destroyAllWindows()
        camera.StopGrabbing()
        camera.Close()

        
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
    realtime_basler_yolo_tracking()