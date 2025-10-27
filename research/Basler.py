import cv2
import os
import torch
from ultralytics import YOLO
from pypylon import pylon
import time
import numpy as np
from collections import deque

DEVICE = 0
DISPLAY_ENABLED = True
SKIP_FRAMES = 1
CONF_THRESHOLD = 0.25

# Line crossing configuration
LINE_Y_POSITION = 420  # Y-coordinate of horizontal line (center of 640px frame)
LINE_COLOR_DEFAULT = (0, 255, 0)  # Green
LINE_COLOR_CROSSED = (0, 0, 255)  # Red
LINE_THICKNESS = 3
LINE_ALERT_DURATION = 2.0  # Seconds to keep line red after crossing


class LineCrossingDetector:
    """Tracks person movements and detects line crossings from top to bottom"""
    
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
    print(f"\n🚨 LINE CROSSED! Person ID: {track_id} at position ({center_x}, {center_y})")
    # Add your custom logic here:
    # - Send GPIO signal
    # - Trigger API call
    # - Save event to database
    # - Send notifi+cation
    pass


def realtime_basler_yolo_tracking():
    cuda_available = torch.cuda.is_available()
    print(f"  CUDA Available: {cuda_available}")
    
    # Load model
    print(f"\n[1/4] Loading YOLOv8 model...")
    try:
        TENSORRT_MODEL = "yolov8n.engine"
    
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
    camera.PixelFormat = "BGR8"
    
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
        total_crossings = 0
        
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
                
                # Track active person IDs for cleanup
                active_person_ids = set()
                
                # Check for person detections and line crossings
                person_detected_this_frame = False
                if results[0].boxes.id is not None:
                    for i, box in enumerate(results[0].boxes):
                        class_id = int(box.cls[0])
                        track_id = int(box.id[0])
                        
                        if class_id == 0:  # Person class
                            person_detected_this_frame = True
                            active_person_ids.add(track_id)
                            
                            # Calculate center point
                            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                            center_x = int((x1 + x2) / 2)
                            center_y = int((y1 + y2) / 2)
                            
                            # New person detected
                            if track_id not in tracked_person_ids:
                                tracked_person_ids.add(track_id)
                                print(f"\n🚶 NEW PERSON DETECTED! ID: {track_id}")
                            
                            # Check for line crossing
                            if line_detector.update(track_id, center_x, center_y):
                                total_crossings += 1
                                send_crossing_signal(track_id, center_x, center_y)
                
                if person_detected_this_frame:
                    person_detected_frames.add(processed_count)
                
                # Cleanup old tracks
                line_detector.cleanup_old_tracks(active_person_ids)
                
                # Display frame with annotations
                if DISPLAY_ENABLED:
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
                            if class_id == 0:  # Only for persons
                                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                                center_x = int((x1 + x2) / 2)
                                center_y = int((y1 + y2) / 2)
                                
                                # Draw red dot with white border
                                cv2.circle(annotated, (center_x, center_y), 5, (0, 0, 255), -1)
                                cv2.circle(annotated, (center_x, center_y), 6, (255, 255, 255), 1)
                                
                                # Draw trajectory line if available
                                track_id = int(box.id[0])
                                if track_id in line_detector.track_positions:
                                    positions = list(line_detector.track_positions[track_id])
                                    if len(positions) > 1:
                                        for j in range(len(positions) - 1):
                                            pt1 = (int(positions[j][0]), int(positions[j][1]))
                                            pt2 = (int(positions[j+1][0]), int(positions[j+1][1]))
                                            cv2.line(annotated, pt1, pt2, (255, 0, 0), 2)
                    
                    # Display statistics
                    stats_text = f"Crossings: {total_crossings} | Tracked: {len(tracked_person_ids)}"
                    cv2.putText(annotated, stats_text, (10, annotated.shape[0] - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    
                    cv2.imshow("Detection + Tracking", annotated)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                
            except Exception as e:
                print(f"⚠ Frame {processed_count} error: {e}")
                continue
        
        # Final statistics
        elapsed = time.time() - start_time
        print("\n" + "="*60)
        print("FINAL STATISTICS")
        print("="*60)
        print(f"Total frames captured: {frame_count}")
        print(f"Frames processed: {processed_count}")
        print(f"Unique persons tracked: {len(tracked_person_ids)}")
        print(f"Total line crossings: {total_crossings}")
        print(f"Total detections: {total_detections}")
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