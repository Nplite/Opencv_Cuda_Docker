from utils.opencv_data import preprocess_gpu_bgr_to_nchw_rgb_float
from ultralytics import YOLO
from utils.plc import test_m0_trigger
from utils.line_detector import LineCrossingDetector
from pypylon import pylon
import cv2
import time
import os
import torch

# Settings
MODEL_PATH = 'models/yolov8n.engine'
IMGSZ = 640
CONF_THRESHOLD = 0.25
IOU = 0.45
LINE_Y_POSITION = 1620
LINE_THICKNESS = 2
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DISPLAY_ENABLED = True
PLC_LAST_TRIGGER = 0
PLC_TRIGGER_COOLDOWN = 2  # seconds
LINE_THICKNESS = 6  # increased line thickness
TEXT_SCALE = 1.5   # increased text size
TEXT_THICKNESS = 5
DOT_RADIUS = 10
DOT_BORDER = 3
TRAJECTORY_THICKNESS = 5


# Counters and trackers
total_detections = 0
detection_count = 0
total_crossings = 0
processed_count = 0
tracked_brass_ids = set()
brass_detected_frames = set()

# Initialize line detector
line_detector = LineCrossingDetector(LINE_Y_POSITION)

# Load model
model = YOLO(MODEL_PATH)

# Setup Basler camera
camera = pylon.InstantCamera(pylon.TlFactory.GetInstance().CreateFirstDevice())
camera.Open()
camera.StartGrabbing()

converter = pylon.ImageFormatConverter()
converter.OutputPixelFormat = pylon.PixelType_BGR8packed

# Function to send signal to PLC
def send_crossing_signal(track_id, center_x, center_y):
    global PLC_LAST_TRIGGER
    now = time.time()
    if now - PLC_LAST_TRIGGER < PLC_TRIGGER_COOLDOWN:
        return  # skip to avoid spamming PLC
    PLC_LAST_TRIGGER = now

    print(f"\n🚨 LINE CROSSED! brass ID: {track_id} at position ({center_x}, {center_y})")

    test_m0_trigger()
    print("🚨 Signal sent to PLC!\n")

    cuda_available = torch.cuda.is_available()
    print(f"  CUDA Available: {cuda_available}")



##################################################################################################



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
 
###########################################################################################

# Main loop
while camera.IsGrabbing():
    grab = camera.RetrieveResult(5000, pylon.TimeoutHandling_ThrowException)
    if grab.GrabSucceeded():
        img = converter.Convert(grab)
        cpu_frame = img.GetArray()
        cpu_frame_rgb = cv2.cvtColor(cpu_frame, cv2.COLOR_BGR2RGB)

        try:
            # Inference with tracking
            with torch.no_grad():
                results = model.track(
                    source=cpu_frame_rgb,
                    device=DEVICE,
                    verbose=False,
                    conf=CONF_THRESHOLD,
                    iou=IOU,
                    imgsz=IMGSZ,
                    persist=True,
                    tracker="bytetrack.yaml"
                )

            # Count detections
            detections = len(results[0].boxes)
            total_detections += detections
            if detections > 0:
                detection_count += 1

            # Track active brass IDs
            active_brass_ids = set()
            brass_detected_this_frame = False

            if results[0].boxes.id is not None:
                for i, box in enumerate(results[0].boxes):
                    class_id = int(box.cls[0])
                    track_id = int(box.id[0])

                    if class_id == 0:  # brass class
                        brass_detected_this_frame = True
                        active_brass_ids.add(track_id)

                        # Calculate center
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
                brass_detected_frames.add(processed_count)

            # Cleanup old tracks
            line_detector.cleanup_old_tracks(active_brass_ids)

            # Display frame with annotations
            if DISPLAY_ENABLED:
                annotated = results[0].plot()

                # Draw horizontal crossing line
                line_color = line_detector.get_line_color() if hasattr(line_detector, 'get_line_color') else (0,0,255)
                cv2.line(annotated, (0, LINE_Y_POSITION),
                        (annotated.shape[1], LINE_Y_POSITION),
                        line_color,
                        LINE_THICKNESS)

                # Add line label
                cv2.putText(annotated, "CROSSING LINE",
                            (10, LINE_Y_POSITION - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, TEXT_SCALE, line_color, TEXT_THICKNESS)

                # Draw red dots at centers and trajectories
                if results[0].boxes.id is not None:
                    for i, box in enumerate(results[0].boxes):
                        class_id = int(box.cls[0])
                        if class_id == 0:  # only brass
                            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                            center_x = int((x1 + x2) / 2)
                            center_y = int((y1 + y2) / 2)

                            cv2.circle(annotated, (center_x, center_y), DOT_RADIUS, (0,0,255), -1)
                            cv2.circle(annotated, (center_x, center_y), DOT_RADIUS + 1, (255,255,255), DOT_BORDER)

                            # Draw trajectory from line_detector if exists
                            if track_id in line_detector.track_positions:
                                positions = line_detector.track_positions[track_id]
                                for j in range(1, len(positions)):
                                    pt1 = (int(positions[j-1][0]), int(positions[j-1][1]))
                                    pt2 = (int(positions[j][0]), int(positions[j][1]))
                                    cv2.line(annotated, pt1, pt2, (255,0,0), TRAJECTORY_THICKNESS)


                # Display stats
                stats_text = f"Crossings: {total_crossings} | Tracked: {len(tracked_brass_ids)}"
                cv2.putText(annotated, stats_text, (10, annotated.shape[0]-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

                # Show frame
                cv2.imshow("Detections & Tracking", cv2.resize(annotated, (640, 720)))

            processed_count += 1

        except Exception as e:
            print(f"Error: {e}")
            break

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()
torch.cuda.empty_cache()

