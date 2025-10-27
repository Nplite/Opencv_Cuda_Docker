#!/usr/bin/env python3
# -*- coding: utf-8 -*-


import os
import cv2
import torch
import numpy as np
import multiprocessing as mp
from ultralytics import YOLO

# Your zero-copy helper
from utils.memory_repr_pytorch import opencv_gpu_mat_as_pytorch_tensor


# ----------------------- CONFIG -----------------------

# Absolute paths are safer with multiprocessing
VIDEO_PATHS = [
                ("Rabs_ch12_20250624163704_20250624165139.mp4") for i in range(1, 13)
]

MODEL_PATH = os.path.abspath("best.engine")  # change if needed

IMGSZ = 1024
CONF = 0.3
IOU = 0.3

# GPU device to run on (single GPU). If you have multiple GPUs, assign per-worker.
DEVICE = 0

# Grid layout for single window
GRID_ROWS = 3
GRID_COLS = 4
CELL_SIZE = (480, 270)  # (width, height) per tile in the grid window

# Queue size cap to avoid memory bloat if display lags
QUEUE_MAXSIZE = 48

# Optional: limit FPS on display (None for unlimited)
DISPLAY_FPS = None  # e.g., 20 to throttle


# ----------------------- HELPERS -----------------------

def gpu_resize_nchw(t_nchw_float_rgb: torch.Tensor, out_h=1024, out_w=1024) -> torch.Tensor:
    return torch.nn.functional.interpolate(
        t_nchw_float_rgb, size=(out_h, out_w), mode='bilinear', align_corners=False
    )

def preprocess_gpu_bgr_to_nchw_rgb_float(
    gpu_bgr_mat: cv2.cuda.GpuMat,
    device_index: int,
    out_h=1024,
    out_w=1024
) -> torch.Tensor:
    """
    Zero-copy: OpenCV GpuMat (BGR, HWC) -> Torch (1,3,H,W) RGB float32 [0,1] on GPU.
    """
    # Step 1: Get HWC BGR tensor on GPU (zero-copy)
    t_hwc_bgr = opencv_gpu_mat_as_pytorch_tensor(gpu_bgr_mat)  # HWC, uint8 on cuda

    # Step 2: Convert to float32 and normalize (on GPU)
    t_hwc_float = t_hwc_bgr.to(dtype=torch.float32, device=f'cuda:{device_index}') / 255.0

    # Step 3: BGR -> RGB channel swap and HWC -> CHW -> NCHW
    t_hwc_rgb = t_hwc_float[:, :, [2, 1, 0]]
    t_nchw = t_hwc_rgb.permute(2, 0, 1).unsqueeze(0).contiguous()  # (1,3,H,W)

    # Resize
    if t_nchw.shape[2] != out_h or t_nchw.shape[3] != out_w:
        t_nchw = gpu_resize_nchw(t_nchw, out_h=out_h, out_w=out_w)

    return t_nchw


def make_grid(frames, rows: int, cols: int, cell_size=(320, 240)) -> np.ndarray:
    """
    Build a single BGR image grid from a list of frames.
    `frames` length should be >= rows*cols; missing frames are black tiles.
    """
    W, H = cell_size
    tiles = []
    for r in range(rows):
        row_imgs = []
        for c in range(cols):
            idx = r * cols + c
            if idx < len(frames) and frames[idx] is not None:
                f = cv2.resize(frames[idx], (W, H))
            else:
                f = np.zeros((H, W, 3), dtype=np.uint8)
            row_imgs.append(f)
        tiles.append(np.hstack(row_imgs))
    return np.vstack(tiles)


# ----------------------- WORKER -----------------------

def worker_process(video_path: str, idx: int, out_queue: mp.Queue, device_for_worker: int):
    """
    Decode frames (GPU NVDEC if possible, else CPU), preprocess on GPU, run YOLO,
    and send annotated BGR frames to the main process via out_queue.
    """
    try:
        # Bind CUDA context for this process
        cv2.cuda.setDevice(device_for_worker)
        torch.cuda.set_device(device_for_worker)
    except Exception as e:
        print(f"[Worker {idx}] CUDA device set failed: {e}")

    if not os.path.exists(video_path):
        print(f"[Worker {idx}] File not found: {video_path}")
        out_queue.put((idx, None))  # signal done
        return

    # Load YOLO once per process
    try:
        model = YOLO(MODEL_PATH)
    except Exception as e:
        print(f"[Worker {idx}] Failed to load model: {e}")
        out_queue.put((idx, None))
        return

    # Try GPU VideoReader
    gpu_reader = None
    cap = None
    use_gpu_decode = False
    try:
        params = cv2.cudacodec.VideoReaderInitParams()
        # You can tune params.minNumDecodeSurfaces if needed
        gpu_reader = cv2.cudacodec.createVideoReader(video_path, params=params)
        # Some builds support explicit color format selection:
        # gpu_reader.set(cv2.cudacodec.COLOR_FORMAT_BGR)
        use_gpu_decode = True
        print(f"[Worker {idx}] Using NVDEC for {os.path.basename(video_path)}")
    except Exception as e:
        print(f"[Worker {idx}] NVDEC unavailable, falling back to CPU decode: {e}")
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"[Worker {idx}] Failed to open with VideoCapture: {video_path}")
            out_queue.put((idx, None))
            return

    try:
        while True:
            if use_gpu_decode:
                ret, gpu_frame = gpu_reader.nextFrame()
                if not ret:
                    break
            else:
                ret, frame = cap.read()
                if not ret:
                    break
                # Upload CPU frame -> GPU GpuMat
                gpu_frame = cv2.cuda_GpuMat()
                gpu_frame.upload(frame)

            # Preprocess to NCHW float RGB on GPU
            input_tensor = preprocess_gpu_bgr_to_nchw_rgb_float(
                gpu_frame, device_index=device_for_worker, out_h=IMGSZ, out_w=IMGSZ
            )

            # YOLO inference
            results = model.predict(
                input_tensor, conf=CONF, iou=IOU, device=device_for_worker, verbose=False
            )

            # results[0].plot() returns BGR np.ndarray (CPU numpy)
            vis_bgr = results[0].plot(
                conf=False,
                line_width=1,
                labels=True,
                boxes=True,
                masks=False,
                probs=False,
                show=False,
                save=False,
                color_mode="class",
            )

            # Emit to main process (non-blocking preferred—use try/except if you set a small queue)
            try:
                out_queue.put((idx, vis_bgr), timeout=0.2)
            except Exception:
                # If the queue is full, drop the frame (keeps latency low)
                pass

    except Exception as e:
        print(f"[Worker {idx}] Runtime error: {e}")

    finally:
        # Signal completion for this worker
        out_queue.put((idx, None))
        if cap is not None:
            cap.release()
        # gpu_reader has no explicit release; it goes out of scope
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass

        print(f"[Worker {idx}] Finished.")


# ----------------------- MAIN / DISPLAY -----------------------

def display_loop(out_queue: mp.Queue, n_videos: int):
    """
    Receives frames from workers, builds a grid, and shows it in one window.
    Stops when 'q' is pressed or all workers have signaled completion.
    """
    frames = [None] * n_videos
    alive = [True] * n_videos
    done_count = 0

    # Optional FPS throttle
    if DISPLAY_FPS is not None and DISPLAY_FPS > 0:
        import time
        next_deadline = 0.0
        frame_interval = 1.0 / float(DISPLAY_FPS)
    else:
        time = None

    window_name = "Detections (12-view grid)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    while True:
        # Pull as many frames as available quickly
        try:
            # Small timeout to allow GUI to refresh
            idx, frame = out_queue.get(timeout=0.01)
            if frame is None:
                # This worker ended
                if alive[idx]:
                    alive[idx] = False
                    done_count += 1
            else:
                frames[idx] = frame
        except Exception:
            pass

        # If all workers done and we have shown the last grid, exit
        if done_count == n_videos:
            # show final grid one last time (optional)
            grid = make_grid(frames, GRID_ROWS, GRID_COLS, CELL_SIZE)
            cv2.imshow(window_name, grid)
            cv2.waitKey(500)  # brief pause
            break

        # Build & show grid if we have at least one frame
        if any(f is not None for f in frames):
            if DISPLAY_FPS is not None and DISPLAY_FPS > 0:
                now = time.time()
                if now < next_deadline:
                    # Skip rendering until it's time
                    pass
                else:
                    grid = make_grid(frames, GRID_ROWS, GRID_COLS, CELL_SIZE)
                    cv2.imshow(window_name, grid)
                    next_deadline = now + frame_interval
            else:
                grid = make_grid(frames, GRID_ROWS, GRID_COLS, CELL_SIZE)
                cv2.imshow(window_name, grid)

        # Handle keyboard
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cv2.destroyAllWindows()


def assign_device_for_worker(idx: int) -> int:
    """
    If you have multiple GPUs, map idx -> device here.
    For single GPU setups, always return DEVICE.
    """
    return DEVICE


def main():
    # Safer start method across platforms when using CUDA/PyTorch
    mp.set_start_method("spawn", force=True)

    # Validate layout vs number of videos
    assert GRID_ROWS * GRID_COLS >= len(VIDEO_PATHS), \
        f"Grid {GRID_ROWS}x{GRID_COLS} cannot fit {len(VIDEO_PATHS)} videos."

    out_queue = mp.Queue(maxsize=QUEUE_MAXSIZE)

    # Launch workers
    procs = []
    for idx, video in enumerate(VIDEO_PATHS):
        dev = assign_device_for_worker(idx)
        p = mp.Process(target=worker_process, args=(video, idx, out_queue, dev), daemon=True)
        p.start()
        procs.append(p)

    # Run display in main process
    try:
        display_loop(out_queue, len(VIDEO_PATHS))
    except KeyboardInterrupt:
        pass
    finally:
        # Cleanup child processes
        for p in procs:
            if p.is_alive():
                p.terminate()
        for p in procs:
            p.join(timeout=1.0)


if __name__ == "__main__":
    main()
