import cv2
import torch
from ultralytics import YOLO



### THIS CODE IS WORKING FINE YOU JUST NEED TO RUN IT AS USING THIS DOCKERFILE ###
'''
1. docker pull npkite/opencvgpu:new_8.9
2. docker run --gpus all -it --rm \
    -v /tmp/.X11-unix:/tmp/.X11-unix \
    -e DISPLAY=$DISPLAY \
    -v /home/aiserver/Desktop/Cuda_setup:/workspace \
    -v /dev/bus/usb:/dev/bus/usb \
    --privileged \
    opencv-cuda:new_8.9 /bin/bash'''

# Your zero-copy helpers
# from utils.memory_repr_pytorch import opencv_gpu_mat_as_pytorch_tensor


# Zero-copy GPU memory interface
OPENCV_TO_NUMPY_MAP = {
    cv2.CV_8U: '|u1',
    cv2.CV_8S: '|i1',
    cv2.CV_16U: '<u2',
    cv2.CV_16S: '<i2',
    cv2.CV_32S: '<i4',
    cv2.CV_32F: '<f4',
    cv2.CV_64F: '<f8',
}
class OpenCVGpuMatCudaInterface:
    """OpenCV GpuMat __cuda_array_interface__."""
    def __init__(self, gpu_mat: cv2.cuda.GpuMat):
        width, height = gpu_mat.size()
        channels = gpu_mat.channels()
        type_str = OPENCV_TO_NUMPY_MAP.get(gpu_mat.depth())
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

def opencv_gpu_mat_pytorch_tensor(gpu_mat: cv2.cuda.GpuMat) -> torch.Tensor:
    """Returns PyTorch tensor in HWC format for the given OpenCV GpuMat (zero-copy)."""
    return torch.as_tensor(OpenCVGpuMatCudaInterface(gpu_mat), device='cuda')


# Settings
VIDEO_PATH = 'rtsp://192.168.1.144:8080/h264_ulaw.sdp'
MODEL_PATH = 'models/yolov8n.engine'
IMGSZ = 640     
CONF = 0.3        
IOU = 0.3        
max_det=2
DEVICE = 0

cv2.cuda.setDevice(DEVICE)
torch.cuda.set_device(DEVICE)

def gpu_resize_nchw(t_nchw_float_rgb: torch.Tensor, out_h=640, out_w=640) -> torch.Tensor:
    """
    Resize an (N,3,H,W) float RGB tensor on GPU using bilinear interpolation.
    """
    return torch.nn.functional.interpolate(
        t_nchw_float_rgb, size=(out_h, out_w), mode='bilinear', align_corners=False
    )

def preprocess_gpu_bgr_to_nchw_rgb_float(gpu_bgr_mat: cv2.cuda.GpuMat, out_h=640, out_w=640) -> torch.Tensor:
    """
    Zero-copy: OpenCV GpuMat (BGR, HWC) -> Torch (1,3,H,W) RGB float32 [0,1] on GPU.
    Uses your opencv_gpu_mat_as_pytorch_tensor method.
    """
    # Step 1: Get HWC BGR tensor on GPU (zero-copy)
    t_hwc_bgr = opencv_gpu_mat_pytorch_tensor(gpu_bgr_mat)  # HWC, uint8 on cuda

    # Step 2: Convert to float32 and normalize (on GPU)
    t_hwc_float = t_hwc_bgr.to(dtype=torch.float32, device=f'cuda:{DEVICE}') / 255.0

    # Step 3: BGR -> RGB channel swap and HWC -> CHW -> NCHW
    t_hwc_rgb = t_hwc_float[:, :, [2,1,0]] 
    
    # HWC -> CHW -> NCHW
    t_nchw = t_hwc_rgb.permute(2, 0, 1).unsqueeze(0).contiguous()  # (1,3,H,W)

    # Resize if needed
    if t_nchw.shape[2] != out_h or t_nchw.shape[3] != out_w:
        t_nchw = gpu_resize_nchw(t_nchw, out_h=out_h, out_w=out_w)

    return t_nchw 

def main():
    # Load model
    model = YOLO(MODEL_PATH)
    # model = model.to(f'cuda:{DEVICE}')

    # OpenCV CUDA video reader
    params = cv2.cudacodec.VideoReaderInitParams()
    # Decode at native size, then we control resizing in our torch pipeline
    # If you prefer decode-side resize, you could set params.targetSz = (IMGSZ, IMGSZ)
    params.minNumDecodeSurfaces = 8

    video_reader = cv2.cudacodec.createVideoReader(VIDEO_PATH, params=params)
    video_reader.set(cv2.cudacodec.COLOR_FORMAT_BGR)

    while True:
        ret, gpu_frame = video_reader.nextFrame()
        if not ret:
            break

        try:
            # Preprocess to the model’s expected tensor
            input_tensor = preprocess_gpu_bgr_to_nchw_rgb_float(
                gpu_bgr_mat=gpu_frame,
                out_h=IMGSZ,
                out_w=IMGSZ
            )

            # Predict
            results = model.predict(
                input_tensor,
                conf=CONF,
                iou=IOU,
                device=DEVICE,
                verbose=True
            )

            # Visualize
            vis_bgr = results[0].plot(conf = False,
            line_width= 1, labels = True,
            boxes = True, masks = False, probs = False,
            show = False, save = False, color_mode = "class",)
            vis_rgb = vis_bgr[..., ::-1]
            cv2.imshow('Detections', cv2.resize(vis_rgb, (640, 720)))
        except Exception as e:
            print(f"Error in processing: {e}")
            break

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cv2.destroyAllWindows()
    torch.cuda.empty_cache()

if __name__ == '__main__':
    main()




