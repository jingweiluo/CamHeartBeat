"""Shared CPU and OpenCV runtime throttling for live inference threads."""
from contextlib import nullcontext
import os
import threading

DEFAULT_TORCH_DEVICE = "cpu"
TORCH_DEVICE_ENV = "CAMHEARTBEAT_DEVICE"

CPU_INFERENCE_LOCK = threading.Lock()
_CONFIG_LOCK = threading.Lock()
_OPENCV_CONFIGURED = False


def configured_torch_device(device=None):
    """Resolve the requested PyTorch device spec (default: cpu; supports auto/gpu/cuda)."""
    raw = os.environ.get(TORCH_DEVICE_ENV, DEFAULT_TORCH_DEVICE) if device is None else device
    spec = str(raw).strip().lower()
    if spec == "gpu":
        return "cuda"
    return spec or DEFAULT_TORCH_DEVICE


def resolve_torch_device(torch_mod, device=None):
    """Resolve a PyTorch device object from explicit arg or CAMHEARTBEAT_DEVICE."""
    if isinstance(device, torch_mod.device):
        return device
    spec = configured_torch_device(device)
    if spec == "auto":
        return torch_mod.device("cuda" if torch_mod.cuda.is_available() else "cpu")
    return torch_mod.device(spec)


def recommended_torch_cpu_threads(num_threads=None):
    """Cap PyTorch CPU threads so camera, face detection and Flask stay responsive."""
    if num_threads is not None:
        return max(1, int(num_threads))
    cpus = os.cpu_count() or 2
    return max(1, min(6, cpus // 2))


def configure_torch_cpu_threads(torch_mod, num_threads=None):
    threads = recommended_torch_cpu_threads(num_threads)
    torch_mod.set_num_threads(threads)
    return threads


def cpu_inference_guard(device):
    """Serialize heavy PyTorch CPU forward passes across estimators; no-op on GPU."""
    if device is not None and getattr(device, "type", str(device)) == "cpu":
        return CPU_INFERENCE_LOCK
    return nullcontext()


def configure_opencv_threads(max_threads=4):
    """Prevent OpenCV from waking all logical cores on every small per-frame call."""
    global _OPENCV_CONFIGURED
    with _CONFIG_LOCK:
        if _OPENCV_CONFIGURED:
            return
        try:
            import cv2

            cpus = os.cpu_count() or 4
            target = max(1, min(int(max_threads), max(1, cpus // 3)))
            cv2.setNumThreads(target)
        except Exception:  # noqa: BLE001
            pass
        _OPENCV_CONFIGURED = True
