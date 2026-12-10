"""GPU detection helpers.

Not used by the observers; provided for scripts that want to choose a GPU
training configuration (e.g. `device="cuda"`) when one is available.
"""

import subprocess
import sys
from typing import Dict, Any


def is_gpu_available() -> bool:
    """Return whether a CUDA GPU appears to be available.

    Tries, in order, the first of these that can be imported: CuPy
    (`cupy.cuda.is_available()`), PyTorch (`torch.cuda.is_available()`) and
    TensorFlow (any physical `"GPU"` device). Only the first importable
    library is asked, even if it reports no GPU. If none is installed, it
    runs `nvidia-smi` (5 s timeout) and reports whether it exits with code 0.

    This is a quick heuristic; it does not check that LightGBM, XGBoost or
    CatBoost were built with GPU support.

    Returns:
        `True` if the check finds a GPU, `False` otherwise (including when
        `nvidia-smi` is missing or times out).

    Examples:
        ```python
        from boostwatch.utils.gpu_utils import is_gpu_available

        params = {"device": "cuda"} if is_gpu_available() else {}
        ```
    """
    try:
        # Try to import cupy or check for CUDA
        import cupy as cp
        return cp.cuda.is_available()
    except ImportError:
        try:
            # Try torch
            import torch
            return torch.cuda.is_available()
        except ImportError:
            # Try tensorflow
            try:
                import tensorflow as tf
                return len(tf.config.list_physical_devices('GPU')) > 0
            except ImportError:
                # Fallback: check nvidia-smi
                try:
                    result = subprocess.run(
                        ['nvidia-smi'], 
                        capture_output=True, 
                        text=True, 
                        timeout=5
                    )
                    return result.returncode == 0
                except (subprocess.TimeoutExpired, FileNotFoundError):
                    return False


def get_gpu_info() -> Dict[str, Any]:
    """Return basic information about the first CUDA GPU, as seen by CuPy.

    Only CuPy is consulted. Without CuPy installed (or with CuPy reporting no
    GPU) the defaults below are returned, so this can say
    `"available": False` while `is_gpu_available()` returns `True` through
    another library or `nvidia-smi`.

    Returns:
        A dict with keys:

        - `"available"` (`bool`): `True` if CuPy reports a CUDA device.
        - `"device_count"` (`int`): number of CUDA devices; 0 if unavailable.
        - `"device_name"` (`str` or `None`): name of device 0, if available.
        - `"driver_version"` (`None`): reserved; currently always `None`.
        - `"cuda_version"` (`None`): reserved; currently always `None`.

    Examples:
        ```python
        from boostwatch.utils.gpu_utils import get_gpu_info

        info = get_gpu_info()
        if info["available"]:
            print(info["device_count"], info["device_name"])
        ```
    """
    info = {
        "available": False,
        "device_count": 0,
        "device_name": None,
        "driver_version": None,
        "cuda_version": None
    }
    
    try:
        import cupy as cp
        if cp.cuda.is_available():
            info["available"] = True
            info["device_count"] = cp.cuda.runtime.getDeviceCount()
            # Get device properties
            if info["device_count"] > 0:
                props = cp.cuda.runtime.getDeviceProperties(0)
                info["device_name"] = props["name"].decode('utf-8')
    except ImportError:
        pass
        
    return info