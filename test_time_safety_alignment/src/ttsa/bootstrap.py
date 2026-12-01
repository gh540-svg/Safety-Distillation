"""Preload Windows PyTorch dependencies; do not alter the installed environment."""
import ctypes
import importlib.util
import os
from pathlib import Path
import sys

_handles = []


def bootstrap():
    if sys.platform != "win32" or sys.version_info < (3, 12) or _handles:
        return
    spec = importlib.util.find_spec("torch")
    if spec is None or spec.origin is None:
        return
    folder = Path(spec.origin).parent / "lib"
    if not folder.exists():
        return
    _handles.append(os.add_dll_directory(str(folder)))
    for name in ("c10.dll", "c10_cuda.dll", "torch_cpu.dll", "torch_cuda.dll", "shm.dll", "torch_python.dll"):
        path = folder / name
        if path.is_file():
            _handles.append(ctypes.WinDLL(str(path)))
