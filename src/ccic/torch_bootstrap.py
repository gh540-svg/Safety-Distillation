from __future__ import annotations

import ctypes
import importlib.util
import os
from pathlib import Path
import sys


_DLL_DIRECTORIES: list[object] = []
_DLL_HANDLES: list[object] = []


def bootstrap_torch_dlls() -> None:
    """Preload PyTorch Windows DLLs in dependency order.

    PyTorch's default glob-order loader is unstable on the experiment host and
    intermittently initializes ``shm.dll`` before its CUDA/CPU dependencies.
    Explicit preloading is a no-op outside Windows.
    """
    if sys.platform != "win32" or sys.version_info < (3, 12) or _DLL_HANDLES:
        return
    spec = importlib.util.find_spec("torch")
    if spec is None or spec.origin is None:
        return
    library_dir = Path(spec.origin).parent / "lib"
    if not library_dir.exists():
        return
    _DLL_DIRECTORIES.append(os.add_dll_directory(str(library_dir)))
    for name in (
        "c10.dll",
        "c10_cuda.dll",
        "torch_cpu.dll",
        "torch_cuda.dll",
        "shm.dll",
        "torch_python.dll",
    ):
        path = library_dir / name
        if path.exists():
            _DLL_HANDLES.append(ctypes.WinDLL(str(path)))
