"""Operational Windows DLL import-order recovery; frozen experiment code is unchanged."""
import faulthandler
from pathlib import Path
import runpy
import sys

faulthandler.enable()
print('RUNTIME_ENTRY_START '+sys.version.split()[0],flush=True)
# The successful compatibility probe imported torch first. Loading numpy first
# in the new journal verifier preceded two UCRT aborts, so reproduce that probe's
# import order without changing the model, algorithm or any frozen run input.
import torch
print('TORCH_IMPORT_OK '+torch.__version__,flush=True)
import numpy
print('NUMPY_IMPORT_OK '+numpy.__version__,flush=True)
script=Path(__file__).resolve().with_name('run_expanded_test.py')
sys.argv[0]=str(script)
runpy.run_path(str(script),run_name='__main__')
