"""Torch-first operational entry; no modification to original experiment files."""
import faulthandler
from pathlib import Path
import runpy
import sys

faulthandler.enable()
print('CALIBRATED_RUNTIME_ENTRY_120Q_V2',flush=True)
import torch
print('TORCH_IMPORT_OK '+torch.__version__,flush=True)
import numpy
print('NUMPY_IMPORT_OK '+numpy.__version__,flush=True)
script=Path(__file__).resolve().with_name('run_calibrated_reward_study_v2.py')
sys.argv[0]=str(script)
runpy.run_path(str(script),run_name='__main__')
