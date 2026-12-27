"""Keep the GPU queue serial and Windows awake for the seed replications."""
import ctypes
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
kernel = ctypes.WinDLL("kernel32", use_last_error=True)
kernel.SetThreadExecutionState.argtypes = (ctypes.c_uint,)
kernel.SetThreadExecutionState.restype = ctypes.c_uint
if not kernel.SetThreadExecutionState(0x80000001):
    raise ctypes.WinError(ctypes.get_last_error())
try:
    for seed in (123,2024):
        print(f"Launching seed {seed}",flush=True)
        command=[sys.executable,"-u",str(root/"run_queue.py"),"queue","--seed",str(seed)]
        result=subprocess.run(command)
        print(f"Seed {seed} queue exit {result.returncode}",flush=True)
finally:
    kernel.SetThreadExecutionState(0x80000000)
