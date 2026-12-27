"""Repeat the queue once after startup failures, preserving finished results."""
import ctypes
import os
from pathlib import Path
import subprocess
import sys

here = Path(__file__).resolve().parent
parent_pid = int(sys.argv[1])
kernel = ctypes.WinDLL("kernel32",use_last_error=True)
kernel.OpenProcess.argtypes = (ctypes.c_uint,ctypes.c_int,ctypes.c_uint)
kernel.OpenProcess.restype = ctypes.c_void_p
kernel.WaitForSingleObject.argtypes = (ctypes.c_void_p,ctypes.c_uint)
kernel.WaitForSingleObject.restype = ctypes.c_uint
kernel.CloseHandle.argtypes = (ctypes.c_void_p,)
kernel.SetThreadExecutionState.argtypes = (ctypes.c_uint,)
kernel.SetThreadExecutionState.restype = ctypes.c_uint
if not kernel.SetThreadExecutionState(0x80000001):
    raise ctypes.WinError(ctypes.get_last_error())
try:
    handle = kernel.OpenProcess(0x00100000,False,parent_pid)
    if handle:
        print(f"Waiting for queue PID {parent_pid}; failed jobs will retry serially.",flush=True)
        try:
            if kernel.WaitForSingleObject(handle,0xffffffff):
                raise ctypes.WinError(ctypes.get_last_error())
        finally:
            kernel.CloseHandle(handle)
    import json
    status=json.loads((here/"status.json").read_text(encoding="utf-8"))
    if any(job["state"]!="completed" for job in status["jobs"]):
        subprocess.run([sys.executable,"-u",str(here/"run_queue.py"),"queue"],check=True)
finally:
    kernel.SetThreadExecutionState(0x80000000)
