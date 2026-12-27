"""Keep Windows awake while the overnight queue is alive."""
import ctypes
import os
from pathlib import Path
import time

folder = Path(__file__).resolve().parent
pid = int((folder / "evaluation.pid").read_text().strip())
kernel = ctypes.WinDLL("kernel32", use_last_error=True)
kernel.OpenProcess.argtypes = (ctypes.c_uint, ctypes.c_int, ctypes.c_uint)
kernel.OpenProcess.restype = ctypes.c_void_p
kernel.WaitForSingleObject.argtypes = (ctypes.c_void_p, ctypes.c_uint)
kernel.WaitForSingleObject.restype = ctypes.c_uint
kernel.CloseHandle.argtypes = (ctypes.c_void_p,)
kernel.SetThreadExecutionState.argtypes = (ctypes.c_uint,)
kernel.SetThreadExecutionState.restype = ctypes.c_uint
handle = kernel.OpenProcess(0x00100000, False, pid)
if not handle:
    raise ctypes.WinError(ctypes.get_last_error())
if not kernel.SetThreadExecutionState(0x80000001):
    raise ctypes.WinError(ctypes.get_last_error())
print(f"Sleep prevention active in PID {os.getpid()} while queue PID {pid} runs.", flush=True)
try:
    result=kernel.WaitForSingleObject(handle,0xffffffff)
    if result != 0:
        raise ctypes.WinError(ctypes.get_last_error())
finally:
    kernel.SetThreadExecutionState(0x80000000)
    kernel.CloseHandle(handle)

