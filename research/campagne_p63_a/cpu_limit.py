"""Limiter le processus à la moitié de son affinité Windows disponible."""
import ctypes
import os


def limit_to_half():
    if os.name!='nt': raise RuntimeError('Limite CPU prévue pour Windows')
    from ctypes import wintypes
    k=ctypes.WinDLL('kernel32',use_last_error=True)
    k.GetCurrentProcess.restype=wintypes.HANDLE
    k.GetProcessAffinityMask.argtypes=[wintypes.HANDLE,ctypes.POINTER(ctypes.c_size_t),ctypes.POINTER(ctypes.c_size_t)]
    k.SetProcessAffinityMask.argtypes=[wintypes.HANDLE,ctypes.c_size_t]
    handle=k.GetCurrentProcess(); process=ctypes.c_size_t(); system=ctypes.c_size_t()
    if not k.GetProcessAffinityMask(handle,ctypes.byref(process),ctypes.byref(system)):
        raise ctypes.WinError(ctypes.get_last_error())
    bits=[1<<i for i in range(8*ctypes.sizeof(ctypes.c_size_t)) if process.value & (1<<i)]
    count=max(1,len(bits)//2); mask=sum(bits[:count])
    if not k.SetProcessAffinityMask(handle,mask): raise ctypes.WinError(ctypes.get_last_error())
    for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[name]=str(count)
    return count
