"""Small interface to the independent integer-flow and witness calculations."""
import ctypes
from pathlib import Path
import numpy as np

lib=ctypes.CDLL(str(Path(__file__).with_name('runs.so').resolve()))
lib.run_bounds.argtypes=[np.ctypeslib.ndpointer(np.uint8,ndim=3,flags="C_CONTIGUOUS"),
                         ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int,
                         np.ctypeslib.ndpointer(np.int32,ndim=2,flags="C_CONTIGUOUS")]
lib.run_bounds.restype=ctypes.c_int


def bounds(f,k):
    x=np.ascontiguousarray(f,dtype=np.uint8)
    n,m,h=x.shape
    out=np.zeros((n,5),dtype=np.int32)
    error=lib.run_bounds(x,n,m,h,k,out)
    if error:raise ValueError("Flow or witness mismatch",error)
    return out
