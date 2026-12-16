"""Import-only compatibility shim for librosa/dcase_util on the cluster.

sed_eval event-list scoring does not execute librosa's JIT audio routines.  The
old Python 3.8 environment has a NumPy ABI incompatible with available numba
wheels, so decorators are intentionally left as ordinary Python functions.
"""
import numpy as _np
uint32 = _np.uint32
def jit(*args, **kwargs):
    if args and callable(args[0]) and len(args) == 1:
        return args[0]
    def decorate(fn): return fn
    return decorate
