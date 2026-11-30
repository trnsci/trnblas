"""
trnblas — BLAS operations for AWS Trainium via NKI.

Provides Level 1 (vector), Level 2 (matrix-vector), and Level 3 (matrix-matrix)
BLAS operations with NKI kernel acceleration on Trainium hardware.
Part of the trnsci scientific computing suite.

Target workloads: DF-MP2 tensor contractions, Fock matrix builds,
Cholesky-based density fitting, and general scientific linear algebra.
"""

__version__ = "0.15.0"

# fp64-class vector arithmetic (float-float and exact integer paths)
from . import fp64

# Level 1 — Vector operations
from .level1 import asum, axpy, dot, iamax, nrm2, scal

# Level 2 — Matrix-vector operations
from .level2 import gemv, ger, symv, trmv

# Level 3 — Matrix-matrix operations
from .level3 import batched_gemm, gemm, gemm_fp64, metric_inv_half, symm, syrk, trmm, trsm

# Backend control
from .nki import (
    HAS_NKI,
    address_rotation,
    get_address_rotation,
    get_autotune,
    get_backend,
    get_cores,
    reset_address_rotation,
    set_address_rotation,
    set_autotune,
    set_backend,
    set_cores,
)

__all__ = [
    # Level 1
    "axpy",
    "dot",
    "nrm2",
    "scal",
    "asum",
    "iamax",
    # Level 2
    "gemv",
    "symv",
    "trmv",
    "ger",
    # Level 3
    "gemm",
    "gemm_fp64",
    "batched_gemm",
    "symm",
    "syrk",
    "trsm",
    "trmm",
    "metric_inv_half",
    # fp64-class vector arithmetic
    "fp64",
    # Backend
    "HAS_NKI",
    "set_backend",
    "set_autotune",
    "get_autotune",
    "get_backend",
    "set_cores",
    "get_cores",
    "set_address_rotation",
    "get_address_rotation",
    "reset_address_rotation",
    "address_rotation",
]
