"""
NKI dispatch for BLAS operations.

Backend selection mirrors trnfft: auto/pytorch/nki.
The GEMM kernel is the primary acceleration target — it uses stationary
tile reuse on the Tensor Engine for 2x fewer SBUF loads vs naive.
"""

from __future__ import annotations

import functools
import importlib.util
import json
import math
import os
import threading
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch

from . import allocator

try:
    import nki
    import nki.isa as nisa
    import nki.language as nl

    HAS_NKI = True
except ImportError:
    HAS_NKI = False

# When set, kernel-path failures re-raise instead of falling back to PyTorch.
# Used by the validation suite to catch silent kernel breakage during iteration.
_REQUIRE_NKI = os.environ.get("TRNBLAS_REQUIRE_NKI", "").lower() in ("1", "true", "yes")

# When set, dispatch bypasses torch_xla and runs kernels through
# `nki.simulate(kernel)(np_args)` on CPU. Lets us iterate kernels on any
# x86_64 Linux box without paying the NEFF compile + hardware dispatch
# cost. Semantics follow NKI 0.3.0's simulator: no NEFF compile, no
# SBUF/PSUM capacity checks, no latency/parallelism modelling. For
# correctness iteration only; hardware still owns perf numbers.
_USE_SIMULATOR = os.environ.get("TRNBLAS_USE_SIMULATOR", "").lower() in (
    "1",
    "true",
    "yes",
)


def _use_simulator() -> bool:
    return _USE_SIMULATOR and HAS_NKI


class NkiFallbackWarning(UserWarning):
    """Emitted once per distinct error when the NKI path silently falls
    back to torch.matmul. Prevents the class of bug where PATH / plugin
    misconfiguration causes every NKI call to hit torch without any
    user-visible signal — the v0.4.x-era 'libneuronpjrt-path' silent
    fallback is the motivating example.
    """


_fallback_warned: set[tuple[str, str]] = set()


def _warn_fallback(
    exc: BaseException,
    what: str = "NKI kernel dispatch failed — falling back to torch.matmul",
) -> None:
    """Emit NkiFallbackWarning once per unique error signature."""
    lines = str(exc).splitlines()
    key = f"{type(exc).__name__}: {(lines[0] if lines else '')[:200]}"
    if (what, key) in _fallback_warned:
        return
    _fallback_warned.add((what, key))
    warnings.warn(
        f"{what} (set TRNBLAS_REQUIRE_NKI=1 to re-raise). First error: {key}",
        NkiFallbackWarning,
        stacklevel=3,
    )


# Tile shapes for the systolic array (NKI 2.24 limits):
# stationary partition ≤ 128 (= K), free ≤ 128 (= M); moving free ≤ 512 (= N).
_TILE_M = 128
_TILE_K = 128
_TILE_N = 512

# Batched-pair energy kernel — full-batch vs chunked routing (#46).
# nl.affine_range traces all iterations eagerly into the XLA graph IR.
# Empirically: 768 iters (small bench, nocc=16) → ~240 MB JSON (fine);
# 786,432 iters (medium, nocc=64) → 18 GB (exceeds available disk).
# When est_iters = nocc² × N_A² × N_K exceeds this threshold, route to
# the chunked impl (_j_batched_kernel, Python i-loop, NOCC dispatches).
#
# The value is path-aware (see `_batched_pair_chunk_threshold`). XLA keeps
# 4096. On the native TorchNeuron path (~0.2 ms dispatch floor) the trade is
# compile time vs warm time, measured on trn2 (SDK 2.33, #52):
#
#   nocc,nvir,naux  est_iters  full first/warm    chunked first/warm
#   4,128,128           16      8.3 s / 0.90 ms    1.5 s / 1.86 ms
#   16,128,384         768      8.8 s / 2.33 ms    2.1 s / 25.7 ms
#   32,128,384        3072     35.8 s / 6.67 ms    2.4 s / 71.9 ms
#   16,256,512        4096     43.2 s / 7.0 ms     4.3 s / 42.3 ms
#   64,128,128        4096    177.9 s / 21.8 ms    3.2 s / 168.7 ms
#
# Full-batch is 2-11x faster warm everywhere, but its compile grows with the
# trace. Native takes full-batch up to est_iters 3072 (compile <= ~36 s) and the
# chunked kernel above it, where measured compiles reach 43-178 s. est_iters
# predicts compile only roughly: both 4096 rows differ 4x, tracking
# nocc^2 * N_A^2 more than N_K.
# TRNBLAS_BATCHED_PAIR_CHUNK_THRESHOLD overrides both (for re-benchmarking, #50).
_BATCHED_PAIR_CHUNK_THRESHOLD = 4096
_BATCHED_PAIR_CHUNK_THRESHOLD_NATIVE = 3072

# J-sub-chunking: within the chunked impl, `_j_batched_kernel` receives the full
# B:(nocc × nvir_pad × naux_pad) tensor.  At large shapes (nocc=96, nvir_pad≈768,
# naux_pad=2304, ≈680 MB FP32) this exhausts neuronx-cc's compiler RAM on
# trn1.2xlarge (32 GB).  When the total B size exceeds this threshold, the j-loop
# is split into sub-chunks so each call receives B:(j_chunk × nvir_pad × naux_pad)
# within the ~256 MB range that compiles cleanly (medium B ≈ 251 MB is fine).
_J_CHUNK_MAX_B_BYTES = 256 * 1024 * 1024

# NRT hardware inner tile count limit: N_A × N_B × N_K per j-iteration.
# When this exceeds ~192 the compiled NEFF cannot be loaded by the NeuronCore
# NRT regardless of j_chunk size.  Confirmed empirically (2026-04-22, trn1):
#   Medium: 4 × 4 × 12 = 192  → NRT load OK
#   Large:  6 × 6 × 18 = 648  → NRT_RESOURCE for j_chunk = 1, 16, 32
# Conservative threshold: 300 (safely above 192, safely below 648).
# When inner_ops > this value, proactively fall back to torch to avoid
# ~30 min of wasted NEFF compilation before a guaranteed NRT failure.
_NRT_INNER_OP_LIMIT = 300

# Autotuner — sweeps tile candidates on hardware once per shape bucket and
# caches the winner to disk. Opt-in since #50: TRNBLAS_AUTOTUNE=1 or
# set_autotune(True). On trn2 the first-call sweep made cold GEMM 7-12x slower
# (2048^3: 25.1 s vs 3.4 s; 4096^3: 182.7 s vs 15.6 s) and the tile it picked
# gave no warm benefit, so the default is the fixed heuristic (128, 128, 512),
# clamped per dimension by the kernel for small shapes. Never used in simulator mode.
_AUTOTUNE_ENABLED: bool = os.environ.get("TRNBLAS_AUTOTUNE", "0").lower() in ("1", "true", "yes")

# In-kernel ragged-edge GEMM (#50). Unaligned shapes go to _gemm_kernel_ragged,
# which handles the M/K/N remainder tiles in-kernel, so there is no torch-level
# pad/slice on the device. TRNBLAS_GEMM_RAGGED=0 restores the pad-in-torch path.
# If the ragged kernel fails, dispatch falls back to the padded path (or
# re-raises under TRNBLAS_REQUIRE_NKI=1).
_RAGGED_ENABLED: bool = os.environ.get("TRNBLAS_GEMM_RAGGED", "1").lower() not in (
    "0",
    "false",
    "no",
)
# ── Native-path routing of the plain GEMM family (#62, #63) ──────────────────
#
# `gemm`, `batched_gemm`, `syrk`, `symm` and left `trsm` have three candidate
# routes on the native path: the NKI kernel, aten on the `neuron` device, and
# (for host inputs) the op in torch on the host CPU. `_gemm_route` picks one
# from measured times (scripts/bench_auto_routes.py; tables in #63 / #62):
#
# trn2.3xlarge, SDK 2.33, one LNC=2 logical core, 2 pinned host threads, warm
# medians in ms. Host operands, host result (upload + op + download):
#
#   op / shape (fp32)          host CPU   upload+aten   upload+NKI
#   gemm 256^3                    0.12        0.33         0.42
#   gemm 384^3                    0.47        0.68         0.84
#   gemm 512^3                    0.87        0.54         0.67
#   gemm 4096^3                    438        19.5         27.6
#   gemm 8192^3                   3126        88.4          182
#   gemm 16x128x49152             1.05        2.70         2.69
#   gemm 32x256x196608            30.1        18.6         19.0
#   batched 16x112x128x384        1.51        1.12         66.7
#   batched 16x1024^3              131        17.7         99.6
#   syrk 256x256                  0.34        0.55         0.81
#   syrk 8192x2048                1077        34.9         58.6
#   symm 4096^2                    606        20.5            -
#   trsm 768, 768 rhs             2.69        12.5         11.7
#   trsm 2304, 2304 rhs           59.9        96.9          100
#
# bf16 moves the host/device crossover up 2-30x: the host's bf16 matmul
# (AMX) ran 4096^3 in 115 ms and 32x256x196608 in 4.0 ms (device 10.2 ms).
# Device-resident operands: aten beat the single-program NKI kernel at every
# GEMM, batched and SYRK shape and dtype measured, by 1.1x (32x256x196608,
# syrk 1024x256) to 6x (8192^3 bf16: 7.7 vs 47 ms; fp32 29.4 vs 116 ms), and
# by 20-310x for batched_gemm (one kernel launch per slice). It stays
# reachable through `set_backend("nki")` / TRNBLAS_NATIVE_GEMM=nki. The
# LNC-split GEMM (#79) wins one device-resident region, which `auto` routes to
# it (`_lnc_gemm_wins`); TRNBLAS_NATIVE_GEMM=lnc forces it.
# TRSM: see `_trsm_route`.
#
# The host CPUs on the measurement box share physical cores with other jobs,
# and host-CPU times swung 2-5x between runs (bf16 most). The thresholds are
# fitted to the quieter run; on a contended host the device route is better
# than they predict near the crossover.
#
# TRNBLAS_NATIVE_GEMM=auto|nki|aten|host|lnc overrides `auto` (for validation
# and re-benchmarking; `host` applies to all-host inputs only, `lnc` to
# device-resident 2-D `gemm` only). An explicit
# `set_backend("nki")` always runs the NKI kernels. The XLA path, the simulator
# and the "cpu" dispatch path keep the kernel route, as before. The fused
# kernels (MP2 energy, batched pair, pair_energy_sym) are not affected.
_NATIVE_GEMM_CHOICES = ("auto", "nki", "aten", "host", "lnc")

# Host-vs-device model: for all-host operands, the host CPU wins when
#   macs < scale * (fixed + per_byte * link_bytes)
# with link_bytes = upload + download bytes and scale = host threads /
# _HOST_GEMM_MODEL_THREADS (the CPU side is compute-bound and scales with
# threads; it was measured on 2). `fixed` is the ~0.3 ms launch-and-transfer
# floor of the device route in host multiply-adds; `per_byte` prices the link
# against the CPU. Fitted per (op, dtype) to the sweep; bf16 has its own row
# because the host's bf16 matmul (AMX) is 4-6x faster than its fp32 one.
# float16 uses the fp32 row (not measured).
_HOST_GEMM_MODEL_THREADS = 2
_HOST_GEMM_MODEL: dict[tuple[str, str], tuple[float, float]] = {
    ("gemm", "fp32"): (6.0e7, 4.0),
    ("gemm", "bf16"): (2.5e8, 25.0),
    ("batched_gemm", "fp32"): (6.0e7, 4.0),
    ("batched_gemm", "bf16"): (2.5e8, 100.0),
    ("syrk", "fp32"): (6.0e7, 4.0),
    ("syrk", "bf16"): (1.5e8, 25.0),
    ("symm", "fp32"): (6.0e7, 4.0),
    ("symm", "bf16"): (2.5e8, 25.0),
}
# Only these dtypes have a device route under `auto`; anything else on the
# host (float64, complex, integer) stays on the host, where it ran correctly
# before (Trainium has no float64 matmul).
_DEVICE_GEMM_DTYPES = {torch.float32: "fp32", torch.bfloat16: "bf16", torch.float16: "fp32"}


def _native_gemm_policy() -> str:
    value = os.environ.get("TRNBLAS_NATIVE_GEMM", "auto").strip().lower()
    if value not in _NATIVE_GEMM_CHOICES:
        raise ValueError(
            f"TRNBLAS_NATIVE_GEMM must be one of {_NATIVE_GEMM_CHOICES}; got {value!r}"
        )
    return value


def _on_neuron_device(*tensors: torch.Tensor) -> bool:
    return all(t.device.type == "neuron" for t in tensors)


def _on_host(*tensors: torch.Tensor) -> bool:
    return all(t.device.type == "cpu" for t in tensors)


def _upload_nbytes(t: torch.Tensor) -> int:
    """Bytes `_upload(t)` sends over the host link (0 if already on the device)."""
    if t.device.type == "neuron":
        return 0
    if t.dim() >= 3 and t.stride(0) == 0:
        return _upload_nbytes(t[0])
    return t.numel() * t.element_size()


def _upload(t: torch.Tensor) -> torch.Tensor:
    """`t` on the `neuron` device, sending each distinct byte once.

    A strided upload is far slower than a dense one on trn2 (~60x for the
    column-major metric factor, see `_host_inv_chol_factor`), and a host-side
    `.contiguous()` is a page-fault-bound pass. So a transposed view uploads
    its dense base and is transposed back on the device, and a batch-broadcast
    operand (stride 0 on the batch dim, e.g. `C.T.expand(nocc, ...)`) uploads
    one slice and is expanded on the device.
    """
    if t.device.type == "neuron":
        return t
    if t.is_contiguous():
        return t.to(_NEURON_DEVICE)
    if t.dim() >= 3 and t.stride(0) == 0:
        return _upload(t[0]).unsqueeze(0).expand(t.shape)
    if t.dim() >= 2:
        tt = t.transpose(-2, -1)
        if tt.is_contiguous():
            return tt.to(_NEURON_DEVICE).transpose(-2, -1)
    return t.contiguous().to(_NEURON_DEVICE)


def _host_gemm_wins(op: str, macs: float, nbytes: int, dtype: torch.dtype) -> bool:
    """True when `op` on all-host operands is faster on the host CPU than
    upload + aten + download (see `_HOST_GEMM_MODEL`)."""
    kind = _DEVICE_GEMM_DTYPES.get(dtype)
    if kind is None:
        return True
    fixed, per_byte = _HOST_GEMM_MODEL[(op, kind)]
    scale = max(1, torch.get_num_threads()) / _HOST_GEMM_MODEL_THREADS
    return macs < scale * (fixed + per_byte * nbytes)


def _kernel_dtypes_ok(*tensors: torch.Tensor) -> bool:
    """True when every operand has a dtype the NKI GEMM kernels compute."""
    return all(t.dtype in _DEVICE_GEMM_DTYPES for t in tensors)


def _mixed_dtypes(*tensors: torch.Tensor) -> bool:
    """True when the operands do not share one dtype.

    torch.matmul raises on mixed operands (e.g. fp32 @ bf16), so these go to
    torch and raise the same error there (#90). Before 0.10.1 each operand
    was checked on its own, and a mixed call took the NKI kernel route.
    """
    return len({t.dtype for t in tensors}) > 1


def _no_kernel_for_dtype(
    what: str, *tensors: torch.Tensor, takes: str = "float32/bfloat16/float16"
) -> None:
    """Under TRNBLAS_REQUIRE_NKI, refuse a dtype the kernels do not take.

    Without it the caller runs torch instead. Before 0.9.1 float64 operands
    went into the FP32 kernels under ``set_backend("nki")`` and came back
    non-finite, with no error (#68).
    """
    if _REQUIRE_NKI:
        dts = sorted({str(t.dtype) for t in tensors})
        raise NotImplementedError(
            f"trnblas {what}: the NKI kernels take {takes}, got {dts}. "
            "Unset TRNBLAS_REQUIRE_NKI to compute in torch (or, for float64 under "
            "set_backend('nki'), on the kernel at float32 precision)."
        )


# ── float64 policy (suite-wide, trnblas#89) ──────────────────────────────────
#
# Trainium computes float64 at fp32 precision, so no NKI kernel gives float64
# accuracy. `auto` runs float64 in torch (host or device aten) at float64
# accuracy. An explicit `set_backend("nki")` asks for the kernel: float64
# operands are cast to float32, the kernel runs, the result is cast back to
# the pytorch backend's dtype, and a UserWarning is emitted once per op.
# TRNBLAS_REQUIRE_NKI=1 refuses float64 with NotImplementedError instead
# (`_no_kernel_for_dtype`), and takes precedence over the cast.
_fp32_cast_warned: set[str] = set()


def _nki_casts_fp64(*tensors: torch.Tensor) -> bool:
    """True when float64 `tensors` go to an FP32 kernel as float32: explicit
    `set_backend("nki")` and every operand float64 (a mix of float64 with
    other dtypes keeps its torch route, as the pytorch backend would)."""
    return _backend == "nki" and all(t.dtype == torch.float64 for t in tensors)


def _warn_fp32_cast(op: str) -> None:
    """One UserWarning per op: float64 operands ran on an FP32 kernel."""
    _fp32_note("cast", op)
    if op in _fp32_cast_warned:
        return
    _fp32_cast_warned.add(op)
    warnings.warn(
        f"trnblas {op}: set_backend('nki') runs float64 operands on the FP32 NKI "
        "kernel; precision is reduced to float32 (the result keeps float64 dtype). "
        "Use set_backend('auto') for float64 accuracy in torch, or set "
        "TRNBLAS_REQUIRE_NKI=1 to raise instead.",
        UserWarning,
        stacklevel=3,
    )


def _as_result_dtype(out, dtype: torch.dtype):
    """`out` cast to `dtype` (the pytorch backend's result dtype) when they differ."""
    if (
        isinstance(out, torch.Tensor)
        and out.dtype != dtype
        and (dtype.is_floating_point or dtype.is_complex)
    ):
        return out.to(dtype)
    return out


# ── float64 on the neuron device (trnblas#89 amendment) ─────────────────────
#
# On Trainium, device aten computes float64 at fp32 precision (measured on
# Trn2), so "torch at float64 accuracy" under `auto` cannot mean device aten
# for float64 data already on the `neuron` device. `_fp64_host_guard` wraps
# every public op: under `auto`, a float64 / complex128 operand on the neuron
# device sends the call to the host (operands copied down, host torch at
# float64) and the result comes back to the original device in float64, with
# one UserWarning per op. TRNBLAS_FP64_ON_DEVICE=1 keeps device aten (fp32
# precision) for callers who prefer speed. Host-resident float64 is unchanged
# (host torch). TRNBLAS_REQUIRE_NKI=1 raises NotImplementedError for float64 /
# complex128 on the neuron device at every public op, with no host copy
# (`_refuse_device_fp64`), under `auto` and `nki` alike and ahead of
# TRNBLAS_FP64_ON_DEVICE: no NKI kernel computes them at float64 accuracy,
# and the routes without a kernel (device aten: `auto` gemm, symm, Level 1/2)
# would compute them at fp32 precision with no error.
_FP64_ON_DEVICE = os.environ.get("TRNBLAS_FP64_ON_DEVICE", "").lower() in ("1", "true", "yes")
_FP64_DTYPES = frozenset({torch.float64, torch.complex128})
_fp64_host_warned: set[str] = set()
_fp64_host_state = threading.local()


def _is_neuron(t: torch.Tensor) -> bool:
    """True for a tensor on the `neuron` device."""
    return t.device.type == "neuron"


def _fp64_device_resident(t) -> bool:
    """True for a float64 / complex128 tensor on the `neuron` device."""
    return isinstance(t, torch.Tensor) and t.dtype in _FP64_DTYPES and _is_neuron(t)


def _fp64_to_host(t: torch.Tensor) -> torch.Tensor:
    """Host copy of a device-resident operand (keeps dtype and autograd)."""
    return t.to("cpu")


def _fp64_from_host(t: torch.Tensor, device) -> torch.Tensor:
    """Host result back on the operands' device (keeps dtype and autograd)."""
    return t.to(device)


def _map_tensors(obj, fn):
    """`obj` with `fn` applied to every tensor inside tuples / lists / dicts."""
    if isinstance(obj, torch.Tensor):
        return fn(obj)
    if isinstance(obj, tuple) and hasattr(obj, "_fields"):  # namedtuple
        return type(obj)(*(_map_tensors(o, fn) for o in obj))
    if isinstance(obj, (tuple, list)):
        return type(obj)(_map_tensors(o, fn) for o in obj)
    if isinstance(obj, dict):
        return {k: _map_tensors(v, fn) for k, v in obj.items()}
    return obj


def _any_tensor(obj, pred) -> bool:
    if isinstance(obj, torch.Tensor):
        return pred(obj)
    if isinstance(obj, (tuple, list)):
        return any(_any_tensor(o, pred) for o in obj)
    if isinstance(obj, dict):
        return any(_any_tensor(v, pred) for v in obj.values())
    return False


def _first_tensor(obj, pred):
    if isinstance(obj, torch.Tensor):
        return obj if pred(obj) else None
    items = obj.values() if isinstance(obj, dict) else obj if isinstance(obj, (tuple, list)) else ()
    for o in items:
        t = _first_tensor(o, pred)
        if t is not None:
            return t
    return None


def _refuse_device_fp64(op: str, obj) -> None:
    """Under TRNBLAS_REQUIRE_NKI (NKI backends), raise for float64 / complex128
    on the neuron device anywhere in `obj` (see the section comment above)."""
    found: list[torch.Tensor] = []

    def visit(t):
        if _fp64_device_resident(t):
            found.append(t)
        return t

    _map_tensors(obj, visit)
    if found:
        dts = sorted({str(t.dtype) for t in found})
        raise NotImplementedError(
            f"trnblas {op}: no NKI kernel computes {dts} on the neuron device at float64 "
            "accuracy (device arithmetic is fp32). Unset TRNBLAS_REQUIRE_NKI to compute "
            "on the host at float64 accuracy, or pass float32."
        )


def _warn_fp64_host(op: str) -> None:
    """One UserWarning per op: device-resident float64 computed on the host."""
    if op in _fp64_host_warned:
        return
    _fp64_host_warned.add(op)
    warnings.warn(
        f"trnblas {op}: float64 on the neuron device is computed on the host for "
        "float64 accuracy (device arithmetic is fp32); pass float32 to stay on "
        "device, or set TRNBLAS_FP64_ON_DEVICE=1 to keep device aten at fp32 precision.",
        UserWarning,
        stacklevel=3,
    )


def _warn_fp32_device(op: str, kernel: bool = False, stacklevel: int = 3) -> None:
    """One UserWarning per op (shared with `_warn_fp32_cast`): explicit `nki`,
    float64 / complex128 on the neuron device, and device aten computes it at
    fp32 precision. `kernel=False`: the op has no NKI kernel. `kernel=True`:
    the op has one, but this call did not take its float32 cast (#103)."""
    _fp32_note("device")
    if op in _fp32_cast_warned:
        return
    _fp32_cast_warned.add(op)
    if kernel:
        why = (
            "this call does not take the NKI kernel's float32 cast (complex128, float64 "
            "mixed with another dtype, or a shape or side the kernel does not cover), so its "
            "float64 / complex128 operands on the neuron device run on device aten"
        )
    else:
        why = (
            "has no NKI kernel for this op, so float64 / complex128 operands on the neuron "
            "device run on device aten"
        )
    warnings.warn(
        f"trnblas {op}: set_backend('nki') {why}; precision is reduced to "
        "float32 (device arithmetic is fp32; the result keeps its dtype). Use "
        "set_backend('auto') for float64 accuracy on the host, or set "
        "TRNBLAS_REQUIRE_NKI=1 to raise instead.",
        UserWarning,
        stacklevel=stacklevel,
    )


# Explicit `nki`, ops with a kernel (#103): the outermost guarded call with a
# float64 / complex128 operand on the neuron device records what its routes
# did, then warns (`_warn_fp32_device(kernel=True)`) unless the call took the
# op's own float32 cast (which warned) or ran only on the host at full
# precision. "Warn unless shown otherwise" covers every route that ends in
# device aten (complex128, mixed dtypes, batched / 1-D `gemm`, right-side
# `trsm`, an fp64 `C`, the size-chosen energy aten route) without listing
# them, and a new route defaults to the warning.
_fp32_track = threading.local()


def _fp32_key(op: str) -> str:
    """Dedup key shared by an op's guard and its kernel cast (`nki_gemm` -> `gemm`)."""
    return op.removeprefix("nki_")


def _fp32_note(kind: str, op: str | None = None) -> None:
    """Record, for the call being tracked (if any), that a route took the
    float32 kernel cast (`cast`, for `op`), ran only on the host at full
    precision (`host`), or computed on device aten at fp32 precision (`device`)."""
    rec = getattr(_fp32_track, "rec", None)
    if rec is None:
        return
    if kind == "cast":
        rec["cast"].add(op)
    else:
        rec[kind] = True


def _fp32_note_device_if(*tensors) -> None:
    """`_fp32_note("device")` when any of `tensors` is float64 / complex128 on
    the neuron device (a route that is otherwise host-only computes on it)."""
    if any(_fp64_device_resident(t) for t in tensors):
        _fp32_note("device")


def _fp64_host_guard(op: str, kernel: bool = True):
    """Decorator for a public op: device-resident float64 runs on the host.

    Applies under `set_backend("auto")` when some tensor argument is float64
    or complex128 on the `neuron` device, unless TRNBLAS_FP64_ON_DEVICE=1 or
    TRNBLAS_REQUIRE_NKI=1 (which raises for such operands, `_refuse_device_fp64`). Neuron-resident operands are copied to the host,
    the op runs there (host float64 takes host torch), and tensor results
    are moved back to the device of the first such operand, in their dtype.
    Nested guarded calls inside the host call do nothing.

    `kernel=False` marks an op with no NKI kernel (Level 1/2, `symm`,
    `trmm`): under an explicit `set_backend("nki")` its device-resident
    float64 / complex128 runs on device aten at fp32 precision, which warns
    once per op, as the kernel ops' float32 cast does (`_warn_fp32_cast`).
    For an op with a kernel, the same warning follows a call whose
    device-resident float64 / complex128 did not take the float32 cast
    (`_tracked_nki_call`, #103).
    """

    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            nested = getattr(_fp64_host_state, "active", False)
            if _REQUIRE_NKI and not nested and _use_nki():
                _refuse_device_fp64(op, (args, kwargs))
            if (
                _backend == "nki"
                and not nested
                and _use_nki()
                and _any_tensor((args, kwargs), _fp64_device_resident)
            ):
                if not kernel:
                    _warn_fp32_device(op)
                elif getattr(_fp32_track, "rec", None) is None:
                    return _tracked_nki_call(op, fn, args, kwargs)
            if (
                _backend != "auto"
                or _FP64_ON_DEVICE
                or _REQUIRE_NKI
                or getattr(_fp64_host_state, "active", False)
                or not _any_tensor((args, kwargs), _fp64_device_resident)
            ):
                return fn(*args, **kwargs)
            _warn_fp64_host(op)
            device = _first_tensor((args, kwargs), _fp64_device_resident).device

            def down(t):
                return _fp64_to_host(t) if _is_neuron(t) else t

            h_args, h_kwargs = _map_tensors((args, kwargs), down)
            _fp64_host_state.active = True
            try:
                out = fn(*h_args, **h_kwargs)
            finally:
                _fp64_host_state.active = False
            return _map_tensors(out, lambda t: _fp64_from_host(t, device))

        return wrapper

    return deco


def _tracked_nki_call(op: str, fn, args, kwargs):
    """`fn(*args, **kwargs)` for a kernel op under explicit `nki` with float64 /
    complex128 on the neuron device; warns once per op afterwards unless the
    call took its own float32 cast or stayed on the host (see `_fp32_track`)."""
    key = _fp32_key(op)
    rec = {"cast": set(), "host": False, "device": False}
    _fp32_track.rec = rec
    try:
        out = fn(*args, **kwargs)
    finally:
        _fp32_track.rec = None
    if key not in rec["cast"] and (rec["device"] or not rec["host"]):
        _warn_fp32_device(key, kernel=True, stacklevel=4)  # the op's caller
    return out


def _fp64_stays_on_host(*tensors: torch.Tensor) -> bool:
    """True when host-resident float64 / complex128 must not be uploaded to
    device aten (which computes it at fp32 precision): `auto`, all operands
    on the host, one of them float64 / complex128, no TRNBLAS_FP64_ON_DEVICE."""
    return (
        _backend == "auto"
        and not _FP64_ON_DEVICE
        and _on_host(*tensors)
        and any(t.dtype in _FP64_DTYPES for t in tensors)
    )


def _gemm_route(
    *tensors: torch.Tensor, op: str = "gemm", macs: float | None = None, nbytes: int | None = None
) -> str:
    """'torch', 'nki', 'nki_fp32', 'lnc', 'aten' or 'host' for a plain GEMM-family call.

    'torch' is the pytorch backend (torch on whatever device the data is on).
    'nki_fp32' (float64 under explicit `set_backend("nki")`) is the NKI kernel
    on float32 copies; the caller warns once and casts the result back.
    Callers without a kernel (`symm`) treat it as 'torch'.
    `macs` / `nbytes` (multiply-adds and host-link bytes) are needed only for
    all-host operands under `auto`; they default to `tensors[0] @ tensors[1]`.
    """
    if not _use_nki() or _mixed_dtypes(*tensors):
        return "torch"
    if _backend == "nki" or _use_simulator() or _get_dispatch_path() != "native":
        if not _kernel_dtypes_ok(*tensors):
            _no_kernel_for_dtype(op, *tensors)
            # Explicit `nki`: float64 runs the kernel in float32 (the caller
            # casts and warns). `auto`: torch at float64 accuracy.
            return "nki_fp32" if _nki_casts_fp64(*tensors) else "torch"
        return "nki"
    policy = _native_gemm_policy()
    if policy == "nki" and not _kernel_dtypes_ok(*tensors):
        _no_kernel_for_dtype(op, *tensors)
        return "torch"
    if policy in ("lnc", "aten") and _fp64_stays_on_host(*tensors):
        return "host"  # device aten computes float64 at fp32 precision
    if policy == "lnc":
        # Forces the LNC-split GEMM (#79) for plain 2-D device-resident GEMMs;
        # everything else takes aten, as under `aten`.
        lnc_ok = op == "gemm" and _on_neuron_device(*tensors) and _kernel_dtypes_ok(*tensors)
        return "lnc" if lnc_ok and tensors[0].dim() == 2 else "aten"
    if policy in ("nki", "aten"):
        return policy
    if not _on_host(*tensors):
        # Device-resident (or mixed): aten, except the shapes where the
        # LNC-split kernel measured faster (#79, `_lnc_gemm_wins`).
        if op == "gemm" and _on_neuron_device(*tensors) and _lnc_gemm_wins(*tensors[:2]):
            return "lnc"
        return "aten"
    if policy == "host":
        return "host"
    if macs is None:
        a, b = tensors[0], tensors[1]
        macs = a.shape[-2] * a.shape[-1] * b.shape[-1] * max(1, math.prod(a.shape[:-2]))
        nbytes = (
            sum(_upload_nbytes(t) for t in tensors[:2])
            + (macs // max(1, a.shape[-1])) * a.element_size()
        )
    return "host" if _host_gemm_wins(op, macs, nbytes, tensors[0].dtype) else "aten"


def _gemm_via_aten(*tensors: torch.Tensor) -> bool:
    """True when a plain GEMM on these operands does not run the NKI kernel
    (aten on the device, or torch on the host). Kept for callers that only
    distinguish kernel from not-kernel (e.g. the umbrella DF-MP2 profile)."""
    return _gemm_route(*tensors) in ("aten", "host")


# ── LNC-split GEMM (#79) under `auto` ────────────────────────────────────────
#
# `_gemm_lnc_tn_kernel` / `_gemm_lnc_kernel` split C over both physical cores of
# the logical core and keep a <= 512-row A^T block stationary in SBUF over all
# of K. On the device their Tensor Engine time matches aten's from ~4096^3 up
# (neuron-explorer profiles on #79), but each custom-op launch costs ~0.1 ms of
# host time against ~0.016 ms for an aten matmul, so a synchronous call wins
# only where the kernel saves more than that. `auto` takes it in the measured
# win region (trn2.3xlarge, SDK 2.33, LNC=2, device-resident, warm medians;
# tables on #79): fp32 with A a transposed view, 16 <= M <= 64,
# 128 <= K <= 512, N >= 256 K and K * N >= 2^24 (B at least 64 MiB). That is
# the DF-MP2 half-transform `C_occ.T @ eri.reshape(nao, nao * naux)` from the
# umbrella profile's `l` size up: 1.5x at `l` and 1.7x at `xl`, and at `xxl`
# 4.0 ms against 6.3 ms for aten on the transposed view. Everywhere else
# measured, aten is as fast or faster.
_LNC_GEMM_M = (16, 64)
_LNC_GEMM_K = (128, 512)
_LNC_GEMM_N_PER_K = 256
_LNC_GEMM_MIN_KN = 1 << 24


def _lnc_gemm_wins(a: torch.Tensor, b: torch.Tensor) -> bool:
    """True when device-resident `a @ b` is in the measured win region of the
    LNC-split GEMM kernel (see the table above)."""
    if a.dim() != 2 or b.dim() != 2 or a.dtype != torch.float32 or b.dtype != torch.float32:
        return False
    M, K = a.shape
    N = b.shape[1]
    if not (a.mT.is_contiguous() and not a.is_contiguous()):
        return False
    return (
        _LNC_GEMM_M[0] <= M <= _LNC_GEMM_M[1]
        and _LNC_GEMM_K[0] <= K <= _LNC_GEMM_K[1]
        and N >= _LNC_GEMM_N_PER_K * K
        and K * N >= _LNC_GEMM_MIN_KN
    )


def _nki_gemm_lnc(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """`A @ B` on the LNC-split kernels (#79), operands already on the device.

    A transposed view goes to `_gemm_lnc_tn_kernel` as its dense base (no
    copy, no transposes); anything else to `_gemm_lnc_kernel`. Falls back to
    aten if the kernel fails (re-raises under TRNBLAS_REQUIRE_NKI=1). Operands
    with the #112 layout take the blocked aten route instead (`_neuron_matmul`):
    the kernels' B-tile DMAs step by one B row as aten's do."""
    if _neuron_mm_unsafe(A, B):
        return _neuron_matmul(A, B)
    b = B.contiguous()
    try:
        if A.mT.is_contiguous():
            return _call_kernel(_gemm_lnc_tn_kernel, "gemm_lnc_tn", A.mT, b)
        return _call_kernel(_gemm_lnc_kernel, "gemm_lnc", A.contiguous(), b)
    except Exception as exc:
        if _REQUIRE_NKI:
            raise
        _warn_fallback(exc, "LNC GEMM kernel failed — falling back to aten")
        return _neuron_matmul(A, B)


# ── fp64-class Ozaki GEMM (#22) ──────────────────────────────────────────────
# `trnblas.gemm_fp64`: the host splits fp64 A and B into bf16 integer slices
# (`trnblas/ozaki.py`), `_ozaki_gemm_kernel` runs the slice products with
# exact PSUM groups and a VectorE TwoSum, and the host recombines in fp64.
# The kernel runs on the native path (Trn2/Trn3) and under the simulator;
# everywhere else (CPU, Trn1/XLA, set_backend("pytorch")) gemm_fp64 is host
# fp64 BLAS.


def _ozaki_route() -> str:
    """ "kernel" (NKI Ozaki kernel) or "host" (host fp64 matmul) for gemm_fp64."""
    if not _use_nki():
        return "host"
    if _use_simulator():
        return "kernel"
    if _get_dispatch_path() == "native":
        return "kernel"
    if _REQUIRE_NKI:
        raise RuntimeError(
            "trnblas gemm_fp64: the Ozaki kernel needs the native TorchNeuron path "
            "(Trn2/Trn3) or TRNBLAS_USE_SIMULATOR=1; unset TRNBLAS_REQUIRE_NKI for host fp64"
        )
    return "host"


def _simulate_bf16(kernel, *tensors: torch.Tensor) -> torch.Tensor:
    """`nki.simulate(kernel)` on bf16 torch tensors (via ml_dtypes), result as torch."""
    import ml_dtypes

    arrs = [t.contiguous().view(torch.int16).numpy().view(ml_dtypes.bfloat16) for t in tensors]
    return torch.from_numpy(np.asarray(nki.simulate(kernel)(*arrs), dtype=np.float32))


# Operands whose slices stay under this many bytes are uploaded once per
# gemm_fp64 call and cut into launch blocks on the device; larger ones are
# uploaded block by block (a device copy of a slice of a tensor with a 4 GiB
# partition span is itself wrong, #112).
_OZ_RESIDENT_BYTES = 1 << 31


# Launch blocks of a resident operand (#146). A device copy of one block,
# `full[:, :, x0 : x0 + xb].contiguous()`, compiles a slice kernel keyed by
# the block's offset x0: on Trn2 (window 9, trnsci#196) every 1024-column
# block of a wide gemm_fp64 compiled the same copy again (183 copies of one
# HLO module per slice count at n_ao 250, about 1-1.6 h of cold compile per
# level at n_ao 490, and one NEFF load each in a new process). So the blocks
# of the first block width are cut with one copy for all of them, into a
# (nblocks, k, kb, xb) stack whose entries are contiguous views (an NKI
# launch is keyed by shapes and dtypes, not offsets), and only a narrower
# last block, at an offset fixed by the shape, takes a copy of its own.


# Launch views (#178). A resident K-major operand with one K block, cut into
# several launch blocks, is passed to the kernel as strided column views of
# its digit stack: no block is copied (no `_oz_tiles` restack: 2.09 GB for
# the DF-SCF Y call at alkane20, 22 ms, and 29 ms at alkane40), and the
# device route lets launches of small M x K products be wider, up to
# `ozaki.LAUNCH_N_WIDE` columns (`ozaki.LAUNCH_VOLUME`; `_oz_launch_cols`).
# The kernel reads the same digits, so the bits do not change. A process
# traces each view shape once (its time grows with the launch), and each
# view offset is its own compiled kernel: compiled once per machine (kept in
# the compile cache), loaded once per process (about 10 ms each on Trn2).
# TRNBLAS_OZAKI_LAUNCH_VIEWS=0 restores launches of at most LAUNCH_N columns
# cut from one restacked copy.
_OZ_LAUNCH_VIEWS = os.environ.get("TRNBLAS_OZAKI_LAUNCH_VIEWS", "1").strip().lower() not in (
    "0",
    "false",
    "no",
    "off",
)


def _oz_launch_cols() -> int:
    """Widest launch of the views route: TRNBLAS_OZAKI_LAUNCH_COLS, else
    `ozaki.LAUNCH_N_WIDE` (0 or less: no cap but `ozaki.LAUNCH_VOLUME`)."""
    from .. import ozaki

    v = os.environ.get("TRNBLAS_OZAKI_LAUNCH_COLS", "").strip()
    return int(v) if v else ozaki.LAUNCH_N_WIDE


def _oz_tiles(blk: torch.Tensor, kmajor: bool, k0: int, kb: int, w: int, nt: int):
    """The first nt blocks of width w of `blk` (K rows k0 .. k0 + kb - 1),
    K-major, as one contiguous (nt, k, kb, w) tensor: one device copy."""
    k = blk.shape[0]
    if kmajor:  # (k, Kp, X)
        v = blk[:, k0 : k0 + kb, : nt * w].reshape(k, kb, nt, w).permute(2, 0, 1, 3)
    else:  # (k, X, Kp): transpose on the device (~500 GB/s)
        v = blk[:, : nt * w, k0 : k0 + kb].reshape(k, nt, w, kb).permute(1, 0, 3, 2)
    return v.contiguous()


def _oz_slice(blk: torch.Tensor, kmajor: bool, k0: int, kb: int, x0: int, xb: int):
    """One K-major (k, kb, xb) block of `blk`: a view when it is all of a
    K-major `blk`, else one device copy."""
    if kmajor:
        if (k0, kb, x0, xb) == (0, blk.shape[1], 0, blk.shape[2]):
            return blk
        return blk[:, k0 : k0 + kb, x0 : x0 + xb].contiguous()
    return blk[:, x0 : x0 + xb, k0 : k0 + kb].transpose(1, 2).contiguous()


def _oz_device_block(dg, cache: dict, key: str, kk, xx) -> torch.Tensor:
    """K-major device slices (k, kb, xb) of one operand's launch block.

    A resident operand is uploaded once (`cache[key]`). The first block
    asked for at x0 = 0 (narrower than the operand) sets the block width w
    of its K block: all of that K block's whole w-blocks are cut by one copy
    (`_oz_tiles`), and every later block of width w at a multiple of w is a
    view into it. Any other block (the narrower last one) is one copy,
    cached. So a call compiles at most two block copies per operand and K
    block, not one per block (#146)."""
    (k0, kb), (x0, xb) = kk, xx
    full = dg.d
    if full.numel() * full.element_size() >= _OZ_RESIDENT_BYTES:
        ck = (key, k0, kb, x0, xb)
        if ck in cache:
            return cache[ck]
        host = dg.block(k0, k0 + kb, x0, x0 + xb).contiguous()
        v = _to_device(host)[0][0]
        if not dg.kmajor:
            v = v.transpose(1, 2).contiguous()
        if key == "a":  # A blocks are used for one row of N blocks, then dropped
            for old in [c for c in cache if isinstance(c, tuple) and c[0] == "a"]:
                del cache[old]
        cache[ck] = v
        return v
    if key not in cache:
        cache[key] = _to_device(full.contiguous())[0][0]
    blk = cache[key]
    # A's blocks cover its padded rows (`ozaki.plan`), B's its N columns
    ext = dg.xp if key == "a" else min(dg.xp, len(dg.e))
    if _OZ_LAUNCH_VIEWS and dg.kmajor and kb == blk.shape[1] and xb < ext:
        return blk[:, :, x0 : x0 + xb]  # a strided view: no copy (#178)
    tk = (key, "tiles", k0, kb)
    if tk not in cache and x0 == 0 and xb < dg.xp:
        cache[tk] = (xb, _oz_tiles(blk, dg.kmajor, k0, kb, xb, max(1, ext // xb)))
    if tk in cache:
        w, tiles = cache[tk]
        if xb == w and x0 % w == 0 and x0 // w < tiles.shape[0]:
            return tiles[x0 // w]
    ck = (key, k0, kb, x0, xb)
    if ck not in cache:
        cache[ck] = _oz_slice(blk, dg.kmajor, k0, kb, x0, xb)
    return cache[ck]


# Slice loads of the Ozaki kernel (#182, `_oz_ld`): TRNBLAS_OZAKI_GEMM_LOADS
# picks the kernel. "hwdge" (default): chunks of K tiles and slices kept in
# SBUF across pairs, with hardware DMA descriptor generation; "auto": the same
# loads, descriptor generation left to the compiler; "tile": the 0.19.1 loads
# (a_t and b_t once per slice pair and K tile). All three return the same bits.
_OZ_GEMM_LOADS = {
    "hwdge": ("_ozaki_gemm_kernel", "ozaki_gemm"),
    "auto": ("_ozaki_gemm_auto_kernel", "ozaki_gemm_auto"),
    "tile": ("_ozaki_gemm_tile_kernel", "ozaki_gemm_tile"),
}

# The accumulation schedule (#192, `ozaki.resolve_diag_pass`):
# TRNBLAS_OZAKI_DIAG_PASS=2 (default) runs the kernels above, with the pass
# schedule at Kp >= 4096; =1 runs their `_dp1` twins (custom ops
# `trnblas::ozaki_gemm_dp1`, `_auto_dp1`, `_tile_dp1`), the 0.20.0 schedule
# bit for bit. The bits differ between the two at Kp >= 4096, so one
# gemm_fp64 call reads the setting once (`_ozaki_launcher`), and the host
# reference (`ozaki.reference_from_digits`) reads the same variable. The
# variants are separate kernels, not an env read in a kernel: the trace cache
# keys on neither (`tests/test_trace_cache_safety.py`).


def _oz_gemm_loads(diag_pass=None) -> tuple:
    """(kernel, native op name) of the Ozaki kernel for TRNBLAS_OZAKI_GEMM_LOADS
    (read at each launch; default "hwdge") and the schedule `diag_pass`
    (None: TRNBLAS_OZAKI_DIAG_PASS, see `ozaki.resolve_diag_pass`)."""
    from .. import ozaki

    v = os.environ.get("TRNBLAS_OZAKI_GEMM_LOADS", "").strip().lower() or "hwdge"
    if v not in _OZ_GEMM_LOADS:
        raise ValueError(
            f"TRNBLAS_OZAKI_GEMM_LOADS must be one of {sorted(_OZ_GEMM_LOADS)}, got {v!r}"
        )
    name, op = _OZ_GEMM_LOADS[v]
    if ozaki.resolve_diag_pass(diag_pass) == 1:
        name, op = name.replace("_kernel", "_dp1_kernel"), op + "_dp1"
    return globals()[name], op


def _ozaki_launcher(keep_on_device: bool = False, diag_pass=None):
    """`ozaki.run`'s launch for one gemm_fp64 call: the NKI kernel on K-major
    device slices (uploaded once when they fit, see `_OZ_RESIDENT_BYTES`), or
    under the simulator on host slices. Returns fp32 (2, mb, nb): on the
    host, or left on the device with `keep_on_device` (for the device
    combine, #125). The schedule (`diag_pass`, None: TRNBLAS_OZAKI_DIAG_PASS)
    is read once here, so every launch of the call uses the same one."""
    from .. import ozaki

    cache: dict = {}
    dp = ozaki.resolve_diag_pass(diag_pass)

    def launch(da, db, m, kk, n):
        kernel, op = _oz_gemm_loads(dp)
        if _use_simulator():
            at, bt = ozaki.host_blocks(da, db, m, kk, n)
            _check_kernel_operands(op, at, bt)
            return _simulate_bf16(kernel, at, bt)
        _check_kernel_operands(op, da.d, db.d)
        at = _oz_device_block(da, cache, "a", kk, m)
        bt = _oz_device_block(db, cache, "b", kk, n)
        hilo = _call_kernel(kernel, op, at, bt)
        return hilo if keep_on_device else _to_host(hilo, "cpu")

    return launch


def _ozaki_host_empty(shape, dtype):
    """Host buffers of gemm_fp64 (slices, result): on the native path the
    caching pinned allocator (already faulted in, faster uploads, #61); a
    fresh allocation would page-fault on every write (~4 ns per fp64 element)."""
    return _host_empty(shape, dtype, "cpu")


# ── Device split (#123) ──────────────────────────────────────────────────────
# The host split costs ~11 ns per element at k = 8 on one host core, which
# made gemm_fp64 slower than host fp64 on narrow products. On the kernel
# route each operand is instead uploaded as its raw fp64 bits (8 bytes per
# element, a plain copy) and split on the device by `_ozaki_emax_kernel` and
# `_ozaki_split_kernel` into the same digits. TRNBLAS_OZAKI_DEVICE_SPLIT=0
# keeps the host split. An operand whose raw bits or digit stack would pass
# `_OZ_RESIDENT_BYTES`, or with a row (of A) / column (of B) whose largest
# element is subnormal, is split on the host.

_OZ_DEVICE_SPLIT = os.environ.get("TRNBLAS_OZAKI_DEVICE_SPLIT", "1").strip().lower() not in (
    "0",
    "false",
    "no",
    "off",
)


# Split engines (#186). The split kernels were VectorE-bound on Trn2 (#173:
# VectorE 98 % busy, ScalarE ~10 %, GpSimd ~12 %; ~130 VectorE instructions
# per 128 x 512 tile). The default ("balanced") kernels run the exact
# multiply / add steps and the casts on ScalarE and keep the rounding's small
# integers in bf16, where VectorE runs 2-4x faster (`_ozs_split_tile`). The
# bitwise steps stay on VectorE (the only engine that runs them), and so does
# GpSimd's share: its tensor ops hold the SBUF ports VectorE shares with it.
# The digits are the same bits. TRNBLAS_OZAKI_SPLIT_ENGINES=vector runs the
# 0.19.1 kernels (`_ozaki_split_vec_kernel`, `_ozaki_split_col_vec_kernel`).
_OZ_SPLIT_ENGINES = ("balanced", "vector")


def _oz_split_kernel(rows: bool):
    """(kernel, op) of the device split per row / column, by
    TRNBLAS_OZAKI_SPLIT_ENGINES (read at each call)."""
    v = os.environ.get("TRNBLAS_OZAKI_SPLIT_ENGINES", "").strip().lower() or "balanced"
    if v not in _OZ_SPLIT_ENGINES:
        raise ValueError(
            f"TRNBLAS_OZAKI_SPLIT_ENGINES must be one of {_OZ_SPLIT_ENGINES}, got {v!r}"
        )
    op = ("ozaki_split" if rows else "ozaki_split_col") + ("_vec" if v == "vector" else "")
    return globals()[f"_{op}_kernel"], op


class _OzNonFinite(Exception):
    """A gemm_fp64 operand has inf / nan (seen by the device split)."""


def _oz_simulate(kernel, *arrays: np.ndarray) -> np.ndarray:
    return np.asarray(nki.simulate(kernel)(*arrays))


def _oz_device_split(X: torch.Tensor, k: int, per: str):
    """`ozaki.split(X, k, per, pad=(128, 128))` on the device: digits
    (k, Rp, Cp) bf16 in X's layout (a device tensor; a host one under the
    simulator) and the exponents, from X's raw bits. X is a contiguous host
    fp64 (R, C) matrix. Returns None when X must take the host split (size,
    or a subnormal row / column maximum, whose exponent comes from its bit
    length); raises `_OzNonFinite` for inf / nan."""
    from .. import ozaki

    R, C = X.shape
    Rp, Cp = ozaki._round_up(R, 128), ozaki._round_up(C, 128)
    if 8 * R * C >= _OZ_RESIDENT_BYTES or 2 * k * Rp * Cp >= _OZ_RESIDENT_BYTES:
        return None
    rows = per == "row"
    emax_k, emax_op = (
        (_ozaki_emax_kernel, "ozaki_emax") if rows else (_ozaki_emax_col_kernel, "ozaki_emax_col")
    )
    split_k, split_op = _oz_split_kernel(rows)
    bits = X.view(torch.int32)  # (R, 2C): a view of the raw bits, no copy
    sim = _use_simulator()
    if sim:
        xw = bits.numpy()
        emax = _oz_simulate(emax_k, xw).reshape(-1)
    else:
        xw = _to_device(bits)[0][0]
        emax = _to_host(_call_kernel(emax_k, emax_op, xw), "cpu").reshape(-1).numpy()
    if (emax >= 2047).any():
        raise _OzNonFinite()
    zero = np.nonzero(emax == 0)[0]
    if len(zero):
        idx = torch.from_numpy(zero)
        if bool((X[idx] if rows else X[:, idx]).ne(0).any()):
            return None  # subnormal maximum: its exponent is the host's job
    e = np.where(emax > 0, emax.astype(np.int64) - 1022, 0)
    n, npad = (R, Rp) if rows else (C, Cp)
    rc = torch.full((npad, k), 1003.0, dtype=torch.float32)
    rc[:n, 0] = torch.from_numpy((1003 + e).astype(np.float32))
    if not rows:
        rc = rc.mT.contiguous()  # (k, Cp): row 0 is broadcast down the partitions
    if sim:
        out = _oz_simulate(split_k, xw, rc.numpy())
        d = torch.from_numpy(np.ascontiguousarray(out).view(np.int16)).view(torch.bfloat16)
    else:
        d = _call_kernel(split_k, split_op, xw, _to_device(rc)[0][0])
    return d, e


# Split once (#184). In DF-SCF's K = Ym^T Ym, op(A) = Ym.mT and op(B) = Ym:
# A's rows and B's columns are the same columns of the same matrix, split
# per column the same way, so the two splits give the same digits and
# exponents (in the device-split route at alkane20 / alkane40, about 0.11 /
# 0.87 s per SCF iteration for the second split, #173). When op(A)'s split
# view is op(B)'s (same storage, offset, shape and strides, split the same
# way), B reuses A's `Digits`. The launches read the same digits, so the
# bits do not change. TRNBLAS_OZAKI_SPLIT_ONCE=0 splits both operands.
_OZ_SPLIT_ONCE = os.environ.get("TRNBLAS_OZAKI_SPLIT_ONCE", "1").strip().lower() not in (
    "0",
    "false",
    "no",
    "off",
)


def _oz_split_views(A: torch.Tensor, B: torch.Tensor):
    """(X, per, kmajor) of A and of B: the matrix each one's split reads and
    how (the layouts of `ozaki.split_a` / `split_b`: a transposed view
    splits as is, per column of A.mT / per row of B.mT)."""
    if A.mT.is_contiguous() and not A.is_contiguous():
        va = (A.mT, "col", True)
    else:
        va = (A, "row", False)
    if B.mT.is_contiguous() and not B.is_contiguous():
        vb = (B.mT, "row", False)
    else:
        vb = (B, "col", True)
    return va, vb


def _oz_same_split(va, vb) -> bool:
    """True when the two splits read the same elements the same way."""
    (Xa, pa, _), (Xb, pb, _) = va, vb
    return (
        pa == pb
        and Xa.dtype == Xb.dtype
        and Xa.device == Xb.device
        and Xa.shape == Xb.shape
        and Xa.stride() == Xb.stride()
        and Xa.data_ptr() == Xb.data_ptr()
    )


def _ozaki_split_ab(device_split: bool):
    """`ozaki.run`'s splitter: `ozaki.split_a` / `split_b`, with each
    `ozaki.split` call on the device where it applies (same digits, same
    layouts), else on the host after a finiteness check (the device split's
    inf / nan check is then missing). When both operands split the same
    matrix the same way (op(A) = op(B)^T on the same storage), B reuses A's
    split (`_OZ_SPLIT_ONCE`)."""
    from .. import ozaki

    def split_ab(A, B, k, empty):
        va, vb = _oz_split_views(A, B)
        once = _OZ_SPLIT_ONCE and _oz_same_split(va, vb)
        if not device_split:
            da = ozaki.split_a(A, k, empty)
            return da, (da if once else ozaki.split_b(B, k, empty))

        def one(X, per, kmajor):
            X = X.contiguous()
            got = _oz_device_split(X, k, per)
            if got is None:
                if not bool(torch.isfinite(X).all()):
                    raise _OzNonFinite()
                got = ozaki.split(X, k, per=per, pad=(ozaki.TILE_K, ozaki.TILE_K), empty=empty)
            return ozaki.Digits(got[0], got[1], kmajor)

        da = one(*va)
        return da, (da if once else one(*vb))

    return split_ab


# ── Device combine (#125) ────────────────────────────────────────────────────
# The host combine (download the kernel's (hi, lo), RN64(hi + lo) times the
# row and column scales in fp64) was ~4 ns per element on 2 vCPUs, 66 of
# 181 ms at 4096^3. On the kernel route the (hi, lo) blocks stay on the
# device and `_fp64_ff_bits_kernel` (trnblas.fp64, #134) builds the float64
# words there from exact fp32 and bitvec ops, bitwise equal to
# `ozaki.combine`: measured on Trn2, 14.5 against 79.4 ms for a 4096^2
# block. Rows it flags (a non-finite element, or one whose result leaves
# the normal float64 range) are recombined on the host, as are products
# with several K blocks. TRNBLAS_OZAKI_DEVICE_COMBINE=0 keeps the host
# combine.
#
# A combine launch that fails (compile or run) raises under
# TRNBLAS_REQUIRE_NKI, as every kernel fallback does, and under
# TRNBLAS_OZAKI_DEVICE_COMBINE=require (the narrower switch, for device
# validation). Otherwise the band is combined on the host, with the same
# bits, and one NkiFallbackWarning, and the band shape is remembered, so
# later calls do not try that compile again (#146: through 0.16.0 every call
# recompiled the failing kernel).


def _oz_combine_setting(value: str) -> tuple[bool, bool]:
    """(device combine on, failures raise) for a TRNBLAS_OZAKI_DEVICE_COMBINE value."""
    v = value.strip().lower()
    return v not in ("0", "false", "no", "off"), v in ("require", "strict")


_OZ_DEVICE_COMBINE, _OZ_COMBINE_STRICT = _oz_combine_setting(
    os.environ.get("TRNBLAS_OZAKI_DEVICE_COMBINE", "1")
)
# (Rp, column-block widths, combine width) of bands whose device combine failed
_oz_combine_failed: set = set()


def _oz_device_combine(hilo, ea, eb, slices, rows, N, out=None):
    """`ozaki.run`'s `device_combine`: `fp64_kernels.combine_bits_device`
    (under the simulator, on host (hi, lo) through `nki.simulate`). `hilo` is
    the band's list of (hi, lo) column blocks (or one tensor). If the combine
    fails, it raises under TRNBLAS_REQUIRE_NKI or
    TRNBLAS_OZAKI_DEVICE_COMBINE=require; otherwise the band is combined on
    the host (same bits) with a warning, and bands of that shape skip the
    device combine from then on."""
    from .. import ozaki
    from . import fp64_kernels

    parts = list(hilo) if isinstance(hilo, (list, tuple)) else [hilo]
    key = (parts[0].shape[1], tuple(int(p.shape[2]) for p in parts), fp64_kernels.combine_cols())
    strict = _REQUIRE_NKI or _OZ_COMBINE_STRICT
    if strict or key not in _oz_combine_failed:
        try:
            return fp64_kernels.combine_bits_device(
                parts, ea, eb, slices, rows, N, simulate=_use_simulator(), out=out
            )
        except Exception as exc:
            if strict:
                if _OZ_COMBINE_STRICT:  # nki_gemm_fp64 re-raises it, not falling back
                    exc._trnblas_combine_required = True
                raise
            _oz_combine_failed.add(key)
            lines = str(exc).splitlines()
            warnings.warn(
                "gemm_fp64 device combine failed — combining bands of "
                f"{key[0]} x {N} on the host (same bits; set TRNBLAS_REQUIRE_NKI=1 "
                "or TRNBLAS_OZAKI_DEVICE_COMBINE=require to re-raise). First error: "
                f"{type(exc).__name__}: {(lines[0] if lines else '')[:200]}",
                NkiFallbackWarning,
                stacklevel=3,
            )
    return ozaki.combine(fp64_kernels._host_cat(parts), ea, eb, slices, rows, N)


def nki_gemm_fp64(A: torch.Tensor, B: torch.Tensor, slices: int) -> torch.Tensor:
    """fp64 (M, N) = A @ B for 2-D host fp64 A (M, K), B (K, N): the Ozaki
    kernel on the native path, else host fp64 matmul (see `_ozaki_route`).
    Non-finite operands take host fp64 (the slices cannot represent them)."""
    from .. import ozaki

    k = ozaki.check_slices(slices)
    if _ozaki_route() == "host":
        return torch.matmul(A, B)
    dev = _OZ_DEVICE_SPLIT
    if not dev and not (torch.isfinite(A).all() and torch.isfinite(B).all()):
        return torch.matmul(A, B)
    comb = _oz_device_combine if _OZ_DEVICE_COMBINE else None
    try:
        return ozaki.run(
            A,
            B,
            k,
            _ozaki_launcher(keep_on_device=comb is not None),
            empty=_ozaki_host_empty,
            max_m=ozaki.LAUNCH_M,
            max_n=ozaki.LAUNCH_N,
            split_ab=_ozaki_split_ab(dev),
            device_combine=comb,
            max_volume=ozaki.LAUNCH_VOLUME if _OZ_LAUNCH_VIEWS else None,
            max_wide=_oz_launch_cols(),
        )
    except _OzNonFinite:
        return torch.matmul(A, B)
    except Exception as exc:
        if _REQUIRE_NKI or getattr(exc, "_trnblas_combine_required", False):
            raise
        _warn_fallback(exc, "Ozaki fp64 GEMM kernel failed — falling back to host fp64")
        return torch.matmul(A, B)


def _aten_on_device(fn, *tensors: torch.Tensor) -> torch.Tensor:
    """`fn(*tensors)` as aten on the `neuron` device; the result is returned on
    the device of the first input (host results come down through `_to_host`)."""
    orig = tensors[0].device
    return _to_host(fn(*[_upload(t) for t in tensors]), orig)


# aten::mm on the native `neuron` device aborts (execution timeout, then
# "NRT status 1203, A DMA engine encountered an unrecoverable error") when the
# left operand is a transposed view and the right operand is larger than
# 4 GiB: (96, 768)-view @ (768, 1399808) fails, (768, 1397760) runs, and a
# contiguous left operand runs at 5.4 GB. DF-MP2's half-transform
# `C_occ.T @ eri_flat` hits it from nbasis 768 / naux 2304. Until the runtime
# is fixed, copy the (small) left operand to row-major first.
_NEURON_MM_BIG_RHS_BYTES = 1 << 32


def _neuron_mm_lhs(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """`a`, made contiguous when `a @ b` would hit the strided-lhs/>4 GiB abort."""
    if (
        not a.is_contiguous()
        and b.numel() * b.element_size() >= _NEURON_MM_BIG_RHS_BYTES
        and _on_neuron_device(a, b)
    ):
        return a.contiguous()
    return a


# aten::mm on the native `neuron` device is also silently wrong (or aborts with
# NRT status 1203) with a *contiguous* left operand once one operand's 128 DMA
# partitions span 4 GiB or more. Its memory rows are the partition step, and
# with a step of 32 MiB or more partitions 64-127 are read from 4 GiB below the
# right address (#112, aws-neuron-sdk#1457, trnsci/trnsci#140). The rule is
# min(rows, 128) * row_bytes >= 2**32; for B (K, N) with K >= 128 that is a row
# of 32 MiB or more (fp32 N >= 8,388,608). Measured on Trn2 (SDK 2.33, LNC=2,
# B uploaded above a decoy holding other data, 2026-11-07):
#   - (96, 128) @ (128, 8,389,632): rel err 0.79, no error. bmm: the same.
#   - (128, 8,389,632) @ (8,389,632, 64), the long rows in A: rel err 0.80.
#   - the same B as a transposed view (short memory rows): correct.
#   - K = 64 with the same long rows: correct (trnsci#140).
#   - a device copy of a column slice of such a B (`B[:, :n].contiguous()`) is
#     itself wrong (max abs err 13), so chunking B by columns on the device does
#     not help. A host round trip of the whole tensor is bit-exact.
# A block of whole memory rows is a contiguous view and needs no copy, so
# `_neuron_matmul` cuts each long-row operand into row blocks spanning at most
# about 2 GiB (the measured-safe K = 64 x 32 MiB regime): it splits K (partial sums)
# or M / N (concatenated results). Row blocks at offsets up to 6 GB with
# partial sums over K measured correct (rel err 2.8e-7), and so did M blocks of
# a long-row A. A result with the bad layout is built from blocks of its rows
# (a device `cat` along dim 0, measured correct). Every other product is left
# untouched.
_NEURON_SPAN_BYTES = 1 << 32
_NEURON_PARTITIONS = 128
# Rows per block: a span of at most 2 GiB + 1 MiB, so 64 rows of up to
# 32 MiB + 16 KiB (measured correct: K = 64 at 32 MiB + 4 KiB on #140, and
# 63-row blocks here) and fewer rows for longer ones. All of them sit in
# partitions 0-63, which the upstream analysis says are read correctly.
_NEURON_BLOCK_BYTES = (1 << 31) + (1 << 20)


def _even_step(total: int, step: int) -> int:
    """A block length of at most `step` that cuts `total` into near-equal blocks.

    Fewer distinct block shapes means fewer NEFF compiles: 128 rows in blocks of
    at most 64 is 64 + 64, not 63 + 63 + 2."""
    return -(-total // -(-total // step))


def _span_bytes(t: torch.Tensor) -> int:
    """Bytes from the first to the last element of `t`'s view, inclusive."""
    if t.numel() == 0:
        return 0
    return (
        1 + sum((n - 1) * abs(s) for n, s in zip(t.shape, t.stride(), strict=True))
    ) * t.element_size()


def _row_layout(t: torch.Tensor) -> tuple[int, int, int]:
    """(row dim, rows, row bytes) of the memory rows of a 2-D `t`.

    A row-major matrix has its memory rows along dim 0, and a transposed view
    (`X.T` of a row-major X) along dim 1. Row bytes is the row stride, or the
    row length if that is larger, so a slice of a wider matrix counts its
    parent's rows.
    """
    item = t.element_size()
    if t.stride(1) == 1 or (t.stride(0) != 1 and t.shape[1] == 1):
        return 0, t.shape[0], max(t.shape[1], abs(t.stride(0))) * item
    return 1, t.shape[1], max(t.shape[0], abs(t.stride(1))) * item


def _span_block(t: torch.Tensor) -> int:
    """0 if a 2-D `t` is a safe device matmul operand, else its rows per block.

    Unsafe means min(rows, 128) * row bytes >= 2**32 (see above). A block of
    that many memory rows spans at most 2 GiB + 1 MiB (and holds at least one row).
    """
    if t.dim() != 2 or _span_bytes(t) < _NEURON_SPAN_BYTES:
        return 0
    _, rows, row_bytes = _row_layout(t)
    if min(rows, _NEURON_PARTITIONS) * row_bytes < _NEURON_SPAN_BYTES:
        return 0
    return max(1, _NEURON_BLOCK_BYTES // row_bytes)


def _out_block(M: int, N: int, itemsize: int) -> int:
    """0 if a fresh row-major (M, N) result is safe, else its rows per block."""
    row_bytes = N * itemsize
    if min(M, _NEURON_PARTITIONS) * row_bytes < _NEURON_SPAN_BYTES:
        return 0
    return max(1, _NEURON_BLOCK_BYTES // row_bytes)


def _neuron_cat(parts: list, dim: int) -> torch.Tensor:
    """`torch.cat(parts, dim)` of 2-D device blocks, safe when the result has the bad layout.

    Measured on Trn2: a device `cat` along dim 0 into a (128, 8,389,632) fp32
    result is correct (whole-row blocks), along dim 1 it is wrong (rel err
    0.71). So a dim-1 result with that layout is assembled on the host and
    uploaded (an upload lands bit-exact). `_neuron_mm2d` blocks the output rows
    first, so its dim-1 concatenations never need that.
    """
    if len(parts) == 1:
        return parts[0]
    M = sum(p.shape[0] for p in parts) if dim == 0 else parts[0].shape[0]
    N = sum(p.shape[1] for p in parts) if dim == 1 else parts[0].shape[1]
    if dim != 0 and _is_neuron(parts[0]) and _out_block(M, N, parts[0].element_size()):
        return torch.cat([p.cpu() for p in parts], dim).to(parts[0].device)
    return torch.cat(parts, dim)


def _neuron_mm_unsafe(a: torch.Tensor, b: torch.Tensor) -> bool:
    """True when device `torch.matmul(a, b)` needs `_neuron_matmul`'s blocking.

    Cheap and conservative: False whenever neither operand nor the result
    spans 4 GiB, so ordinary products keep their exact aten call.
    """
    if a.dim() < 2 or b.dim() < 2 or not (_is_neuron(a) or _is_neuron(b)):
        return False
    try:
        batch = torch.broadcast_shapes(a.shape[:-2], b.shape[:-2])
    except RuntimeError:
        return False  # torch.matmul raises its own error
    out_bytes = math.prod(batch) * a.shape[-2] * b.shape[-1] * a.element_size()
    if max(_span_bytes(a), _span_bytes(b), out_bytes) < _NEURON_SPAN_BYTES:
        return False
    M, N = a.shape[-2], b.shape[-1]
    rows = math.prod(batch) * M
    return bool(_batched_block(a) or _batched_block(b) or _out_block(rows, N, a.element_size()))


def _batched_block(t: torch.Tensor) -> int:
    """`_span_block` of a (batched) operand, its matrices' rows counted together.

    Conservative for batches: the memory rows of all matrices count toward the
    128 partitions, as for an elementwise op on the whole tensor.
    """
    if t.dim() == 2:
        return _span_block(t)
    if _span_bytes(t) < _NEURON_SPAN_BYTES:
        return 0
    _, rows, row_bytes = _row_layout(t[(0,) * (t.dim() - 2)])
    rows *= math.prod(t.shape[:-2])
    if min(rows, _NEURON_PARTITIONS) * row_bytes < _NEURON_SPAN_BYTES:
        return 0
    return max(1, _NEURON_BLOCK_BYTES // row_bytes)


def _neuron_mm2d(a: torch.Tensor, b: torch.Tensor, mm=None) -> torch.Tensor:
    """2-D `a @ b` on the device, cut into row blocks wherever #112 applies.

    `mm` computes each safe block (default: aten, with `_neuron_mm_lhs`)."""
    M, K = a.shape
    N = b.shape[1]
    ob = _out_block(M, N, a.element_size())
    if ob and ob < M:  # the result itself: blocks of output rows
        ob = _even_step(M, ob)
        return _neuron_cat([_neuron_mm2d(a[i : i + ob], b, mm) for i in range(0, M, ob)], 0)
    ab = _span_block(a)
    if ab:
        if _row_layout(a)[0] == 0 and ab < M:  # long rows of A: split M
            ab = _even_step(M, ab)
            return _neuron_cat([_neuron_mm2d(a[i : i + ab], b, mm) for i in range(0, M, ab)], 0)
        if _row_layout(a)[0] == 1 and ab < K:  # A = X.T, long rows of X: split K
            return _neuron_mm_ksum(a, b, ab, mm)
    bb = _span_block(b)
    if bb:
        if _row_layout(b)[0] == 0 and bb < K:  # long rows of B: split K
            return _neuron_mm_ksum(a, b, bb, mm)
        if _row_layout(b)[0] == 1 and bb < N:  # B = Y.T, long rows of Y: split N
            bb = _even_step(N, bb)
            return _neuron_cat([_neuron_mm2d(a, b[:, j : j + bb], mm) for j in range(0, N, bb)], 1)
    if mm is not None and not _neuron_mm_unsafe(a, b):
        return mm(a, b)
    return torch.matmul(_neuron_mm_lhs(a, b), b)


def _neuron_mm_ksum(a: torch.Tensor, b: torch.Tensor, step: int, mm=None) -> torch.Tensor:
    """Sum over K blocks of `step` of a[:, k] @ b[k], in order."""
    out = None
    step = _even_step(a.shape[1], step)
    for k in range(0, a.shape[1], step):
        ak, bk = a[:, k : k + step], b[k : k + step]
        # The other operand's slice is small and strided: give it a dense copy.
        if not _span_block(ak):
            ak = ak.contiguous()
        if not _span_block(bk):
            bk = bk.contiguous()
        part = _neuron_mm2d(ak, bk, mm)
        out = part if out is None else out + part
    return out


def _neuron_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """`torch.matmul(a, b)`, correct on the `neuron` device at any size (#112).

    The same call as before (with `_neuron_mm_lhs`) unless an operand or the
    result has a partition span of 4 GiB or more; then the product is cut into
    row blocks of the long operand (see `_NEURON_SPAN_BYTES`). Splitting K
    changes the fp32 summation order of those products only. Batched operands
    then run matrix by matrix. Host tensors are never affected.
    """
    if not _neuron_mm_unsafe(a, b):
        return torch.matmul(_neuron_mm_lhs(a, b), b)
    if a.dim() == 2 and b.dim() == 2:
        return _neuron_mm2d(a, b)
    batch = torch.broadcast_shapes(a.shape[:-2], b.shape[:-2])
    ae = a.expand(*batch, *a.shape[-2:])
    be = b.expand(*batch, *b.shape[-2:])
    M, N = a.shape[-2], b.shape[-1]
    parts = [_neuron_mm2d(ae[idx], be[idx]) for idx in np.ndindex(*batch)]
    return _neuron_cat(parts, 0).reshape(*batch, M, N)


def _neuron_mv(a: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """`torch.mv(a, x)`, blocked like `_neuron_matmul` when `a` is a #112 layout."""
    if x.dim() == 1 and _neuron_mm_unsafe(a, x.unsqueeze(1)):
        return _neuron_mm2d(a, x.unsqueeze(1))[:, 0]
    return torch.mv(a, x)


_AUTOTUNE_CACHE_FILE: Path = Path(
    os.environ.get("TRNBLAS_AUTOTUNE_CACHE", "/var/tmp/trnblas-autotune/cache.json")
)
# Tile candidates: {64,128} × {128} × {128,256,512}.
# Default (128,128,512) is always included; filtered by divisibility at sweep time.
_TILE_CANDIDATES: list[tuple[int, int, int]] = [
    (64, 128, 128),
    (64, 128, 256),
    (64, 128, 512),
    (128, 128, 128),
    (128, 128, 256),
    (128, 128, 512),
]
# Registry: tile config → @nki.jit kernel (populated at import time in if HAS_NKI block).
_gemm_kernel_registry: dict[tuple[int, int, int], Any] = {}
# Persistent autotune results: shape bucket → winning tile config.
_autotune_mem: dict[tuple[int, int, int], tuple[int, int, int]] = {}
_autotune_loaded: bool = False


# ── Operand dtypes at the NKI kernel boundary (trnsci/trnsci#35) ─────────────
#
# Every kernel launch goes through `_call_kernel` (native custom op or XLA),
# `_simulate` (nki.simulate) or a `_native.OPS` entry, and each of them checks
# its operands against `_KERNEL_DTYPES[op_name]` and raises TypeError for any
# other dtype, or for an op with no entry. The wrappers decide what to do
# with other dtypes before they get there (torch, an exact upcast, or
# NotImplementedError under TRNBLAS_REQUIRE_NKI), so the check never fires
# on a supported call; it is the backstop that keeps float64, integer, bool
# and complex tensors out of the FP32 kernels if a wrapper forgets.
#
# GEMM / SYRK kernels: FP32 PSUM accumulation, output in the input dtype.
# DF-MP2 energy kernels: FP32 SBUF tiles and an FP32 result, FP32 operands.
_GEMM_KERNEL_DTYPES = frozenset(_DEVICE_GEMM_DTYPES)
_FP32_KERNEL_DTYPES = frozenset({torch.float32})
_KERNEL_DTYPES: dict[str, frozenset] = {
    **{f"gemm_{tm}_{tk}_{tn}": _GEMM_KERNEL_DTYPES for tm, tk, tn in _TILE_CANDIDATES},
    "gemm_ragged": _GEMM_KERNEL_DTYPES,
    "gemm_lnc": _GEMM_KERNEL_DTYPES,  # LNC-split GEMM, #79
    "gemm_lnc_tn": _GEMM_KERNEL_DTYPES,  # LNC-split GEMM, #79
    "syrk": _GEMM_KERNEL_DTYPES,
    "mp2_energy": _FP32_KERNEL_DTYPES,
    "fused_gemm_energy": _FP32_KERNEL_DTYPES,
    "batched_pair": _FP32_KERNEL_DTYPES,
    "j_batched": _FP32_KERNEL_DTYPES,
    "pair_energy_sym": _FP32_KERNEL_DTYPES,
    "ozaki_gemm": frozenset({torch.bfloat16}),  # integer slices, #22
    "ozaki_gemm_auto": frozenset({torch.bfloat16}),  # its load variants, #182
    "ozaki_gemm_tile": frozenset({torch.bfloat16}),
    "ozaki_gemm_dp1": frozenset({torch.bfloat16}),  # the 0.20.0 schedule, #192
    "ozaki_gemm_auto_dp1": frozenset({torch.bfloat16}),
    "ozaki_gemm_tile_dp1": frozenset({torch.bfloat16}),
    "ozaki_emax": frozenset({torch.int32}),  # raw fp64 bits, #123
    "ozaki_split": frozenset({torch.int32, torch.float32}),  # raw bits + exponent constants
    "ozaki_emax_col": frozenset({torch.int32}),
    "ozaki_split_col": frozenset({torch.int32, torch.float32}),
    "ozaki_split_vec": frozenset({torch.int32, torch.float32}),
    "ozaki_split_col_vec": frozenset({torch.int32, torch.float32}),
    # Ozaki II prototype (#132, nki/ozaki2_kernels.py): bf16 residues in,
    # fp32 residues into the device CRT
    **{f"ozaki2_gemm_{f}": frozenset({torch.bfloat16}) for f in ("b7", "b8", "b9")},
    **{f"ozaki2_crt_{f}": frozenset({torch.float32}) for f in ("b7", "b8", "b9")},
    **{f"ozaki2_fused_{f}": frozenset({torch.bfloat16}) for f in ("b7", "b8", "b9")},
}


def _check_kernel_operands(op_name: str, *tensors) -> None:
    """Raise TypeError unless every tensor operand of kernel `op_name` has a
    dtype in `_KERNEL_DTYPES[op_name]` (and the op has an entry)."""
    allowed = _KERNEL_DTYPES.get(op_name)
    if allowed is None:
        raise TypeError(
            f"trnblas: NKI kernel {op_name!r} has no entry in _KERNEL_DTYPES; "
            "add its operand dtypes before launching it"
        )
    dts = [t.dtype for t in tensors if isinstance(t, torch.Tensor)]
    bad = sorted({str(d) for d in dts if d not in allowed})
    if bad:
        raise TypeError(
            f"trnblas: NKI kernel {op_name!r} takes {sorted(str(d) for d in allowed)}; "
            f"got operand dtypes {[str(d) for d in dts]} (unsupported: {bad})"
        )


# The energy kernels compute in FP32. bfloat16/float16 operands are upcast
# exactly. Float64 operands (amplitudes or orbital energies) follow the
# float64 policy above: torch under `auto`, a float32 cast plus a one-time
# warning under explicit `nki`, NotImplementedError under TRNBLAS_REQUIRE_NKI.
# Integer / bool / complex operands run the torch reference (the pytorch
# backend). Every route returns the pytorch backend's result dtype
# (trnblas#89; `_mp2_result_dtype` and friends).
_ENERGY_DATA_DTYPES = _GEMM_KERNEL_DTYPES


def _energy_operands(what: str, data: tuple, eps: tuple):
    """FP32 operands for a DF-MP2 energy kernel, or None to run torch.

    `data` are the amplitude / B tensors, `eps` the orbital energies. Under
    TRNBLAS_REQUIRE_NKI an operand the kernel does not take (float64
    included) raises NotImplementedError instead.
    """
    ts = (*data, *eps)
    if any(t.dtype not in _ENERGY_DATA_DTYPES for t in ts):
        _no_kernel_for_dtype(
            what,
            *ts,
            takes="float32 amplitudes and orbital energies (bfloat16/float16 upcast)",
        )
        bad = [t for t in ts if t.dtype not in _ENERGY_DATA_DTYPES]
        if not _nki_casts_fp64(*bad):
            return None  # `auto`, or integer / bool / complex: torch
        _warn_fp32_cast(what)
    f32 = torch.float32
    return tuple(t.to(f32) for t in data), tuple(t.to(f32) for t in eps)


def _mp2_result_dtype(T_flat, eps_occ_chunk, eps_occ_full, eps_vir) -> torch.dtype:
    """dtype `_torch_mp2_energy` (the pytorch backend) returns."""
    dt = torch.promote_types(T_flat.dtype, eps_occ_chunk.dtype)
    return torch.promote_types(dt, torch.promote_types(eps_occ_full.dtype, eps_vir.dtype))


def _pair_result_dtype(B, eps_vir) -> torch.dtype:
    """dtype `_torch_batched_pair_energy` / `_torch_fused_pair_energy` return.

    The occupied energies enter those references as Python floats, so only
    the amplitudes and `eps_vir` set the dtype.
    """
    return torch.promote_types(B.dtype, eps_vir.dtype)


def _simulate(kernel, op_name: str, *tensors: torch.Tensor, device=None) -> torch.Tensor:
    """`nki.simulate(kernel)` on `tensors` (TRNBLAS_USE_SIMULATOR), result on `device`."""
    _check_kernel_operands(op_name, *tensors)
    out = nki.simulate(kernel)(*[t.detach().cpu().numpy() for t in tensors])
    out = torch.from_numpy(np.asarray(out))
    return out if device is None else out.to(device)


_backend = "auto"


def set_backend(backend: str):
    global _backend
    assert backend in ("auto", "pytorch", "nki")
    if backend == "nki" and not HAS_NKI:
        raise RuntimeError("NKI backend requires nki>=0.3.0 (Neuron SDK 2.29+)")
    _backend = backend


def get_backend() -> str:
    return _backend


def set_autotune(enabled: bool) -> None:
    """Enable/disable the first-call GEMM tile sweep (off by default since #50)."""
    global _AUTOTUNE_ENABLED
    _AUTOTUNE_ENABLED = bool(enabled)


def get_autotune() -> bool:
    return _AUTOTUNE_ENABLED


def _use_nki() -> bool:
    if _backend == "nki":
        return True
    if _backend == "pytorch":
        return False
    return HAS_NKI


@_fp64_host_guard("nki_batched_gemm")
def nki_batched_gemm(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Batched GEMM with torch.matmul batch semantics: A (..., M, K) and
    B (..., K, N) broadcast their batch dims → C (*batch, M, N).

    Loops over the broadcast batch index, dispatching the 2D `_nki_gemm_impl` per
    slice. Every slice after the first hits the NEFF cache (identical
    kernel signature), so per-slice cost is HBM transfer + Tensor Engine
    dispatch only. A true 3D-batched NKI kernel is a future optimisation
    if benchmarks justify it.

    For DF-MP2 tensor contractions over auxiliary basis indices, the
    natural use case is one batched_gemm with batch=N_aux per orbital
    pair — exactly this loop's sweet spot.
    """
    if A.dim() < 2 or B.dim() < 2:
        return torch.matmul(A, B)
    # torch.matmul batch semantics: the batch dims broadcast, and either
    # operand may be 2-D or have several batch dims (#84).
    batch = torch.broadcast_shapes(A.shape[:-2], B.shape[:-2])
    if math.prod(batch) == 0:
        return torch.matmul(A, B)
    route = _gemm_route(A, B, op="batched_gemm")
    if route in ("torch", "host"):
        return _neuron_matmul(A, B)
    if route == "aten":
        return _aten_on_device(_neuron_matmul, A, B)
    out_dtype = None
    if route == "nki_fp32":
        _warn_fp32_cast("batched_gemm")
        out_dtype = A.dtype
        A, B = A.to(torch.float32), B.to(torch.float32)
    # Loop over the broadcast batch index on expanded views (no copies). Each
    # slice is copied into one preallocated result as it arrives (a
    # `torch.stack` would be one more pass into fresh host memory, #61).
    a = A.expand(*batch, *A.shape[-2:])
    b = B.expand(*batch, *B.shape[-2:])
    out = None
    for idx in np.ndindex(*batch):
        c = _nki_gemm_impl(a[idx], b[idx])
        if out is None:
            out = _host_empty((*batch, *c.shape), out_dtype or c.dtype, c.device)
        out[idx].copy_(c)
    return out


def _torch_mp2_energy(
    T_flat: torch.Tensor,
    eps_occ_chunk: torch.Tensor,
    eps_occ_full: torch.Tensor,
    eps_vir: torch.Tensor,
) -> torch.Tensor:
    """Torch reference for the fused MP2 energy reduction.

    T_flat: (ic*nvir, nocc*nvir). eps_occ_chunk: (ic,). eps_occ_full:
    (nocc,). eps_vir: (nvir,). Returns a 0-d tensor — sum of
    T*(2T - T.T)/denom over the chunk. Mirrors the expression in
    examples/df_mp2.py so the NKI path can be swapped in transparently.
    """
    ic = eps_occ_chunk.shape[0]
    nocc = eps_occ_full.shape[0]
    nvir = eps_vir.shape[0]
    T = T_flat.reshape(ic, nvir, nocc, nvir).permute(0, 2, 1, 3)
    denom = (
        eps_occ_chunk.view(ic, 1, 1, 1)
        + eps_occ_full.view(1, nocc, 1, 1)
        - eps_vir.view(1, 1, nvir, 1)
        - eps_vir.view(1, 1, 1, nvir)
    )
    return (T * (2.0 * T - T.transpose(-2, -1)) / denom).sum()


@_fp64_host_guard("nki_mp2_energy")
def nki_mp2_energy(
    T_flat: torch.Tensor,
    eps_occ_chunk: torch.Tensor,
    eps_occ_full: torch.Tensor,
    eps_vir: torch.Tensor,
) -> torch.Tensor:
    """Fused MP2 energy reduction — NKI-dispatched (#15).

    On NKI backend: a single kernel streams T_flat tiles on-chip and
    computes T*(2T - T.T)/denom + sum in one pass, avoiding the four
    HBM round-trips of the torch expression.

    On PyTorch backend (or when the kernel can't handle the shape
    yet): falls back to the torch reference.
    """
    if not _use_nki():
        return _torch_mp2_energy(T_flat, eps_occ_chunk, eps_occ_full, eps_vir)
    feeds = _energy_operands("mp2_energy", (T_flat,), (eps_occ_chunk, eps_occ_full, eps_vir))
    if feeds is None:  # no FP32 kernel for these dtypes: the pytorch backend
        return _torch_mp2_energy(T_flat, eps_occ_chunk, eps_occ_full, eps_vir)
    (t_k,), (eo_c_k, eo_f_k, ev_k) = feeds
    dt = _mp2_result_dtype(T_flat, eps_occ_chunk, eps_occ_full, eps_vir)
    try:
        return _as_result_dtype(_nki_mp2_energy_impl(t_k, eo_c_k, eo_f_k, ev_k), dt)
    except Exception as exc:
        if _REQUIRE_NKI:
            raise
        _warn_fallback(exc)
        return _torch_mp2_energy(T_flat, eps_occ_chunk, eps_occ_full, eps_vir)


def _nki_mp2_energy_impl(
    T_flat: torch.Tensor,
    eps_occ_chunk: torch.Tensor,
    eps_occ_full: torch.Tensor,
    eps_vir: torch.Tensor,
) -> torch.Tensor:
    if not HAS_NKI:
        raise RuntimeError("NKI not available")
    # Pass eps_* in the orientation each access needs. NKI's partition
    # dim is physical; we can't reshape a partition=1 SBUF tile to
    # partition=N in the kernel ('illegal partition step' BIR error).
    #   eps_vir_col: (NVIR, 1) — strip loads pick (P_TILE, 1) slices
    #   eps_vir_row: (1, NVIR) — full free-dim vector for broadcast
    #   eps_occ_*:   (1, N)    — (1,1) scalars picked from the row
    t_in = T_flat.contiguous()
    eo_c_in = eps_occ_chunk.reshape(1, -1).contiguous()
    eo_f_in = eps_occ_full.reshape(1, -1).contiguous()
    ev_col_in = eps_vir.reshape(-1, 1).contiguous()
    ev_row_in = eps_vir.reshape(1, -1).contiguous()

    if _use_simulator():
        partial = _simulate(
            _mp2_energy_kernel,
            "mp2_energy",
            t_in,
            eo_c_in,
            eo_f_in,
            ev_col_in,
            ev_row_in,
            device=T_flat.device,
        )
    else:
        partial = _launch(
            _mp2_energy_kernel, "mp2_energy", t_in, eo_c_in, eo_f_in, ev_col_in, ev_row_in
        )
    return partial.sum()


@_fp64_host_guard("nki_gemm")
def nki_gemm(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """GEMM with NKI dispatch.

    On NKI backend: uses tiled GEMM with stationary A reuse.
    On PyTorch backend: torch.matmul.

    NKI GEMM strategy (stationary tile reuse):
        1. Load A tile to SBUF as stationary (stays in systolic array)
        2. Stream B tiles as moving → accumulate in PSUM
        3. One A load serves multiple B tiles

    For DF-MP2 tensor contractions where A is the MO coefficient matrix
    (reused across auxiliary basis indices), this cuts SBUF loads in half.
    """
    route = _gemm_route(A, B)
    if route == "nki":
        return _nki_gemm_impl(A, B)
    if route == "nki_fp32":
        _warn_fp32_cast("gemm")
        return _nki_gemm_impl(A.to(torch.float32), B.to(torch.float32)).to(A.dtype)
    if route == "lnc":
        return _nki_gemm_lnc(A, B)
    if route == "aten":
        return _aten_on_device(_neuron_matmul, A, B)
    return _neuron_matmul(A, B)


@_fp64_host_guard("nki_syrk")
def nki_syrk(A: torch.Tensor, symmetrize: bool = False) -> torch.Tensor:
    """SYRK via single-operand NKI matmul. Returns A @ A.T.

    On NKI: dispatches `_syrk_kernel`, which loads A directly for both
    operand roles (avoids the A.T.contiguous() HBM write that would
    happen if we just called `nki_gemm(A, A.T)`).

    On PyTorch: falls back to `torch.matmul(A, A.T)`.

    ``symmetrize=True`` returns ``0.5 * (C + C.T)`` (bitwise the same values),
    which is exactly symmetric. On the native path a large host-input result
    is symmetrised on the device before it comes down (#61).
    """
    M, K = A.shape
    route = _gemm_route(A, op="syrk", macs=M * M * K, nbytes=(M * K + M * M) * A.element_size())
    if route in ("nki", "nki_fp32") and (
        _neuron_mm_unsafe(A, A.T) or (_is_neuron(A) and _out_block(M, K, A.element_size()))
    ):
        # #112: the kernel reads a row-major A, which is unsafe here, and there
        # is no blocked SYRK kernel; the blocked aten product instead.
        if route == "nki_fp32":
            _warn_fp32_cast("syrk")
        r = _neuron_matmul(A, A.T)
        return _symmetrize(r) if symmetrize else r
    if route == "nki":
        return _nki_syrk_impl(A, symmetrize=symmetrize)
    if route == "nki_fp32":
        _warn_fp32_cast("syrk")
        return _nki_syrk_impl(A.to(torch.float32), symmetrize=symmetrize).to(A.dtype)
    if route == "aten" and A.device.type != "neuron":
        a = _upload(A)
        r = _neuron_matmul(a, a.T)
        if symmetrize:
            # Symmetrise on the device, before the result comes down (#61):
            # a few aten ops there, no kernel compile, bitwise 0.5 * (C + C.T).
            return _to_host(0.5 * (r + r.T), A.device)
        r = _to_host(r, A.device)
    else:
        r = _neuron_matmul(A, A.T)
    return _symmetrize(r) if symmetrize else r


@_fp64_host_guard("nki_trsm")
def nki_trsm(
    A: torch.Tensor,
    B: torch.Tensor,
    side: str = "left",
    uplo: str = "upper",
    trans: bool = False,
    diag: str = "nonunit",
    alpha: float = 1.0,
) -> torch.Tensor:
    """Blocked triangular solve: op(A) X = alpha * B (side='left') or
    X op(A) = alpha * B (side='right').

    On NKI + side='left': blocked panel algorithm — the diagonal panel
    solve stays on torch.linalg.solve_triangular (tiny P×P, intrinsically
    sequential), while the trailing off-diagonal update is one nki_gemm
    call per block. GEMM dominates the work for large M, so this
    captures most of the speedup without writing a substitution kernel.

    Falls back to torch for side='right' (uncommon in chemistry hot
    paths) or when _use_nki() is False.

    On the native path `auto` picks the route for the whole solve
    (`_trsm_route`): host operands solve with LAPACK on the host, and
    device-resident operands run the blocked solve with aten updates on the
    device. `TRNBLAS_NATIVE_GEMM=aten` uploads host operands once and runs
    the blocked solve on the device. The NKI route (explicit
    `set_backend("nki")`, the XLA path) uses the NKI GEMM for every update.
    """
    if side != "left" or not _use_nki() or B.dim() != 2:
        return _trsm_torch(alpha, A, B, side, uplo, trans, diag)
    route = _trsm_route(A, B)
    if route == "torch":
        return _trsm_torch(alpha, A, B, side, uplo, trans, diag)
    if route == "host":
        return _trsm_on_host(alpha, A, B, uplo, trans, diag)
    try:
        if route == "aten":
            if _on_neuron_device(A, B):
                return _nki_trsm_left(A, B, uplo, trans, diag, alpha, mm=_neuron_matmul)
            X = _nki_trsm_left(_upload(A), _upload(B), uplo, trans, diag, alpha, mm=_neuron_matmul)
            return _to_host(X, B.device)
        if route == "nki_fp32":
            _warn_fp32_cast("trsm")
            f32 = torch.float32
            X = _nki_trsm_left(A.to(f32), B.to(f32), uplo, trans, diag, alpha, mm=_nki_gemm_impl)
            return X.to(B.dtype)
        return _nki_trsm_left(A, B, uplo, trans, diag, alpha, mm=_nki_gemm_impl)
    except Exception as exc:
        if _REQUIRE_NKI:
            raise
        _warn_fallback(exc)
        return _trsm_torch(alpha, A, B, side, uplo, trans, diag)


# TRSM on the native path (#62, #63). The blocked solve on the device is
# bound by its diagonal-panel `solve_triangular` launches, not by the GEMM
# updates: with aten or NKI updates it costs the same (fp32, device-resident:
# 12 ms at n = 768, 91 ms at 2304, 200 ms at 1024 x 16384 rhs). From host
# operands, LAPACK on 2 host threads was 1.6-30x faster than every device
# route up to n = 2304 in the quieter run, and within noise of the best device
# route on wide right-hand sides (1024 x 16384: 150-160 ms vs 127-153 ms for
# host panels + NKI updates); 2048 x 8192 favoured upload + blocked aten (215
# vs 258 ms). With the host CPUs contended (see above), the device route won
# from n = 1536 (41 vs 55 ms) and on wide right-hand sides (1024 x 16384: 197
# vs 275 ms). So `auto` solves host operands on the host, and keeps
# device-resident operands on the device (copying them down to solve was
# within noise of the device route, sometimes slower). bf16/fp16 host
# operands solve in fp32 (LAPACK has no bf16 TRSM; `auto` used to raise).


def _trsm_route(A: torch.Tensor, B: torch.Tensor) -> str:
    """'torch', 'nki', 'nki_fp32', 'aten' or 'host' for a left TRSM (with `_use_nki()`)."""
    if _mixed_dtypes(A, B):
        # Same result as the pytorch backend, never a mixed kernel GEMM (#90).
        return "torch"
    if _backend == "nki" or _use_simulator() or _get_dispatch_path() != "native":
        route = "nki"
    else:
        route = _native_gemm_policy()
        if route not in ("nki", "aten") or (route == "aten" and _fp64_stays_on_host(A, B)):
            return "host" if _on_host(A, B) else "aten"
    if route == "nki" and not _kernel_dtypes_ok(A, B):
        # The NKI GEMM updates are FP32-only (#68): solve with torch instead,
        # except float64 under explicit `nki` (kernel in float32, warned once).
        _no_kernel_for_dtype("trsm", A, B)
        return "nki_fp32" if _nki_casts_fp64(A, B) else "host"
    return route


def _trsm_on_host(
    alpha: float, A: torch.Tensor, B: torch.Tensor, uplo: str, trans: bool, diag: str
) -> torch.Tensor:
    """Left TRSM with LAPACK on the host; the result has B's device and dtype.

    Differentiable: the copies and casts are autograd ops and the solve is
    `torch.linalg.solve_triangular`, so gradients reach A and B (#101; the
    operands were detached in 0.9.0-0.11.0).
    """
    dev, dt = B.device, B.dtype
    cdt = torch.float32 if dt in (torch.bfloat16, torch.float16) else dt
    _fp32_note("host")
    Ah = A.to(device="cpu", dtype=cdt)
    Bh = B.to(device="cpu", dtype=cdt)
    X = _trsm_torch(alpha, Ah, Bh, "left", uplo, trans, diag)
    if X.dtype != dt:
        X = X.to(dt)
    return X if dev.type == "cpu" else X.contiguous().to(dev)


def _trsm_torch(
    alpha: float,
    A: torch.Tensor,
    B: torch.Tensor,
    side: str,
    uplo: str,
    trans: bool,
    diag: str,
) -> torch.Tensor:
    """Pure-torch TRSM reference. Mirrors the body of the original
    `trnblas.trsm` so the NKI dispatch wrapper has a pinned fallback
    that is independent of the public wrapper's evolution.
    """
    if uplo == "upper":
        tri = torch.triu(A)
    else:
        tri = torch.tril(A)

    if diag == "unit":
        tri = (
            tri
            - torch.diag(torch.diag(tri))
            + torch.eye(A.shape[0], dtype=A.dtype, device=A.device)
        )

    mat = tri.T if trans else tri

    if side == "left":
        upper_flag = (uplo == "upper" and not trans) or (uplo == "lower" and trans)
        return alpha * torch.linalg.solve_triangular(mat, B, upper=upper_flag)
    upper_flag = (uplo == "lower" and not trans) or (uplo == "upper" and trans)
    return alpha * torch.linalg.solve_triangular(mat.T, B.T, upper=upper_flag).T


def _nki_trsm_left(
    A: torch.Tensor,
    B: torch.Tensor,
    uplo: str,
    trans: bool,
    diag: str,
    alpha: float,
    block: int = 128,
    mm=None,
) -> torch.Tensor:
    """Blocked left-side TRSM. Diagonal panels solved via
    torch.linalg.solve_triangular (small, strictly sequential);
    trailing updates via `mm` (dominant work for large M; default `nki_gemm`).
    """
    if mm is None:
        mm = nki_gemm
    if trans:
        mat = A.T.contiguous()
        eff_upper = uplo == "lower"
    else:
        mat = A
        eff_upper = uplo == "upper"

    M = B.shape[0]
    unit = diag == "unit"

    # Small M: skip blocking — direct solve is cheap enough that
    # blocking only adds Python-loop overhead.
    if block >= M:
        X = torch.linalg.solve_triangular(mat, B, upper=eff_upper, unitriangular=unit)
        return alpha * X

    # In place throughout: on host operands every out-of-place step would be
    # another pass into fresh, page-faulting memory (#61).
    X = _host_empty_like(B).copy_(B)
    if not eff_upper:
        # Lower triangular: forward substitution.
        for k in range(0, M, block):
            ke = min(k + block, M)
            X[k:ke] = torch.linalg.solve_triangular(
                mat[k:ke, k:ke],
                X[k:ke],
                upper=False,
                unitriangular=unit,
            )
            if ke < M:
                X[ke:].sub_(mm(mat[ke:, k:ke].contiguous(), X[k:ke]))
    else:
        # Upper triangular: back substitution.
        for k in range(M, 0, -block):
            ks = max(k - block, 0)
            X[ks:k] = torch.linalg.solve_triangular(
                mat[ks:k, ks:k],
                X[ks:k],
                upper=True,
                unitriangular=unit,
            )
            if ks > 0:
                X[:ks].sub_(mm(mat[:ks, ks:k].contiguous(), X[ks:k]))
    return X.mul_(alpha) if alpha != 1.0 else X


# ── DF metric factor J^-1/2 = L^-T: host LAPACK vs device ────────────────────
#
# DF-MP2 needs X = L^-T with J = L L^T (so B = (ia|Q) X gives B B^T =
# (ia|Q) J^-1 (jb|Q)^T). On the native path with a device-resident J, the
# device route is `torch.linalg.cholesky` + the blocked `trsm` against the
# identity, i.e. ~naux/128 small solves and aten updates, each its own
# launch: 5-26 ms and noisy at naux 71-555 (#55). The host route copies J
# down once (naux^2 floats), runs LAPACK potrf + trsm in float64, and
# uploads X once. Float64 also helps accuracy: RI metrics have condition
# numbers of 1e6-1e9, where an FP32 Cholesky loses most of its digits.
#
# Measured on trn2 (SDK 2.33, fp32 J resident on the device, host on 2
# threads with OMP_WAIT_POLICY=PASSIVE, warm median ms;
# scripts/bench_metric_solve.py; resid = max|X^T J X - I| at cond(J) = 1e4):
#
#   naux    device (chol + trsm)    host (down + fp64 + up)   resid dev / host
#     71      2.6  (1.8 + 0.8)          0.5                    3e-5 / 3e-7
#    300      5.9  (1.9 + 4.0)          1.6                    4e-5 / 2e-7
#    423      9.4  (3.3 + 6.2)          3.1                    3e-5 / 2e-7
#    555     13.5  (4.6 + 8.9)          9.0                    7e-5 / 2e-7
#   1024     38.9  (23.4 + 15.4)       40.2                    4e-5 / 1e-7
#   1536     93.6  (52.1 + 41.6)      115                      5e-5 / 1e-7
#   2304    215    (124 + 91)         278                      4e-5 / 1e-7
#
# Host wins by 1.5-6x up to naux 555 and ties at 1024; from 1536 the device
# is 1.2-1.3x faster. `_METRIC_HOST_MAX_NAUX` sits at the tie, where the host
# route's 100-300x smaller residual decides it (2000-8000x at cond 1e7).
# The device route also compiles once per new naux (33-210 s at naux
# 1024-6144 the first time; cached on disk afterwards); the host route
# never compiles.
# TRNBLAS_METRIC_SOLVE=auto|host|device overrides. Host tensors, the XLA
# path, the simulator and the pytorch backend keep the device route (which
# is plain torch there), so the XLA path and the aten baseline are unchanged.
_METRIC_SOLVE_CHOICES = ("auto", "host", "device")
_METRIC_HOST_MAX_NAUX = 1024


def _metric_solve_route(J: torch.Tensor) -> str:
    """'host' or 'device' for `nki_metric_inv_half` on this J."""
    choice = os.environ.get("TRNBLAS_METRIC_SOLVE", "auto").strip().lower()
    if choice not in _METRIC_SOLVE_CHOICES:
        raise ValueError(
            f"TRNBLAS_METRIC_SOLVE must be one of {_METRIC_SOLVE_CHOICES}; got {choice!r}"
        )
    if not _use_nki() or _use_simulator() or not _on_neuron_device(J):
        return "device"
    if choice != "auto":
        return choice
    return "host" if J.shape[0] <= _METRIC_HOST_MAX_NAUX else "device"


def _host_inv_chol_factor(J: torch.Tensor) -> torch.Tensor:
    """L^-T for J = L L^T on the host in float64 (torch's LAPACK potrf + trsm).

    torch's own LAPACK, not SciPy's: a second BLAS runtime in the process
    brings a second spinning thread pool, which on a few pinned cores made
    torch's own LAPACK calls several times slower when the two interleaved.

    Differentiable in J (every step is an autograd op; J was detached in
    0.8.0-0.11.0, #101).
    """
    Jd = J.to(device="cpu", dtype=torch.float64)
    L, info = torch.linalg.cholesky_ex(Jd)
    if int(info) != 0:
        raise torch.linalg.LinAlgError(
            f"metric Cholesky failed: leading minor of order {int(info)} is not positive-definite"
        )
    eye = torch.eye(Jd.shape[0], dtype=torch.float64)
    # solve_triangular returns a column-major result; make it row-major on the
    # host. Uploading the strided tensor costs ~3.8 ms at naux 71 on trn2
    # (the device materialises the layout), against 0.06 ms contiguous.
    return torch.linalg.solve_triangular(L.T, eye, upper=True).contiguous()


def _device_inv_chol_factor(J: torch.Tensor) -> torch.Tensor:
    _fp32_note_device_if(J)  # the Cholesky runs on device aten, whatever trsm does
    L = torch.linalg.cholesky(J)
    eye = torch.eye(J.shape[0], dtype=J.dtype, device=J.device)
    return nki_trsm(L, eye, uplo="lower", trans=True)


@_fp64_host_guard("nki_metric_inv_half")
def nki_metric_inv_half(J: torch.Tensor) -> torch.Tensor:
    """Cholesky inverse factor X = L^-T of an SPD metric J = L L^T.

    X X^T = J^-1, so `A @ X` is the density-fitting metric contraction
    (`B = (ia|Q) J^-1/2` in DF-MP2). On the native path with J on the
    `neuron` device and naux <= `_METRIC_HOST_MAX_NAUX`, the factor is
    computed on the host in float64 and uploaded once (one download of J,
    one upload of X); otherwise `torch.linalg.cholesky` + `nki_trsm`.
    The result has J's dtype and device.
    """
    if not (J.is_floating_point() or J.is_complex()):
        # The host route would compute in float64 and truncate the factor back
        # to an integer dtype (#86); the torch route raises. Raise on every route.
        raise NotImplementedError(
            f"metric_inv_half: expected a floating point or complex tensor; got {J.dtype}"
        )
    if _metric_solve_route(J) == "host":
        _fp32_note("host")
        X = _host_inv_chol_factor(J)
        return X.to(dtype=J.dtype).to(J.device)
    return _device_inv_chol_factor(J)


def _round_up(n: int, multiple: int) -> int:
    return ((n + multiple - 1) // multiple) * multiple


def _to_xla(*tensors):
    """Move tensors to the XLA device for NKI kernel dispatch."""
    import torch_xla.core.xla_model as xm

    device = xm.xla_device()
    orig = tensors[0].device
    return [t.to(device) for t in tensors], orig


# ── Device dispatch path: native TorchNeuron vs XLA ──────────────────────────
#
# Two Neuron PyTorch lineages coexist:
#   native  torch-neuronx 2.14+ (TorchNeuron, Trn2/Trn3): Trainium is a
#           PyTorch `neuron` device; kernels are custom ops registered via
#           `torch_neuronx.nki_op` (see `_native.py`).
#   xla     torch-neuronx 2.9 lineage (PyTorch/XLA; Trn1 and Inf2 stay
#           here): kernels dispatch on the torch_xla device via `_to_xla()`.
# Anything else is "cpu": no device path, so a kernel launch outside the
# simulator raises (from `_to_xla`) exactly as it did before the native
# path existed, and the public wrappers fall back to torch as before.
# Detection runs on the first launch, not at import, and the native probe
# never imports torch_xla.

_NEURON_DEVICE = "neuron"
_dispatch_path: str | None = None
_native_ops: dict | None = None
_xla_deprecation_warned: bool = False

_XLA_DEPRECATION_MESSAGE = (
    "the PyTorch/XLA path is deprecated on Trn2/Trn3; use TorchNeuron (native). "
    "Trn1/Inf2 remain supported in maintenance mode."
)


def _native_available() -> bool:
    try:
        import torch_neuronx
    except Exception:
        return False
    # The XLA-lineage torch_neuronx has no `nki_op`.
    if not hasattr(torch_neuronx, "nki_op"):
        return False
    try:
        torch.device(_NEURON_DEVICE)  # torch_neuronx renames PrivateUse1 to "neuron"
        return torch_neuronx.device_count() > 0
    except Exception:
        return False


def _detect_dispatch_path() -> str:
    # TRNSCI_NKI_DISPATCH=auto|native|xla is shared by every trnsci library, so
    # one variable pins the whole suite on hosts that have both lineages.
    forced = os.environ.get("TRNSCI_NKI_DISPATCH", "auto").strip().lower()
    if forced == "native":
        if not _native_available():
            raise RuntimeError(
                "TRNSCI_NKI_DISPATCH=native, but no TorchNeuron backend with a "
                "'neuron' device is available"
            )
        return "native"
    if forced == "xla":
        if importlib.util.find_spec("torch_xla") is None:
            raise RuntimeError("TRNSCI_NKI_DISPATCH=xla, but torch_xla is not installed")
        return "xla"
    if forced != "auto":
        raise ValueError(f"TRNSCI_NKI_DISPATCH must be auto, native, or xla; got {forced!r}")
    if _native_available():
        return "native"
    if importlib.util.find_spec("torch_xla") is not None:
        return "xla"
    return "cpu"


def _maybe_warn_xla_deprecated() -> None:
    """Dormant XLA deprecation hook (trnsci/trnsci#35).

    Off by default; the suite turns it on (TRNSCI_XLA_DEPRECATION=1) when
    TorchNeuron reaches GA. Emits a single DeprecationWarning per process.
    """
    global _xla_deprecation_warned
    if _xla_deprecation_warned:
        return
    if os.environ.get("TRNSCI_XLA_DEPRECATION", "").strip().lower() not in ("1", "true", "yes"):
        return
    _xla_deprecation_warned = True
    warnings.warn(_XLA_DEPRECATION_MESSAGE, DeprecationWarning, stacklevel=3)


def _get_dispatch_path() -> str:
    """Return "native", "xla", or "cpu" (cached after the first call)."""
    global _dispatch_path
    if _dispatch_path is None:
        _dispatch_path = _detect_dispatch_path()
        if _dispatch_path == "xla":
            _maybe_warn_xla_deprecated()
    return _dispatch_path


def _get_native_ops() -> dict:
    """Import `_native` (registering the trnblas:: custom ops) on first use."""
    global _native_ops
    if _native_ops is None:
        from . import _native

        _native_ops = _native.OPS
    return _native_ops


def _to_device(*tensors):
    """Move tensors to the kernel device for the selected dispatch path.

    Returns ``(device_tensors, orig_device)``. Native: ``device="neuron"``.
    XLA (and "cpu", which then raises as before): ``_to_xla``, unchanged.
    """
    if _get_dispatch_path() == "native":
        orig = tensors[0].device
        return [t.to(_NEURON_DEVICE) for t in tensors], orig
    return _to_xla(*tensors)


# ── Host-link downloads (#61) ────────────────────────────────────────────────
#
# Copying device -> host into fresh host memory is bound by first-touch page
# faults, not by the link. Measured on trn2 (SDK 2.33, one logical core,
# 2 host threads), one copy down:
#
#   destination                                     64 MB   256 MB    1 GB
#   `.cpu()` / `.to("cpu")` / `torch.empty` + copy_   3.8     3.9      4.1 GB/s
#   `torch.empty` + `zero_()` (prefault) + copy_      3.6     3.8      4.0
#   fresh mmap with MADV_HUGEPAGE + copy_             7.6     8.0      8.0
#   reused host buffer, copy_                        12.9    13.8     14.2
#   fresh `torch.empty(pin_memory=True)` + copy_     12.8    13.9     14.2
#
# `pin_memory=True` goes through the accelerator's caching host allocator.
# Each call still gets a fresh tensor, and a block is recycled only after the
# tensor that owned it has been freed, so results never alias. The memory
# comes back already faulted in. Uploads from pageable memory already run at
# the link rate (13.5-13.8 GB/s), so uploads are unchanged.
#
# Costs: blocks are rounded up to a power of two, and freed blocks stay cached
# until `torch.accelerator.empty_host_cache()`. TRNBLAS_PINNED_OUTPUT=0 turns
# this off (plain `.to(device)`). Results under `_PINNED_OUTPUT_MIN_BYTES`
# always take `.to(device)`. The XLA path and the simulator are unchanged.
_PINNED_OUTPUT_MIN_BYTES = 1 << 20


def _pinned_output_enabled() -> bool:
    value = os.environ.get("TRNBLAS_PINNED_OUTPUT", "1").strip().lower()
    return value not in ("0", "false", "no", "off")


def _use_host_cache(device, nbytes: int) -> bool:
    """True when a CPU result of `nbytes` should come from the caching host
    allocator: native path, CPU destination, large enough, not disabled."""
    return (
        torch.device(device).type == "cpu"
        and nbytes >= _PINNED_OUTPUT_MIN_BYTES
        and _pinned_output_enabled()
        and not _use_simulator()
        and _get_dispatch_path() == "native"
    )


def _host_empty(shape, dtype: torch.dtype, device) -> torch.Tensor:
    """`torch.empty(shape, dtype=dtype, device=device)`; a large CPU tensor on the
    native path comes from the caching host allocator (fresh, already faulted in)."""
    shape = tuple(shape)
    nbytes = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
    if _use_host_cache(device, nbytes):
        # Without an accelerator to pin for (a CPU-only or a CUDA torch build
        # on a host with no GPU, e.g. Linux CI) pinning raises; fall back to
        # pageable memory, as `multicore._stage_to_host` does.
        try:
            return torch.empty(shape, dtype=dtype, pin_memory=True)
        except RuntimeError:
            pass
    return torch.empty(shape, dtype=dtype, device=device)


def _host_empty_like(t: torch.Tensor) -> torch.Tensor:
    """Contiguous `_host_empty` with `t`'s shape, dtype and device."""
    return _host_empty(t.shape, t.dtype, t.device)


def _to_host(t: torch.Tensor, device) -> torch.Tensor:
    """`t.to(device)`. A large device -> CPU copy lands in a fresh tensor from
    the caching host allocator, about 3.5x faster than `.to("cpu")` (#61)."""
    if t.device.type == "cpu" or not _use_host_cache(device, t.numel() * t.element_size()):
        return t.to(device)
    return _host_empty(t.shape, t.dtype, device).copy_(t)


# ── Eager call handles (native path) ─────────────────────────────────────────
#
# A `trnblas::` custom-op call costs ~0.10 ms of host time before the kernel
# is queued; an aten op costs ~0.02 ms (trn2, SDK 2.33, trivial copy kernel).
# Most of the gap is per-call work that never changes for a given kernel:
#   - nki's `Kernel.__call__` rebuilds the torch handle on every call
#     (`nki.framework.kernel.wrap_nki_to_torch_hop`: `inspect.signature`, a
#     fresh `TorchNativeKernel` hashed into the registry, LNC resolution):
#     ~0.06 ms;
#   - the `torch.library` custom-op layer (autograd and dispatcher hops, the
#     int64-policy wrapper): ~0.01-0.02 ms.
# So eager calls on plain neuron tensors build a handle once per kernel with
# the public `torch_neuronx.wrap_nki` and call it directly (~0.02 ms). It is
# the same kind of `NKIHOPCaller` that `Kernel.__call__` builds, for the same
# registered kernel, but gridless, so NKI resolves the LNC grid itself
# (checked on trn2: 2 programs per launch at LNC=2, 1 at LNC=1).
# Under torch.compile, for tensor subclasses (fake / functional), tensors that
# require grad, and int64 inputs (the custom op applies the TorchNeuron int64
# policy), the custom op is used as before.
# `TRNBLAS_NKI_EAGER_HANDLE=0` turns the fast path off.

_EAGER_HANDLE_ENABLED: bool = os.environ.get(
    "TRNBLAS_NKI_EAGER_HANDLE", "1"
).strip().lower() not in ("0", "false", "no", "off")
# id(kernel) -> (kernel, handle); holding the kernel keeps its id unique.
_eager_handles: dict[int, tuple[Any, Any]] = {}
_wrap_nki: Any = None  # torch_neuronx.wrap_nki, resolved on first use; False if absent


def _eager_handle(kernel):
    """Torch call handle for `kernel`, built once; None if unavailable."""
    entry = _eager_handles.get(id(kernel))
    if entry is not None:
        return entry[1]
    global _wrap_nki
    if _wrap_nki is None:
        try:
            import torch_neuronx

            _wrap_nki = getattr(torch_neuronx, "wrap_nki", False)
        except ImportError:
            _wrap_nki = False
    if _wrap_nki is False or not hasattr(kernel, "func"):
        return None  # no torch_neuronx.wrap_nki, or not an @nki.jit kernel
    handle = _wrap_nki(kernel)
    _eager_handles[id(kernel)] = (kernel, handle)
    return handle


def _eager_call_ok(tensors) -> bool:
    """True when calling the cached handle is equivalent to the custom op."""
    if not _EAGER_HANDLE_ENABLED or torch.compiler.is_compiling():
        return False
    for t in tensors:
        if (
            type(t) is not torch.Tensor
            or t.device.type != _NEURON_DEVICE
            or t.requires_grad
            or t.dtype == torch.int64
        ):
            return False
    return True


def _call_kernel(kernel, op_name: str, *device_tensors: torch.Tensor) -> torch.Tensor:
    """Run one kernel on tensors already on the kernel device (see `_to_device`).

    `op_name` is the `trnblas::<op_name>` custom op used on the native path;
    the XLA path calls `kernel` directly on torch_xla tensors. Operand dtypes
    are checked against `_KERNEL_DTYPES[op_name]` first (TypeError). Eager
    native calls on plain neuron tensors skip the custom-op layer through a
    cached handle (see above).
    """
    _check_kernel_operands(op_name, *device_tensors)
    if _get_dispatch_path() == "native":
        if _eager_call_ok(device_tensors):
            # under this kernel's allocator (#148); the custom op applies it too
            out = allocator.launch(kernel, _eager_launch, *device_tensors)
            if out is not _NO_HANDLE:
                return out
        return _get_native_ops()[op_name](*device_tensors)
    return kernel(*device_tensors)


_NO_HANDLE = object()


def _eager_launch(kernel, *device_tensors: torch.Tensor):
    """`kernel` on its cached eager handle, or `_NO_HANDLE` without one."""
    handle = _eager_handle(kernel)
    return _NO_HANDLE if handle is None else handle(*device_tensors)


def _launch(kernel, op_name: str, *tensors: torch.Tensor) -> torch.Tensor:
    """Run one kernel launch on the Neuron device and return the result on
    the device of the first input. Every host wrapper goes through here (or
    through `_to_device` + `_call_kernel` when operands stay resident across
    several launches)."""
    _check_kernel_operands(op_name, *tensors)
    xs, orig = _to_device(*tensors)
    return _to_host(_call_kernel(kernel, op_name, *xs), orig)


def _device_synchronize() -> None:
    """Wait for queued native kernels (for timing). No-op on the XLA path,
    whose sweep timing is unchanged."""
    if _get_dispatch_path() != "native":
        return
    import torch_neuronx

    sync = getattr(torch_neuronx, "synchronize", None)
    if sync is None:
        sync = torch_neuronx.neuron.synchronize
    sync()


def _gemm_op_name(tile_m: int, tile_k: int, tile_n: int) -> str:
    """Native custom-op name for a GEMM tile-config kernel."""
    return f"gemm_{tile_m}_{tile_k}_{tile_n}"


def _batched_pair_chunk_threshold() -> int:
    """est_iters above which batched-pair takes the chunked kernel (path-aware).

    XLA keeps 4096. Native uses 3072: full-batch is 2-11x faster warm, but
    above that its first-call compile was 43-178 s on trn2 (see the table at
    `_BATCHED_PAIR_CHUNK_THRESHOLD`).
    """
    env = os.environ.get("TRNBLAS_BATCHED_PAIR_CHUNK_THRESHOLD", "").strip()
    if env:
        return int(env)
    if not _use_simulator() and _get_dispatch_path() == "native":
        return _BATCHED_PAIR_CHUNK_THRESHOLD_NATIVE
    return _BATCHED_PAIR_CHUNK_THRESHOLD


def _get_gemm_kernel(tile_m: int, tile_k: int, tile_n: int):
    """Return the @nki.jit kernel for the given tile config.

    NKI's AST-based compiler resolves names from source rather than following
    Python closure chains, so tile constants must be literal integers baked
    into each kernel's function body at definition time.  All six candidates
    are defined as module-level @nki.jit functions in the ``if HAS_NKI:``
    block below and registered in ``_gemm_kernel_registry`` at import time.
    """
    key = (tile_m, tile_k, tile_n)
    if key not in _gemm_kernel_registry:
        raise KeyError(
            f"No pre-compiled GEMM kernel for tile config {key}. "
            f"Valid configs: {sorted(_gemm_kernel_registry)}"
        )
    return _gemm_kernel_registry[key]


def _ceil_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def _autotune_bucket(M: int, K: int, N: int) -> tuple[int, int, int]:
    """Coarse shape bucket — same bucket for shapes within a DF-MP2 run."""
    return (_ceil_pow2(M), _ceil_pow2(K), _ceil_pow2(N))


def _load_autotune_cache() -> None:
    global _autotune_mem, _autotune_loaded
    if _autotune_loaded:
        return
    try:
        if _AUTOTUNE_CACHE_FILE.exists():
            raw = json.loads(_AUTOTUNE_CACHE_FILE.read_text())
            _autotune_mem = {
                tuple(map(int, k.split(","))): tuple(v)  # type: ignore[assignment]
                for k, v in raw.items()
            }
    except Exception:
        pass
    _autotune_loaded = True


def _save_autotune_cache() -> None:
    try:
        _AUTOTUNE_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        _AUTOTUNE_CACHE_FILE.write_text(
            json.dumps({",".join(map(str, k)): list(v) for k, v in _autotune_mem.items()})
        )
    except Exception:
        pass


def _sweep_tile_configs(M_pad: int, K_pad: int, N_pad: int, a_dev, b_dev) -> tuple[int, int, int]:
    """Time each candidate tile config on hardware; return the fastest.

    ``a_dev`` / ``b_dev`` are already on the kernel device (`_to_device`).
    Skips configs that don't evenly divide the padded shape. Falls back to
    the default if every candidate errors or gets filtered out. On the native
    path each timing is fenced with a device synchronize (eager launches are
    asynchronous); the XLA path times exactly as before.
    """
    import time

    best: tuple[int, int, int] = (_TILE_M, _TILE_K, _TILE_N)
    best_t = float("inf")
    for tm, tk, tn in _TILE_CANDIDATES:
        if M_pad % tm or K_pad % tk or N_pad % tn:
            continue
        k = _get_gemm_kernel(tm, tk, tn)
        op_name = _gemm_op_name(tm, tk, tn)
        try:
            _call_kernel(k, op_name, a_dev, b_dev)  # warm-up (compile + first run)
            _device_synchronize()
            t0 = time.perf_counter()
            for _ in range(3):
                _call_kernel(k, op_name, a_dev, b_dev)
            _device_synchronize()
            t = (time.perf_counter() - t0) / 3
            if t < best_t:
                best, best_t = (tm, tk, tn), t
        except Exception:
            continue
    return best


def _sweep_on_default_pad(
    M: int, K: int, N: int, A: torch.Tensor, B: torch.Tensor
) -> tuple[int, int, int]:
    """Pad with default tile sizes to produce aligned sweep inputs, then sweep."""
    A_p, B_p, _ = _pad_gemm_operands(A, B, _TILE_M, _TILE_K, _TILE_N)
    (a, b), _ = _to_device(A_p, B_p)
    return _sweep_tile_configs(A_p.shape[0], A_p.shape[1], B_p.shape[1], a, b)


def _gemm_padded_shape(
    M: int, K: int, N: int, tile_m: int, tile_k: int, tile_n: int
) -> tuple[int, int, int]:
    """Padded (M, K, N) the GEMM kernels accept for a given tile config.

    The kernels loop ``M // tile_m``, ``K // tile_k`` and ``N // TILE_N`` with
    no remainder handling, so M and K must be exact tile multiples. Along N the
    kernel clamps ``TILE_N = N`` when ``N <= tile_n`` (single N-tile), so N is
    left alone in that case and rounded up to ``tile_n`` otherwise.
    """
    M_pad = _round_up(M, tile_m)
    K_pad = _round_up(K, tile_k)
    N_pad = N if tile_n >= N else _round_up(N, tile_n)
    return M_pad, K_pad, N_pad


def _pad_gemm_operands(
    A: torch.Tensor, B: torch.Tensor, tile_m: int, tile_k: int, tile_n: int
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Zero-pad A:(M, K) and B:(K, N) to the kernel's tile multiples (#50).

    Zero padding along K is exact (padded terms contribute 0 to every dot
    product); padded M rows / N columns only produce output that the caller
    slices off. When the shape is already aligned no padded copy is made:
    the operands are returned as-is (``.contiguous()`` is a no-op for
    contiguous inputs; transposed views get one dense copy, which the kernel
    needs anyway).
    """
    M, K = A.shape
    K2, N = B.shape
    if K != K2:
        raise ValueError(
            f"GEMM inner dimensions differ: A is {tuple(A.shape)}, B is {tuple(B.shape)}"
        )
    M_pad, K_pad, N_pad = _gemm_padded_shape(M, K, N, tile_m, tile_k, tile_n)
    if (M_pad, K_pad, N_pad) == (M, K, N):
        return A.contiguous(), B.contiguous(), False
    A_p = torch.zeros(M_pad, K_pad, dtype=A.dtype, device=A.device)
    A_p[:M, :K] = A
    B_p = torch.zeros(K_pad, N_pad, dtype=B.dtype, device=B.device)
    B_p[:K, :N] = B
    return A_p, B_p, True


def _run_padded_gemm(
    A: torch.Tensor,
    B: torch.Tensor,
    kernel_fn,
    tile_m: int = _TILE_M,
    tile_k: int = _TILE_K,
    tile_n: int = _TILE_N,
) -> torch.Tensor:
    """Pad A/B to tile multiples, run ``kernel_fn(A_feed, B_feed)``, slice to (M, N).

    ``kernel_fn`` takes the padded torch operands and returns a torch tensor of
    shape (M_pad, N_pad). Keeping the device hop (XLA / simulator) inside
    ``kernel_fn`` lets CPU tests drive this wrapper with a stand-in kernel.
    """
    M = A.shape[0]
    N = B.shape[1]
    A_feed, B_feed, needs_pad = _pad_gemm_operands(A, B, tile_m, tile_k, tile_n)
    result = kernel_fn(A_feed, B_feed)
    return result[:M, :N] if needs_pad else result


def _ragged_dim_plan(D: int, tile: int) -> tuple[int, int, int]:
    """Edge-tile plan for one GEMM dimension, mirroring `_gemm_kernel_ragged`.

    Returns ``(T, n_full, rem)``: tile size ``T = min(tile, D)``, the number of
    full tiles ``n_full = D // T`` (always >= 1), and the remainder tile size
    ``rem = D - n_full * T`` (0 when aligned). The remainder tile starts at
    ``n_full * T``. Every index in ``[0, D)`` is covered exactly once.
    """
    if D < 1:
        raise ValueError(f"GEMM dimension must be >= 1, got {D}")
    T = tile if tile < D else D
    n_full = D // T
    return T, n_full, D - n_full * T


def _ragged_tiles(D: int, tile: int) -> list[tuple[int, int]]:
    """(offset, size) list of the tiles `_gemm_kernel_ragged` visits along D."""
    T, n_full, rem = _ragged_dim_plan(D, tile)
    tiles = [(i * T, T) for i in range(n_full)]
    if rem > 0:
        tiles.append((n_full * T, rem))
    return tiles


def _ragged_gemm_reference(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Torch emulation of `_gemm_kernel_ragged`'s tile walk (for CPU tests).

    Same loop structure and the same per-tile slices as the kernel: the
    stationary tile is A[m, k].T (partitions = k size), the moving tile is
    B[k, n] (partitions = k size, so the counts match), and partial products
    accumulate into an FP32 "PSUM" tile of shape (m size, n size).
    """
    M, K = A.shape
    _, N = B.shape
    C = torch.empty(M, N, dtype=A.dtype)
    for m_off, msz in _ragged_tiles(M, _TILE_M):
        for n_off, nsz in _ragged_tiles(N, _TILE_N):
            psum = torch.zeros(msz, nsz, dtype=torch.float64)
            for k_off, ksz in _ragged_tiles(K, _TILE_K):
                a_t = A[m_off : m_off + msz, k_off : k_off + ksz].T
                b_t = B[k_off : k_off + ksz, n_off : n_off + nsz]
                assert a_t.shape[0] == b_t.shape[0] == ksz <= _TILE_K
                assert msz <= _TILE_M and nsz <= _TILE_N
                psum += a_t.T.double() @ b_t.double()
            C[m_off : m_off + msz, n_off : n_off + nsz] = psum.to(A.dtype)
    return C


def _nki_gemm_impl(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """NKI GEMM implementation with tile-shape autotuner (#26).

    With autotune enabled: sweeps tile candidates once per shape bucket and caches the
    winner to disk (``/var/tmp/trnblas-autotune/cache.json`` by default).
    Subsequent calls for the same bucket hit the in-process dict and then the
    NEFF cache — no re-sweep.

    The sweep is opt-in (``TRNBLAS_AUTOTUNE=1`` / ``set_autotune(True)``) since
    #50; by default and in simulator mode the (128, 128, 512) heuristic is used.
    With the default tiles, unaligned shapes run ``_gemm_kernel_ragged`` (edge
    tiles in-kernel, no torch pad). Otherwise operands are padded *after* tile
    selection so alignment matches the chosen tile sizes.

    Set ``TRNBLAS_REQUIRE_NKI=1`` to re-raise kernel errors instead of falling
    back to ``torch.matmul``.
    """
    if not HAS_NKI:
        raise RuntimeError("NKI not available")
    if _neuron_mm_unsafe(A, B):
        # #112: the kernel's B-tile DMAs step by one B row, like aten's, and a
        # kernel over 8M-column blocks would compile one huge NEFF per shape.
        # The blocked aten product (validated on Trn2) instead.
        return _neuron_matmul(A, B)
    M, K = A.shape
    _, N = B.shape

    # Tile selection: autotuner on hardware, defaults elsewhere.
    if _AUTOTUNE_ENABLED and not _use_simulator():
        _load_autotune_cache()
        bucket = _autotune_bucket(M, K, N)
        if bucket not in _autotune_mem:
            tile_m, tile_k, tile_n = _sweep_on_default_pad(M, K, N, A, B)
            _autotune_mem[bucket] = (tile_m, tile_k, tile_n)
            _save_autotune_cache()
        tile_m, tile_k, tile_n = _autotune_mem[bucket]
    else:
        tile_m, tile_k, tile_n = _TILE_M, _TILE_K, _TILE_N

    def _run(kernel, op_name: str, A_feed: torch.Tensor, B_feed: torch.Tensor) -> torch.Tensor:
        if _use_simulator():
            return _simulate(kernel, op_name, A_feed, B_feed, device=A.device)
        return _launch(kernel, op_name, A_feed, B_feed)

    def _launch_tiled(A_feed: torch.Tensor, B_feed: torch.Tensor) -> torch.Tensor:
        return _run(
            _get_gemm_kernel(tile_m, tile_k, tile_n),
            _gemm_op_name(tile_m, tile_k, tile_n),
            A_feed,
            B_feed,
        )

    # Ragged shapes with the default tiles: the edge tiles are handled in-kernel
    # (#50), so there is no torch pad/slice and no per-shape pad/slice graphs on
    # the device.
    aligned = _gemm_padded_shape(M, K, N, tile_m, tile_k, tile_n) == (M, K, N)
    if _RAGGED_ENABLED and not aligned and (tile_m, tile_k, tile_n) == (_TILE_M, _TILE_K, _TILE_N):
        try:
            return _run(_gemm_kernel_ragged, "gemm_ragged", A.contiguous(), B.contiguous())
        except Exception as exc:
            if _REQUIRE_NKI:
                raise
            _warn_fallback(exc, "ragged GEMM kernel failed — falling back to padded NKI GEMM")

    try:
        return _run_padded_gemm(A, B, _launch_tiled, tile_m, tile_k, tile_n)
    except Exception as exc:
        if _REQUIRE_NKI:
            raise
        _warn_fallback(exc)
        return _neuron_matmul(A, B)


def _torch_batched_pair_energy(
    B: torch.Tensor,
    eps_occ: torch.Tensor,
    eps_vir: torch.Tensor,
) -> torch.Tensor:
    """PyTorch reference for the batched pair energy kernel.

    B: (nocc, nvir, naux). Returns a 0-d scalar — total MP2 energy
    summed over all (i, j) orbital pairs.
    """
    e = torch.zeros((), dtype=B.dtype, device=B.device)
    nocc = B.shape[0]
    for i in range(nocc):
        for j in range(nocc):
            T = B[i] @ B[j].T
            denom = (
                float(eps_occ[i]) + float(eps_occ[j]) - eps_vir.unsqueeze(1) - eps_vir.unsqueeze(0)
            )
            e = e + (T * (2.0 * T - T.T) / denom).sum()
    return e


@_fp64_host_guard("nki_batched_pair_energy")
def nki_batched_pair_energy(
    B: torch.Tensor,
    eps_occ: torch.Tensor,
    eps_vir: torch.Tensor,
) -> torch.Tensor:
    """Batched DF-MP2 pair energy — O(1) dispatch for all NOCC² pairs (#43).

    Replaces the per-pair loop over `nki_fused_gemm_energy` with a single
    @nki.jit dispatch that computes all orbital-pair energies in one NEFF.
    Eliminates the ~100ms × nocc² Neuron XLA per-dispatch overhead.

    Routing between the full-batch kernel and the chunked per-i kernel is
    path-aware (`_batched_pair_chunk_threshold`): the native TorchNeuron path
    switches to the chunked kernel above est_iters 3072 (XLA: 4096), where the
    full-batch compile becomes prohibitive.

    On NKI backend: one `_batched_pair_kernel` call covering all pairs.
    On PyTorch backend (or hardware errors): falls back to the torch
    reference — equivalent result, O(nocc²) Python overhead but no
    Trainium cost.

    B: (nocc, nvir, naux) — DF-fitted B matrix for all occupied orbitals.
    eps_occ: (nocc,) — occupied orbital energies.
    eps_vir: (nvir,) — virtual orbital energies.
    Returns: 0-d scalar tensor (total MP2 pair energy, same sign convention
    as nki_fused_gemm_energy).
    """
    if not _use_nki():
        return _torch_batched_pair_energy(B, eps_occ, eps_vir)
    # Every route returns the pytorch backend's dtype (trnblas#89).
    return _as_result_dtype(
        _batched_pair_energy_routed(B, eps_occ, eps_vir), _pair_result_dtype(B, eps_vir)
    )


def _batched_pair_energy_routed(
    B: torch.Tensor, eps_occ: torch.Tensor, eps_vir: torch.Tensor
) -> torch.Tensor:
    """`nki_batched_pair_energy` under `_use_nki()`, before the result-dtype cast."""
    route = _pair_energy_route(B)  # 'aten' for amplitudes the kernels do not take
    feeds = None
    if route != "aten":
        feeds = _energy_operands("batched_pair_energy", (B,), (eps_occ, eps_vir))
        if feeds is None:  # no FP32 kernel for these dtypes: torch, as the pytorch backend
            if route == "sym":  # device-resident: the aten route
                return _torch_chunked_pair_energy(B, eps_occ, eps_vir)
            return _torch_batched_pair_energy(B, eps_occ, eps_vir)
    if route in ("sym", "aten"):
        from .multicore import pair_energy_devices, pair_energy_multicore

        devices = pair_energy_devices(B)
        if devices is not None:
            if route == "sym":  # FP32 kernel operands (float64 cast under explicit nki)
                (B_k,), (eo_k, ev_k) = feeds
                return pair_energy_multicore(B_k, eo_k, ev_k, route, devices)
            return pair_energy_multicore(B, eps_occ, eps_vir, route, devices)
    if route == "aten":
        return _torch_chunked_pair_energy(B, eps_occ, eps_vir)
    (B_k,), (eo_k, ev_k) = feeds
    if route == "sym":
        try:
            return _nki_pair_energy_sym_impl(B_k, eo_k, ev_k)
        except Exception as exc:
            if _REQUIRE_NKI:
                raise
            _warn_fallback(exc, "pair_energy_sym kernel failed — falling back to aten")
            return _torch_chunked_pair_energy(B, eps_occ, eps_vir)
    try:
        return _nki_batched_pair_energy_impl(B_k, eo_k, ev_k)
    except Exception as exc:
        if _REQUIRE_NKI:
            raise
        _warn_fallback(exc)
        return _torch_batched_pair_energy(B, eps_occ, eps_vir)


# ── Native batched-pair energy: symmetric kernel, both cores at LNC=2 (`_pair_energy_sym_kernel`) ──
#
# On device-resident inputs on the native path, `nki_batched_pair_energy` picks
# between the LNC=2 symmetric kernel and aten (chunked GEMM + torch reduction):
# the kernel launches once per occupied row, so it pays ~nocc launch floors and
# only wins once each row carries enough work. Measured on trn2 (SDK 2.33,
# fp32, device-resident, warm; aten = `_torch_chunked_pair_energy` on the
# device; row GFLOP = 2 * (nocc//2 + 1) * nvir_pad^2 * naux_pad):
#
#   nocc,nvir,naux   row GFLOP   aten        sym kernel
#   16,128,384          0.11      1.9 ms      5.5 ms
#   20,200,555          0.92      4.3 ms      7.5 ms
#   32,256,768          1.71     12.1 ms     13.8 ms
#   32,384,1024         5.13     27.3 ms     20.5 ms
#   48,384,1152         8.50     61.9 ms     39.4 ms
#   64,448,1536        26.6     207 ms      118 ms
#   96,672,2304        66.9     1.22 s      0.69 s
#
# (#55 recorded 63 s for aten at 96/672/2304. That number is not aten's
# steady state: with a few GB free on the logical core the warm chunked
# reduction takes 1.22 s, and it degrades to 35-64 s only when 10-14 GB of
# the 24 GB core are already held, as in a full 768/96/2304 DF-MP2 run. See
# trnblas#50.)
# The crossover sits between 1.7 and 5.1 row GFLOP; `_PAIR_SYM_MIN_ROW_FLOP`
# takes 3e9. TRNBLAS_PAIR_ENERGY overrides: auto | sym | aten | legacy (the
# full-batch / chunked kernels).
_PAIR_ENERGY_CHOICES = ("auto", "sym", "aten", "legacy")
_PAIR_SYM_MIN_ROW_FLOP = 3.0e9
# SBUF bytes per partition the kernel keeps live: B[i].T and B[j].T
# (NK * NVIR each) plus the T strip block (NA * NVIR), all fp32. Conservative:
# SBUF is 192 KiB per partition on Trn1 and 224 KiB on Trn2 (about 207 KiB of
# it allocatable by NKI); leave room for the compiler's temporaries.
_PAIR_SYM_SBUF_BUDGET = 144 * 1024


def _pair_sym_dims(nocc: int, nvir: int, naux: int) -> dict:
    """Padded sizes, j-window length and per-d weights for `_pair_energy_sym_kernel`.

    Row i takes j = i + d (mod nocc) for d = 0..nocc//2, so every unordered
    pair {i, j} is visited by exactly one (i, d) — twice for d = nocc/2 when
    nocc is even. e_ij = e_ji, so off-diagonal d get weight 2 except that
    doubled d, which gets 1. The window is padded to an even length (one j
    per LNC=2 program) with weight-0 entries.
    """
    nvir_pad = _round_up(nvir, 128)
    naux_pad = _round_up(naux, 128)
    half = nocc // 2
    nd = half + 1
    nd_pad = nd + (nd % 2)
    weights = [2.0] * nd_pad
    weights[0] = 1.0
    if half > 0 and nocc % 2 == 0:
        weights[half] = 1.0
    for d in range(nd, nd_pad):
        weights[d] = 0.0
    na, nk = nvir_pad // 128, naux_pad // 128
    sbuf_bytes = 4 * nvir_pad * (2 * nk + na)
    return dict(
        nvir_pad=nvir_pad,
        naux_pad=naux_pad,
        nd_pad=nd_pad,
        weights=weights,
        sbuf_bytes=sbuf_bytes,
        row_flop=2.0 * nd * nvir_pad * nvir_pad * naux_pad,
    )


def _pair_energy_route(B: torch.Tensor) -> str:
    """'sym', 'aten' or 'legacy' for `nki_batched_pair_energy` on these inputs."""
    choice = os.environ.get("TRNBLAS_PAIR_ENERGY", "auto").strip().lower()
    if choice not in _PAIR_ENERGY_CHOICES:
        raise ValueError(
            f"TRNBLAS_PAIR_ENERGY must be one of {_PAIR_ENERGY_CHOICES}; got {choice!r}"
        )
    if _use_simulator() or not _on_neuron_device(B) or _get_dispatch_path() != "native":
        return "legacy"
    if choice in ("sym", "auto") and B.dtype not in _ENERGY_DATA_DTYPES:
        # The sym kernel is FP32: float64 / integer / complex B runs as aten
        # (torch on the device), at full precision. Float64 under explicit
        # `nki` takes the usual choice; the sym kernel then gets float32.
        _no_kernel_for_dtype(
            "batched_pair_energy", B, takes="float32 amplitudes (bfloat16/float16 upcast)"
        )
        if not _nki_casts_fp64(B):
            return "aten"
    if choice != "auto":
        return choice
    dims = _pair_sym_dims(*B.shape)
    if dims["sbuf_bytes"] > _PAIR_SYM_SBUF_BUDGET:
        return "aten"
    return "sym" if dims["row_flop"] >= _PAIR_SYM_MIN_ROW_FLOP else "aten"


def _torch_chunked_pair_energy(
    B: torch.Tensor,
    eps_occ: torch.Tensor,
    eps_vir: torch.Tensor,
    mem_budget_bytes: int = 1_500_000_000,
) -> torch.Tensor:
    """MP2 energy as chunked GEMM + torch reduction (the aten path).

    T_chunk = B[i_chunk] @ B_flat.T, then sum T * (2T - T^T) / denom, with the
    i chunk sized so one T_chunk stays under `mem_budget_bytes`.
    """
    nocc, nvir, naux = B.shape
    i_block = max(1, min(nocc, int(mem_budget_bytes // (4 * nvir * nocc * nvir))))
    B_flat = B.reshape(nocc * nvir, naux)
    eps_o_pair = eps_occ.view(nocc, 1, 1, 1) + eps_occ.view(1, nocc, 1, 1)
    eps_v_pair = eps_vir.view(1, 1, nvir, 1) + eps_vir.view(1, 1, 1, nvir)
    e = torch.zeros((), dtype=B.dtype, device=B.device)
    for i0 in range(0, nocc, i_block):
        i1 = min(i0 + i_block, nocc)
        T = (B_flat[i0 * nvir : i1 * nvir] @ B_flat.T).reshape(i1 - i0, nvir, nocc, nvir)
        T = T.permute(0, 2, 1, 3)
        e = e + (T * (2.0 * T - T.transpose(-2, -1)) / (eps_o_pair[i0:i1] - eps_v_pair)).sum()
    return e


def _pair_sym_feeds(B: torch.Tensor, eps_occ: torch.Tensor, eps_vir: torch.Tensor, dims: dict):
    """Device operands for `_pair_energy_sym_kernel`: B[j].T stacked twice (so each
    row's j window is a contiguous slice), the matching eps window row, and the
    padded eps_vir column/row."""
    nocc, nvir, naux = B.shape
    nv, na = dims["nvir_pad"], dims["naux_pad"]
    if (nv, na) != (nvir, naux):
        Bp = torch.zeros(nocc, nv, na, dtype=B.dtype, device=B.device)
        Bp[:, :nvir, :naux] = B
    else:
        Bp = B
    Bt = Bp.permute(0, 2, 1).contiguous()  # (nocc, naux_pad, nvir_pad)
    Bx = torch.cat([Bt, Bt], dim=0)
    eo = eps_occ.reshape(1, nocc).to(B.dtype)
    ex = torch.cat([eo, eo], dim=1)
    ev = torch.zeros(nv, dtype=B.dtype, device=B.device)
    ev[:nvir] = eps_vir
    return Bt, Bx, eo, ex, ev.reshape(nv, 1).contiguous(), ev.reshape(1, nv).contiguous()


def _pair_sym_reference(B: torch.Tensor, eps_occ: torch.Tensor, eps_vir: torch.Tensor):
    """Torch emulation of the sym kernel's (i, d) walk and weights (for CPU tests)."""
    nocc = B.shape[0]
    dims = _pair_sym_dims(*B.shape)
    Bt, Bx, eo, ex, evc, evr = _pair_sym_feeds(B, eps_occ, eps_vir, dims)
    nd_pad = dims["nd_pad"]
    w = torch.tensor(dims["weights"], dtype=torch.float64)
    total = torch.zeros((), dtype=torch.float64)
    for i in range(nocc):
        for d in range(nd_pad):
            bi, bj = Bt[i].double(), Bx[i + d].double()
            T = bi.T @ bj
            denom = float(eo[0, i]) + float(ex[0, i + d]) - evc.double() - evr.double()
            total = total + w[d] * (T * (2.0 * T - T.T) / denom).sum()
    return total


def _nki_pair_energy_sym_impl(
    B: torch.Tensor, eps_occ: torch.Tensor, eps_vir: torch.Tensor
) -> torch.Tensor:
    if not HAS_NKI:
        raise RuntimeError("NKI not available")
    nocc = B.shape[0]
    dims = _pair_sym_dims(*B.shape)
    if dims["sbuf_bytes"] > _PAIR_SYM_SBUF_BUDGET:
        raise ValueError(
            f"pair_energy_sym needs {dims['sbuf_bytes']} SBUF bytes per partition "
            f"(budget {_PAIR_SYM_SBUF_BUDGET}) for B of shape {tuple(B.shape)}"
        )
    Bt, Bx, eo, ex, evc, evr = _pair_sym_feeds(B, eps_occ, eps_vir, dims)
    nd_pad = dims["nd_pad"]
    op = _get_native_ops()["pair_energy_sym"]
    acc = None
    for i in range(nocc):
        p = op(
            Bt[i],
            Bx[i : i + nd_pad],
            eo[:, i : i + 1],
            ex[:, i : i + nd_pad].contiguous(),
            evc,
            evr,
        )
        acc = p if acc is None else acc + p
    w = torch.tensor(dims["weights"], dtype=acc.dtype).to(acc.device)
    return (acc.sum(0) * w).sum()


def _nki_batched_pair_energy_impl(
    B: torch.Tensor,
    eps_occ: torch.Tensor,
    eps_vir: torch.Tensor,
) -> torch.Tensor:
    if not HAS_NKI:
        raise RuntimeError("NKI not available")

    nocc, nvir, naux = B.shape

    # Route to chunked dispatch when the full-batch XLA graph would exceed disk.
    # est_iters mirrors the nl.affine_range trace depth for _batched_pair_kernel.
    _N_A = _round_up(nvir, 128) // 128
    _N_K = _round_up(naux, 128) // 128
    est_iters = (nocc * nocc) * _N_A * _N_A * _N_K
    if est_iters > _batched_pair_chunk_threshold():
        return _nki_batched_pair_energy_chunked_impl(B, eps_occ, eps_vir)

    TILE = 128
    TILE_K = 128

    nvir_pad = _round_up(nvir, TILE)
    naux_pad = _round_up(naux, TILE_K)
    needs_pad = (nvir_pad != nvir) or (naux_pad != naux)

    eps_occ_row = eps_occ.reshape(1, nocc).contiguous()
    ev_col = eps_vir.reshape(-1, 1).contiguous()
    ev_row = eps_vir.reshape(1, -1).contiguous()

    if needs_pad:
        B_feed = torch.zeros(nocc, nvir_pad, naux_pad, dtype=B.dtype, device=B.device)
        B_feed[:, :nvir, :naux] = B
        if nvir_pad != nvir:
            ev_col_feed = torch.zeros(nvir_pad, 1, dtype=eps_vir.dtype, device=eps_vir.device)
            ev_col_feed[:nvir] = ev_col
            ev_row_feed = torch.zeros(1, nvir_pad, dtype=eps_vir.dtype, device=eps_vir.device)
            ev_row_feed[0, :nvir] = ev_row
        else:
            ev_col_feed, ev_row_feed = ev_col, ev_row
    else:
        B_feed = B.contiguous()
        ev_col_feed, ev_row_feed = ev_col, ev_row

    if _use_simulator():
        partial = _simulate(
            _batched_pair_kernel,
            "batched_pair",
            B_feed,
            eps_occ_row,
            ev_col_feed,
            ev_row_feed,
            device=B.device,
        )
    else:
        partial = _launch(
            _batched_pair_kernel,
            "batched_pair",
            B_feed,
            eps_occ_row,
            ev_col_feed.to(B.device),
            ev_row_feed.to(B.device),
        )

    return partial.sum()


def _nki_batched_pair_energy_chunked_impl(
    B: torch.Tensor,
    eps_occ: torch.Tensor,
    eps_vir: torch.Tensor,
) -> torch.Tensor:
    """Chunked batched-pair dispatch: Python i-loop over _j_batched_kernel (#46).

    Used when est_iters > _BATCHED_PAIR_CHUNK_THRESHOLD — i.e. the full-batch
    XLA graph would be too large to compile.

    NRT fallback: if N_A × N_B × N_K > _NRT_INNER_OP_LIMIT, the compiled NEFF
    cannot be loaded by the NeuronCore NRT on trn1 regardless of j_chunk size.
    Falls back to `_torch_batched_pair_energy` immediately (skips ~30 min of
    wasted compilation).  Large shape (inner_ops=648) hits this path; medium
    (inner_ops=192) does not.

    J-sub-chunking: if B:(nocc × nvir_pad × naux_pad) exceeds _J_CHUNK_MAX_B_BYTES,
    the j-loop is split so each call gets B:(j_chunk × nvir_pad × naux_pad) ≤ 256 MB.
    Medium (B ≈ 201 MB): j_chunk_size = nocc, original call signature preserved.
    """
    nocc, nvir, naux = B.shape
    TILE = 128
    TILE_K = 128
    nvir_pad = _round_up(nvir, TILE)
    naux_pad = _round_up(naux, TILE_K)
    needs_pad = (nvir_pad != nvir) or (naux_pad != naux)

    # ---- NRT hardware inner-complexity check ----------------------------------
    # _j_batched_kernel is rejected by the NeuronCore NRT when the inner loop
    # tile count N_A × N_B × N_K exceeds the hardware limit (~192 on trn1).
    # Proactively fall back to avoid ~30 min of wasted NEFF compilation followed
    # by guaranteed NRT_RESOURCE.  j_chunk=1,16,32 all confirmed failing for
    # large shape (inner_ops=648); the limit is on inner_ops, not j_chunk×inner_ops.
    _n_a = nvir_pad // TILE
    _n_k = naux_pad // TILE_K
    _inner_ops = _n_a * _n_a * _n_k  # N_A × N_B × N_K
    if _inner_ops > _NRT_INNER_OP_LIMIT:
        _warn_fallback(
            RuntimeError(
                f"_j_batched_kernel inner tile count {_inner_ops} "
                f"(N_A×N_B×N_K = {_n_a}×{_n_a}×{_n_k}) "
                f"exceeds trn1 NRT hardware limit (~{_NRT_INNER_OP_LIMIT}). "
                f"j_chunk=1,16,32 all confirmed NRT_RESOURCE. Falling back to torch."
            )
        )
        return _torch_batched_pair_energy(B, eps_occ, eps_vir)

    eps_occ_row = eps_occ.reshape(1, nocc).contiguous()
    ev_col = eps_vir.reshape(-1, 1).contiguous()
    ev_row = eps_vir.reshape(1, -1).contiguous()

    if needs_pad:
        B_feed = torch.zeros(nocc, nvir_pad, naux_pad, dtype=B.dtype, device=B.device)
        B_feed[:, :nvir, :naux] = B
        if nvir_pad != nvir:
            ev_col_feed = torch.zeros(nvir_pad, 1, dtype=eps_vir.dtype, device=eps_vir.device)
            ev_col_feed[:nvir] = ev_col
            ev_row_feed = torch.zeros(1, nvir_pad, dtype=eps_vir.dtype, device=eps_vir.device)
            ev_row_feed[0, :nvir] = ev_row
        else:
            ev_col_feed, ev_row_feed = ev_col, ev_row
    else:
        B_feed = B.contiguous()
        ev_col_feed, ev_row_feed = ev_col, ev_row

    # ---- j-sub-chunking ---------------------------------------------------
    # When B:(nocc × nvir_pad × naux_pad) > 256 MB, neuronx-cc OOMs during
    # NEFF compilation.  Split the j-loop so each call gets ≤ 256 MB.
    # Medium (B ≈ 201 MB < 256 MB): j_chunk_size = nocc, no sub-chunking.
    # Large shapes with inner_ops > _NRT_INNER_OP_LIMIT are caught above and
    # returned to torch before reaching this code.
    bytes_per_j = nvir_pad * naux_pad * 4  # float32
    if bytes_per_j * nocc > _J_CHUNK_MAX_B_BYTES:
        _raw = max(1, _J_CHUNK_MAX_B_BYTES // bytes_per_j)
        j_chunk_size = 1 << (_raw.bit_length() - 1)  # floor to power-of-2
    else:
        j_chunk_size = nocc  # no sub-chunking
    nocc_padded = ((nocc + j_chunk_size - 1) // j_chunk_size) * j_chunk_size
    if nocc_padded > nocc:
        _jpad = nocc_padded - nocc
        # Zero B rows → T = B_i @ 0.T = 0 → energy contribution = 0 (safe).
        B_feed = torch.cat(
            [B_feed, torch.zeros(_jpad, nvir_pad, naux_pad, dtype=B.dtype, device=B_feed.device)],
            dim=0,
        )
        eps_occ_row = torch.cat(
            [eps_occ_row, torch.zeros(1, _jpad, dtype=eps_occ.dtype, device=eps_occ_row.device)],
            dim=1,
        )

    if _use_simulator():
        e_total = torch.zeros((), dtype=B.dtype, device=B.device)
        for i in range(nocc):
            b_i_feed = B_feed[i].contiguous()
            eo_i = eps_occ[i : i + 1].reshape(1, 1).contiguous()
            if j_chunk_size == nocc:
                partial = _simulate(
                    _j_batched_kernel,
                    "j_batched",
                    b_i_feed,
                    B_feed,
                    eo_i,
                    eps_occ_row,
                    ev_col_feed,
                    ev_row_feed,
                )
                e_total = e_total + float(partial.sum())
            else:
                for j_start in range(0, nocc_padded, j_chunk_size):
                    B_j = B_feed[j_start : j_start + j_chunk_size].contiguous()
                    eo_j = eps_occ_row[0:1, j_start : j_start + j_chunk_size]
                    partial = _simulate(
                        _j_batched_kernel,
                        "j_batched",
                        b_i_feed,
                        B_j,
                        eo_i,
                        eo_j,
                        ev_col_feed,
                        ev_row_feed,
                    )
                    e_total = e_total + float(partial.sum())
        return e_total

    # Hardware: move fixed tensors to the device once; slice b_i, eo_i, and
    # j-chunks per i on the device (native or XLA, via `_to_device`).
    # When j_chunk_size == nocc: original single-call path (preserves NEFF cache).
    # When j_chunk_size < nocc: j-sub-chunked path; all j-chunks share the same
    # B_j shape → ONE NEFF compile, nocc × (nocc_padded/j_chunk_size) warm dispatches.
    (B_xla, eo_row_xla, evc_xla, evr_xla), orig = _to_device(
        B_feed,
        eps_occ_row,
        ev_col_feed.to(B.device),
        ev_row_feed.to(B.device),
    )
    e_total = torch.zeros((), dtype=B.dtype, device=B.device)
    for i in range(nocc):
        b_i_xla = B_xla[i]  # (nvir_pad, naux_pad)
        eo_i_xla = eo_row_xla[0:1, i : i + 1]  # (1, 1)
        if j_chunk_size == nocc:
            # Original call signature — no slice, preserves existing NEFF cache.
            partial = _call_kernel(
                _j_batched_kernel,
                "j_batched",
                b_i_xla,
                B_xla,
                eo_i_xla,
                eo_row_xla,
                evc_xla,
                evr_xla,
            ).to(orig)
            e_total = e_total + partial.sum()
        else:
            for j_start in range(0, nocc_padded, j_chunk_size):
                B_j = B_xla[j_start : j_start + j_chunk_size]
                eo_j = eo_row_xla[0:1, j_start : j_start + j_chunk_size]
                partial = _call_kernel(
                    _j_batched_kernel, "j_batched", b_i_xla, B_j, eo_i_xla, eo_j, evc_xla, evr_xla
                ).to(orig)
                e_total = e_total + partial.sum()
    return e_total


def _torch_fused_pair_energy(
    b_i: torch.Tensor,
    b_j: torch.Tensor,
    eps_occ_i: float,
    eps_occ_j: float,
    eps_vir: torch.Tensor,
) -> torch.Tensor:
    """PyTorch reference for the fused GEMM+energy kernel.

    b_i, b_j: (nvir, naux). Returns a 0-d scalar tensor — the MP2
    pair energy contribution for orbital pair (i, j).
    """
    T = b_i @ b_j.T  # (nvir, nvir)
    denom = (
        eps_occ_i
        + eps_occ_j
        - eps_vir.unsqueeze(1)  # (nvir, 1)
        - eps_vir.unsqueeze(0)  # (1, nvir)
    )
    return (T * (2.0 * T - T.T) / denom).sum()


@_fp64_host_guard("nki_fused_gemm_energy")
def nki_fused_gemm_energy(
    b_i: torch.Tensor,
    b_j: torch.Tensor,
    eps_occ_i: float,
    eps_occ_j: float,
    eps_vir: torch.Tensor,
) -> torch.Tensor:
    """Fused GEMM+energy kernel for one DF-MP2 orbital pair (#38, v0.5.1).

    On NKI backend: one NEFF per pair — the two GEMMs (T and T_T) and
    the VE energy expression all run inside a single @nki.jit, with T
    and T_T produced into PSUM then tensor_copy'd to SBUF.  The 6.58 GB
    T_flat HBM round-trip present in the two-kernel path is eliminated.

    The T_T = B_j @ B_i.T second GEMM avoids nl.load_transpose2d from
    HBM (which would defeat the HBM-elimination goal) by computing T_T
    as a fresh GEMM in the same kernel body.

    On PyTorch backend (or hardware errors): falls back to the torch
    reference — T materialised in HBM then element-wise ops.

    b_i, b_j: (nvir, naux).  eps_occ_i, eps_occ_j: scalar floats.
    eps_vir: (nvir,).  Returns a 0-d scalar tensor.
    """
    if not _use_nki():
        return _torch_fused_pair_energy(b_i, b_j, eps_occ_i, eps_occ_j, eps_vir)
    feeds = _energy_operands("fused_gemm_energy", (b_i, b_j), (eps_vir,))
    if feeds is None:  # no FP32 kernel for these dtypes: the pytorch backend
        return _torch_fused_pair_energy(b_i, b_j, eps_occ_i, eps_occ_j, eps_vir)
    (bi_k, bj_k), (ev_k,) = feeds
    dt = torch.promote_types(_pair_result_dtype(b_i, eps_vir), b_j.dtype)
    try:
        out = _nki_fused_gemm_energy_impl(bi_k, bj_k, eps_occ_i, eps_occ_j, ev_k)
        return _as_result_dtype(out, dt)
    except Exception as exc:
        if _REQUIRE_NKI:
            raise
        _warn_fallback(exc)
        return _torch_fused_pair_energy(b_i, b_j, eps_occ_i, eps_occ_j, eps_vir)


def _nki_fused_gemm_energy_impl(
    b_i: torch.Tensor,
    b_j: torch.Tensor,
    eps_occ_i: float,
    eps_occ_j: float,
    eps_vir: torch.Tensor,
) -> torch.Tensor:
    if not HAS_NKI:
        raise RuntimeError("NKI not available")

    nvir, naux = b_i.shape
    # load_transpose2d constrains both partition and free dims to ≤ 128.
    TILE = 128
    TILE_K = 128

    nvir_pad = _round_up(nvir, TILE)
    naux_pad = _round_up(naux, TILE_K)
    needs_pad = (nvir_pad != nvir) or (naux_pad != naux)

    # eps_occ_sum: (1, 1) — the scalar sum passed as a 2D tile so NKI
    # can load it cleanly as partition=1, free=1.
    eo_sum = torch.tensor([[eps_occ_i + eps_occ_j]], dtype=torch.float32)

    # eps_vir in column orientation (NVIR, 1) for a-strip loads and
    # row orientation (1, NVIR) for b-strip loads.
    ev_col = eps_vir.reshape(-1, 1).contiguous()
    ev_row = eps_vir.reshape(1, -1).contiguous()

    if needs_pad:
        bi_feed = torch.zeros(nvir_pad, naux_pad, dtype=b_i.dtype, device=b_i.device)
        bi_feed[:nvir, :naux] = b_i
        bj_feed = torch.zeros(nvir_pad, naux_pad, dtype=b_j.dtype, device=b_j.device)
        bj_feed[:nvir, :naux] = b_j
        if nvir_pad != nvir:
            ev_col_feed = torch.zeros(nvir_pad, 1, dtype=eps_vir.dtype, device=eps_vir.device)
            ev_col_feed[:nvir] = ev_col
            ev_row_feed = torch.zeros(1, nvir_pad, dtype=eps_vir.dtype, device=eps_vir.device)
            ev_row_feed[0, :nvir] = ev_row
        else:
            ev_col_feed = ev_col
            ev_row_feed = ev_row
    else:
        bi_feed = b_i.contiguous()
        bj_feed = b_j.contiguous()
        ev_col_feed = ev_col
        ev_row_feed = ev_row

    if _use_simulator():
        partial = _simulate(
            _fused_gemm_energy_kernel,
            "fused_gemm_energy",
            bi_feed,
            bj_feed,
            eo_sum,
            ev_col_feed,
            ev_row_feed,
            device=b_i.device,
        )
    else:
        partial = _launch(
            _fused_gemm_energy_kernel,
            "fused_gemm_energy",
            bi_feed,
            bj_feed,
            eo_sum,
            ev_col_feed.to(b_i.device),
            ev_row_feed.to(b_i.device),
        )

    # Slice unpadded rows (zero-pad rows contribute zero energy, but
    # slice keeps the caller's sum from touching padding artefacts).
    if nvir_pad != nvir:
        partial = partial[:nvir, :]
    return partial.sum()


# Host-side 0.5 * (C + C.T) reads C transposed, which is cache-hostile. For
# 8192^2 fp32 on 2 threads (trn2 host) it takes 726 ms out of place, 596 ms
# into cached memory and 224 ms blocked in place; at 1024^2 it takes 5.0 /
# 1.6 ms. On the device it takes 2.9 ms at 8192^2 and 0.4 ms at 1024^2, plus
# a one-off compile of up to ~2.5 s per shape, cached on disk afterwards.
# Results with n >= this go through the device; smaller ones use the blocked
# host version. Both give bitwise the same values as `0.5 * (C + C.T)`.
_SYRK_DEVICE_SYM_MIN_N = 1024
_SYM_BLOCK = 512


def _symmetrize(r: torch.Tensor) -> torch.Tensor:
    """`0.5 * (r + r.T)`. A fresh, owned, dense CPU `r` is updated in place, in
    blocks (no fresh host memory, cache-friendly transposes)."""
    if not (
        r.device.type == "cpu"
        and r.dim() == 2
        and r.is_contiguous()
        and r.is_floating_point()
        and not (torch.is_grad_enabled() and r.requires_grad)
    ):
        return 0.5 * (r + r.T)
    n, bs = r.shape[0], _SYM_BLOCK
    for i in range(0, n, bs):
        ie = min(i + bs, n)
        d = r[i:ie, i:ie]
        d.copy_(0.5 * (d + d.T))
        for j in range(ie, n, bs):
            je = min(j + bs, n)
            up, lo = r[i:ie, j:je], r[j:je, i:ie]
            up.add_(lo.T).mul_(0.5)
            lo.copy_(up.T)
    return r


def _nki_syrk_impl(A: torch.Tensor, symmetrize: bool = False) -> torch.Tensor:
    """NKI SYRK implementation. Returns A @ A.T for A of shape (M, K).

    Pads M to TILE_M and K to TILE_K multiples. For M > TILE_N, pads to
    a multiple of TILE_N in the N (= M) direction so the kernel can tile
    output cleanly. Falls back to torch.matmul on kernel errors unless
    TRNBLAS_REQUIRE_NKI=1.
    """
    if not HAS_NKI:
        raise RuntimeError("NKI not available")
    M, K = A.shape
    M_pad = _round_up(M, _TILE_M)
    K_pad = _round_up(K, _TILE_K)
    # Output is (M_pad, M_pad); same TILE_N logic as GEMM applies.
    N_pad = M_pad if M_pad <= _TILE_N else _round_up(M_pad, _TILE_N)
    # M_pad must also equal N_pad (output is square); enforce.
    M_pad = max(M_pad, N_pad)
    needs_pad = (M_pad != M) or (K_pad != K)

    try:
        if needs_pad:
            A_p = torch.zeros(M_pad, K_pad, dtype=A.dtype, device=A.device)
            A_p[:M, :K] = A
            A_feed = A_p.contiguous()
        else:
            A_feed = A.contiguous()

        if _use_simulator():
            result = _simulate(_syrk_kernel, "syrk", A_feed, device=A.device)
        else:
            (a,), orig = _to_device(A_feed)
            result = _call_kernel(_syrk_kernel, "syrk", a)
            if symmetrize and M >= _SYRK_DEVICE_SYM_MIN_N:
                # Symmetrise on the device, before the result comes down.
                r = result[:M, :M] if needs_pad else result
                return _to_host(0.5 * (r + r.T), orig)
            result = _to_host(result, orig)
        if needs_pad:
            result = result[:M, :M]
        if not symmetrize:
            return result
        if not result.is_contiguous():
            result = _host_empty_like(result).copy_(result)
        return _symmetrize(result)
    except Exception as exc:
        if _REQUIRE_NKI:
            raise
        _warn_fallback(exc)
        r = _neuron_matmul(A, A.T)
        return _symmetrize(r) if symmetrize else r


# ── LNC-split GEMM (#79): static tiling helpers ──────────────────────────────
# Plain Python on static sizes, called while the kernels trace; defined outside
# the `HAS_NKI` block so CPU tests can check the tiling covers C exactly.


def _lnc_sizes(D, T):
    """Static tile sizes covering D: full T tiles, then the remainder."""
    out = [T] * (D // T)
    if D % T:
        out.append(D % T)
    return out


# Slice loads of the Ozaki kernel (#182). On Trn2 (#173, window 11) the
# 0.19 kernel loaded a_t and b_t once per (slice pair, K tile): 72 DMAs
# per K tile for the 36 pairs of k = 8, each a software-DGE descriptor
# build on GpSimd (~775 ns), which bound the long-K calls (GpSimd 99 %
# busy, TensorE 16-68 %). The loads now come in chunks of several K
# tiles, one DMA per (pair, operand, chunk), with hardware DGE (`mode`
# "hwdge": a's on the Sync queue, b's on the Scalar queue), and when one
# tile's slices fit in SBUF they are loaded once and kept for all pairs
# (a's for every N tile of its M block). Only where the operands come
# from changes: every nc_matmul has the same operands, `accumulate` flag
# and order as before, so the PSUM groups, their evictions and the bits
# are those of 0.19.1. Modes: "hwdge" (default), "auto" (the same loads,
# the compiler picks the descriptor generation), "tile" (0.19.1's loads).
_OZ_CHUNK_BYTES = 24 * 1024  # per partition: a streamed chunk of a and b
_OZ_KEEP_BYTES = 96 * 1024  # per partition: slices kept for a whole tile

# Diagonal passes (#192, `ozaki.pass_schedule`, the default schedule): at
# KT >= 32 the kernel streams K once per pass of two diagonals (d, d - 1), in
# chunks of A_0..A_d and B_0..B_d that feed both diagonals' pairs: 40 slice
# reads per output tile at k = 8, against 72 with one stream per pair.
# - SBUF. A pass chunk takes _OZ_PASS_BYTES = _OZ_CHUNK_BYTES (24 KiB per
#   partition), the same budget as a per-pair chunk: (d + 1) (256 TM + 2 W)
#   bytes per K tile, so 2 / 2 / 4 / 8 K tiles at d = 7 / 5 / 3 / 1 for the
#   DF-SCF K call (TM 2, W 490: 23.3 KiB at d = 7). The device decided this
#   (trnblas#193, Trn2 window 13): chunks that took the unused keep budget too
#   (120 KiB, 8 K tiles and 93.3 KiB at d = 7) were not double-buffered, so
#   each chunk's loads waited for the previous chunk's matmuls; the K call
#   read 44 % fewer slice bytes and was not faster than 0.20.0 (alkane20 7.26
#   against 7.24 ms, alkane40 13.64 against 12.64). At 24 KiB the loads run
#   under the matmuls again (Tensor busy 98 % of the span at alkane20):
#   5.05 and 10.79 ms, -30 % and -15 %. 48 and 12 KiB were slower than 24.
#   The pass's second diagonal folds into a (hi2, lo2) of its own
#   (`ozaki.fold_passes`), 8 TM W bytes beside the tile's (hi, lo): 7.7 KiB
#   at TM 2, W 490, 16 KiB at most (TM 2, W 1024).
# - PSUM. The shared walk keeps one open group per diagonal, 2 TM NS banks
#   of the _OZ_PSUM_BANKS: 4 at TM 2 with one sub-tile (the other 4 hold each
#   diagonal's next group while the last one is evicted), all 8 at TM 2 with
#   two. A tile that cannot hold the two open groups (and the "tile" loads)
#   computes the same groups in the same order one at a time, each pair
#   streamed on its own. Loads never change the bits: every group sum is an
#   exact integer, and each diagonal's groups fold in K order into its own
#   (hi, lo) of the pass (`ozaki.fold_passes`), whatever the interleaving.
_OZ_PASS_BYTES = _OZ_CHUNK_BYTES  # 24 KiB: double-buffered on device (see above)
_OZ_PSUM_BANKS = 8  # 2 KiB per partition each: one (128, <= 512) fp32 tile


def _oz_chunk(per, budget=_OZ_CHUNK_BYTES):
    """K tiles per streamed chunk: the largest power of two up to the
    32-tile PSUM group whose `per` bytes per K tile fit `budget`."""
    c = 32
    while c > 1 and c * per > budget:
        c //= 2
    return c


def _oz_keep(k, KT, TM, W):
    """(keep a, keep b): slice tiles held in SBUF for the whole tile."""
    a, b = k * KT * 256 * TM, k * KT * 2 * W
    if a + b <= _OZ_KEEP_BYTES:
        return True, True
    return 2 * a <= _OZ_KEEP_BYTES, False


def _oz_pass_chunk(D, TM, W, keep_a, keep_b):
    """K tiles per chunk of a pass whose larger diagonal is D: A_0..A_D
    (unless a's slices are kept) and B_0..B_D (unless b's are kept)."""
    per = (D + 1) * ((0 if keep_a else 256 * TM) + (0 if keep_b else 2 * W))
    return _oz_chunk(per, _OZ_PASS_BYTES)


def _oz_pass_shared(TM, NS, mode):
    """Whether a pass shares its loads across both diagonals: chunked loads
    and one open PSUM group per diagonal (2 TM NS banks) within PSUM."""
    return mode != "tile" and 2 * TM * NS <= _OZ_PSUM_BANKS


def _lnc_tm(K, itemsize):
    """128-row M tiles per block: up to 4, with the block's A^T at most
    64 KiB per partition (a staged block and the next one's rows can be
    live at once). B is re-read once per block, so a bigger block saves
    HBM traffic; 4 tiles x one 2 KiB PSUM bank leaves half of PSUM free
    for the next N tile."""
    tm = 4
    while tm > 1 and K * tm * itemsize > 64 * 1024:
        tm -= 1
    return tm


def _lnc_nplan(NP, TM):
    """N tiling of an NP-column range for an M block of TM tiles:
    (W, NF, full, tail). NF super-tiles of W columns start at multiples of W,
    each split into the 512-wide (or narrower, when NP < 512) PSUM sub-tiles
    `full`; the remaining NP - NF * W columns are the sub-tiles `tail`. A
    super-tile has 4 // TM sub-tiles, so a block holds at most 4 PSUM banks
    and the next one can start while it drains, and every B load is
    4 // TM sub-tiles wide."""
    tns = 512 if NP > 512 else NP
    nsub = max(1, 4 // TM)
    W = tns * nsub if tns * nsub <= NP else tns
    NF = NP // W
    return W, NF, [tns] * (W // tns), _lnc_sizes(NP - NF * W, tns)


def _lnc_blocks_of(MP, TM):
    """Static (row offset, M tile sizes) of the M blocks of an MP-row range."""
    sizes = _lnc_sizes(MP, 128)
    return [(i * 128, sizes[i : i + TM]) for i in range(0, len(sizes), TM)]


def _lnc_split(M, N, n_prog):
    """(split, rows per program, cols per program): split 'm' (rows), 'n'
    (columns) or '' (one program does everything). For an odd split the
    two programs' ranges overlap by one row/column, which both compute and
    store with identical values."""
    if n_prog > 1 and M >= 256:
        return "m", (M + n_prog - 1) // n_prog, N
    if n_prog > 1 and N >= 2:
        return "n", M, (N + n_prog - 1) // n_prog
    return "", M, N


if HAS_NKI:
    # ---------------------------------------------------------------------------
    # GEMM tile-config kernels — one @nki.jit per candidate in _TILE_CANDIDATES.
    #
    # NKI's AST-based compiler reads source from the on-disk file and resolves
    # names from the local namespace only; closure variables from an enclosing
    # factory function are treated as "unbound" and cause a compile error.
    # The fix is to define each variant as a module-level function with literal
    # integer constants (no closures), and register all six in
    # _gemm_kernel_registry at import time.
    # ---------------------------------------------------------------------------

    @nki.jit
    def _gemm_kernel_64_128_128(a, b):
        M, K = a.shape
        _, N = b.shape
        TILE_M = 64
        TILE_K = 128
        TILE_N = 128 if N > 128 else N
        c = nl.ndarray((M, N), dtype=a.dtype, buffer=nl.shared_hbm)
        for m in nl.affine_range(M // TILE_M):
            for n in nl.affine_range(N // TILE_N):
                m_off = m * TILE_M
                n_off = n * TILE_N
                psum = nl.ndarray((TILE_M, TILE_N), dtype=nl.float32, buffer=nl.psum)
                # The first K step opens the accumulation group (trnsci#185).
                a_0 = nl.load_transpose2d(a[m_off : m_off + TILE_M, 0:TILE_K])
                b_0 = nl.load(b[0:TILE_K, n_off : n_off + TILE_N])
                nisa.nc_matmul(dst=psum, stationary=a_0, moving=b_0, accumulate=False)
                for k in nl.affine_range(K // TILE_K - 1):
                    k_off = (k + 1) * TILE_K
                    a_t = nl.load_transpose2d(a[m_off : m_off + TILE_M, k_off : k_off + TILE_K])
                    b_tile = nl.load(b[k_off : k_off + TILE_K, n_off : n_off + TILE_N])
                    nisa.nc_matmul(dst=psum, stationary=a_t, moving=b_tile, accumulate=True)
                c_sbuf = nl.ndarray((TILE_M, TILE_N), dtype=a.dtype, buffer=nl.sbuf)
                nisa.tensor_copy(src=psum, dst=c_sbuf)
                nl.store(c[m_off : m_off + TILE_M, n_off : n_off + TILE_N], value=c_sbuf)
        return c

    @nki.jit
    def _gemm_kernel_64_128_256(a, b):
        M, K = a.shape
        _, N = b.shape
        TILE_M = 64
        TILE_K = 128
        TILE_N = 256 if N > 256 else N
        c = nl.ndarray((M, N), dtype=a.dtype, buffer=nl.shared_hbm)
        for m in nl.affine_range(M // TILE_M):
            for n in nl.affine_range(N // TILE_N):
                m_off = m * TILE_M
                n_off = n * TILE_N
                psum = nl.ndarray((TILE_M, TILE_N), dtype=nl.float32, buffer=nl.psum)
                # The first K step opens the accumulation group (trnsci#185).
                a_0 = nl.load_transpose2d(a[m_off : m_off + TILE_M, 0:TILE_K])
                b_0 = nl.load(b[0:TILE_K, n_off : n_off + TILE_N])
                nisa.nc_matmul(dst=psum, stationary=a_0, moving=b_0, accumulate=False)
                for k in nl.affine_range(K // TILE_K - 1):
                    k_off = (k + 1) * TILE_K
                    a_t = nl.load_transpose2d(a[m_off : m_off + TILE_M, k_off : k_off + TILE_K])
                    b_tile = nl.load(b[k_off : k_off + TILE_K, n_off : n_off + TILE_N])
                    nisa.nc_matmul(dst=psum, stationary=a_t, moving=b_tile, accumulate=True)
                c_sbuf = nl.ndarray((TILE_M, TILE_N), dtype=a.dtype, buffer=nl.sbuf)
                nisa.tensor_copy(src=psum, dst=c_sbuf)
                nl.store(c[m_off : m_off + TILE_M, n_off : n_off + TILE_N], value=c_sbuf)
        return c

    @nki.jit
    def _gemm_kernel_64_128_512(a, b):
        M, K = a.shape
        _, N = b.shape
        TILE_M = 64
        TILE_K = 128
        TILE_N = 512 if N > 512 else N
        c = nl.ndarray((M, N), dtype=a.dtype, buffer=nl.shared_hbm)
        for m in nl.affine_range(M // TILE_M):
            for n in nl.affine_range(N // TILE_N):
                m_off = m * TILE_M
                n_off = n * TILE_N
                psum = nl.ndarray((TILE_M, TILE_N), dtype=nl.float32, buffer=nl.psum)
                # The first K step opens the accumulation group (trnsci#185).
                a_0 = nl.load_transpose2d(a[m_off : m_off + TILE_M, 0:TILE_K])
                b_0 = nl.load(b[0:TILE_K, n_off : n_off + TILE_N])
                nisa.nc_matmul(dst=psum, stationary=a_0, moving=b_0, accumulate=False)
                for k in nl.affine_range(K // TILE_K - 1):
                    k_off = (k + 1) * TILE_K
                    a_t = nl.load_transpose2d(a[m_off : m_off + TILE_M, k_off : k_off + TILE_K])
                    b_tile = nl.load(b[k_off : k_off + TILE_K, n_off : n_off + TILE_N])
                    nisa.nc_matmul(dst=psum, stationary=a_t, moving=b_tile, accumulate=True)
                c_sbuf = nl.ndarray((TILE_M, TILE_N), dtype=a.dtype, buffer=nl.sbuf)
                nisa.tensor_copy(src=psum, dst=c_sbuf)
                nl.store(c[m_off : m_off + TILE_M, n_off : n_off + TILE_N], value=c_sbuf)
        return c

    @nki.jit
    def _gemm_kernel_128_128_128(a, b):
        M, K = a.shape
        _, N = b.shape
        TILE_M = 128
        TILE_K = 128
        TILE_N = 128 if N > 128 else N
        c = nl.ndarray((M, N), dtype=a.dtype, buffer=nl.shared_hbm)
        for m in nl.affine_range(M // TILE_M):
            for n in nl.affine_range(N // TILE_N):
                m_off = m * TILE_M
                n_off = n * TILE_N
                psum = nl.ndarray((TILE_M, TILE_N), dtype=nl.float32, buffer=nl.psum)
                # The first K step opens the accumulation group (trnsci#185).
                a_0 = nl.load_transpose2d(a[m_off : m_off + TILE_M, 0:TILE_K])
                b_0 = nl.load(b[0:TILE_K, n_off : n_off + TILE_N])
                nisa.nc_matmul(dst=psum, stationary=a_0, moving=b_0, accumulate=False)
                for k in nl.affine_range(K // TILE_K - 1):
                    k_off = (k + 1) * TILE_K
                    a_t = nl.load_transpose2d(a[m_off : m_off + TILE_M, k_off : k_off + TILE_K])
                    b_tile = nl.load(b[k_off : k_off + TILE_K, n_off : n_off + TILE_N])
                    nisa.nc_matmul(dst=psum, stationary=a_t, moving=b_tile, accumulate=True)
                c_sbuf = nl.ndarray((TILE_M, TILE_N), dtype=a.dtype, buffer=nl.sbuf)
                nisa.tensor_copy(src=psum, dst=c_sbuf)
                nl.store(c[m_off : m_off + TILE_M, n_off : n_off + TILE_N], value=c_sbuf)
        return c

    @nki.jit
    def _gemm_kernel_128_128_256(a, b):
        M, K = a.shape
        _, N = b.shape
        TILE_M = 128
        TILE_K = 128
        TILE_N = 256 if N > 256 else N
        c = nl.ndarray((M, N), dtype=a.dtype, buffer=nl.shared_hbm)
        for m in nl.affine_range(M // TILE_M):
            for n in nl.affine_range(N // TILE_N):
                m_off = m * TILE_M
                n_off = n * TILE_N
                psum = nl.ndarray((TILE_M, TILE_N), dtype=nl.float32, buffer=nl.psum)
                # The first K step opens the accumulation group (trnsci#185).
                a_0 = nl.load_transpose2d(a[m_off : m_off + TILE_M, 0:TILE_K])
                b_0 = nl.load(b[0:TILE_K, n_off : n_off + TILE_N])
                nisa.nc_matmul(dst=psum, stationary=a_0, moving=b_0, accumulate=False)
                for k in nl.affine_range(K // TILE_K - 1):
                    k_off = (k + 1) * TILE_K
                    a_t = nl.load_transpose2d(a[m_off : m_off + TILE_M, k_off : k_off + TILE_K])
                    b_tile = nl.load(b[k_off : k_off + TILE_K, n_off : n_off + TILE_N])
                    nisa.nc_matmul(dst=psum, stationary=a_t, moving=b_tile, accumulate=True)
                c_sbuf = nl.ndarray((TILE_M, TILE_N), dtype=a.dtype, buffer=nl.sbuf)
                nisa.tensor_copy(src=psum, dst=c_sbuf)
                nl.store(c[m_off : m_off + TILE_M, n_off : n_off + TILE_N], value=c_sbuf)
        return c

    @nki.jit
    def _gemm_kernel_128_128_512(a, b):
        M, K = a.shape
        _, N = b.shape
        TILE_M = 128
        TILE_K = 128
        TILE_N = 512 if N > 512 else N
        c = nl.ndarray((M, N), dtype=a.dtype, buffer=nl.shared_hbm)
        for m in nl.affine_range(M // TILE_M):
            for n in nl.affine_range(N // TILE_N):
                m_off = m * TILE_M
                n_off = n * TILE_N
                psum = nl.ndarray((TILE_M, TILE_N), dtype=nl.float32, buffer=nl.psum)
                # The first K step opens the accumulation group (trnsci#185).
                a_0 = nl.load_transpose2d(a[m_off : m_off + TILE_M, 0:TILE_K])
                b_0 = nl.load(b[0:TILE_K, n_off : n_off + TILE_N])
                nisa.nc_matmul(dst=psum, stationary=a_0, moving=b_0, accumulate=False)
                for k in nl.affine_range(K // TILE_K - 1):
                    k_off = (k + 1) * TILE_K
                    a_t = nl.load_transpose2d(a[m_off : m_off + TILE_M, k_off : k_off + TILE_K])
                    b_tile = nl.load(b[k_off : k_off + TILE_K, n_off : n_off + TILE_N])
                    nisa.nc_matmul(dst=psum, stationary=a_t, moving=b_tile, accumulate=True)
                c_sbuf = nl.ndarray((TILE_M, TILE_N), dtype=a.dtype, buffer=nl.sbuf)
                nisa.tensor_copy(src=psum, dst=c_sbuf)
                nl.store(c[m_off : m_off + TILE_M, n_off : n_off + TILE_N], value=c_sbuf)
        return c

    @nki.jit
    def _gemm_kernel_ragged(a, b):
        """GEMM with in-kernel edge tiles for unaligned M/K/N (#50).

        Tile sizes are the default (128, 128, 512), clamped to the dimension
        when it is smaller. All shapes are static per compile: each dimension
        splits into ``D // T`` full tiles plus one remainder tile of
        ``D - (D // T) * T`` (see ``_ragged_dim_plan``). The K remainder is
        accumulated into the same PSUM tile as a shorter matmul whose
        stationary and moving operands both have ``KR`` partitions, starting
        at partition 0. M/N remainder tiles are narrower PSUM/SBUF tiles.
        The first full K tile opens each PSUM tile with ``accumulate=False``
        (trnsci#185); ``KF >= 1`` because ``TK <= K``.
        The body is written out once per (M-tile kind, N-tile kind) because
        the frontend resolves names from source and does not support kernel
        helper closures.
        """
        M, K = a.shape
        _, N = b.shape
        TM = 128 if M > 128 else M
        TK = 128 if K > 128 else K
        TN = 512 if N > 512 else N
        MF = M // TM
        KF = K // TK
        NF = N // TN
        MR = M - MF * TM
        KR = K - KF * TK
        NR = N - NF * TN
        M0 = MF * TM
        K0 = KF * TK
        N0 = NF * TN
        c = nl.ndarray((M, N), dtype=a.dtype, buffer=nl.shared_hbm)

        # Full M tiles.
        for m in nl.affine_range(MF):
            m_off = m * TM
            # Full M x full N.
            for n in nl.affine_range(NF):
                n_off = n * TN
                psum = nl.ndarray((TM, TN), dtype=nl.float32, buffer=nl.psum)
                a_0 = nl.load_transpose2d(a[m_off : m_off + TM, 0:TK])
                b_0 = nl.load(b[0:TK, n_off : n_off + TN])
                nisa.nc_matmul(dst=psum, stationary=a_0, moving=b_0, accumulate=False)
                for k in nl.affine_range(KF - 1):
                    k_off = (k + 1) * TK
                    a_t = nl.load_transpose2d(a[m_off : m_off + TM, k_off : k_off + TK])
                    b_t = nl.load(b[k_off : k_off + TK, n_off : n_off + TN])
                    nisa.nc_matmul(dst=psum, stationary=a_t, moving=b_t, accumulate=True)
                if KR > 0:
                    a_r = nl.load_transpose2d(a[m_off : m_off + TM, K0:K])
                    b_r = nl.load(b[K0:K, n_off : n_off + TN])
                    nisa.nc_matmul(dst=psum, stationary=a_r, moving=b_r, accumulate=True)
                c_sbuf = nl.ndarray((TM, TN), dtype=a.dtype, buffer=nl.sbuf)
                nisa.tensor_copy(src=psum, dst=c_sbuf)
                nl.store(c[m_off : m_off + TM, n_off : n_off + TN], value=c_sbuf)
            # Full M x N remainder.
            if NR > 0:
                psum_n = nl.ndarray((TM, NR), dtype=nl.float32, buffer=nl.psum)
                a_0 = nl.load_transpose2d(a[m_off : m_off + TM, 0:TK])
                b_0 = nl.load(b[0:TK, N0:N])
                nisa.nc_matmul(dst=psum_n, stationary=a_0, moving=b_0, accumulate=False)
                for k in nl.affine_range(KF - 1):
                    k_off = (k + 1) * TK
                    a_t = nl.load_transpose2d(a[m_off : m_off + TM, k_off : k_off + TK])
                    b_t = nl.load(b[k_off : k_off + TK, N0:N])
                    nisa.nc_matmul(dst=psum_n, stationary=a_t, moving=b_t, accumulate=True)
                if KR > 0:
                    a_r = nl.load_transpose2d(a[m_off : m_off + TM, K0:K])
                    b_r = nl.load(b[K0:K, N0:N])
                    nisa.nc_matmul(dst=psum_n, stationary=a_r, moving=b_r, accumulate=True)
                c_n = nl.ndarray((TM, NR), dtype=a.dtype, buffer=nl.sbuf)
                nisa.tensor_copy(src=psum_n, dst=c_n)
                nl.store(c[m_off : m_off + TM, N0:N], value=c_n)

        # M remainder tile.
        if MR > 0:
            # M remainder x full N.
            for n in nl.affine_range(NF):
                n_off = n * TN
                psum_m = nl.ndarray((MR, TN), dtype=nl.float32, buffer=nl.psum)
                a_0 = nl.load_transpose2d(a[M0:M, 0:TK])
                b_0 = nl.load(b[0:TK, n_off : n_off + TN])
                nisa.nc_matmul(dst=psum_m, stationary=a_0, moving=b_0, accumulate=False)
                for k in nl.affine_range(KF - 1):
                    k_off = (k + 1) * TK
                    a_t = nl.load_transpose2d(a[M0:M, k_off : k_off + TK])
                    b_t = nl.load(b[k_off : k_off + TK, n_off : n_off + TN])
                    nisa.nc_matmul(dst=psum_m, stationary=a_t, moving=b_t, accumulate=True)
                if KR > 0:
                    a_r = nl.load_transpose2d(a[M0:M, K0:K])
                    b_r = nl.load(b[K0:K, n_off : n_off + TN])
                    nisa.nc_matmul(dst=psum_m, stationary=a_r, moving=b_r, accumulate=True)
                c_m = nl.ndarray((MR, TN), dtype=a.dtype, buffer=nl.sbuf)
                nisa.tensor_copy(src=psum_m, dst=c_m)
                nl.store(c[M0:M, n_off : n_off + TN], value=c_m)
            # M remainder x N remainder (corner).
            if NR > 0:
                psum_mn = nl.ndarray((MR, NR), dtype=nl.float32, buffer=nl.psum)
                a_0 = nl.load_transpose2d(a[M0:M, 0:TK])
                b_0 = nl.load(b[0:TK, N0:N])
                nisa.nc_matmul(dst=psum_mn, stationary=a_0, moving=b_0, accumulate=False)
                for k in nl.affine_range(KF - 1):
                    k_off = (k + 1) * TK
                    a_t = nl.load_transpose2d(a[M0:M, k_off : k_off + TK])
                    b_t = nl.load(b[k_off : k_off + TK, N0:N])
                    nisa.nc_matmul(dst=psum_mn, stationary=a_t, moving=b_t, accumulate=True)
                if KR > 0:
                    a_r = nl.load_transpose2d(a[M0:M, K0:K])
                    b_r = nl.load(b[K0:K, N0:N])
                    nisa.nc_matmul(dst=psum_mn, stationary=a_r, moving=b_r, accumulate=True)
                c_mn = nl.ndarray((MR, NR), dtype=a.dtype, buffer=nl.sbuf)
                nisa.tensor_copy(src=psum_mn, dst=c_mn)
                nl.store(c[M0:M, N0:N], value=c_mn)
        return c

    # Register all six variants.  The default (128, 128, 512) is also kept as
    # the module-level alias _gemm_kernel for backward compatibility.
    _gemm_kernel_registry.update(
        {
            (64, 128, 128): _gemm_kernel_64_128_128,
            (64, 128, 256): _gemm_kernel_64_128_256,
            (64, 128, 512): _gemm_kernel_64_128_512,
            (128, 128, 128): _gemm_kernel_128_128_128,
            (128, 128, 256): _gemm_kernel_128_128_256,
            (128, 128, 512): _gemm_kernel_128_128_512,
        }
    )
    _gemm_kernel = _gemm_kernel_registry[(_TILE_M, _TILE_K, _TILE_N)]

    # ---------------------------------------------------------------------------
    # LNC=2 GEMM (#79): `_gemm_lnc_kernel` (A row-major) and `_gemm_lnc_tn_kernel`
    # (A given as A^T). Helpers take only static Python sizes plus symbolic
    # offsets, and read no module or closure state (aws-neuron-sdk#1454).
    # ---------------------------------------------------------------------------

    def _lnc_kmm(aT, b, ps, kt, n0, msizes, nsizes, acc):
        """K tile `kt` of `_lnc_ntile`: one B load, then the matmul of every
        (M tile, N sub-tile) PSUM tile, accumulating iff `acc`."""
        TM = len(msizes)
        W = sum(nsizes)
        noff = [sum(nsizes[:j]) for j in range(len(nsizes))]
        b_t = nl.load(b[kt * 128 : (kt + 1) * 128, n0 : n0 + W])
        for mt in range(TM):
            col = (kt * TM + mt) * 128
            for j in range(len(nsizes)):
                nisa.nc_matmul(
                    dst=ps[mt][j],
                    stationary=aT[0:128, col : col + msizes[mt]],
                    moving=b_t[0:128, noff[j] : noff[j] + nsizes[j]],
                    accumulate=acc,
                )

    def _lnc_ntile(aT, aTr, b, c, m0, msizes, n0, nsizes):
        """One M block x one N super-tile (sub-tiles `nsizes`, each <= 512)
        of C, accumulated over K in PSUM. Each B load covers the whole
        super-tile (wide DMAs), and each B sub-tile is used by every M tile's
        stationary A^T. K tile 0 (the K remainder when K < 128) opens every
        PSUM tile with accumulate=False (trnsci#185)."""
        K = b.shape[0]
        NKF = K // 128
        KR = K - NKF * 128
        TM = len(msizes)
        W = sum(nsizes)
        noff = [sum(nsizes[:j]) for j in range(len(nsizes))]
        ps = [
            [nl.ndarray((ms, ns), dtype=nl.float32, buffer=nl.psum) for ns in nsizes]
            for ms in msizes
        ]
        if NKF > 0:
            _lnc_kmm(aT, b, ps, 0, n0, msizes, nsizes, False)
            for kt in nl.affine_range(NKF - 1):
                _lnc_kmm(aT, b, ps, kt + 1, n0, msizes, nsizes, True)
        if KR > 0:
            b_r = nl.load(b[K - KR : K, n0 : n0 + W])
            for mt in range(TM):
                for j in range(len(nsizes)):
                    nisa.nc_matmul(
                        dst=ps[mt][j],
                        stationary=aTr[0:KR, mt * 128 : mt * 128 + msizes[mt]],
                        moving=b_r[0:KR, noff[j] : noff[j] + nsizes[j]],
                        accumulate=NKF > 0,
                    )
        for mt in range(TM):
            c_sb = nl.ndarray((msizes[mt], W), dtype=c.dtype, buffer=nl.sbuf)
            for j in range(len(nsizes)):
                nisa.tensor_copy(
                    src=ps[mt][j], dst=c_sb[0 : msizes[mt], noff[j] : noff[j] + nsizes[j]]
                )
            r = m0 + mt * 128
            nl.store(c[r : r + msizes[mt], n0 : n0 + W], value=c_sb)

    def _lnc_load_at(at, m0, msizes):
        """SBUF A^T block for rows [m0, m0 + sum(msizes)) from `at` (K, M):
        plain DMAs with K on the partition axis. Column (kt * TM + mt) * 128
        holds M tile mt of K tile kt."""
        K = at.shape[0]
        TM = len(msizes)
        MS = sum(msizes)
        NKF = K // 128
        KR = K - NKF * 128
        aT = nl.ndarray((128, max(NKF, 1) * TM * 128), dtype=at.dtype, buffer=nl.sbuf)
        aTr = nl.ndarray((max(KR, 1), TM * 128), dtype=at.dtype, buffer=nl.sbuf)
        for kt in nl.affine_range(NKF):
            aT[0:128, kt * TM * 128 : kt * TM * 128 + MS] = nl.load(
                at[kt * 128 : (kt + 1) * 128, m0 : m0 + MS]
            )
        if KR > 0:
            aTr[0:KR, 0:MS] = nl.load(at[K - KR : K, m0 : m0 + MS])
        return aT, aTr

    def _lnc_block_n(aT, aTr, b, c, m0, msizes, n0, NP):
        """Every N super-tile of one M block (`_lnc_nplan`)."""
        W, NF, full, tail = _lnc_nplan(NP, len(msizes))
        for nt in nl.affine_range(NF):
            _lnc_ntile(aT, aTr, b, c, m0, msizes, n0 + nt * W, full)
        if tail:
            _lnc_ntile(aT, aTr, b, c, m0, msizes, n0 + NF * W, tail)

    def _lnc_region_t(at, b, c, r0, MP, c0, NP):
        """Rows [r0, r0 + MP) x columns [c0, c0 + NP) of C from A^T in HBM,
        one M block at a time. Each block's A^T gets its own SBUF buffer, so
        the next block's load overlaps this block's matmuls. (Issuing it
        explicitly before them measured 1-3% slower: it queues ahead of the
        current block's B tiles.)"""
        K = at.shape[0]
        TM = _lnc_tm(K, 4 if at.dtype == nl.float32 else 2)
        for m_off, msizes in _lnc_blocks_of(MP, TM):
            aT, aTr = _lnc_load_at(at, r0 + m_off, msizes)
            _lnc_block_n(aT, aTr, b, c, r0 + m_off, msizes, c0, NP)

    def _lnc_load_rows(a, m0, msizes):
        """Plain DMAs of A's rows for one M block: per M tile, [ms, <= KC]
        chunks along K with KC = 16 KiB per partition (a single 32 KiB row
        tile, K = 8192 fp32, ran the kernel 2.3x slower)."""
        K = a.shape[1]
        KC = 4096 if a.dtype == nl.float32 else 8192
        return [
            [
                nl.load(a[m0 + mt * 128 : m0 + mt * 128 + msizes[mt], k0 : k0 + kw])
                for k0, kw in zip(range(0, K, KC), _lnc_sizes(K, KC), strict=True)
            ]
            for mt in range(len(msizes))
        ]

    def _lnc_rows_to_at(a, rows, msizes):
        """SBUF A^T block (layout of `_lnc_load_at`) from staged rows, by
        Tensor Engine transposes, K-tile-major within each K chunk."""
        K = a.shape[1]
        KC = 4096 if a.dtype == nl.float32 else 8192
        TM = len(msizes)
        NKF = K // 128
        KR = K - NKF * 128
        aT = nl.ndarray((128, max(NKF, 1) * TM * 128), dtype=a.dtype, buffer=nl.sbuf)
        aTr = nl.ndarray((max(KR, 1), TM * 128), dtype=a.dtype, buffer=nl.sbuf)
        for ci, kw in enumerate(_lnc_sizes(K, KC)):
            kt0 = ci * (KC // 128)
            for j in nl.affine_range(kw // 128):
                for mt in range(TM):
                    ms = msizes[mt]
                    pt = nl.ndarray((128, ms), dtype=a.dtype, buffer=nl.psum)
                    nisa.nc_transpose(dst=pt, data=rows[mt][ci][0:ms, j * 128 : (j + 1) * 128])
                    col = ((kt0 + j) * TM + mt) * 128
                    nisa.tensor_copy(src=pt, dst=aT[0:128, col : col + ms])
        if KR > 0:
            last = len(rows[0]) - 1
            kw = K - last * KC
            for mt in range(TM):
                ms = msizes[mt]
                pr = nl.ndarray((KR, ms), dtype=a.dtype, buffer=nl.psum)
                nisa.nc_transpose(dst=pr, data=rows[mt][last][0:ms, kw - KR : kw])
                nisa.tensor_copy(src=pr, dst=aTr[0:KR, mt * 128 : mt * 128 + ms])
        return aT, aTr

    def _lnc_region_f(a, b, c, r0, MP, c0, NP):
        """As `_lnc_region_t` from row-major A, with no HBM scratch: block
        i+1's rows are staged by DMA while block i computes, then transposed
        on the Tensor Engine into the block's SBUF A^T."""
        K = a.shape[1]
        TM = _lnc_tm(K, 4 if a.dtype == nl.float32 else 2)
        blocks = _lnc_blocks_of(MP, TM)
        rows = _lnc_load_rows(a, r0 + blocks[0][0], blocks[0][1])
        for i in range(len(blocks)):
            aT, aTr = _lnc_rows_to_at(a, rows, blocks[i][1])
            if i + 1 < len(blocks):
                rows = _lnc_load_rows(a, r0 + blocks[i + 1][0], blocks[i + 1][1])
            _lnc_block_n(aT, aTr, b, c, r0 + blocks[i][0], blocks[i][1], c0, NP)

    @nki.jit
    def _gemm_lnc_kernel(a, b):
        """C = A @ B on the native path (Trn2), split over the logical core (#79).

        Launched gridless: at LNC=2 NKI traces it once per physical core
        (`num_programs() == 2`), at LNC=1 once. Each program takes a
        contiguous half of the rows of C (of the columns when M < 256).
        A's rows are loaded with plain `nl.load` (no DMA transposes,
        aws-neuron-sdk#1452) and transposed on the Tensor Engine into an
        SBUF-resident A^T block per M block; then the tiling is that of
        `_gemm_lnc_tn_kernel`.
        Any M, K, N >= 1; fp32/bf16/fp16 in, same dtype out, FP32 PSUM.
        """
        M, K = a.shape
        _, N = b.shape
        c = nl.ndarray((M, N), dtype=a.dtype, buffer=nl.shared_hbm)
        n_prog = nl.num_programs() if nl.program_ndim() > 0 else 1
        split, MP, NPP = _lnc_split(M, N, n_prog)
        r0 = nl.program_id(0) * (M - MP) if split == "m" else 0
        c0 = nl.program_id(0) * (N - NPP) if split == "n" else 0
        _lnc_region_f(a, b, c, r0, MP, c0, NPP)
        return c

    @nki.jit
    def _gemm_lnc_tn_kernel(at, b):
        """C = A @ B from A^T: `at` is (K, M) row-major (A is a transposed
        view). Same split and tiling as `_gemm_lnc_kernel`, with no
        transposes: each program's A^T blocks are plain DMAs with K on the
        partition axis, held in SBUF while every N tile of B streams past."""
        K, M = at.shape
        _, N = b.shape
        c = nl.ndarray((M, N), dtype=at.dtype, buffer=nl.shared_hbm)
        n_prog = nl.num_programs() if nl.program_ndim() > 0 else 1
        split, MP, NPP = _lnc_split(M, N, n_prog)
        r0 = nl.program_id(0) * (M - MP) if split == "m" else 0
        c0 = nl.program_id(0) * (N - NPP) if split == "n" else 0
        _lnc_region_t(at, b, c, r0, MP, c0, NPP)
        return c

    # ---------------------------------------------------------------------------
    # fp64-class Ozaki GEMM (#22): bf16 integer slices, exact PSUM groups,
    # VectorE TwoSum eviction. Host half and schedule: trnblas/ozaki.py.
    # Helpers take only static Python sizes plus symbolic offsets.
    # ---------------------------------------------------------------------------

    def _oz_evict(ps, hi, lo, scale, TM, nsizes):
        """Evict one PSUM group: p = group * scale (exact: an integer times a
        power of two), then (hi, lo) += p by Knuth TwoSum, in place. The op
        order is that of `ozaki._two_sum32` (the bitwise reference)."""
        for i in range(TM):
            for j in range(len(nsizes)):
                shape = (128, nsizes[j])
                p = nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=p, data=ps[i][j], op0=nl.multiply, operand0=scale)
                _oz_two_sum(hi[i][j], lo[i][j], p, shape)

    def _oz_two_sum(h, w, p, shape):
        """(h, w) += p by Knuth TwoSum, in place, in `ozaki._two_sum32`'s op
        order; all three fp32 SBUF tiles of `shape`."""
        f32 = nl.float32
        s = nl.ndarray(shape, dtype=f32, buffer=nl.sbuf)
        bb = nl.ndarray(shape, dtype=f32, buffer=nl.sbuf)
        t = nl.ndarray(shape, dtype=f32, buffer=nl.sbuf)
        e1 = nl.ndarray(shape, dtype=f32, buffer=nl.sbuf)
        e2 = nl.ndarray(shape, dtype=f32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=s, data1=h, data2=p, op=nl.add)
        nisa.tensor_tensor(dst=bb, data1=s, data2=h, op=nl.subtract)
        nisa.tensor_tensor(dst=t, data1=s, data2=bb, op=nl.subtract)
        nisa.tensor_tensor(dst=e1, data1=h, data2=t, op=nl.subtract)
        nisa.tensor_tensor(dst=e2, data1=p, data2=bb, op=nl.subtract)
        nisa.tensor_tensor(dst=t, data1=e1, data2=e2, op=nl.add)
        nisa.tensor_tensor(dst=w, data1=w, data2=t, op=nl.add)
        nisa.tensor_copy(src=s, dst=h)

    def _oz_zeros(TM, nsizes):
        """One fp32 (hi or lo) accumulator of a tile: TM x len(nsizes) SBUF
        tiles of zeros."""
        return [
            [nl.zeros((128, ns), dtype=nl.float32, buffer=nl.sbuf) for ns in nsizes]
            for _ in range(TM)
        ]

    def _oz_psum(TM, nsizes):
        """One PSUM group: TM x len(nsizes) fp32 tiles, left uninitialised.
        `_oz_run(..., first=True)` opens each with a matmul write."""
        return [
            [nl.ndarray((128, ns), dtype=nl.float32, buffer=nl.psum) for ns in nsizes]
            for _ in range(TM)
        ]

    def _oz_ld(src, s, k0, c, x0, w, keep, eng, mode):
        """K tiles k0 // 128 .. + c - 1 of slice s of `src` (k, Kp, X),
        columns x0 .. x0 + w - 1, as (tile, index of K tile k0 // 128 in it).
        The tile is SBUF (128, n, w): K row r of K tile j at partition r and
        index j. With `keep` (a dict) each slice is loaded once, all of K."""
        if keep is not None:
            if s not in keep:
                keep[s] = _oz_dma(src, s, 0, src.shape[1] // 128, x0, w, eng, mode)
            return keep[s], k0 // 128
        return _oz_dma(src, s, k0, c, x0, w, eng, mode), 0

    def _oz_dma(src, s, k0, c, x0, w, eng, mode):
        t = nl.ndarray((128, c, w), dtype=src.dtype, buffer=nl.sbuf)
        v = src[s, k0 : k0 + c * 128, x0 : x0 + w].reshape_dim(0, (c, 128)).permute((1, 0, 2))
        if mode == "hwdge":
            nisa.dma_copy(dst=t, src=v, dge_mode=nisa.dge_mode.hwdge, engine=eng)
        else:
            nisa.dma_copy(dst=t, src=v)
        return t

    def _oz_mm(at, b, ps, s, t, k0, m0, TM, n0, nsizes, acc):
        """One K tile (rows k0 .. k0 + 127) of slice pair (s, t) into PSUM,
        accumulating iff `acc`, from its own two loads (mode "tile")."""
        W = sum(nsizes)
        a_t = nl.load(at[s, k0 : k0 + 128, m0 : m0 + 128 * TM])
        b_t = nl.load(b[t, k0 : k0 + 128, n0 : n0 + W])
        off = 0
        for j in range(len(nsizes)):
            for i in range(TM):
                nisa.nc_matmul(
                    dst=ps[i][j],
                    stationary=a_t[0:128, i * 128 : (i + 1) * 128],
                    moving=b_t[0:128, off : off + nsizes[j]],
                    accumulate=acc,
                )
            off += nsizes[j]

    def _oz_mm_at(A, ia, B, ib, ps, TM, nsizes, acc):
        """`_oz_mm` on loaded tiles: K tile `ia` of A and `ib` of B."""
        off = 0
        for j in range(len(nsizes)):
            for i in range(TM):
                nisa.nc_matmul(
                    dst=ps[i][j],
                    stationary=A[0:128, ia, i * 128 : (i + 1) * 128],
                    moving=B[0:128, ib, off : off + nsizes[j]],
                    accumulate=acc,
                )
            off += nsizes[j]

    # The load plan of the 0.19.1 kernel: two loads per K tile (`_oz_mm`).
    # The Ozaki II kernels (`ozaki2_kernels`) pass it to `_oz_run` as is.
    _OZ_TILE_LOADS = {"mode": "tile"}

    def _oz_run(at, b, ps, s, t, k0, n, m0, TM, n0, nsizes, first, L):
        """n K tiles (static n >= 1) of slice pair (s, t) from row k0 into PSUM
        group `ps`, in K order. With `first` the run opens the group: its
        first K tile overwrites PSUM (accumulate=False) and the rest
        accumulate; on NeuronCore-v3 a matmul may not accumulate onto PSUM
        set by a non-matmul instruction (trnsci#185). `L` is the tile's load
        plan (`_oz_tile`): the K tiles come in chunks of L["chunk"], or from
        the kept slices L["a"] / L["b"]."""
        if L["mode"] == "tile":
            if first:
                _oz_mm(at, b, ps, s, t, k0, m0, TM, n0, nsizes, False)
                for kk in nl.affine_range(n - 1):
                    _oz_mm(at, b, ps, s, t, k0 + (kk + 1) * 128, m0, TM, n0, nsizes, True)
            else:
                for kk in nl.affine_range(n):
                    _oz_mm(at, b, ps, s, t, k0 + kk * 128, m0, TM, n0, nsizes, True)
            return
        W = sum(nsizes)
        mode = L["mode"]
        for kt in range(0, n, L["chunk"]):
            c = min(L["chunk"], n - kt)
            r = k0 + kt * 128
            A, ia = _oz_ld(at, s, r, c, m0, 128 * TM, L["a"], nisa.engine.sync, mode)
            B, ib = _oz_ld(b, t, r, c, n0, W, L["b"], nisa.engine.scalar, mode)
            for kk in range(c):
                _oz_mm_at(A, ia + kk, B, ib + kk, ps, TM, nsizes, kt + kk > 0 or not first)

    def _oz_pass(at, b, acc, m0, TM, n0, nsizes, L, diags, order):
        """One pass of `ozaki.pass_schedule` with shared loads (#192).

        K streams once, in chunks of A_0..A_D and B_0..B_D (D = diags[0],
        `_oz_pass_chunk`), and every K tile goes into the open group of each
        diagonal of the pass: per stationary column block of A_s, the pairs
        (s, d - s) of both diagonals back to back. Groups are evicted in
        `order`, each as soon as its last K tile is in, so at most one group
        per diagonal is open; diagonal diags[i] folds into acc[i], its
        (hi, lo) of the pass (`ozaki.fold_passes`). A group's first matmul
        into each of its PSUM tiles opens it (accumulate=False). Matmul order
        within a group does not matter: its sum is an exact integer."""
        KT = at.shape[1] // 128
        NS = len(nsizes)
        W = sum(nsizes)
        mode = L["mode"]
        D = diags[0]
        C = _oz_pass_chunk(D, TM, W, L["a"] is not None, L["b"] is not None)
        span = []  # K tiles [k0, k1) of each group: all its runs cover the same ones
        for _d, _scale, g in order:
            k0, n = g[0][2], g[0][3]
            assert all((r[2], r[3]) == (k0, n) for r in g), "a pass group spans one K range"
            span.append((k0, k0 + n))
        mine = {d: [q for q in range(len(order)) if order[q][0] == d] for d in diags}
        for d in diags:  # each diagonal's groups tile K, in K order
            ends = [0] + [span[q][1] for q in mine[d]]
            assert [span[q][0] for q in mine[d]] == ends[:-1] and ends[-1] == KT
        cur = {d: 0 for d in diags}
        ps: dict = {}
        opened: set = set()
        nxt = 0  # the next group of `order` to evict
        for c0 in range(0, KT, C):
            c = min(C, KT - c0)
            r = c0 * 128
            A = [
                _oz_ld(at, s, r, c, m0, 128 * TM, L["a"], nisa.engine.sync, mode)
                for s in range(D + 1)
            ]
            B = [_oz_ld(b, t, r, c, n0, W, L["b"], nisa.engine.scalar, mode) for t in range(D + 1)]
            for kk in range(c):
                j = c0 + kk
                live = []
                for d in diags:
                    while span[mine[d][cur[d]]][1] <= j:
                        cur[d] += 1
                    q = mine[d][cur[d]]
                    if q not in ps:
                        ps[q] = _oz_psum(TM, nsizes)
                    live.append((d, q))
                for i in range(TM):
                    for s in range(D + 1):
                        As, ia = A[s]
                        for d, q in live:
                            if s > d:
                                continue
                            Bt, ib = B[d - s]
                            off = 0
                            for jn in range(NS):
                                nisa.nc_matmul(
                                    dst=ps[q][i][jn],
                                    stationary=As[0:128, ia + kk, i * 128 : (i + 1) * 128],
                                    moving=Bt[0:128, ib + kk, off : off + nsizes[jn]],
                                    accumulate=(q, i, jn) in opened,
                                )
                                opened.add((q, i, jn))
                                off += nsizes[jn]
                while nxt < len(order) and span[nxt][1] <= j + 1:
                    h, w = acc[diags.index(order[nxt][0])]
                    _oz_evict(ps.pop(nxt), h, w, order[nxt][1], TM, nsizes)
                    nxt += 1
        assert nxt == len(order) and not ps

    def _oz_passes(at, b, hi, lo, m0, TM, n0, nsizes, L):
        """The pass schedule (#192, KT >= 32), pass by pass in
        `ozaki.pass_schedule` order. A pass (d, d - 1) folds d into (hi, lo)
        and d - 1 into a (hi2, lo2) of its own from zero, which then folds
        into (hi, lo), hi2 then lo2 (`ozaki.fold_passes`). With chunked
        loads and PSUM room for one open group per diagonal
        (`_oz_pass_shared`) a pass shares its loads (`_oz_pass`); otherwise
        the same groups are computed and evicted in the same order one at a
        time, each pair's run loaded on its own (`_oz_run` with the tile's
        plan `L`). Both give the same bits."""
        from .. import ozaki

        share = _oz_pass_shared(TM, len(nsizes), L["mode"])
        for diags, order in ozaki.pass_schedule(at.shape[0], at.shape[1] // 128):
            acc = [(hi, lo)]
            if len(diags) > 1:
                acc.append((_oz_zeros(TM, nsizes), _oz_zeros(TM, nsizes)))
            if share:
                _oz_pass(at, b, acc, m0, TM, n0, nsizes, L, diags, order)
            else:
                for d, scale, grp in order:
                    ps = _oz_psum(TM, nsizes)
                    for i, (s, t, k0, n) in enumerate(grp):
                        _oz_run(at, b, ps, s, t, k0 * 128, n, m0, TM, n0, nsizes, i == 0, L)
                    h, w = acc[diags.index(d)]
                    _oz_evict(ps, h, w, scale, TM, nsizes)
            if len(diags) > 1:
                h2, l2 = acc[1]
                for i in range(TM):
                    for j in range(len(nsizes)):
                        shape = (128, nsizes[j])
                        _oz_two_sum(hi[i][j], lo[i][j], h2[i][j], shape)
                        _oz_two_sum(hi[i][j], lo[i][j], l2[i][j], shape)

    def _oz_diags(at, b, hi, lo, m0, TM, n0, nsizes, L):
        """The 0.20.0 schedule (and the pass schedule at KT < 32): diagonals
        d = k-1 .. 0 (smallest first), each in the groups of
        `ozaki.diag_groups(KT, d, 1)`, every group evicted as it completes."""
        k = at.shape[0]
        KT = at.shape[1] // 128
        for d in range(k - 1, -1, -1):
            scale = float(2 ** (7 * (k - 1 - d)))
            if KT >= 32:
                G = KT // 32
                R = KT - G * 32
                for jp in nl.sequential_range(d + 1):
                    for g in nl.sequential_range(G):
                        ps = _oz_psum(TM, nsizes)
                        _oz_run(at, b, ps, jp, d - jp, g * 4096, 32, m0, TM, n0, nsizes, True, L)
                        _oz_evict(ps, hi, lo, scale, TM, nsizes)
                    if R:
                        ps = _oz_psum(TM, nsizes)
                        _oz_run(at, b, ps, jp, d - jp, G * 4096, R, m0, TM, n0, nsizes, True, L)
                        _oz_evict(ps, hi, lo, scale, TM, nsizes)
            else:
                P = 32 // KT
                NG = (d + 1) // P
                RP = d + 1 - NG * P
                for g in nl.sequential_range(NG):
                    ps = _oz_psum(TM, nsizes)
                    jp0 = g * P
                    _oz_run(at, b, ps, jp0, d - jp0, 0, KT, m0, TM, n0, nsizes, True, L)
                    for jj in nl.affine_range(P - 1):
                        jp = jp0 + jj + 1
                        _oz_run(at, b, ps, jp, d - jp, 0, KT, m0, TM, n0, nsizes, False, L)
                    _oz_evict(ps, hi, lo, scale, TM, nsizes)
                if RP:
                    ps = _oz_psum(TM, nsizes)
                    jp0 = NG * P
                    _oz_run(at, b, ps, jp0, d - jp0, 0, KT, m0, TM, n0, nsizes, True, L)
                    for jj in nl.affine_range(RP - 1):
                        jp = jp0 + jj + 1
                        _oz_run(at, b, ps, jp, d - jp, 0, KT, m0, TM, n0, nsizes, False, L)
                    _oz_evict(ps, hi, lo, scale, TM, nsizes)

    def _oz_tile(at, b, out, m0, TM, n0, nsizes, mode, keep_a, dp):
        """TM M tiles (128 rows each) x N sub-tiles `nsizes` (each <= 512) of
        the (hi, lo) output, from row m0 and column n0, in the schedule `dp`
        (`ozaki.schedule` with diag_pass dp; all loops unroll at trace time).

        With KT < 32 (either schedule), diagonals d = k-1 .. 0 (smallest
        first), each in groups of 32 // KT whole pairs. With KT >= 32 the
        pass schedule (dp 2) runs `_oz_passes`; the 0.20.0 schedule (dp 1)
        runs each pair (s, t) = (j, d - j) as its own 32-tile groups plus a
        remainder. Each group's integer sum is exact in PSUM and is evicted
        by `_oz_evict` (with dp 2 at KT >= 32, into its pass's accumulator). `keep_a` (a dict, or None) holds the M block's kept a
        slices (`_oz_mblock`); b's are kept per tile when `_oz_keep` says
        they fit."""
        k = at.shape[0]
        KT = at.shape[1] // 128
        NS = len(nsizes)
        noff = [sum(nsizes[:j]) for j in range(NS)]
        W = sum(nsizes)
        kb = _oz_keep(k, KT, TM, W)[1] and keep_a is not None
        per = (0 if keep_a is not None else 256 * TM) + (0 if kb else 2 * W)
        L = {"mode": mode, "chunk": _oz_chunk(per), "a": keep_a, "b": {} if kb else None}
        hi, lo = _oz_zeros(TM, nsizes), _oz_zeros(TM, nsizes)
        if dp == 2 and KT >= 32:
            _oz_passes(at, b, hi, lo, m0, TM, n0, nsizes, L)
        else:
            _oz_diags(at, b, hi, lo, m0, TM, n0, nsizes, L)
        for i in range(TM):
            r = m0 + i * 128
            for j in range(NS):
                c = n0 + noff[j]
                nl.store(out[0, r : r + 128, c : c + nsizes[j]], value=hi[i][j])
                nl.store(out[1, r : r + 128, c : c + nsizes[j]], value=lo[i][j])

    def _oz_mblock(at, b, out, m0, TM, c0, NP, mode, dp):
        """Columns [c0, c0 + NP) of one M block: N super-tiles of two
        512-column PSUM sub-tiles, then the tail. a's slices are kept for
        all of them when `_oz_keep` allows it at the widest tile."""
        NF = NP // 1024
        W = 1024 if NF else NP
        keep = mode != "tile" and _oz_keep(at.shape[0], at.shape[1] // 128, TM, W)[0]
        ka = {} if keep else None
        for nb in nl.affine_range(NF):
            _oz_tile(at, b, out, m0, TM, c0 + nb * 1024, [512, 512], mode, ka, dp)
        if NP - NF * 1024:
            tail = _lnc_sizes(NP - NF * 1024, 512)
            _oz_tile(at, b, out, m0, TM, c0 + NF * 1024, tail, mode, ka, dp)

    def _oz_gemm(at, b, mode, dp):
        """The body of `_ozaki_gemm_kernel` with slice loads `mode` and the
        schedule `dp` (2: the pass schedule, 1: the 0.20.0 schedule)."""
        Mp = at.shape[2]
        N = b.shape[2]
        out = nl.ndarray((2, Mp, N), dtype=nl.float32, buffer=nl.shared_hbm)
        n_prog = nl.num_programs() if nl.program_ndim() > 0 else 1
        MT = Mp // 128
        if n_prog > 1 and MT <= 2 and N >= 2:  # split the columns
            NPP = (N + n_prog - 1) // n_prog
            _oz_mblock(at, b, out, 0, MT, nl.program_id(0) * (N - NPP), NPP, mode, dp)
            return out
        MPT = (MT + n_prog - 1) // n_prog
        r0 = nl.program_id(0) * ((MT - MPT) * 128) if n_prog > 1 else 0
        NB = MPT // 2
        for mb in nl.affine_range(NB):
            _oz_mblock(at, b, out, r0 + mb * 256, 2, 0, N, mode, dp)
        if MPT % 2:
            _oz_mblock(at, b, out, r0 + NB * 256, 1, 0, N, mode, dp)
        return out

    @nki.jit
    def _ozaki_gemm_kernel(at, b):
        """fp64-class GEMM from bf16 integer slices (#22, `trnblas.gemm_fp64`).

        `at` (k, Kp, Mp) holds A^T's k slices and `b` (k, Kp, N) B's, with
        Kp and Mp multiples of 128 (`ozaki.split`). Returns (2, Mp, N) fp32:
        hi and lo of sum_d 2^(7 (k-1-d)) sum_{s+t=d} A_s B_t, d < k.
        Gridless: at LNC=2 each program takes a contiguous half of the
        128-row M tiles (for an odd count both compute the middle tile, with
        identical values); with at most two M tiles it takes half of the
        columns instead, so the programs do not load the same moving data.
        Every output element gets the same sequence of
        exact group sums and fp32 TwoSums, so the result is bitwise the same
        at LNC=1 and LNC=2 and equals `ozaki.reference_from_digits` (with
        diag_pass 2: the pass schedule, #192, two diagonals per K stream at
        Kp >= 4096; the `_dp1` kernels run the 0.20.0 schedule).
        Slice loads: chunks of K tiles with hardware DGE, and slices kept in
        SBUF across pairs where they fit (#182, `_oz_ld`).
        """
        return _oz_gemm(at, b, "hwdge", 2)

    @nki.jit
    def _ozaki_gemm_auto_kernel(at, b):
        """`_ozaki_gemm_kernel` with the same loads, the DMA descriptor
        generation left to the compiler (TRNBLAS_OZAKI_GEMM_LOADS=auto)."""
        return _oz_gemm(at, b, "auto", 2)

    @nki.jit
    def _ozaki_gemm_tile_kernel(at, b):
        """`_ozaki_gemm_kernel` with 0.19.1's loads: a_t and b_t once per
        (slice pair, K tile) (TRNBLAS_OZAKI_GEMM_LOADS=tile)."""
        return _oz_gemm(at, b, "tile", 2)

    # The 0.20.0 schedule (TRNBLAS_OZAKI_DIAG_PASS=1, #192): the three load
    # variants above with every pair cut on its own at Kp >= 4096, bit for
    # bit the 0.20.0 kernels.
    @nki.jit
    def _ozaki_gemm_dp1_kernel(at, b):
        """`_ozaki_gemm_kernel` with the 0.20.0 schedule (diag_pass 1)."""
        return _oz_gemm(at, b, "hwdge", 1)

    @nki.jit
    def _ozaki_gemm_auto_dp1_kernel(at, b):
        """`_ozaki_gemm_auto_kernel` with the 0.20.0 schedule (diag_pass 1)."""
        return _oz_gemm(at, b, "auto", 1)

    @nki.jit
    def _ozaki_gemm_tile_dp1_kernel(at, b):
        """`_ozaki_gemm_tile_kernel` with the 0.20.0 schedule (diag_pass 1)."""
        return _oz_gemm(at, b, "tile", 1)

    # ---------------------------------------------------------------------------
    # Device split of gemm_fp64 (#123). The fp64 operand arrives as its raw
    # bits (an int32 pair per element, a plain copy) and the digits of
    # `ozaki.split(per="row")` come out bit for bit from bitvec ops and exact
    # fp32 arithmetic only: device float64 arithmetic is fp32, so the host's
    # fp64 rint chain cannot run here. Algorithm (CPU twin:
    # `ozaki.split_rows_from_bits`):
    # - |x| 2^(20 - e) = P1 + P2 + P3, three fp32 pieces with disjoint bits
    #   (24, 23 and 6 mantissa bits), built from the bit fields and an
    #   exponent of 2^max(E - 1003 - e, -70) (an element that small has all-zero
    #   digits);
    # - Q_j = floor(|x| 2^(20 - e + 21 j)) mod 2^21, the 21-bit chunks of the
    #   fixed-point value, from the exact chain y -> 2^21 (y - floor(y)) on
    #   each piece (floor from the fp32 -> uint32 cast, corrected); the 7-bit
    #   fields F_s (F_0 = floor(|x| 2^(6 - e))) by shifts;
    # - digit_s = F_s + r_s - 128 r_(s-1), where r_s is the round-half-even
    #   carry of level s: R_s = F_s + r_s = rint(F_s + G_(s+1) / 256) with
    #   G_s = 2 F_s + [anything below level s is nonzero] (one more field
    #   and a sticky bit at the bottom), and rint by the fp32 1.5 * 2^23 trick.
    # ---------------------------------------------------------------------------

    _OZS_CW = 512  # fp64 columns per tile
    _OZS_EW = 2048  # fp64 columns per tile of the exponent pass

    def _ozs_tile(xw, r0, n, c0, cw, W):
        """(128, 2 W) uint32 bits of rows r0 .. r0 + n - 1 and fp64 columns
        c0 .. c0 + cw - 1 of `xw`; rows from n and columns from cw are zero."""
        if n == 128 and cw == W:
            return nl.load(xw[r0 : r0 + 128, 2 * c0 : 2 * c0 + 2 * W]).view(nl.uint32)
        t = nl.ndarray((128, 2 * W), dtype=nl.int32, buffer=nl.sbuf)
        nisa.memset(dst=t, value=0)
        part = nl.load(xw[r0 : r0 + n, 2 * c0 : 2 * c0 + 2 * cw])
        nisa.tensor_copy(dst=t[0:n, 0 : 2 * cw], src=part)
        return t.view(nl.uint32)

    def _ozs_emax_rows(xw, out, r0, n):
        """out[r0 : r0 + n, 0] = max biased exponent of each row (fp32)."""
        C = xw.shape[1] // 2
        W = _OZS_EW
        CF = C // W
        acc = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=acc, value=0.0)
        if CF:
            for c in nl.sequential_range(CF):
                _ozs_emax_acc(_ozs_tile(xw, r0, n, c * W, W, W), acc, W)
        if C - CF * W:
            _ozs_emax_acc(_ozs_tile(xw, r0, n, CF * W, C - CF * W, W), acc, W)
        nl.store(out[r0 : r0 + n, 0:1], value=acc[0:n, 0:1])

    def _ozs_emax_acc(t, acc, W):
        E = nl.ndarray((128, W), dtype=nl.uint32, buffer=nl.sbuf)
        nisa.tensor_scalar(
            dst=E,
            data=t[:, 1 : 2 * W : 2],
            op0=nl.right_shift,
            operand0=20,
            op1=nl.bitwise_and,
            operand1=0x7FF,
        )
        m = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=m, op=nl.maximum, data=E, axis=1, keepdims=True)
        nisa.tensor_tensor(dst=acc, data1=acc, data2=m, op=nl.maximum)

    def _ozs_range(n, T):
        """This program's share of [0, n) in tiles of T: (first, count) of the
        full tiles, split in contiguous halves between programs (an odd middle
        tile computed by both, identically), plus (start, size) of the partial
        tail, which every program computes (identical writes)."""
        n_prog = nl.num_programs() if nl.program_ndim() > 0 else 1
        NT = n // T
        per = (NT + n_prog - 1) // n_prog
        x0 = nl.program_id(0) * ((NT - per) * T) if n_prog > 1 else 0
        return x0, per, NT * T, n - NT * T

    def _ozs_share(n, T):
        """This program's share of the n // T full tiles of T in [0, n), with
        no tile in two shares: (first, count, end of the shares). Every
        program gets the same count, so the (n // T) % programs full tiles
        from the end of the shares on are left over (#168)."""
        n_prog = nl.num_programs() if nl.program_ndim() > 0 else 1
        per = (n // T) // n_prog
        x0 = nl.program_id(0) * (per * T) if n_prog > 1 else 0
        return x0, per, per * n_prog * T

    @nki.jit
    def _ozaki_emax_kernel(xw):
        """Row maxima of the biased fp64 exponent field (#123): `xw` (R, 2C)
        int32 is the bit pattern of an fp64 (R, C) matrix; returns (R, 1) fp32.
        0 means the row is zero or subnormal, 2047 that it has inf / nan."""
        R = xw.shape[0]
        out = nl.ndarray((R, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        r0, MPT, rt, tail = _ozs_range(R, 128)
        if MPT:
            for i in nl.affine_range(MPT):
                _ozs_emax_rows(xw, out, r0 + i * 128, 128)
        if tail:
            _ozs_emax_rows(xw, out, rt, tail)
        return out

    def _ozs_f(W):
        return nl.ndarray((128, W), dtype=nl.float32, buffer=nl.sbuf)

    def _ozs_u(W):
        return nl.ndarray((128, W), dtype=nl.uint32, buffer=nl.sbuf)

    def _ozs_h(W):
        return nl.ndarray((128, W), dtype=nl.bfloat16, buffer=nl.sbuf)

    def _ozs_split_tile(t, rc, out, r0, c0, ws, k, W, bal):
        """Digits of one (128, W) tile of fp64 bits `t` into
        out[:, r0 : r0 + 128, c0 : c0 + ws]; `rc` = 1003 + e, (128, 1) per
        row or (128, W) per column.

        `bal` (the default kernels, #186): the exact multiply / add steps
        and the casts run on ScalarE (q2, q3, the exponent word s1, every
        chunk's uint32 cast, the fields' fp32 casts, the sign), and the
        small integers of the rounding (F, G, mn, R, r, the signed digit's
        magnitude and the sign, all of at most 8 bits) are kept in bf16,
        where VectorE's tensor ops run 2-4x faster. Every value is the same
        number (exact in each dtype, and every op exact or the rint, which
        stays on VectorE), so the digits are the same bits. `bal=False` is
        the 0.19.1 tile, all on VectorE (TRNBLAS_OZAKI_SPLIT_ENGINES=vector)."""
        f, u = _ozs_f, _ozs_u
        h = _ozs_h if bal else _ozs_f  # small exact integers
        sc = {"engine": nisa.engine.scalar} if bal else {}
        lo = t[:, 0 : 2 * W : 2]
        hi = t[:, 1 : 2 * W : 2]
        E = u(W)
        nisa.tensor_scalar(
            dst=E, data=hi, op0=nl.right_shift, operand0=20, op1=nl.bitwise_and, operand1=0x7FF
        )
        X = f(W)  # exponent of P1: max(E, 1) - 1003 - e
        if rc.shape[1] == 1:
            nisa.tensor_scalar(
                dst=X, data=E, op0=nl.maximum, operand0=1.0, op1=nl.subtract, operand1=rc
            )
        else:
            nisa.scalar_tensor_tensor(
                dst=X, data=E, op0=nl.maximum, operand0=1.0, op1=nl.subtract, operand1=rc
            )
        b1 = (f if bal else u)(W)  # biased fp32 exponent, clamped: 2^-70 and below give zero digits
        nisa.tensor_scalar(
            dst=b1, data=X, op0=nl.maximum, operand0=-70.0, op1=nl.add, operand1=127.0
        )
        s1 = u(W)
        if bal:  # b1 2^23 (b1 in [57, 146]): the bits of b1 << 23
            nisa.tensor_scalar(dst=s1, data=b1, op0=nl.multiply, operand0=2.0**23, **sc)
        else:
            nisa.tensor_scalar(dst=s1, data=b1, op0=nl.left_shift, operand0=23)
        z = f(W)  # zero / subnormal: no implicit bit
        nisa.tensor_scalar(dst=z, data=E, op0=nl.equal, operand0=0.0)
        a1 = u(W)
        nisa.tensor_scalar(
            dst=a1, data=hi, op0=nl.bitwise_and, operand0=0xFFFFF, op1=nl.left_shift, operand1=3
        )
        a2 = u(W)
        nisa.tensor_scalar(
            dst=a2, data=lo, op0=nl.right_shift, operand0=29, op1=nl.bitwise_or, operand1=0x3F800000
        )
        m1 = u(W)  # 1.(top 23 fraction bits)
        nisa.tensor_tensor(dst=m1, data1=a1, data2=a2, op=nl.bitwise_or)
        a3 = u(W)
        nisa.tensor_scalar(
            dst=a3, data=lo, op0=nl.left_shift, operand0=3, op1=nl.right_shift, operand1=9
        )
        m2 = u(W)  # 1.(next 23)
        nisa.tensor_scalar(dst=m2, data=a3, op0=nl.bitwise_or, operand0=0x3F800000)
        a4 = u(W)
        nisa.tensor_scalar(
            dst=a4, data=lo, op0=nl.bitwise_and, operand0=0x3F, op1=nl.left_shift, operand1=17
        )
        m3 = u(W)  # 1.(last 6)
        nisa.tensor_scalar(dst=m3, data=a4, op0=nl.bitwise_or, operand0=0x3F800000)
        S1 = s1.view(nl.float32)
        q1 = f(W)
        nisa.scalar_tensor_tensor(
            dst=q1, data=z, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=m1.view(nl.float32)
        )
        P1 = f(W)
        nisa.tensor_tensor(dst=P1, data1=q1, data2=S1, op=nl.multiply)
        q2 = f(W)
        if bal:  # m2 2^-23 - 2^-23 = (m2 - 1) 2^-23: both steps exact (Sterbenz)
            nisa.tensor_scalar(
                dst=q2,
                data=m2.view(nl.float32),
                op0=nl.multiply,
                operand0=2.0**-23,
                op1=nl.add,
                operand1=-(2.0**-23),
                **sc,
            )
        else:
            nisa.tensor_scalar(
                dst=q2,
                data=m2.view(nl.float32),
                op0=nl.subtract,
                operand0=1.0,
                op1=nl.multiply,
                operand1=2.0**-23,
            )
        P2 = f(W)
        nisa.tensor_tensor(dst=P2, data1=q2, data2=S1, op=nl.multiply)
        q3 = f(W)
        if bal:
            nisa.tensor_scalar(
                dst=q3,
                data=m3.view(nl.float32),
                op0=nl.multiply,
                operand0=2.0**-46,
                op1=nl.add,
                operand1=-(2.0**-46),
                **sc,
            )
        else:
            nisa.tensor_scalar(
                dst=q3,
                data=m3.view(nl.float32),
                op0=nl.subtract,
                operand0=1.0,
                op1=nl.multiply,
                operand1=2.0**-46,
            )
        P3 = f(W)
        nisa.tensor_tensor(dst=P3, data1=q3, data2=S1, op=nl.multiply)
        # 21-bit chunks of floor(|x| 2^(20 - e + 21 j)), j = 0 .. nch - 1:
        # per piece, t (the piece, then 2^21 times the previous fraction) is
        # cast to uint32 (c), d = t - c, and floor(t) = c - [d < 0],
        # frac(t) = d + [d < 0]: right whether the cast rounds to nearest (as
        # the simulator does) or toward zero; every t is in [0, 2^21). The
        # pieces' bits are disjoint, so a chunk is the OR of theirs.
        nch = (k + 3) // 3
        fr = [None, None, None]
        Q = []
        for j in range(nch):
            fl = []
            for i, P in enumerate((P1, P2, P3)):
                c = u(W)
                dl = f(W)
                if j == 0:
                    nisa.tensor_copy(dst=c, src=P, **sc)
                    nisa.scalar_tensor_tensor(
                        dst=dl, data=c, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=P
                    )
                else:
                    nisa.tensor_scalar(dst=c, data=fr[i], op0=nl.multiply, operand0=2.0**21, **sc)
                    nisa.scalar_tensor_tensor(
                        dst=dl,
                        data=fr[i],
                        op0=nl.multiply,
                        operand0=2.0**21,
                        op1=nl.subtract,
                        operand1=c,
                    )
                a = u(W)
                nisa.scalar_tensor_tensor(
                    dst=a,
                    data=dl,
                    op0=nl.less,
                    operand0=0.0,
                    op1=nl.subtract,
                    operand1=c,
                    reverse1=True,
                )
                b = f(W)
                nisa.scalar_tensor_tensor(
                    dst=b, data=dl, op0=nl.less, operand0=0.0, op1=nl.add, operand1=dl
                )
                fl.append(a)
                fr[i] = b
            q = u(W)
            nisa.tensor_tensor(dst=q, data1=fl[0], data2=fl[1], op=nl.bitwise_or)
            nisa.tensor_tensor(dst=q, data1=q, data2=fl[2], op=nl.bitwise_or)
            Q.append(q)
        frs = f(W)  # > 0 iff a piece has bits below the last chunk
        nisa.tensor_tensor(dst=frs, data1=fr[0], data2=fr[1], op=nl.add)
        nisa.tensor_tensor(dst=frs, data1=frs, data2=fr[2], op=nl.add)
        F = []
        for s in range(k + 1):
            sh = 14 - 7 * (s % 3)
            g = u(W)
            if sh:
                nisa.tensor_scalar(
                    dst=g,
                    data=Q[s // 3],
                    op0=nl.right_shift,
                    operand0=sh,
                    op1=nl.bitwise_and,
                    operand1=127,
                )
            else:
                nisa.tensor_scalar(dst=g, data=Q[s // 3], op0=nl.bitwise_and, operand0=127)
            gf = h(W)
            nisa.tensor_copy(dst=gf, src=g, **sc)
            F.append(gf)
        low = 14 - 7 * (k % 3)
        nz = h(W)  # anything below field k nonzero
        if low:
            rest = u(W)
            nisa.tensor_scalar(
                dst=rest, data=Q[k // 3], op0=nl.bitwise_and, operand0=(1 << low) - 1
            )
            restf = f(W)
            nisa.tensor_copy(dst=restf, src=rest, **sc)
            nisa.tensor_tensor(dst=restf, data1=restf, data2=frs, op=nl.maximum)
            nisa.tensor_scalar(dst=nz, data=restf, op0=nl.greater, operand0=0.0)
        else:
            nisa.tensor_scalar(dst=nz, data=frs, op0=nl.greater, operand0=0.0)
        G = h(W)
        nisa.scalar_tensor_tensor(
            dst=G, data=F[k], op0=nl.multiply, operand0=2.0, op1=nl.add, operand1=nz
        )
        Rr = [None] * k
        for s in range(k - 1, -1, -1):
            v = f(W)
            nisa.scalar_tensor_tensor(
                dst=v, data=G, op0=nl.multiply, operand0=1.0 / 256, op1=nl.add, operand1=F[s]
            )
            rv = h(W)  # rint (round half even), exact below 2^22; R <= 128
            nisa.tensor_scalar(
                dst=rv,
                data=v,
                op0=nl.add,
                operand0=12582912.0,
                op1=nl.subtract,
                operand1=12582912.0,
            )
            Rr[s] = rv
            if s:
                mn = h(W)
                nisa.tensor_scalar(dst=mn, data=G, op0=nl.minimum, operand0=1.0)
                G2 = h(W)
                nisa.scalar_tensor_tensor(
                    dst=G2, data=F[s], op0=nl.multiply, operand0=2.0, op1=nl.add, operand1=mn
                )
                G = G2
        sb = u(W)
        nisa.tensor_scalar(dst=sb, data=hi, op0=nl.right_shift, operand0=31)
        sg = h(W)  # +1 / -1
        nisa.tensor_scalar(
            dst=sg, data=sb, op0=nl.multiply, operand0=-2.0, op1=nl.add, operand1=1.0, **sc
        )
        for s in range(k):
            d = nl.ndarray((128, W), dtype=nl.bfloat16, buffer=nl.sbuf)
            if s:
                r = h(W)
                nisa.tensor_tensor(dst=r, data1=Rr[s - 1], data2=F[s - 1], op=nl.subtract)
                dd = h(W)
                nisa.scalar_tensor_tensor(
                    dst=dd, data=r, op0=nl.multiply, operand0=-128.0, op1=nl.add, operand1=Rr[s]
                )
                nisa.tensor_tensor(dst=d, data1=dd, data2=sg, op=nl.multiply)
            else:
                nisa.tensor_tensor(dst=d, data1=Rr[0], data2=sg, op=nl.multiply)
            nl.store(out[s, r0 : r0 + 128, c0 : c0 + ws], value=d[:, 0:ws])

    def _ozs_split_rows(xw, rcs, out, r0, n, k, bal):
        """All column tiles of the 128-row tile from r0 (n real rows)."""
        C = xw.shape[1] // 2
        Cp = out.shape[2]
        W = _OZS_CW
        CF = C // W
        rc = nl.load(rcs[r0 : r0 + 128, 0:1])
        if CF:
            for c in nl.affine_range(CF):
                t = _ozs_tile(xw, r0, n, c * W, W, W)
                _ozs_split_tile(t, rc, out, r0, c * W, W, k, W, bal)
        if Cp - CF * W:
            # The tail tile at its stored width, C - CF W rounded up to 128
            # (#170), as in the split-col kernel (#168).
            Wt = _ozs_col_width(C - CF * W)
            t = _ozs_tile(xw, r0, n, CF * W, C - CF * W, Wt)
            _ozs_split_tile(t, rc, out, r0, CF * W, Cp - CF * W, k, Wt, bal)

    def _ozs_split_row_kernel(xw, rcs, bal):
        """Device split of `trnblas.gemm_fp64` (#123): the digits of
        `ozaki.split(X, k, per="row", pad=(128, 128))` from the raw bits.

        `xw` (R, 2C) int32 is the bit pattern of a finite fp64 (R, C) matrix;
        `rcs` (Rp, k) fp32 holds 1003 + e_i in column 0 (e_i the row exponent,
        from `_ozaki_emax_kernel`; Rp = R rounded up to 128, padding rows any
        moderate value), and its width is the slice count k. Returns
        (k, Rp, Cp) bf16 digits, Cp = C rounded up to 128, zero-padded. Every
        element is computed independently, so the tiling and the LNC split
        (row tiles by program_id) cannot change a bit."""
        R = xw.shape[0]
        C = xw.shape[1] // 2
        k = rcs.shape[1]
        Rp = ((R + 127) // 128) * 128
        Cp = ((C + 127) // 128) * 128
        out = nl.ndarray((k, Rp, Cp), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        r0, MPT, rt, tail = _ozs_range(R, 128)
        if MPT:
            for i in nl.affine_range(MPT):
                _ozs_split_rows(xw, rcs, out, r0 + i * 128, 128, k, bal)
        if tail:
            _ozs_split_rows(xw, rcs, out, rt, tail, k, bal)
        return out

    @nki.jit
    def _ozaki_split_kernel(xw, rcs):
        """`_ozs_split_row_kernel` with the engine-balanced tile (#186)."""
        return _ozs_split_row_kernel(xw, rcs, True)

    @nki.jit
    def _ozaki_split_vec_kernel(xw, rcs):
        """`_ozs_split_row_kernel` with the 0.19.1 tile, all on VectorE."""
        return _ozs_split_row_kernel(xw, rcs, False)

    def _ozs_emax_cols(xw, out, c0, cw, W):
        """out[0, c0 : c0 + cw] = max biased exponent of each column (fp32)."""
        R = xw.shape[0]
        RT = R // 128
        acc = nl.ndarray((128, W), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=acc, value=0.0)
        if RT:
            for r in nl.sequential_range(RT):
                _ozs_emax_max(_ozs_tile(xw, r * 128, 128, c0, cw, W), acc, W)
        if R - RT * 128:
            _ozs_emax_max(_ozs_tile(xw, RT * 128, R - RT * 128, c0, cw, W), acc, W)
        m = nl.ndarray((1, W), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_partition_reduce(dst=m, op=nl.maximum, data=acc)
        nl.store(out[0:1, c0 : c0 + cw], value=m[0:1, 0:cw])

    def _ozs_emax_max(t, acc, W):
        E = nl.ndarray((128, W), dtype=nl.uint32, buffer=nl.sbuf)
        nisa.tensor_scalar(
            dst=E,
            data=t[:, 1 : 2 * W : 2],
            op0=nl.right_shift,
            operand0=20,
            op1=nl.bitwise_and,
            operand1=0x7FF,
        )
        nisa.tensor_tensor(dst=acc, data1=acc, data2=E, op=nl.maximum)

    def _ozs_col_width(C):
        """Column tile width of the per-column kernels: 512, or C rounded up
        to 128 for a narrower matrix (B of a DF-MP2 product, N = 241)."""
        return min(_OZS_CW, ((C + 127) // 128) * 128)

    @nki.jit
    def _ozaki_emax_col_kernel(xw):
        """Column maxima of the biased fp64 exponent field (#123): `xw`
        (R, 2C) int32 is the bit pattern of an fp64 (R, C) matrix; returns
        (1, C) fp32 (0: zero or subnormal column, 2047: inf / nan)."""
        C = xw.shape[1] // 2
        W = _ozs_col_width(C)
        out = nl.ndarray((1, C), dtype=nl.float32, buffer=nl.shared_hbm)
        c0, NCT, ct, tail = _ozs_range(C, W)
        if NCT:
            for c in nl.affine_range(NCT):
                _ozs_emax_cols(xw, out, c0 + c * W, W, W)
        if tail:
            _ozs_emax_cols(xw, out, ct, tail, W)
        return out

    def _ozs_split_cols(xw, rcs, out, c0, cw, ws, k, W, rows, bal):
        """The W-column tile from c0 (cw real columns, ws stored), for the row
        tiles `rows` = (first row, full tiles, tail start, tail rows)."""
        r0, RTn, rt, tail = rows
        rc = nl.ndarray((128, W), dtype=nl.float32, buffer=nl.sbuf)
        if ws < W:
            nisa.memset(dst=rc, value=1003.0)
        nisa.dma_copy(dst=rc[:, 0:ws], src=rcs[0:1, c0 : c0 + ws].broadcast(0, 128))
        if RTn:
            for r in nl.affine_range(RTn):
                rr = r0 + r * 128
                t = _ozs_tile(xw, rr, 128, c0, cw, W)
                _ozs_split_tile(t, rc, out, rr, c0, ws, k, W, bal)
        if tail:
            t = _ozs_tile(xw, rt, tail, c0, cw, W)
            _ozs_split_tile(t, rc, out, rt, c0, ws, k, W, bal)

    def _ozs_split_col_kernel(xw, rcs, bal):
        """`_ozaki_split_kernel` per column: the digits of
        `ozaki.split(X, k, per="col", pad=(128, 128))`, in X's layout (so B's
        are K-major as the GEMM kernel takes them). `rcs` (k, Cp) fp32 holds
        1003 + e_j in row 0 (padding columns any moderate value). At LNC=2
        each program takes an equal share of the full column tiles, over all
        the rows; the programs split the row tiles of the rest, a full tile
        left over (an odd count) and the partial tail (#166, #168). The tail
        tile is as wide as its stored columns, C - ct rounded up to 128."""
        R = xw.shape[0]
        C = xw.shape[1] // 2
        k = rcs.shape[0]
        W = _ozs_col_width(C)
        Rp = ((R + 127) // 128) * 128
        Cp = ((C + 127) // 128) * 128
        out = nl.ndarray((k, Rp, Cp), dtype=nl.bfloat16, buffer=nl.shared_hbm)
        if C <= W:
            _ozs_split_cols(xw, rcs, out, 0, C, Cp, k, W, _ozs_range(R, 128), bal)
            return out
        RT = R // 128
        c0, NCT, cs = _ozs_share(C, W)
        if NCT:
            for c in nl.affine_range(NCT):
                _ozs_split_cols(
                    xw, rcs, out, c0 + c * W, W, W, k, W, (0, RT, RT * 128, R - RT * 128), bal
                )
        # The rest, split by row tiles (#166, #168): `_ozs_range(C, W)` would
        # give an odd middle tile and the tail to every program over all the
        # rows. Every element's digits are computed on their own, so the
        # partition changes no bit. At LNC=1 there is no rest but the tail,
        # and `rows` is every row tile, as above.
        rows = _ozs_range(R, 128)
        ct = (C // W) * W
        for c in range(cs, ct, W):
            _ozs_split_cols(xw, rcs, out, c, W, W, k, W, rows, bal)
        if C - ct:
            # The tail tile at its stored width, C - ct rounded up to 128
            # (#168), as for C <= W: the columns past it were never stored.
            Wt = _ozs_col_width(C - ct)
            _ozs_split_cols(xw, rcs, out, ct, C - ct, Cp - ct, k, Wt, rows, bal)
        return out

    @nki.jit
    def _ozaki_split_col_kernel(xw, rcs):
        """`_ozs_split_col_kernel` with the engine-balanced tile (#186)."""
        return _ozs_split_col_kernel(xw, rcs, True)

    @nki.jit
    def _ozaki_split_col_vec_kernel(xw, rcs):
        """`_ozs_split_col_kernel` with the 0.19.1 tile, all on VectorE."""
        return _ozs_split_col_kernel(xw, rcs, False)

    @nki.jit
    def _mp2_energy_kernel(T_flat, eps_occ_chunk, eps_occ_full, eps_vir_col, eps_vir_row):
        """Fused MP2 energy reduction (#15, M2 correctness fix).

        Computes Σ_{i<ic, j<nocc, a,b<nvir} T[i,j,a,b] *
        (2 T[i,j,a,b] - T[i,j,b,a]) / denom[i,j,a,b] where
        T[i,j,a,b] = T_flat[i*nvir + a, j*nvir + b].

        Sub-tiles the nvir partition dim into strips of P_TILE ≤ 128
        (largest divisor of NVIR under the NKI partition limit).
        Strip partials are accumulated in a (P_TILE, 1) SBUF register
        per (i, j).

        **#35 cross-pair batching.** Rather than storing each (i, j)
        pair's partial immediately to HBM (IC×NOCC stores per chunk),
        all NOCC j-partials for a given i are accumulated in an SBUF
        tile `acc_j (P_TILE, NOCC)` and flushed in a single HBM store
        after the j-loop — IC stores per chunk total. Hypothesis: the
        per-pair store was a serialization fence preventing the compiler
        from pipelining consecutive pairs. SBUF cost: P_TILE×NOCC×4
        bytes (≤ 43 KB at the large bench shape; well under budget).

        eps_* args are shape (1, N) so `nl.load` interprets them as
        partition=1, free=N (a 1D load is treated as partition=len,
        which would exceed the 128-partition limit for NVIR > 128).

        **NKI 0.3.0 broadcast fix.** Partition-mismatched
        tensor-tensor arith (`(1,1) ⊕ (P_TILE,1)`, `(P_TILE,1) ⊕
        (1,NVIR)`) is rejected by the MLIR verifier. `denom` is built
        by lifting all three eps operands to `(P_TILE, NVIR)` via
        `nl.broadcast_to` first, so every subsequent subtract sees
        matching partition dims. This replaces the M1 pattern that
        re-skipped the 5 MP2 tests during the 0.3.0 migration.

        NKI only supports reduction along the free dim. A full
        `(P_TILE, NVIR) → scalar` reduce would need a partition-axis
        reduce which NKI rejects. Instead: reduce free-only to get
        per-partition partials `(P_TILE, 1)`, batch NOCC of them in
        SBUF, emit `(P_TILE, IC*NOCC)` to HBM — caller `.sum()`
        handles the final partition-axis reduction host-side.
        """
        NVIR = eps_vir_row.shape[1]
        IC = eps_occ_chunk.shape[1]
        NOCC = eps_occ_full.shape[1]

        P_TILE = min(NVIR, 128)
        while NVIR % P_TILE != 0:
            P_TILE -= 1
        NSTRIP = NVIR // P_TILE

        # Output layout: (P_TILE, IC*NOCC) — 2D flat so each i-row's
        # NOCC partials can be stored in one nl.store call.  Partition
        # axis FIRST so the store aligns with SBUF partition layout.
        # Host caller's .sum() is shape-agnostic.
        e_partial = nl.ndarray((P_TILE, IC * NOCC), dtype=nl.float32, buffer=nl.shared_hbm)
        # Full eps_vir as a free-dim vector (partition=1, free=NVIR)
        # for the per-b axis of denom.
        ev_row = nl.load(eps_vir_row[0:1, 0:NVIR])

        for i in nl.affine_range(IC):
            eo_i = nl.load(eps_occ_chunk[0:1, i : i + 1])
            # Batch all NOCC pair partials for this i into SBUF before
            # a single HBM store.  IC×NOCC stores → IC stores per chunk.
            acc_j = nl.zeros((P_TILE, NOCC), dtype=nl.float32, buffer=nl.sbuf)
            for j in nl.affine_range(NOCC):
                eo_j = nl.load(eps_occ_full[0:1, j : j + 1])
                eo_sum = nl.add(eo_i, eo_j)

                # Per-strip SBUF slots. Each affine_range iteration
                # writes its own column; a single nl.sum over the
                # NSTRIP free axis at the end reduces strips.
                # (In-place += across affine_range hits NKI's
                # "Unexpected output dependencies" — the compiler
                # wants the strip index in the dst access explicitly.)
                acc_rows = nl.zeros((P_TILE, NSTRIP), dtype=nl.float32, buffer=nl.sbuf)

                for s in nl.affine_range(NSTRIP):
                    a_off = s * P_TILE
                    t = nl.load(
                        T_flat[
                            i * NVIR + a_off : i * NVIR + a_off + P_TILE, j * NVIR : (j + 1) * NVIR
                        ]
                    )
                    t_T = nl.load_transpose2d(
                        T_flat[
                            i * NVIR : (i + 1) * NVIR, j * NVIR + a_off : j * NVIR + a_off + P_TILE
                        ]
                    )
                    # (P_TILE, 1) partition-axis load of eps_vir's
                    # a-strip — matches the output axis of the (P_TILE,
                    # NVIR) tile we're operating on.
                    ev_col = nl.load(eps_vir_col[a_off : a_off + P_TILE, 0:1])
                    # denom[a, b] = eo_sum - ev_col[a] - ev_row[b]
                    #
                    # NKI 0.3.0 MLIR verifier rejects tensor-tensor
                    # arithmetic when partition dims don't match (e.g.
                    # `(1, 1) - (P_TILE, 1)` or `(P_TILE, 1) - (1, N)`).
                    # Use `nl.broadcast_to` to explicitly lift every
                    # operand to the target `(P_TILE, NVIR)` shape first,
                    # then subtract at matching partition dims.
                    eo_sum_bc = nl.broadcast_to(eo_sum, (P_TILE, NVIR))
                    ev_col_bc = nl.broadcast_to(ev_col, (P_TILE, NVIR))
                    ev_row_bc = nl.broadcast_to(ev_row, (P_TILE, NVIR))
                    denom = nl.subtract(
                        nl.subtract(eo_sum_bc, ev_col_bc),
                        ev_row_bc,
                    )
                    # NKI 0.3.0 drops tensor-tensor nl.divide;
                    # substitute multiply × reciprocal.
                    term = nl.multiply(
                        nl.multiply(
                            t,
                            nl.subtract(nl.multiply(t, 2.0), t_T),
                        ),
                        nl.reciprocal(denom),
                    )
                    # Free-dim reduce: (P_TILE, NVIR) → (P_TILE, 1).
                    strip_partial = nl.sum(term, axis=1, keepdims=True)
                    # Write the strip's partial into its own slot (s
                    # indexes the free axis of acc_rows).
                    acc_rows[0:P_TILE, s : s + 1] = strip_partial

                # Reduce across strips (free dim) → (P_TILE, 1).
                acc_row = nl.sum(acc_rows, axis=1, keepdims=True)

                # Accumulate this pair's partial into SBUF; no HBM
                # traffic until after all NOCC j-iterations complete.
                acc_j[0:P_TILE, j : j + 1] = acc_row

            # One HBM store for all NOCC pairs in this i-row.
            nl.store(
                e_partial[0:P_TILE, i * NOCC : (i + 1) * NOCC],
                value=acc_j,
            )

        return e_partial

    @nki.jit
    def _syrk_kernel(a):
        """Symmetric rank-k: C = a @ a.T with single-A HBM load.

        Structurally identical to _gemm_kernel, but the "moving"
        operand is loaded from the same `a` HBM region via a
        second `load_transpose2d` — avoiding the materialised
        `a.T.contiguous()` that `nki_gemm(A, A.T)` would otherwise
        issue. K partition dim is at the load_transpose2d limit of 128.

        Caller guarantees M, K are multiples of 128 and M is either
        ≤ 512 or a multiple of 512 (handled by _nki_syrk_impl's HBM
        padding).
        """
        M, K = a.shape

        TILE_M = _TILE_M
        TILE_K = _TILE_K
        TILE_N = M if M <= _TILE_N else _TILE_N

        c = nl.ndarray((M, M), dtype=a.dtype, buffer=nl.shared_hbm)

        for m in nl.affine_range(M // TILE_M):
            for n in nl.affine_range(M // TILE_N):
                m_off = m * TILE_M
                n_off = n * TILE_N

                psum = nl.ndarray((TILE_M, TILE_N), dtype=nl.float32, buffer=nl.psum)

                # The first K step opens the accumulation group (trnsci#185).
                a_stat0 = nl.load_transpose2d(a[m_off : m_off + TILE_M, 0:TILE_K])
                a_mov0 = nl.load_transpose2d(a[n_off : n_off + TILE_N, 0:TILE_K])
                nisa.nc_matmul(dst=psum, stationary=a_stat0, moving=a_mov0, accumulate=False)
                for k in nl.affine_range(K // TILE_K - 1):
                    k_off = (k + 1) * TILE_K

                    # Stationary: a[m_off:m_off+TILE_M, k_off:k_off+TILE_K]
                    # transposed → (TILE_K, TILE_M), partition=K ≤ 128.
                    a_stat = nl.load_transpose2d(a[m_off : m_off + TILE_M, k_off : k_off + TILE_K])
                    # Moving: a.T[k_off:k_off+TILE_K, n_off:n_off+TILE_N]
                    # = a[n_off:n_off+TILE_N, k_off:k_off+TILE_K].T
                    # load_transpose2d swaps axes → (TILE_K, TILE_N),
                    # partition=K ≤ 128.
                    a_mov = nl.load_transpose2d(a[n_off : n_off + TILE_N, k_off : k_off + TILE_K])
                    nisa.nc_matmul(dst=psum, stationary=a_stat, moving=a_mov, accumulate=True)

                # PSUM → SBUF via tensor_copy (NKI 0.3.0 rejects
                # dma_copy reading from PSUM; nl.copy returns a view).
                c_sbuf = nl.ndarray((TILE_M, TILE_N), dtype=a.dtype, buffer=nl.sbuf)
                nisa.tensor_copy(src=psum, dst=c_sbuf)
                nl.store(
                    c[m_off : m_off + TILE_M, n_off : n_off + TILE_N],
                    value=c_sbuf,
                )

        return c

    @nki.jit
    def _fused_gemm_energy_kernel(b_i, b_j, eps_occ_sum, eps_vir_col, eps_vir_row):
        """Fused GEMM+energy kernel for one DF-MP2 pair (#38, v0.5.1).

        b_i, b_j: (NVIR_pad, NAUX_pad) — DF-fitted B matrices, zero-padded
            to TILE multiples by the Python wrapper.
        eps_occ_sum: (1, 1) — eps_occ_i + eps_occ_j pre-summed by caller.
        eps_vir_col: (NVIR_pad, 1) — eps_vir in partition-axis orientation
            (a-strip loads pick TILE rows).
        eps_vir_row: (1, NVIR_pad) — eps_vir in free-axis orientation
            (b-strip loads pick TILE columns).

        Returns e_partial: (NVIR_pad, 1).  Caller `.sum()` for the scalar.

        **Two-GEMM T_T strategy:**  T.T[a,b] = T[b,a] = (B_j @ B_i.T)[a,b].
        Rather than nl.load_transpose2d of T from HBM (which defeats the
        HBM-elimination goal), T_T is computed as a second GEMM tile in the
        same @nki.jit.  Both T and T_T land in SBUF via tensor_copy — no
        HBM write for either intermediate.

        **TILE = 128 everywhere:** nl.load_transpose2d constrains both input
        dimensions to ≤ 128.  TILE_M = TILE_N = TILE_K = 128.

        **Accumulation pattern:** For each a-strip we accumulate b-strip
        partials into acc_b (TILE, N_B_TILES) in SBUF, then do one
        nl.sum(axis=1) → (TILE, 1) before a single nl.store per a-strip.
        This is the same cross-pair batching strategy used in
        _mp2_energy_kernel to minimise HBM traffic.

        **NKI 0.3.0 broadcast fix:** All denom operands are lifted to
        (TILE, TILE) via nl.broadcast_to before arithmetic (same fix as
        _mp2_energy_kernel for the MLIR partition-matching requirement).
        """
        NVIR, NAUX = b_i.shape
        TILE = 128
        TILE_K = 128
        N_A_TILES = NVIR // TILE
        N_B_TILES = NVIR // TILE
        N_K_TILES = NAUX // TILE_K

        e_partial = nl.ndarray((NVIR, 1), dtype=nl.float32, buffer=nl.shared_hbm)

        # Scalar eps_occ_sum: load once, reuse across all (a, b) tiles.
        eo_sum = nl.load(eps_occ_sum[0:1, 0:1])

        for a in nl.affine_range(N_A_TILES):
            a_off = a * TILE
            # eps_vir for the a-strip: (TILE, 1) — partition axis slice.
            ev_col_a = nl.load(eps_vir_col[a_off : a_off + TILE, 0:1])

            # Batch all b-strip partials in SBUF before a single HBM store
            # per a-strip.  Shape (TILE, N_B_TILES): column b holds the
            # (TILE, 1) sum for that b-strip.
            acc_b = nl.zeros((TILE, N_B_TILES), dtype=nl.float32, buffer=nl.sbuf)

            for b in nl.affine_range(N_B_TILES):
                b_off = b * TILE
                # eps_vir for the b-strip: (1, TILE) — free axis slice.
                ev_row_b = nl.load(eps_vir_row[0:1, b_off : b_off + TILE])

                # --- GEMM 1: T[a_strip, b_strip] = B_i[a_strip,:] @ B_j[b_strip,:].T ---
                # Stationary: B_i[a_off:, k_off:] → load_transpose2d → (TILE_K, TILE).
                # Moving:     B_j[b_off:, k_off:] → load_transpose2d → (TILE_K, TILE).
                # PSUM result shape: (TILE, TILE).
                # The first K step opens each accumulation group (trnsci#185).
                psum_t = nl.ndarray((TILE, TILE), dtype=nl.float32, buffer=nl.psum)
                bi_stat0 = nl.load_transpose2d(b_i[a_off : a_off + TILE, 0:TILE_K])
                bj_mov0 = nl.load_transpose2d(b_j[b_off : b_off + TILE, 0:TILE_K])
                nisa.nc_matmul(dst=psum_t, stationary=bi_stat0, moving=bj_mov0, accumulate=False)
                for k in nl.affine_range(N_K_TILES - 1):
                    k_off = (k + 1) * TILE_K
                    bi_stat = nl.load_transpose2d(b_i[a_off : a_off + TILE, k_off : k_off + TILE_K])
                    bj_mov = nl.load_transpose2d(b_j[b_off : b_off + TILE, k_off : k_off + TILE_K])
                    nisa.nc_matmul(dst=psum_t, stationary=bi_stat, moving=bj_mov, accumulate=True)
                t_sbuf = nl.ndarray((TILE, TILE), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(src=psum_t, dst=t_sbuf)

                # --- GEMM 2: T_T[a_strip,b_strip] = B_j[a_strip,:] @ B_i[b_strip,:].T ---
                # T.T[a,b] = T[b,a] = (B_j @ B_i.T)[a,b].
                # Stationary: B_j[a_off:, k_off:] → load_transpose2d.
                # Moving:     B_i[b_off:, k_off:] → load_transpose2d.
                psum_tt = nl.ndarray((TILE, TILE), dtype=nl.float32, buffer=nl.psum)
                bj_stat0 = nl.load_transpose2d(b_j[a_off : a_off + TILE, 0:TILE_K])
                bi_mov0 = nl.load_transpose2d(b_i[b_off : b_off + TILE, 0:TILE_K])
                nisa.nc_matmul(dst=psum_tt, stationary=bj_stat0, moving=bi_mov0, accumulate=False)
                for k in nl.affine_range(N_K_TILES - 1):
                    k_off = (k + 1) * TILE_K
                    bj_stat = nl.load_transpose2d(b_j[a_off : a_off + TILE, k_off : k_off + TILE_K])
                    bi_mov = nl.load_transpose2d(b_i[b_off : b_off + TILE, k_off : k_off + TILE_K])
                    nisa.nc_matmul(dst=psum_tt, stationary=bj_stat, moving=bi_mov, accumulate=True)
                t_t_sbuf = nl.ndarray((TILE, TILE), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(src=psum_tt, dst=t_t_sbuf)

                # --- VE: energy = T * (2T - T_T) / denom, sum over b-strip ---
                # denom[a, b] = eo_sum - ev_vir_col[a] - ev_vir_row[b]
                #
                # NKI 0.3.0 MLIR verifier rejects arithmetic between tiles
                # with mismatched partition dims.  Broadcast all operands to
                # (TILE, TILE) first (same fix as _mp2_energy_kernel).
                eo_bc = nl.broadcast_to(eo_sum, (TILE, TILE))
                evc_bc = nl.broadcast_to(ev_col_a, (TILE, TILE))
                evr_bc = nl.broadcast_to(ev_row_b, (TILE, TILE))
                denom = nl.subtract(nl.subtract(eo_bc, evc_bc), evr_bc)

                two_t = nl.multiply(t_sbuf, 2.0)
                diff = nl.subtract(two_t, t_t_sbuf)
                numer = nl.multiply(t_sbuf, diff)
                energy_tile = nl.multiply(numer, nl.reciprocal(denom))

                # Sum over b-strip (free dim): (TILE, TILE) → (TILE, 1).
                b_partial = nl.sum(energy_tile, axis=1, keepdims=True)
                acc_b[0:TILE, b : b + 1] = b_partial

            # Sum over all b-strip columns (free dim): (TILE, N_B_TILES) → (TILE, 1).
            e_a = nl.sum(acc_b, axis=1, keepdims=True)
            nl.store(e_partial[a_off : a_off + TILE, 0:1], value=e_a)

        return e_partial

    @nki.jit
    def _batched_pair_kernel(B, eps_occ_row, eps_vir_col, eps_vir_row):
        """Batched DF-MP2 pair energy — one NEFF for all NOCC² pairs (#43).

        Eliminates the O(nocc²) × 100ms Neuron XLA per-dispatch overhead by
        computing all orbital-pair energies inside a single @nki.jit.

        B: (NOCC, NVIR_pad, NAUX_pad) — zero-padded to TILE multiples.
        eps_occ_row: (1, NOCC) — occupied orbital energies.
        eps_vir_col: (NVIR_pad, 1) — virtual energies, column orientation.
        eps_vir_row: (1, NVIR_pad) — virtual energies, row orientation.
        Returns: e_partial (TILE, NOCC²) — host calls .sum() for scalar.

        **Loop structure (5 levels of nl.affine_range):**
          i-loop  →  j-loop  →  a-strip  →  b-strip  →  k-tile (GEMM)
          acc_j (TILE, NOCC) batches j-partials per i-row before HBM store.
          acc_a (TILE, N_A) batches a-strip sums per j before j-slot write.
          acc_b (TILE, N_B) batches b-strip partials per a-strip.

        **3D indexing:** Spike A confirmed nl.load_transpose2d(B[i,...]) and
        nl.load_transpose2d(B[j,...]) compile and produce correct results when
        i, j are nl.affine_range loop variables.  Validated on trn1 2026-04-17.

        **NKI partition-axis rule:** no axis=0 reductions inside kernel.
        All reductions are free-dim (axis=1). Host does final .sum().

        **GEMM tile size:** TILE = TILE_K = 128 (nl.load_transpose2d limit on
        trn1). Output partition dim is therefore always 128.
        """
        NOCC = B.shape[0]
        NVIR = B.shape[1]  # NVIR_pad — multiple of TILE
        NAUX = B.shape[2]  # NAUX_pad — multiple of TILE_K

        TILE = 128
        TILE_K = 128
        N_A_TILES = NVIR // TILE
        N_B_TILES = NVIR // TILE
        N_K_TILES = NAUX // TILE_K

        # Output: (TILE, NOCC²).  Host .sum() gives total MP2 energy.
        e_partial = nl.ndarray((TILE, NOCC * NOCC), dtype=nl.float32, buffer=nl.shared_hbm)

        for i in nl.affine_range(NOCC):
            eps_i = nl.load(eps_occ_row[0:1, i : i + 1])  # (1, 1)

            # Batch all NOCC j-partials for this i-row before HBM store.
            acc_j = nl.zeros((TILE, NOCC), dtype=nl.float32, buffer=nl.sbuf)

            for j in nl.affine_range(NOCC):
                eps_j = nl.load(eps_occ_row[0:1, j : j + 1])  # (1, 1)
                eps_occ_sum = nl.add(eps_i, eps_j)  # (1, 1)

                # Batch all N_A_TILES a-strip partials before j-slot write.
                acc_a = nl.zeros((TILE, N_A_TILES), dtype=nl.float32, buffer=nl.sbuf)

                for a in nl.affine_range(N_A_TILES):
                    a_off = a * TILE
                    ev_col_a = nl.load(eps_vir_col[a_off : a_off + TILE, 0:1])  # (TILE, 1)

                    # Batch all N_B_TILES b-strip partials per a-strip.
                    acc_b = nl.zeros((TILE, N_B_TILES), dtype=nl.float32, buffer=nl.sbuf)

                    for b in nl.affine_range(N_B_TILES):
                        b_off = b * TILE
                        ev_row_b = nl.load(eps_vir_row[0:1, b_off : b_off + TILE])  # (1, TILE)

                        # GEMM 1: T[a_strip, b_strip] = B[i][a_strip,:] @ B[j][b_strip,:].T
                        # B[i, a_off:, k_off:] with affine_range vars i, a, k — 3D indexing.
                        # The first K step opens each accumulation group (trnsci#185).
                        psum_t = nl.ndarray((TILE, TILE), dtype=nl.float32, buffer=nl.psum)
                        bi_stat0 = nl.load_transpose2d(B[i, a_off : a_off + TILE, 0:TILE_K])
                        bj_mov0 = nl.load_transpose2d(B[j, b_off : b_off + TILE, 0:TILE_K])
                        nisa.nc_matmul(
                            dst=psum_t, stationary=bi_stat0, moving=bj_mov0, accumulate=False
                        )
                        for k in nl.affine_range(N_K_TILES - 1):
                            k_off = (k + 1) * TILE_K
                            bi_stat = nl.load_transpose2d(
                                B[i, a_off : a_off + TILE, k_off : k_off + TILE_K]
                            )  # (TILE_K, TILE)
                            bj_mov = nl.load_transpose2d(
                                B[j, b_off : b_off + TILE, k_off : k_off + TILE_K]
                            )  # (TILE_K, TILE)
                            nisa.nc_matmul(
                                dst=psum_t, stationary=bi_stat, moving=bj_mov, accumulate=True
                            )
                        t_sbuf = nl.ndarray((TILE, TILE), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_copy(src=psum_t, dst=t_sbuf)

                        # GEMM 2: T_T[a_strip,b_strip] = B[j][a_strip,:] @ B[i][b_strip,:].T
                        # T_T[a,b] = T[b,a] = (B[j] @ B[i].T)[a,b].
                        psum_tt = nl.ndarray((TILE, TILE), dtype=nl.float32, buffer=nl.psum)
                        bj_stat0 = nl.load_transpose2d(B[j, a_off : a_off + TILE, 0:TILE_K])
                        bi_mov0 = nl.load_transpose2d(B[i, b_off : b_off + TILE, 0:TILE_K])
                        nisa.nc_matmul(
                            dst=psum_tt, stationary=bj_stat0, moving=bi_mov0, accumulate=False
                        )
                        for k in nl.affine_range(N_K_TILES - 1):
                            k_off = (k + 1) * TILE_K
                            bj_stat = nl.load_transpose2d(
                                B[j, a_off : a_off + TILE, k_off : k_off + TILE_K]
                            )  # (TILE_K, TILE)
                            bi_mov = nl.load_transpose2d(
                                B[i, b_off : b_off + TILE, k_off : k_off + TILE_K]
                            )  # (TILE_K, TILE)
                            nisa.nc_matmul(
                                dst=psum_tt, stationary=bj_stat, moving=bi_mov, accumulate=True
                            )
                        t_t_sbuf = nl.ndarray((TILE, TILE), dtype=nl.float32, buffer=nl.sbuf)
                        nisa.tensor_copy(src=psum_tt, dst=t_t_sbuf)

                        # VE: energy = T * (2T - T_T) / denom, sum over b-strip.
                        eo_bc = nl.broadcast_to(eps_occ_sum, (TILE, TILE))
                        evc_bc = nl.broadcast_to(ev_col_a, (TILE, TILE))
                        evr_bc = nl.broadcast_to(ev_row_b, (TILE, TILE))
                        denom = nl.subtract(nl.subtract(eo_bc, evc_bc), evr_bc)
                        two_t = nl.multiply(t_sbuf, 2.0)
                        diff = nl.subtract(two_t, t_t_sbuf)
                        numer = nl.multiply(t_sbuf, diff)
                        energy_tile = nl.multiply(numer, nl.reciprocal(denom))
                        # Free-dim reduce: (TILE, TILE) → (TILE, 1).
                        b_partial = nl.sum(energy_tile, axis=1, keepdims=True)
                        acc_b[0:TILE, b : b + 1] = b_partial

                    # Free-dim reduce b-strips: (TILE, N_B_TILES) → (TILE, 1).
                    e_a = nl.sum(acc_b, axis=1, keepdims=True)
                    acc_a[0:TILE, a : a + 1] = e_a

                # Free-dim reduce a-strips: (TILE, N_A_TILES) → (TILE, 1).
                pair_energy = nl.sum(acc_a, axis=1, keepdims=True)
                acc_j[0:TILE, j : j + 1] = pair_energy

            # One HBM store for all NOCC j-partials in this i-row.
            nl.store(e_partial[0:TILE, i * NOCC : (i + 1) * NOCC], value=acc_j)

        return e_partial

    @nki.jit
    def _j_batched_kernel(b_i, B, eps_occ_i, eps_occ_row, eps_vir_col, eps_vir_row):
        """Chunked batched-pair kernel — one NEFF call per i-row (#46).

        Processes all NOCC j-pairs for a single occupied orbital i.
        The host Python loop iterates over i; all calls share the same
        input shapes → ONE NEFF compile, NOCC warm dispatches.

        b_i:         (NVIR_pad, NAUX_pad) — B[i] slice, 2D (stationary operand).
        B:           (NOCC, NVIR_pad, NAUX_pad) — full matrix (j-indexing inside).
        eps_occ_i:   (1, 1) — eo[i], pre-sliced on host.
        eps_occ_row: (1, NOCC) — all eo[j] values.
        eps_vir_col: (NVIR_pad, 1) — virtual energies, column layout.
        eps_vir_row: (1, NVIR_pad) — virtual energies, row layout.
        Returns: e_partial (TILE, NOCC) — host accumulates across i-rows.

        Loop structure (4 levels of nl.affine_range):
          j-loop → a-strip → b-strip → k-tile (GEMM)

        Differences from _batched_pair_kernel:
        - No outer i affine_range; i is resolved by the host.
        - b_i is 2D — simpler load_transpose2d indexing.
        - eps_occ_i is pre-sliced (1,1), not loaded from eps_occ_row inside kernel.
        - Output (TILE, NOCC) vs (TILE, NOCC²).
        - 3D indexing B[j, ...] with affine_range j — validated on trn1 (Spike A/B).
        """
        NOCC = B.shape[0]
        NVIR = b_i.shape[0]  # NVIR_pad
        NAUX = b_i.shape[1]  # NAUX_pad
        TILE = 128
        TILE_K = 128
        N_A_TILES = NVIR // TILE
        N_B_TILES = NVIR // TILE
        N_K_TILES = NAUX // TILE_K

        e_partial = nl.ndarray((TILE, NOCC), dtype=nl.float32, buffer=nl.shared_hbm)

        # Load eps_occ_i into SBUF explicitly so nl.add operates on SBUF
        # operands, not shared_hbm. Without this load the shared_hbm
        # annotation propagates through the NKI compute graph and corrupts
        # the PSUM allocation for psum_t, causing:
        #   tensor_copy src must be SBUF or PSUM, got shared_hbm
        eo_i = nl.load(eps_occ_i[0:1, 0:1])  # (1, 1), now SBUF-resident

        # Batch all NOCC j-partials before single HBM store.
        acc_j = nl.zeros((TILE, NOCC), dtype=nl.float32, buffer=nl.sbuf)

        for j in nl.affine_range(NOCC):
            eps_j = nl.load(eps_occ_row[0:1, j : j + 1])  # (1, 1)
            eps_occ_sum = nl.add(eo_i, eps_j)  # (1, 1)

            acc_a = nl.zeros((TILE, N_A_TILES), dtype=nl.float32, buffer=nl.sbuf)

            for a in nl.affine_range(N_A_TILES):
                a_off = a * TILE
                ev_col_a = nl.load(eps_vir_col[a_off : a_off + TILE, 0:1])  # (TILE, 1)
                acc_b = nl.zeros((TILE, N_B_TILES), dtype=nl.float32, buffer=nl.sbuf)

                for b in nl.affine_range(N_B_TILES):
                    b_off = b * TILE
                    ev_row_b = nl.load(eps_vir_row[0:1, b_off : b_off + TILE])  # (1, TILE)

                    # GEMM 1: T[a,b] = b_i[a_strip,:] @ B[j][b_strip,:].T
                    # The first K step opens each accumulation group (trnsci#185).
                    psum_t = nl.ndarray((TILE, TILE), dtype=nl.float32, buffer=nl.psum)
                    bi_stat0 = nl.load_transpose2d(b_i[a_off : a_off + TILE, 0:TILE_K])
                    bj_mov0 = nl.load_transpose2d(B[j, b_off : b_off + TILE, 0:TILE_K])
                    nisa.nc_matmul(
                        dst=psum_t, stationary=bi_stat0, moving=bj_mov0, accumulate=False
                    )
                    for k in nl.affine_range(N_K_TILES - 1):
                        k_off = (k + 1) * TILE_K
                        bi_stat = nl.load_transpose2d(
                            b_i[a_off : a_off + TILE, k_off : k_off + TILE_K]
                        )  # (TILE_K, TILE) — 2D indexing
                        bj_mov = nl.load_transpose2d(
                            B[j, b_off : b_off + TILE, k_off : k_off + TILE_K]
                        )  # (TILE_K, TILE) — 3D with affine_range j
                        nisa.nc_matmul(
                            dst=psum_t, stationary=bi_stat, moving=bj_mov, accumulate=True
                        )
                    t_sbuf = nl.ndarray((TILE, TILE), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_copy(src=psum_t, dst=t_sbuf)

                    # GEMM 2: T_T[a,b] = B[j][a_strip,:] @ b_i[b_strip,:].T
                    psum_tt = nl.ndarray((TILE, TILE), dtype=nl.float32, buffer=nl.psum)
                    bj_stat0 = nl.load_transpose2d(B[j, a_off : a_off + TILE, 0:TILE_K])
                    bi_mov0 = nl.load_transpose2d(b_i[b_off : b_off + TILE, 0:TILE_K])
                    nisa.nc_matmul(
                        dst=psum_tt, stationary=bj_stat0, moving=bi_mov0, accumulate=False
                    )
                    for k in nl.affine_range(N_K_TILES - 1):
                        k_off = (k + 1) * TILE_K
                        bj_stat = nl.load_transpose2d(
                            B[j, a_off : a_off + TILE, k_off : k_off + TILE_K]
                        )  # (TILE_K, TILE) — 3D with affine_range j
                        bi_mov = nl.load_transpose2d(
                            b_i[b_off : b_off + TILE, k_off : k_off + TILE_K]
                        )  # (TILE_K, TILE) — 2D indexing
                        nisa.nc_matmul(
                            dst=psum_tt, stationary=bj_stat, moving=bi_mov, accumulate=True
                        )
                    t_t_sbuf = nl.ndarray((TILE, TILE), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_copy(src=psum_tt, dst=t_t_sbuf)

                    # VE energy expression (identical to _batched_pair_kernel).
                    eo_bc = nl.broadcast_to(eps_occ_sum, (TILE, TILE))
                    evc_bc = nl.broadcast_to(ev_col_a, (TILE, TILE))
                    evr_bc = nl.broadcast_to(ev_row_b, (TILE, TILE))
                    denom = nl.subtract(nl.subtract(eo_bc, evc_bc), evr_bc)
                    two_t = nl.multiply(t_sbuf, 2.0)
                    diff = nl.subtract(two_t, t_t_sbuf)
                    numer = nl.multiply(t_sbuf, diff)
                    energy_tile = nl.multiply(numer, nl.reciprocal(denom))
                    b_partial = nl.sum(energy_tile, axis=1, keepdims=True)
                    acc_b[0:TILE, b : b + 1] = b_partial

                e_a = nl.sum(acc_b, axis=1, keepdims=True)
                acc_a[0:TILE, a : a + 1] = e_a

            pair_energy = nl.sum(acc_a, axis=1, keepdims=True)
            acc_j[0:TILE, j : j + 1] = pair_energy

        nl.store(e_partial[0:TILE, 0:NOCC], value=acc_j)
        return e_partial

    @nki.jit
    def _pair_energy_sym_kernel(bt_i, Bw, eps_occ_i, eps_occ_w, eps_vir_col, eps_vir_row):
        """DF-MP2 pair energies for one occupied row i over a window of j (native).

        Launched gridless. At LNC=2 (the Trn2 default) NKI traces it once per
        physical core of the logical core (`num_programs() == 2`) and each core
        takes half of the j window; at LNC=1 there is one program and it takes
        the whole window. The logical-core size comes from
        NEURON_LOGICAL_NC_CONFIG, so the same launch works at both (an explicit
        `kernel[2]` grid fails to compile at LNC=1 with NCC_EVRF066). The
        standalone GEMM kernels above run as one program, which is most of why
        aten `matmul` (which uses both cores) beats them.

        bt_i:        (NAUX, NVIR) = B[i].T, so Tensor Engine operands are plain
                     loads (no DMA transposes). Loaded into SBUF once per launch.
        Bw:          (ND, NAUX, NVIR) j window, B[j].T for j = i + d (mod nocc),
                     d = 0..ND-1. ND is even. Each B[j].T is loaded into SBUF once.
        eps_occ_i:   (1, 1). eps_occ_w: (1, ND), eps for the window.
        eps_vir_col: (NVIR, 1); eps_vir_row: (1, NVIR).
        NAUX and NVIR are multiples of 128 (zero padded by the host).

        Per pair, one GEMM fills T = B[i] B[j].T (NVIR x NVIR) in SBUF a 128-row
        strip at a time (fresh PSUM tile per output block, accumulate over K).
        T.T blocks come from Tensor Engine transposes of the SBUF-resident T, so
        the second GEMM of `_batched_pair_kernel` is gone. Returns per-partition
        partials (128, ND); the host weights each d (pair symmetry e_ij = e_ji)
        and sums.
        """
        ND = Bw.shape[0]
        NAUX = Bw.shape[1]
        NVIR = Bw.shape[2]
        TILE = 128
        TN = 512 if NVIR % 512 == 0 else 128
        NA = NVIR // TILE
        NB = NVIR // TN
        NK = NAUX // TILE
        n_prog = nl.num_programs() if nl.program_ndim() > 0 else 1
        if ND % n_prog != 0:  # ND is even, so this only guards n_prog > 2
            n_prog = 1
        pid = nl.program_id(0) if n_prog > 1 else 0
        NJ = ND // n_prog
        e_partial = nl.ndarray((TILE, ND), dtype=nl.float32, buffer=nl.shared_hbm)
        eps_i = nl.load(eps_occ_i[0:1, 0:1])
        ev_row = nl.load(eps_vir_row[0:1, 0:NVIR])
        bi_sb = nl.ndarray((TILE, NK * NVIR), dtype=nl.float32, buffer=nl.sbuf)
        for k in nl.affine_range(NK):
            bi_sb[0:TILE, k * NVIR : (k + 1) * NVIR] = nl.load(
                bt_i[k * TILE : (k + 1) * TILE, 0:NVIR]
            )
        acc_j = nl.zeros((TILE, NJ), dtype=nl.float32, buffer=nl.sbuf)
        for jj in nl.affine_range(NJ):
            j = pid * NJ + jj
            eps_j = nl.load(eps_occ_w[0:1, j : j + 1])
            eo = nl.add(eps_i, eps_j)
            bj_sb = nl.ndarray((TILE, NK * NVIR), dtype=nl.float32, buffer=nl.sbuf)
            for k in nl.affine_range(NK):
                bj_sb[0:TILE, k * NVIR : (k + 1) * NVIR] = nl.load(
                    Bw[j, k * TILE : (k + 1) * TILE, 0:NVIR]
                )
            t_all = nl.ndarray((TILE, NA * NVIR), dtype=nl.float32, buffer=nl.sbuf)
            for a in nl.affine_range(NA):
                a_off = a * TILE
                for b in nl.affine_range(NB):
                    b_off = b * TN
                    # K tile 0 opens the accumulation group (trnsci#185).
                    pt = nl.ndarray((TILE, TN), dtype=nl.float32, buffer=nl.psum)
                    nisa.nc_matmul(
                        dst=pt,
                        stationary=bi_sb[0:TILE, a_off : a_off + TILE],
                        moving=bj_sb[0:TILE, b_off : b_off + TN],
                        accumulate=False,
                    )
                    for k in nl.affine_range(NK - 1):
                        k_off = (k + 1) * NVIR
                        nisa.nc_matmul(
                            dst=pt,
                            stationary=bi_sb[0:TILE, k_off + a_off : k_off + a_off + TILE],
                            moving=bj_sb[0:TILE, k_off + b_off : k_off + b_off + TN],
                            accumulate=True,
                        )
                    nisa.tensor_copy(
                        src=pt, dst=t_all[0:TILE, a * NVIR + b_off : a * NVIR + b_off + TN]
                    )
            acc_ab = nl.zeros((TILE, NA * NA), dtype=nl.float32, buffer=nl.sbuf)
            for a in nl.affine_range(NA):
                a_off = a * TILE
                ev_a = nl.load(eps_vir_col[a_off : a_off + TILE, 0:1])
                for b in nl.affine_range(NA):
                    b_off = b * TILE
                    # T.T[a-strip, b-strip] = (T[b-strip, a-strip]).T
                    ptt = nl.ndarray((TILE, TILE), dtype=nl.float32, buffer=nl.psum)
                    nisa.nc_transpose(
                        dst=ptt, data=t_all[0:TILE, b * NVIR + a_off : b * NVIR + a_off + TILE]
                    )
                    tt = nl.ndarray((TILE, TILE), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_copy(src=ptt, dst=tt)
                    t = t_all[0:TILE, a * NVIR + b_off : a * NVIR + b_off + TILE]
                    denom = nl.subtract(
                        nl.subtract(
                            nl.broadcast_to(eo, (TILE, TILE)), nl.broadcast_to(ev_a, (TILE, TILE))
                        ),
                        nl.broadcast_to(ev_row[0:1, b_off : b_off + TILE], (TILE, TILE)),
                    )
                    num = nl.multiply(t, nl.subtract(nl.multiply(t, 2.0), tt))
                    term = nl.multiply(num, nl.reciprocal(denom))
                    acc_ab[0:TILE, a * NA + b : a * NA + b + 1] = nl.sum(
                        term, axis=1, keepdims=True
                    )
            acc_j[0:TILE, jj : jj + 1] = nl.sum(acc_ab, axis=1, keepdims=True)
        nl.store(e_partial[0:TILE, pid * NJ : pid * NJ + NJ], value=acc_j)
        return e_partial
