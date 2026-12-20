"""
Native TorchNeuron registration of the trnblas NKI kernels.

On the TorchNeuron lineage (Neuron SDK 2.33+, torch-neuronx 2.14,
PyTorch 2.14, Trn2/Trn3), Trainium is a native PyTorch `neuron` device
and an `@nki.jit` kernel is exposed to PyTorch as a custom operator via
`torch_neuronx.nki_op`. Each wrapper below calls an existing kernel from
`dispatch.py` unchanged; the op schema is inferred from the annotations.

Importing this module registers the ops, so `dispatch.py` imports it only
after selecting the native path. CPU-only installs and the Trn1 / XLA
lineage (whose `torch_neuronx` has no `nki_op`) never load it.

This module deliberately does not use `from __future__ import annotations`:
`nki_op` builds the op schema from the live annotation objects.

The kernels are looked up on `dispatch` at call time rather than imported
by name, so registration itself does not trace or compile anything; the
first call per input shape does.
"""

import torch
from torch_neuronx import nki_op

from . import allocator as _alloc
from . import dispatch as _d

# Fake (meta) implementations: output shape/dtype only, no kernel trace.
# Used by torch.compile tracing and for meta-device inputs. Each mirrors the
# `nl.ndarray(..., buffer=nl.shared_hbm)` the kernel returns.

_PAIR_TILE = 128  # output partition dim of the pair-energy kernels


def _fake_gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return a.new_empty((a.shape[0], b.shape[1]))


def _mp2_p_tile(nvir: int) -> int:
    # Largest divisor of NVIR under the 128-partition limit (as in the kernel).
    p = min(nvir, 128)
    while nvir % p != 0:
        p -= 1
    return p


# ── GEMM: one op per tile-config kernel, plus the ragged-edge kernel ─────────


def _register_gemm(tile: tuple) -> object:
    name = _d._gemm_op_name(*tile)

    def gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return _alloc.run(_d._gemm_kernel_registry[tile], a, b)

    gemm.__name__ = name
    return nki_op(f"trnblas::{name}", gemm, mutates_args={}, fake_fn=_fake_gemm)


@nki_op("trnblas::gemm_ragged", mutates_args={}, fake_fn=_fake_gemm)
def gemm_ragged(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return _alloc.run(_d._gemm_kernel_ragged, a, b)


@nki_op("trnblas::gemm_lnc", mutates_args={}, fake_fn=_fake_gemm)
def gemm_lnc(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    # Gridless LNC-split GEMM (#79): one program per physical core at LNC=2.
    return _alloc.run(_d._gemm_lnc_kernel, a, b)


@nki_op(
    "trnblas::gemm_lnc_tn",
    mutates_args={},
    fake_fn=lambda at, b: at.new_empty((at.shape[1], b.shape[1])),
)
def gemm_lnc_tn(at: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return _alloc.run(_d._gemm_lnc_tn_kernel, at, b)


# ── fp64-class Ozaki GEMM (#22) ──────────────────────────────────────────────


@nki_op(
    "trnblas::ozaki_gemm",
    mutates_args={},
    fake_fn=lambda at, b: at.new_empty((2, at.shape[2], b.shape[2]), dtype=torch.float32),
)
def ozaki_gemm(at: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    # Gridless: at LNC=2 the two programs split the M tiles by program_id.
    return _alloc.run(_d._ozaki_gemm_kernel, at, b)


def _fake_ozaki_gemm(at, b):
    return at.new_empty((2, at.shape[2], b.shape[2]), dtype=torch.float32)


# The kernel's slice-load variants (#182, TRNBLAS_OZAKI_GEMM_LOADS): same bits.
@nki_op("trnblas::ozaki_gemm_auto", mutates_args={}, fake_fn=_fake_ozaki_gemm)
def ozaki_gemm_auto(at: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return _alloc.run(_d._ozaki_gemm_auto_kernel, at, b)


@nki_op("trnblas::ozaki_gemm_tile", mutates_args={}, fake_fn=_fake_ozaki_gemm)
def ozaki_gemm_tile(at: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return _alloc.run(_d._ozaki_gemm_tile_kernel, at, b)


# The 0.20.0 schedule (#192, TRNBLAS_OZAKI_DIAG_PASS=1): other bits at Kp >= 4096.
@nki_op("trnblas::ozaki_gemm_dp1", mutates_args={}, fake_fn=_fake_ozaki_gemm)
def ozaki_gemm_dp1(at: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return _alloc.run(_d._ozaki_gemm_dp1_kernel, at, b)


@nki_op("trnblas::ozaki_gemm_auto_dp1", mutates_args={}, fake_fn=_fake_ozaki_gemm)
def ozaki_gemm_auto_dp1(at: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return _alloc.run(_d._ozaki_gemm_auto_dp1_kernel, at, b)


@nki_op("trnblas::ozaki_gemm_tile_dp1", mutates_args={}, fake_fn=_fake_ozaki_gemm)
def ozaki_gemm_tile_dp1(at: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return _alloc.run(_d._ozaki_gemm_tile_dp1_kernel, at, b)


@nki_op(
    "trnblas::ozaki_emax",
    mutates_args={},
    fake_fn=lambda xw: xw.new_empty((xw.shape[0], 1), dtype=torch.float32),
)
def ozaki_emax(xw: torch.Tensor) -> torch.Tensor:
    return _alloc.run(_d._ozaki_emax_kernel, xw)


def _ozaki_split_fake(xw, rcs):
    rp = -(-xw.shape[0] // 128) * 128
    cp = -(-(xw.shape[1] // 2) // 128) * 128
    return xw.new_empty((rcs.shape[1], rp, cp), dtype=torch.bfloat16)


@nki_op("trnblas::ozaki_split", mutates_args={}, fake_fn=_ozaki_split_fake)
def ozaki_split(xw: torch.Tensor, rcs: torch.Tensor) -> torch.Tensor:
    # Gridless: at LNC=2 the two programs split the row tiles by program_id.
    return _alloc.run(_d._ozaki_split_kernel, xw, rcs)


@nki_op(
    "trnblas::ozaki_emax_col",
    mutates_args={},
    fake_fn=lambda xw: xw.new_empty((1, xw.shape[1] // 2), dtype=torch.float32),
)
def ozaki_emax_col(xw: torch.Tensor) -> torch.Tensor:
    return _alloc.run(_d._ozaki_emax_col_kernel, xw)


def _ozaki_split_col_fake(xw, rcs):
    rp = -(-xw.shape[0] // 128) * 128
    cp = -(-(xw.shape[1] // 2) // 128) * 128
    return xw.new_empty((rcs.shape[0], rp, cp), dtype=torch.bfloat16)


@nki_op("trnblas::ozaki_split_col", mutates_args={}, fake_fn=_ozaki_split_col_fake)
def ozaki_split_col(xw: torch.Tensor, rcs: torch.Tensor) -> torch.Tensor:
    # Gridless: at LNC=2 the two programs split the column tiles by program_id.
    return _alloc.run(_d._ozaki_split_col_kernel, xw, rcs)


# The 0.19.1 split kernels, all on VectorE (TRNBLAS_OZAKI_SPLIT_ENGINES=vector).
@nki_op("trnblas::ozaki_split_vec", mutates_args={}, fake_fn=_ozaki_split_fake)
def ozaki_split_vec(xw: torch.Tensor, rcs: torch.Tensor) -> torch.Tensor:
    return _alloc.run(_d._ozaki_split_vec_kernel, xw, rcs)


@nki_op("trnblas::ozaki_split_col_vec", mutates_args={}, fake_fn=_ozaki_split_col_fake)
def ozaki_split_col_vec(xw: torch.Tensor, rcs: torch.Tensor) -> torch.Tensor:
    return _alloc.run(_d._ozaki_split_col_vec_kernel, xw, rcs)


# ── Ozaki II prototype (#132) ────────────────────────────────────────────────
# One residue-GEMM op and one device-CRT op per moduli family; the kernels
# live in `ozaki2_kernels.py`.


def _register_ozaki2(fam: str):
    from .. import ozaki2 as _o2
    from . import ozaki2_kernels as _k2

    def gemm(at: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return _alloc.run(_k2.GEMM_KERNELS[fam], at, b)

    def crt(res: torch.Tensor) -> torch.Tensor:
        return _alloc.run(_k2.CRT_KERNELS[fam], res)

    def fused(at: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return _alloc.run(_k2.FUSED_KERNELS[fam], at, b)

    def gemm_fake(at, b):
        return at.new_empty((at.shape[0], at.shape[2], b.shape[2]), dtype=torch.float32)

    def crt_fake(res):
        keep = _o2.crt(fam, res.shape[0]).keep
        return res.new_empty((keep, res.shape[1], res.shape[2]), dtype=torch.float32)

    def fused_fake(at, b):
        keep = _o2.crt(fam, at.shape[0]).keep
        return at.new_empty((keep, at.shape[2], b.shape[2]), dtype=torch.float32)

    gemm.__name__, crt.__name__ = f"ozaki2_gemm_{fam}", f"ozaki2_crt_{fam}"
    fused.__name__ = f"ozaki2_fused_{fam}"
    return {
        gemm.__name__: nki_op(
            f"trnblas::{gemm.__name__}", gemm, mutates_args={}, fake_fn=gemm_fake
        ),
        crt.__name__: nki_op(f"trnblas::{crt.__name__}", crt, mutates_args={}, fake_fn=crt_fake),
        fused.__name__: nki_op(
            f"trnblas::{fused.__name__}", fused, mutates_args={}, fake_fn=fused_fake
        ),
    }


# ── SYRK ─────────────────────────────────────────────────────────────────────


@nki_op(
    "trnblas::syrk",
    mutates_args={},
    fake_fn=lambda a: a.new_empty((a.shape[0], a.shape[0])),
)
def syrk(a: torch.Tensor) -> torch.Tensor:
    return _alloc.run(_d._syrk_kernel, a)


# ── DF-MP2 energy kernels ────────────────────────────────────────────────────


@nki_op(
    "trnblas::mp2_energy",
    mutates_args={},
    fake_fn=lambda t_flat, eps_occ_chunk, eps_occ_full, eps_vir_col, eps_vir_row: t_flat.new_empty(
        (
            _mp2_p_tile(eps_vir_row.shape[1]),
            eps_occ_chunk.shape[1] * eps_occ_full.shape[1],
        ),
        dtype=torch.float32,
    ),
)
def mp2_energy(
    t_flat: torch.Tensor,
    eps_occ_chunk: torch.Tensor,
    eps_occ_full: torch.Tensor,
    eps_vir_col: torch.Tensor,
    eps_vir_row: torch.Tensor,
) -> torch.Tensor:
    return _alloc.run(
        _d._mp2_energy_kernel, t_flat, eps_occ_chunk, eps_occ_full, eps_vir_col, eps_vir_row
    )


@nki_op(
    "trnblas::fused_gemm_energy",
    mutates_args={},
    fake_fn=lambda b_i, b_j, eps_occ_sum, eps_vir_col, eps_vir_row: b_i.new_empty(
        (b_i.shape[0], 1), dtype=torch.float32
    ),
)
def fused_gemm_energy(
    b_i: torch.Tensor,
    b_j: torch.Tensor,
    eps_occ_sum: torch.Tensor,
    eps_vir_col: torch.Tensor,
    eps_vir_row: torch.Tensor,
) -> torch.Tensor:
    return _alloc.run(_d._fused_gemm_energy_kernel, b_i, b_j, eps_occ_sum, eps_vir_col, eps_vir_row)


@nki_op(
    "trnblas::batched_pair",
    mutates_args={},
    fake_fn=lambda B, eps_occ_row, eps_vir_col, eps_vir_row: B.new_empty(
        (_PAIR_TILE, B.shape[0] * B.shape[0]), dtype=torch.float32
    ),
)
def batched_pair(
    B: torch.Tensor,
    eps_occ_row: torch.Tensor,
    eps_vir_col: torch.Tensor,
    eps_vir_row: torch.Tensor,
) -> torch.Tensor:
    return _alloc.run(_d._batched_pair_kernel, B, eps_occ_row, eps_vir_col, eps_vir_row)


@nki_op(
    "trnblas::j_batched",
    mutates_args={},
    fake_fn=lambda b_i, B, eps_occ_i, eps_occ_row, eps_vir_col, eps_vir_row: B.new_empty(
        (_PAIR_TILE, B.shape[0]), dtype=torch.float32
    ),
)
def j_batched(
    b_i: torch.Tensor,
    B: torch.Tensor,
    eps_occ_i: torch.Tensor,
    eps_occ_row: torch.Tensor,
    eps_vir_col: torch.Tensor,
    eps_vir_row: torch.Tensor,
) -> torch.Tensor:
    return _alloc.run(
        _d._j_batched_kernel, b_i, B, eps_occ_i, eps_occ_row, eps_vir_col, eps_vir_row
    )


@nki_op(
    "trnblas::pair_energy_sym",
    mutates_args={},
    fake_fn=lambda bt_i, Bw, eps_occ_i, eps_occ_w, eps_vir_col, eps_vir_row: Bw.new_empty(
        (_PAIR_TILE, Bw.shape[0]), dtype=torch.float32
    ),
)
def pair_energy_sym(
    bt_i: torch.Tensor,
    Bw: torch.Tensor,
    eps_occ_i: torch.Tensor,
    eps_occ_w: torch.Tensor,
    eps_vir_col: torch.Tensor,
    eps_vir_row: torch.Tensor,
) -> torch.Tensor:
    # Gridless: at LNC=2 NKI runs one program per physical core and the kernel
    # splits the j window by program_id; at LNC=1 one program does it all.
    # (`kernel[2]` fails to compile at LNC=1: NCC_EVRF066.)
    return _alloc.run(
        _d._pair_energy_sym_kernel, bt_i, Bw, eps_occ_i, eps_occ_w, eps_vir_col, eps_vir_row
    )


# Keyed by the short op name used in `dispatch._launch` / `_call_kernel`.
OPS = {
    **{_d._gemm_op_name(*tile): _register_gemm(tile) for tile in _d._TILE_CANDIDATES},
    "gemm_ragged": gemm_ragged,
    "gemm_lnc": gemm_lnc,
    "gemm_lnc_tn": gemm_lnc_tn,
    "syrk": syrk,
    "mp2_energy": mp2_energy,
    "fused_gemm_energy": fused_gemm_energy,
    "batched_pair": batched_pair,
    "j_batched": j_batched,
    "pair_energy_sym": pair_energy_sym,
    "ozaki_gemm": ozaki_gemm,
    "ozaki_gemm_auto": ozaki_gemm_auto,
    "ozaki_gemm_tile": ozaki_gemm_tile,
    "ozaki_gemm_dp1": ozaki_gemm_dp1,
    "ozaki_gemm_auto_dp1": ozaki_gemm_auto_dp1,
    "ozaki_gemm_tile_dp1": ozaki_gemm_tile_dp1,
    "ozaki_emax": ozaki_emax,
    "ozaki_split": ozaki_split,
    "ozaki_emax_col": ozaki_emax_col,
    "ozaki_split_col": ozaki_split_col,
    "ozaki_split_vec": ozaki_split_vec,
    "ozaki_split_col_vec": ozaki_split_col_vec,
    **{k: v for fam in ("b7", "b8", "b9") for k, v in _register_ozaki2(fam).items()},
}


def _dtype_checked(name: str, op):
    """`op` behind the operand-dtype check of `dispatch._KERNEL_DTYPES[name]`.

    Every caller of a `trnblas::` op (`_call_kernel`, and the direct callers
    in `_nki_pair_energy_sym_impl` / `multicore.sym_rows`) gets this wrapper,
    so a float64, integer, bool or complex tensor never reaches a kernel
    (TypeError naming the op and dtypes; trnsci/trnsci#35).
    """

    def checked(*args):
        _d._check_kernel_operands(name, *args)
        return op(*args)

    checked.__name__ = name
    checked.op = op
    return checked


OPS = {name: _dtype_checked(name, op) for name, op in OPS.items()}
