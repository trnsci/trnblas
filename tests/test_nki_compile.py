"""CPU compile check: every NKI kernel lowers to MLIR that passes verification.

`nki.simulate` does not run the MLIR verifier, so a kernel can pass every
simulator test and still fail to compile for hardware (trnsci/trnrand#56 was
such a case). This module runs the NKI frontend (trace -> MLIR -> verify) on
CPU for every trnblas kernel, for trn1 and trn2. It needs `nki` but no
Neuron device and no `neuronx-cc`; it does not run the backend compiler, so
it cannot catch errors raised after MLIR generation.

The same kernels serve the XLA and native TorchNeuron dispatch paths, so one
check covers both.
"""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.nki_simulator

from trnblas.nki.dispatch import _TILE_CANDIDATES, HAS_NKI  # noqa: E402

try:
    from nki.compiler.frontend import FrontendKind, source_to_mlir
except ImportError:
    source_to_mlir = None


def _f32(*shape):
    return np.zeros(shape, dtype=np.float32)


def _i32(*shape):
    return np.zeros(shape, dtype=np.int32)


def _bf16(*shape):
    import ml_dtypes

    return np.zeros(shape, dtype=ml_dtypes.bfloat16)


def _eps_vir(nvir):
    # Non-zero so the reciprocal in the energy kernels is traced on real values.
    return np.full((nvir, 1), -1.0, np.float32), np.full((1, nvir), -1.0, np.float32)


def _mp2_inputs():
    ic, nocc, nvir = 2, 2, 128
    ev_col, ev_row = _eps_vir(nvir)
    return (
        _f32(ic * nvir, nocc * nvir),
        np.full((1, ic), -0.5, np.float32),
        np.full((1, nocc), -0.5, np.float32),
        ev_col,
        ev_row,
    )


def _fused_inputs():
    ev_col, ev_row = _eps_vir(128)
    return (_f32(128, 128), _f32(128, 128), np.full((1, 1), -1.0, np.float32), ev_col, ev_row)


def _batched_pair_inputs():
    nocc = 2
    ev_col, ev_row = _eps_vir(128)
    return (_f32(nocc, 128, 128), np.full((1, nocc), -0.5, np.float32), ev_col, ev_row)


def _j_batched_inputs():
    nocc = 2
    ev_col, ev_row = _eps_vir(128)
    return (
        _f32(128, 128),
        _f32(nocc, 128, 128),
        np.full((1, 1), -0.5, np.float32),
        np.full((1, nocc), -0.5, np.float32),
        ev_col,
        ev_row,
    )


def _pair_sym_inputs():
    nd = 4
    ev_col, ev_row = _eps_vir(256)
    return (
        _f32(256, 256),
        _f32(nd, 256, 256),
        np.full((1, 1), -0.5, np.float32),
        np.full((1, nd), -0.5, np.float32),
        ev_col,
        ev_row,
    )


# kernel id -> (kernel lookup on dispatch, example inputs matching the host wrappers)
_SPLIT_COL_CS = (8, 520, 1000, 1024, 1030, 1206, 1536, 2047)
_SPLIT_ROW_CS = (8, 520, 1030, 1206)

_KERNELS = {
    **{
        f"gemm_{tm}_{tk}_{tn}": (
            lambda d, t=(tm, tk, tn): d._get_gemm_kernel(*t),
            lambda: (_f32(256, 256), _f32(256, 1024)),
        )
        for tm, tk, tn in _TILE_CANDIDATES
    },
    # One K tile: the PSUM group is opened by the peeled first K step alone
    # (trnsci#185), and the accumulate loop has no trips.
    **{
        f"gemm_{tm}_{tk}_{tn}_one_k_tile": (
            lambda d, t=(tm, tk, tn): d._get_gemm_kernel(*t),
            lambda: (_f32(256, 128), _f32(128, 1024)),
        )
        for tm, tk, tn in _TILE_CANDIDATES
    },
    # Every remainder branch (M, K and N edge tiles plus the corner).
    "gemm_ragged": (lambda d: d._gemm_kernel_ragged, lambda: (_f32(300, 200), _f32(200, 600))),
    "gemm_ragged_small": (lambda d: d._gemm_kernel_ragged, lambda: (_f32(1, 1), _f32(1, 1))),
    # LNC-split GEMM (#79): M, N and K remainders, the row split (M >= 256)
    # and the column split (small M), from row-major A and from A^T.
    "gemm_lnc": (lambda d: d._gemm_lnc_kernel, lambda: (_f32(301, 200), _f32(200, 613))),
    "gemm_lnc_small_m": (lambda d: d._gemm_lnc_kernel, lambda: (_f32(17, 130), _f32(130, 2051))),
    "gemm_lnc_tn": (lambda d: d._gemm_lnc_tn_kernel, lambda: (_f32(200, 301), _f32(200, 613))),
    "gemm_lnc_tn_small_m": (
        lambda d: d._gemm_lnc_tn_kernel,
        lambda: (_f32(130, 17), _f32(130, 2051)),
    ),
    "gemm_lnc_tiny": (lambda d: d._gemm_lnc_kernel, lambda: (_f32(1, 1), _f32(1, 1))),
    "syrk": (lambda d: d._syrk_kernel, lambda: (_f32(256, 128),)),
    "mp2_energy": (lambda d: d._mp2_energy_kernel, _mp2_inputs),
    "fused_gemm_energy": (lambda d: d._fused_gemm_energy_kernel, _fused_inputs),
    "batched_pair": (lambda d: d._batched_pair_kernel, _batched_pair_inputs),
    "j_batched": (lambda d: d._j_batched_kernel, _j_batched_inputs),
    "pair_energy_sym": (lambda d: d._pair_energy_sym_kernel, _pair_sym_inputs),
    # Ozaki fp64-class GEMM (#22): an odd M-tile count (the LNC halves share
    # the middle tile), N super-tiles plus a tail, K groups that span pairs
    # (KT = 33), k = 8; a single tile; and K across several 4096-term groups.
    "ozaki_gemm": (
        lambda d: d._ozaki_gemm_kernel,
        lambda: (_bf16(8, 33 * 128, 384), _bf16(8, 33 * 128, 1300)),
    ),
    "ozaki_gemm_tiny": (
        lambda d: d._ozaki_gemm_kernel,
        lambda: (_bf16(1, 128, 128), _bf16(1, 128, 1)),
    ),
    # Two M tiles: at LNC=2 the programs split the columns (narrow-N C^T launches).
    "ozaki_gemm_col_split": (
        lambda d: d._ozaki_gemm_kernel,
        lambda: (_bf16(8, 66 * 128, 256), _bf16(8, 66 * 128, 1023)),
    ),
    "ozaki_gemm_long_k": (
        lambda d: d._ozaki_gemm_kernel,
        lambda: (_bf16(3, 9000 // 128 * 128 + 128, 256), _bf16(3, 9000 // 128 * 128 + 128, 241)),
    ),
    # Slice loads (#182): both operands' slices kept across pairs (small K,
    # two N tiles per program), a's kept and b's streamed (TM = 2, W = 1024
    # at LNC=1), and the other two load variants on the first shape.
    "ozaki_gemm_kept": (
        lambda d: d._ozaki_gemm_kernel,
        lambda: (_bf16(8, 512, 128), _bf16(8, 512, 4096)),
    ),
    "ozaki_gemm_a_kept": (
        lambda d: d._ozaki_gemm_kernel,
        lambda: (_bf16(8, 1024, 256), _bf16(8, 1024, 1024)),
    ),
    "ozaki_gemm_auto": (
        lambda d: d._ozaki_gemm_auto_kernel,
        lambda: (_bf16(8, 33 * 128, 384), _bf16(8, 33 * 128, 1300)),
    ),
    "ozaki_gemm_tile": (
        lambda d: d._ozaki_gemm_tile_kernel,
        lambda: (_bf16(8, 33 * 128, 384), _bf16(8, 33 * 128, 1300)),
    ),
    # The pass schedule (#192) is the default kernels' at KT >= 32, so the
    # KT 33 / 66 / 71 entries above trace it. Its 0.20.0-schedule twins
    # (TRNBLAS_OZAKI_DIAG_PASS=1) on the KT = 33 shape; the DF-SCF K launch
    # structure at KT = 66 (one TM 2, 490-wide tile per LNC=2 program, pass
    # chunks 8 / 8 / 16 / 32 and short last chunks); an odd slice count (the
    # lone (0,) pass) with TM 2 + TM 1 blocks and two sub-tiles.
    **{
        f"ozaki_gemm{v}_dp1": (
            lambda d, v=v: getattr(d, f"_ozaki_gemm{v}_dp1_kernel"),
            lambda: (_bf16(8, 33 * 128, 384), _bf16(8, 33 * 128, 1300)),
        )
        for v in ("", "_auto", "_tile")
    },
    "ozaki_gemm_pass_k_a20": (
        lambda d: d._ozaki_gemm_kernel,
        lambda: (_bf16(8, 66 * 128, 512), _bf16(8, 66 * 128, 490)),
    ),
    "ozaki_gemm_pass_odd_k": (
        lambda d: d._ozaki_gemm_kernel,
        lambda: (_bf16(7, 40 * 128, 384), _bf16(7, 40 * 128, 700)),
    ),
    # Device split (#123): full and partial row tiles (odd count: the LNC
    # halves share the middle one) and column tiles, k = 8 (3 chunks, no
    # rest field) and k = 3, 12 (rest fields); a single partial tile.
    "ozaki_emax": (lambda d: d._ozaki_emax_kernel, lambda: (_i32(3 * 128 + 5, 2 * 2100),)),
    "ozaki_emax_col": (lambda d: d._ozaki_emax_col_kernel, lambda: (_i32(300, 2 * 1100),)),
    "ozaki_split": (
        lambda d: d._ozaki_split_kernel,
        lambda: (_i32(3 * 128 + 5, 2 * 1100), _f32(4 * 128, 8)),
    ),
    "ozaki_split_k3": (lambda d: d._ozaki_split_kernel, lambda: (_i32(130, 2 * 600), _f32(256, 3))),
    "ozaki_split_tiny": (lambda d: d._ozaki_split_kernel, lambda: (_i32(1, 2), _f32(128, 1))),
    "ozaki_split_col": (
        lambda d: d._ozaki_split_col_kernel,
        lambda: (_i32(300, 2 * 1100), _f32(12, 1152)),
    ),
    "ozaki_split_col_narrow": (
        lambda d: d._ozaki_split_col_kernel,
        lambda: (_i32(8400, 2 * 241), _f32(8, 256)),
    ),
    # The 0.19.1 split kernels, all on VectorE (TRNBLAS_OZAKI_SPLIT_ENGINES=vector).
    "ozaki_split_vec": (
        lambda d: d._ozaki_split_vec_kernel,
        lambda: (_i32(3 * 128 + 5, 2 * 1100), _f32(4 * 128, 8)),
    ),
    "ozaki_split_col_vec": (
        lambda d: d._ozaki_split_col_vec_kernel,
        lambda: (_i32(300, 2 * 1100), _f32(12, 1152)),
    ),
    # The split-col program split by C (#166, #168): one partial column tile
    # (C=8); one full tile and a tail (520, 1000); two full tiles (1024), and
    # a tail (1030, 1206); three, an odd count (1536), and a tail (2047). An
    # odd row-tile count and a row tail.
    **{
        f"ozaki_split_col_c{c}": (
            lambda d: d._ozaki_split_col_kernel,
            lambda c=c: (_i32(3 * 128 + 5, 2 * c), _f32(8, -(-c // 128) * 128)),
        )
        for c in _SPLIT_COL_CS
    },
    # The per-row split's column tail at its stored width (#170): one
    # partial column tile (C=8), one full tile and a tail (520), two full
    # tiles and a tail (1030, 1206). An odd row-tile count and a row tail.
    **{
        f"ozaki_split_row_c{c}": (
            lambda d: d._ozaki_split_kernel,
            lambda c=c: (_i32(3 * 128 + 5, 2 * c), _f32(4 * 128, 8)),
        )
        for c in _SPLIT_ROW_CS
    },
    # Ozaki II prototype (#132): every family; K over several groups plus a
    # remainder, an odd M-tile count, an N tail; two M tiles (column split);
    # one tile. The CRT at 16 / 14 / 12 moduli with an N tail, and tiny.
    **{
        f"ozaki2_gemm_{f}{tag}": (
            lambda d, f=f: _k2().GEMM_KERNELS[f],
            lambda f=f, s=s: (_bf16(s[0], s[1], s[2]), _bf16(s[0], s[1], s[3])),
        )
        for f, kt in (("b7", 32), ("b8", 8), ("b9", 2))
        for tag, s in (
            ("", (3, (2 * kt + 1) * 128, 384, 1300)),
            ("_col_split", (2, 3 * 128, 256, 1023)),
            ("_tiny", (2, 128, 128, 1)),
        )
    },
    **{
        f"ozaki2_crt_{f}{tag}": (
            lambda d, f=f: _k2().CRT_KERNELS[f],
            lambda s=s: (_f32(*s),),
        )
        for f, n in (("b7", 16), ("b8", 14), ("b9", 12))
        for tag, s in (("", (n, 384, 1300)), ("_tiny", (2, 128, 1)))
    },
    # fused residue GEMM + CRT: the largest CRT state per tile (b7 at 28
    # moduli, 4 PSUM sub-tiles), K over groups plus a remainder, a column
    # split and a tail.
    **{
        f"ozaki2_fused_{f}{tag}": (
            lambda d, f=f: _k2().FUSED_KERNELS[f],
            lambda s=s: (_bf16(s[0], s[1], s[2]), _bf16(s[0], s[1], s[3])),
        )
        for f, kt in (("b7", 32), ("b8", 8), ("b9", 2))
        for tag, s in (
            ("", (17, (kt + 1) * 128, 384, 1300)),
            ("_n28", (28, 128, 256, 1024)),
            ("_col_split", (3, 3 * 128, 256, 1023)),
        )
    },
}


def _k2():
    from trnblas.nki import ozaki2_kernels

    return ozaki2_kernels


# Native-only kernels that split work across the cores of an LNC=2 logical
# core by program_id (and degrade to one program at LNC=1): verified on trn2
# at both lnc=1 and lnc=2, the only target they are dispatched on.
_LNC2 = {
    "pair_energy_sym",
    "gemm_lnc",
    "gemm_lnc_small_m",
    "gemm_lnc_tn",
    "gemm_lnc_tn_small_m",
    "gemm_lnc_tiny",
    "ozaki_gemm",
    "ozaki_gemm_tiny",
    "ozaki_gemm_long_k",
    "ozaki_gemm_col_split",
    "ozaki_gemm_kept",
    "ozaki_gemm_a_kept",
    "ozaki_gemm_auto",
    "ozaki_gemm_tile",
    "ozaki_gemm_dp1",
    "ozaki_gemm_auto_dp1",
    "ozaki_gemm_tile_dp1",
    "ozaki_gemm_pass_k_a20",
    "ozaki_gemm_pass_odd_k",
    "ozaki_emax",
    "ozaki_emax_col",
    "ozaki_split",
    "ozaki_split_k3",
    "ozaki_split_tiny",
    "ozaki_split_col",
    "ozaki_split_col_narrow",
    "ozaki_split_vec",
    "ozaki_split_col_vec",
    *(f"ozaki_split_col_c{c}" for c in _SPLIT_COL_CS),
    *(f"ozaki_split_row_c{c}" for c in _SPLIT_ROW_CS),
    *(k for k in _KERNELS if k.startswith("ozaki2_")),
}


@pytest.fixture(autouse=True)
def _frontend_available():
    if not HAS_NKI:
        pytest.skip("nki not importable on this host")
    if source_to_mlir is None:
        pytest.skip("nki.compiler.frontend.source_to_mlir not available in this nki")


@pytest.mark.parametrize("target", ["trn1", "trn2"])
@pytest.mark.parametrize("kernel_id", sorted(_KERNELS))
def test_kernel_mlir_verifies(kernel_id, target):
    from trnblas.nki import dispatch

    get_kernel, make_inputs = _KERNELS[kernel_id]
    lnc = 2 if kernel_id in _LNC2 else 1
    if lnc == 2 and target != "trn2":
        pytest.skip("LNC=2 kernels are native-path (Trn2) only")
    result = source_to_mlir(
        get_kernel(dispatch),
        *make_inputs(),
        target=target,
        lnc=lnc,
        frontend=FrontendKind.TRACER,
    )
    result.verify()


@pytest.mark.parametrize("kernel_id", sorted(_LNC2))
def test_lnc_split_kernel_verifies_at_lnc1(kernel_id):
    """The program_id split degrades to one program at LNC=1 (trnblas#50)."""
    from trnblas.nki import dispatch

    get_kernel, make_inputs = _KERNELS[kernel_id]
    source_to_mlir(
        get_kernel(dispatch), *make_inputs(), target="trn2", lnc=1, frontend=FrontendKind.TRACER
    ).verify()


@pytest.mark.parametrize(
    "C,bodies,cols",
    [
        (8, 6, 768),
        (520, 12, 3840),
        (1000, 12, 6144),
        (1024, 8, 4096),
        (1030, 14, 4864),
        (1206, 14, 5632),
        (1536, 14, 7168),
        (2047, 20, 10240),
    ],
)
def test_split_col_lnc2_program_split(C, bodies, cols, monkeypatch):
    """#166, #168: at LNC=2 the split-col kernel's two programs share the
    work. Tile bodies traced over both programs, 389 rows: three full row
    tiles and a tail, so a row split gives each program 3 bodies (the middle
    tile and the tail in both) and all the rows are 4. Each program takes an
    equal share of the full column tiles over all the rows, and its half of
    the rows of the rest: a full tile left over and the column tail. Before,
    both programs took every tile for 520 and 1000 (16, #166), and the
    middle tile and the tail over all the rows from 1024 (16, 16, 16, 24).
    `cols` sums the tile widths: the tail tile is its stored width, C - ct
    rounded up to 128 (8 -> 128, 182 -> 256), no longer 512 (#168)."""
    from trnblas.nki import dispatch

    calls = []
    real = dispatch._ozs_split_tile

    def counting(*a, **kw):
        calls.append(a[7])
        return real(*a, **kw)

    monkeypatch.setattr(dispatch, "_ozs_split_tile", counting)
    Cp = -(-C // 128) * 128
    source_to_mlir(
        dispatch._ozaki_split_col_kernel,
        _i32(3 * 128 + 5, 2 * C),
        _f32(8, Cp),
        target="trn2",
        lnc=2,
        frontend=FrontendKind.TRACER,
    ).verify()
    assert (len(calls), sum(calls)) == (bodies, cols)


@pytest.mark.parametrize(
    "C,lnc,cols",
    [
        (8, 1, 512),
        (520, 1, 2560),
        (1030, 1, 4608),
        (1206, 1, 5120),
        (8, 2, 768),
        (520, 2, 3840),
        (1030, 2, 6912),
        (1206, 2, 7680),
    ],
)
def test_split_row_tail_width(C, lnc, cols, monkeypatch):
    """#170: the per-row split kernel computes its column tail at the
    stored width, C - 512 floor(C / 512) rounded up to 128, not 512. Tile
    widths summed over the traced bodies, 389 rows: 4 row-tile bodies per
    column tile at LNC=1, 3 per program at LNC=2 (the middle row tile and
    the row tail in both). At 512 wide the tails gave 2048, 4096, 6144 and
    6144 at LNC=1."""
    from trnblas.nki import dispatch

    widths = []
    real = dispatch._ozs_split_tile

    def counting(*a, **kw):
        widths.append(a[7])
        return real(*a, **kw)

    monkeypatch.setattr(dispatch, "_ozs_split_tile", counting)
    source_to_mlir(
        dispatch._ozaki_split_kernel,
        _i32(3 * 128 + 5, 2 * C),
        _f32(4 * 128, 8),
        target="trn2",
        lnc=lnc,
        frontend=FrontendKind.TRACER,
    ).verify()
    assert sum(widths) == cols


def test_every_kernel_is_covered():
    """A new @nki.jit kernel in dispatch.py must get an entry above."""
    from trnblas.nki import dispatch

    covered = {id(get(dispatch)) for get, _ in _KERNELS.values()}
    kernels = {
        name
        for name, obj in vars(dispatch).items()
        if name.endswith("_kernel") or name.startswith("_gemm_kernel_")
        if callable(obj) and type(obj).__module__.startswith("nki")
    }
    missing = {k for k in kernels if id(getattr(dispatch, k)) not in covered}
    assert not missing, missing


def test_every_ozaki2_kernel_is_covered():
    """Every @nki.jit kernel of nki/ozaki2_kernels.py has an entry above."""
    from trnblas.nki import dispatch, ozaki2_kernels

    covered = {id(get(dispatch)) for get, _ in _KERNELS.values()}
    kernels = {
        name
        for name, obj in vars(ozaki2_kernels).items()
        if name.endswith("_kernel") and callable(obj) and type(obj).__module__.startswith("nki")
    }
    assert kernels, "no Ozaki II kernels found"
    missing = {k for k in kernels if id(getattr(ozaki2_kernels, k)) not in covered}
    assert not missing, missing


@pytest.mark.parametrize("dp", [1, 2])
def test_ozaki_gemm_k_a20_trace(dp, monkeypatch):
    """#192: the DF-SCF K launch of alkane20, (8, 42240, 512) x (8, 42240, 490),
    traced to verified MLIR at LNC=2 under each schedule (`_ozaki_gemm_dp1_kernel`:
    0.20.0; `_ozaki_gemm_kernel`: the pass schedule). Counted per program:
    23,760 matmuls either way; evicted groups 396 / 394, and with TM 2 and one
    N sub-tile 2 TwoSums per group plus 2 x 8 merging the passes' second
    accumulators; slice DMAs per queue (a's on Sync, b's on Scalar) 756 / 694,
    72 / 40 slice reads of all K."""
    import time
    from collections import Counter

    from trnblas import ozaki
    from trnblas.nki import dispatch

    counts: Counter = Counter()
    real_dma, real_evict, real_mm = dispatch._oz_dma, dispatch._oz_evict, dispatch.nisa.nc_matmul
    real_two_sum = dispatch._oz_two_sum

    def dma(src, s, k0, c, x0, w, eng, mode):
        counts[("dma", str(eng))] += 1
        counts[("tiles", str(eng))] += c
        return real_dma(src, s, k0, c, x0, w, eng, mode)

    def evict(*a):
        counts["evict"] += 1
        return real_evict(*a)

    def mm(*a, **k):
        counts["matmul"] += 1
        return real_mm(*a, **k)

    def two_sum(*a):
        counts["two_sum"] += 1
        return real_two_sum(*a)

    monkeypatch.setattr(dispatch, "_oz_dma", dma)
    monkeypatch.setattr(dispatch, "_oz_evict", evict)
    monkeypatch.setattr(dispatch.nisa, "nc_matmul", mm)
    monkeypatch.setattr(dispatch, "_oz_two_sum", two_sum)
    kernel = dispatch._ozaki_gemm_kernel if dp == 2 else dispatch._ozaki_gemm_dp1_kernel
    t0 = time.perf_counter()
    result = source_to_mlir(
        kernel,
        _bf16(8, 42240, 512),
        _bf16(8, 42240, 490),
        target="trn2",
        lnc=2,
        frontend=FrontendKind.TRACER,
    )
    traced = time.perf_counter() - t0
    result.verify()
    import warnings

    warnings.warn(
        f"#192 K a20 trace dp={dp}: {traced:.1f} s to MLIR, "
        f"{time.perf_counter() - t0:.1f} s with verify",
        stacklevel=1,
    )
    dmas = sorted(v for key, v in counts.items() if key[0] == "dma")
    tiles = sorted(v for key, v in counts.items() if key[0] == "tiles")
    n_prog = 2
    per_queue, evictions = {1: (756, 396), 2: (694, 394)}[dp]
    assert dmas == [n_prog * per_queue] * 2
    assert tiles == [n_prog * 330 * {1: 36, 2: 20}[dp]] * 2  # K tiles per slice read
    assert counts["evict"] == n_prog * evictions == n_prog * ozaki.n_groups(8, 330, dp)
    assert counts["two_sum"] == n_prog * 2 * (evictions + {1: 0, 2: 8}[dp])
    assert counts["matmul"] == n_prog * 23760
