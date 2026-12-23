"""Simulator-backed kernel correctness tests (NKI 0.3.0 Stable).

Run with `TRNBLAS_USE_SIMULATOR=1` on any x86_64 Linux host that has
`nki>=0.3.0` installed. Bypasses torch_xla + NEFF compile; routes
kernel dispatch through `nki.simulate(kernel)(np_args)`.

Intentionally curated to small shapes — the CPU simulator is slow at
1024³ and above. Correctness parity with hardware at these scales is
what we're verifying, not perf.
"""

import os

import pytest
import torch

pytestmark = pytest.mark.nki_simulator


@pytest.fixture(autouse=True)
def _simulator_enabled():
    """Skip the whole module if TRNBLAS_USE_SIMULATOR isn't set.

    The marker alone isn't sufficient — users may `pytest -m
    nki_simulator` on a host where nki isn't importable or the env
    var hasn't been set. Fail loudly vs silently falling back.
    """
    if os.environ.get("TRNBLAS_USE_SIMULATOR", "").lower() not in (
        "1",
        "true",
        "yes",
    ):
        pytest.skip("TRNBLAS_USE_SIMULATOR=1 required")

    from trnblas.nki import HAS_NKI

    if not HAS_NKI:
        pytest.skip("nki package not importable on this host")


class TestGemmSimulator:
    def test_aligned_128(self):
        from trnblas import gemm

        torch.manual_seed(0)
        A = torch.randn(128, 128)
        B = torch.randn(128, 128)
        out = gemm(1.0, A, B)
        torch.testing.assert_close(out, A @ B, atol=1e-3, rtol=1e-4)

    def test_rectangular(self):
        from trnblas import gemm

        torch.manual_seed(0)
        A = torch.randn(256, 128)
        B = torch.randn(128, 256)
        out = gemm(1.0, A, B)
        torch.testing.assert_close(out, A @ B, atol=1e-3, rtol=1e-4)


class TestSyrkSimulator:
    def test_small_square(self):
        from trnblas import syrk

        torch.manual_seed(0)
        A = torch.randn(128, 64)
        out = syrk(1.0, A)
        torch.testing.assert_close(out, A @ A.T, atol=1e-3, rtol=1e-4)


class TestTrsmSimulator:
    """Blocked TRSM uses nki_gemm internally — simulator plumbs through."""

    def test_lower_solve(self):
        from trnblas import trsm

        torch.manual_seed(0)
        n = 128
        A = torch.randn(n, n)
        SPD = A @ A.T + n * torch.eye(n)
        L = torch.linalg.cholesky(SPD)
        B = torch.randn(n, 32)
        X = trsm(1.0, L, B, uplo="lower")
        torch.testing.assert_close(L @ X, B, atol=1e-3, rtol=1e-3)


class TestMp2EnergySimulator:
    """M2 correctness fix — previously re-skipped for partition-broadcast.

    Mirrors the 5 hardware cases in tests/test_nki_mp2_energy.py::TestNkiKernel
    across the `nvir ∈ {8, 16, 64, 256, 448}` sweep that represents the
    DF-MP2 bench shapes. Simulator catches the Python-trace-level class of
    errors (bad kwargs, shape mismatches) but NOT MLIR partition-dim
    broadcast verification — that gate is still hardware-only.
    """

    @staticmethod
    def _make_inputs(nocc, nvir, naux, ic=None, seed=0):
        if ic is None:
            ic = nocc
        g = torch.Generator().manual_seed(seed)
        B = torch.randn(nocc, nvir, naux, generator=g)
        eps_occ = torch.linspace(-1.0, -0.2, nocc)
        eps_vir = torch.linspace(0.2, 1.0, nvir)
        B_flat = B.reshape(nocc * nvir, naux)
        T_flat = B_flat[: ic * nvir] @ B_flat.T
        return T_flat, eps_occ[:ic], eps_occ, eps_vir

    def _run(self, nocc, nvir, naux, ic=None, atol=1e-3, rtol=1e-3):
        from trnblas.nki import nki_mp2_energy
        from trnblas.nki.dispatch import _torch_mp2_energy

        T_flat, eo_c, eo_f, ev = self._make_inputs(nocc, nvir, naux, ic=ic)
        got = nki_mp2_energy(T_flat, eo_c, eo_f, ev)
        ref = _torch_mp2_energy(T_flat, eo_c, eo_f, ev)
        torch.testing.assert_close(got, ref, atol=atol, rtol=rtol)

    def test_small_nvir8(self):
        self._run(nocc=4, nvir=8, naux=16)

    def test_chunked_nvir16(self):
        self._run(nocc=8, nvir=16, naux=32, ic=3)

    def test_nvir64_single_strip(self):
        """NVIR=64 ≤128: P_TILE=64, NSTRIP=1 — single-strip path."""
        self._run(nocc=8, nvir=64, naux=32)

    def test_nvir256_two_strips(self):
        """NVIR=256: P_TILE=128, NSTRIP=2 — exercises multi-strip loop."""
        self._run(nocc=2, nvir=256, naux=8)

    def test_nvir448_bench_shape(self):
        """NVIR=448 (medium DF-MP2): P_TILE=112, NSTRIP=4."""
        self._run(nocc=2, nvir=448, naux=8, atol=1e-2, rtol=1e-3)


class TestFusedGemmEnergySimulator:
    """Simulator correctness tests for _fused_gemm_energy_kernel (#38, v0.5.1).

    Small shapes only — the simulator is slow at large NVIR/NAUX.  Shapes
    are restricted to multiples of TILE=128 here (the kernel requires this
    post-padding); the padding logic is tested on hardware via
    TestFusedGemmEnergy in test_nki_gemm.py.
    """

    def _ref(self, b_i, b_j, eps_occ_i, eps_occ_j, eps_vir):
        T = b_i @ b_j.T
        denom = eps_occ_i + eps_occ_j - eps_vir.unsqueeze(1) - eps_vir.unsqueeze(0)
        return (T * (2.0 * T - T.T) / denom).sum()

    def _run(self, nvir, naux, atol=1e-2, rtol=1e-3):
        import torch

        from trnblas.nki import nki_fused_gemm_energy

        torch.manual_seed(42)
        b_i = torch.randn(nvir, naux)
        b_j = torch.randn(nvir, naux)
        eps_occ_i = 1.5
        eps_occ_j = 1.2
        eps_vir = torch.rand(nvir) * 0.5 + 0.1  # keep denom > 0
        got = nki_fused_gemm_energy(b_i, b_j, eps_occ_i, eps_occ_j, eps_vir)
        ref = self._ref(b_i, b_j, eps_occ_i, eps_occ_j, eps_vir)
        torch.testing.assert_close(got, ref, atol=atol, rtol=rtol)

    def test_single_tile(self):
        """NVIR=128, NAUX=128: one (a, b) tile — simplest case."""
        self._run(nvir=128, naux=128)

    def test_two_a_tiles(self):
        """NVIR=256: two a-strips, exercises acc_b batching."""
        self._run(nvir=256, naux=128)

    def test_two_k_tiles(self):
        """NAUX=256: two TILE_K strips in the GEMM k-loop."""
        self._run(nvir=128, naux=256)


class TestOzakiSimulator:
    """The Ozaki fp64-class GEMM kernel (#22) under nki.simulate equals the
    host reference of its arithmetic bit for bit, and is fp64-accurate."""

    @pytest.mark.parametrize(
        "M,K,N,k",
        [
            (130, 300, 241, 3),
            (384, 4200, 64, 2),
            (256, 128, 1100, 2),
            (200, 1000, 300, 8),
            (1, 5, 1, 1),
        ],
    )
    @pytest.mark.parametrize("dp", [2, 1])
    def test_matches_reference_bitwise(self, M, K, N, k, dp):
        """`_ozaki_gemm_kernel` (the pass schedule, #192) and its `_dp1` twin
        (the 0.20.0 schedule) each equal the reference of their schedule."""
        import numpy as np

        from trnblas import ozaki
        from trnblas.nki import dispatch

        g = torch.Generator().manual_seed(0)
        A = torch.randn(M, K, generator=g, dtype=torch.float64)
        B = torch.randn(K, N, generator=g, dtype=torch.float64)
        da, db = ozaki.split_a(A, k), ozaki.split_b(B, k)
        at, bt = ozaki.kmajor(da.d, da.kmajor), ozaki.kmajor(db.d, db.kmajor)
        kernel = dispatch._ozaki_gemm_kernel if dp == 2 else dispatch._ozaki_gemm_dp1_kernel
        got = dispatch._simulate_bf16(kernel, at, bt).numpy()
        ref = ozaki.reference_from_digits(at, bt, dp)
        assert np.array_equal(got.view(np.int32), ref.view(np.int32))

    # Slice-load variants (#182): (M, K, N, k), the 0.19.1 loads (per pair
    # and K tile) and the chunked / kept loads at LNC=1, under the 0.20.0
    # schedule and the pass schedule (#192). Both slices kept (KT = 3, 8
    # with a in two N tiles); a kept and b streamed (KT = 8, W = 1024);
    # streamed in 16-tile chunks plus a 1-tile remainder (KT = 33, TM = 2);
    # a kept at long K (k = 2, KT = 70, the LNC=2 column split); an odd
    # M-tile count with N sub-tiles 512 + 458 in 8-tile chunks. Below 32 K
    # tiles the two schedules are one; above, the pass schedule streams each
    # slice once per pass, in 24 KiB chunks of all the pass's slices: fewer
    # bytes in more, smaller DMAs (120 for 72, 162 for 122), and where a is
    # kept 2 slices of b share 24 KiB chunks (20 DMAs for 17, with a third
    # fewer bytes).
    _LOAD_CASES = [
        ((130, 300, 241, 3), 36, 6, 6),
        ((128, 512, 2048, 8), 576, 24, 24),
        ((256, 1024, 1024, 8), 576, 44, 44),
        ((512, 33 * 128, 490, 3), 792, 72, 120),
        ((128, 70 * 128, 520, 2), 420, 17, 20),
        ((640, 64 * 128, 970, 2), 1152, 122, 162),
    ]

    @pytest.mark.parametrize("dp", ["1", "2"])
    @pytest.mark.parametrize("lnc", ["1", "2"])
    @pytest.mark.parametrize("case", _LOAD_CASES, ids=lambda c: "x".join(map(str, c[0])))
    def test_load_variants_bitwise(self, case, lnc, dp, monkeypatch):
        """Every slice-load variant of the Ozaki kernel (#182) equals the
        host reference bit for bit, and the 0.19.1 loads ("tile") at both
        LNC settings, in both schedules (TRNBLAS_OZAKI_DIAG_PASS, #192); at
        LNC=1 the loads are the counted ones."""
        import numpy as np

        from trnblas import ozaki
        from trnblas.nki import dispatch

        (M, K, N, k), n_tile, *n_new = case
        n_new = n_new[int(dp) - 1]
        monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", lnc)
        monkeypatch.setenv(ozaki.DIAG_PASS_ENV, dp)
        g = torch.Generator().manual_seed(M + K + N)
        A = torch.randn(M, K, generator=g, dtype=torch.float64)
        B = torch.randn(K, N, generator=g, dtype=torch.float64)
        da, db = ozaki.split_a(A, k), ozaki.split_b(B, k)
        at, bt = ozaki.kmajor(da.d, da.kmajor), ozaki.kmajor(db.d, db.kmajor)
        ref = ozaki.reference_from_digits(at, bt, int(dp)).view(np.int32)
        loads = {"tile": 0, "chunk": 0}
        mm, dma = dispatch._oz_mm, dispatch._oz_dma

        def count_mm(*a):
            loads["tile"] += 2  # a_t and b_t
            return mm(*a)

        def count_dma(*a):
            loads["chunk"] += 1
            return dma(*a)

        monkeypatch.setattr(dispatch, "_oz_mm", count_mm)
        monkeypatch.setattr(dispatch, "_oz_dma", count_dma)
        out = {}
        for mode in ("tile", "auto", "hwdge"):
            monkeypatch.setenv("TRNBLAS_OZAKI_GEMM_LOADS", mode)
            kernel, _ = dispatch._oz_gemm_loads()
            loads.update(tile=0, chunk=0)
            out[mode] = dispatch._simulate_bf16(kernel, at, bt).numpy().view(np.int32)
            assert np.array_equal(out[mode], ref), mode
            if lnc == "1":
                want = (n_tile, 0) if mode == "tile" else (0, n_new)
                assert (loads["tile"], loads["chunk"]) == want, mode
        assert np.array_equal(out["hwdge"], out["tile"])

    def test_gemm_fp64_end_to_end(self):
        from trnblas import gemm_fp64, ozaki

        g = torch.Generator().manual_seed(1)
        A = torch.randn(150, 500, generator=g, dtype=torch.float64)
        B = torch.randn(500, 90, generator=g, dtype=torch.float64)
        C = gemm_fp64(A, B, slices=8)
        assert torch.equal(C, ozaki.reference_gemm(A, B, 8))
        err = ((C - A @ B).abs() / (A.abs() @ B.abs())).max().item()
        assert err < 2e-15

    @pytest.mark.parametrize("lnc", ["1", "2"])
    @pytest.mark.parametrize("M,K,N", [(300, 200, 700), (700, 130, 90)])
    def test_gemm_fp64_device_combine_bands(self, M, K, N, lnc, monkeypatch):
        """The combine on the device (#125) through `_fp64_ff_bits_kernel`,
        one launch per band of output rows over several N blocks (and C^T
        bands for narrow N), with flagged rows: bitwise `reference_gemm`."""
        import numpy as np

        from trnblas import gemm_fp64, ozaki
        from trnblas.nki import dispatch

        monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", lnc)
        monkeypatch.setattr(ozaki, "LAUNCH_M", 256)
        monkeypatch.setattr(ozaki, "LAUNCH_N", 256)
        assert dispatch._OZ_DEVICE_COMBINE
        g = torch.Generator().manual_seed(M)
        A = torch.randn(M, K, generator=g, dtype=torch.float64)
        B = torch.randn(K, N, generator=g, dtype=torch.float64)
        A[3] *= 1e300
        B[:, 8] *= 1e10  # C[3, 8] overflows: a flagged row
        with np.errstate(all="ignore"):
            C = gemm_fp64(A, B, slices=3)
            ref = ozaki.reference_gemm(A, B, 3, max_m=256, max_n=256)
        assert torch.equal(C.view(torch.int64), ref.view(torch.int64))
        assert C[3, 8].isinf()

    @pytest.mark.parametrize("views", [False, True], ids=["blocks", "views"])
    @pytest.mark.parametrize("lnc", ["1", "2"])
    def test_gemm_fp64_wide_n(self, lnc, views, monkeypatch):
        """#146: N = 24577 (past the old ~24k SBUF limit of the combine)
        with the default launch blocks, a flagged row; bitwise
        `reference_gemm`. The 0.19 blocking: 1024-column Ozaki launches cut
        from one stacked copy of B. Launch views (#178): 4096-column launches
        (LAUNCH_N_WIDE) on views of B. Either way the combine runs in
        4096-column launches."""
        import numpy as np

        from trnblas import gemm_fp64, ozaki
        from trnblas.nki import dispatch, fp64_kernels

        monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", lnc)
        monkeypatch.setattr(dispatch, "_OZ_COMBINE_STRICT", True)
        monkeypatch.setattr(dispatch, "_OZ_LAUNCH_VIEWS", views)
        calls: list = []
        real = fp64_kernels.call

        def call(name, *ts, simulate=False):
            calls.append(tuple(ts[0].shape))
            return real(name, *ts, simulate=simulate)

        monkeypatch.setattr(fp64_kernels, "call", call)
        g = torch.Generator().manual_seed(24577)
        A = torch.randn(130, 128, generator=g, dtype=torch.float64)
        B = torch.randn(128, 24577, generator=g, dtype=torch.float64)
        A[3] *= 1e300
        B[:, 8] *= 1e10  # C[3, 8] overflows: a flagged row
        with np.errstate(all="ignore"):
            C = gemm_fp64(A, B, slices=2)
            ref = ozaki.reference_gemm(A, B, 2)
        assert torch.equal(C.view(torch.int64), ref.view(torch.int64))
        assert C[3, 8].isinf()
        assert calls == [(2, 256, 4096)] * 6 + [(2, 256, 1)]  # 6 * 4096 + 1: tail of 1 col, rt = 2


# Test-only kernels: one M block of TM = 4 row tiles (`_oz_gemm` uses TM 1
# and 2), to reach the PSUM rule of the pass schedule (#192) at both of its
# outcomes: one sub-tile, 2 x 4 x 1 = 8 banks (loads shared); two sub-tiles,
# 16 banks (the same groups one at a time).
try:
    import nki as _nki
    import nki.language as _nl

    from trnblas.nki import dispatch as _dispatch
except ImportError:  # pragma: no cover - no nki on this host
    _nki = None

if _nki is not None and _dispatch.HAS_NKI:

    @_nki.jit
    def _oz_tm4_kernel(at, b):
        out = _nl.ndarray((2, at.shape[2], b.shape[2]), dtype=_nl.float32, buffer=_nl.shared_hbm)
        _dispatch._oz_mblock(at, b, out, 0, 4, 0, b.shape[2], "hwdge", 2)
        return out

    @_nki.jit
    def _oz_tm4_dp1_kernel(at, b):
        out = _nl.ndarray((2, at.shape[2], b.shape[2]), dtype=_nl.float32, buffer=_nl.shared_hbm)
        _dispatch._oz_mblock(at, b, out, 0, 4, 0, b.shape[2], "hwdge", 1)
        return out


class TestOzakiDiagPassSim:
    """The pass schedule (#192): two diagonals per K stream at KT >= 32, each
    into its own (hi, lo) of the pass. The kernel equals
    `ozaki.reference_from_digits` under each schedule, at LNC=1 and LNC=2,
    for every tiling and load plan, including the PSUM fallback."""

    @staticmethod
    def _digits(M, K, N, k, seed=0):
        from trnblas import ozaki

        g = torch.Generator().manual_seed(seed + M + K + N + k)
        A = torch.randn(M, K, generator=g, dtype=torch.float64)
        B = torch.randn(K, N, generator=g, dtype=torch.float64)
        da, db = ozaki.split_a(A, k), ozaki.split_b(B, k)
        return ozaki.kmajor(da.d, da.kmajor), ozaki.kmajor(db.d, db.kmajor)

    # (M, K, N, k): k = 8 at KT = 33 (a 1-tile remainder group in every
    # pass; TM 2 and one sub-tile, the column split at LNC=2); odd k = 7
    # (the lone (0,) pass) at KT = 40, TM 2 + TM 1 blocks, sub-tiles
    # 512 + 188; k = 1 at KT = 32 exactly; k = 5 at KT = 35 with a kept and
    # b in 2-slice chunks (one N super-tile and a 276 tail); and KT < 32,
    # where both schedules are the 0.20.0 one.
    _CASES = [
        (256, 33 * 128, 490, 8),
        (384, 40 * 128, 700, 7),
        (128, 32 * 128, 64, 1),
        (128, 35 * 128, 1300, 5),
        (130, 300, 241, 3),
    ]

    @pytest.mark.parametrize("lnc", ["1", "2"])
    @pytest.mark.parametrize("case", _CASES, ids=lambda c: "x".join(map(str, c)))
    def test_both_schedules_bitwise(self, case, lnc, monkeypatch):
        import numpy as np

        from trnblas import ozaki
        from trnblas.nki import dispatch

        M, K, N, k = case
        monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", lnc)
        at, bt = self._digits(M, K, N, k)
        refs = {}
        for dp in (1, 2):
            refs[dp] = ozaki.reference_from_digits(at, bt, dp).view(np.int32)
            for loads in ("hwdge", "tile"):
                monkeypatch.setenv("TRNBLAS_OZAKI_GEMM_LOADS", loads)
                monkeypatch.setenv(ozaki.DIAG_PASS_ENV, str(dp))
                kernel, _ = dispatch._oz_gemm_loads()
                got = dispatch._simulate_bf16(kernel, at, bt).numpy().view(np.int32)
                assert np.array_equal(got, refs[dp]), (dp, loads)
        # the schedules differ from 32 K tiles on (for k = 1 they are one)
        assert np.array_equal(refs[1], refs[2]) == (at.shape[1] // 128 < 32 or k == 1)

    def test_k_a20_launch_structure(self, monkeypatch):
        """The DF-SCF K launch per LNC=2 program (one TM 2 tile, 490 wide,
        `_oz_pass_chunk` 2 / 2 / 4 / 8 K tiles for the passes D = 7, 5, 3,
        1) at KT = 66, so the D = 3 and D = 1 passes end on a short chunk:
        both schedules bitwise, and the DMAs counted per queue."""
        import numpy as np

        from trnblas import ozaki
        from trnblas.nki import dispatch

        monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "2")
        monkeypatch.setenv("TRNBLAS_OZAKI_GEMM_LOADS", "hwdge")
        at, bt = self._digits(490, 66 * 128, 490, 8)
        bt = bt[:, :, :490].contiguous()  # the launch's B block: N columns (`ozaki.plan`)
        assert tuple(at.shape) == (8, 66 * 128, 512) and tuple(bt.shape) == (8, 66 * 128, 490)
        dmas: list = []
        real = dispatch._oz_dma

        def count(src, s, k0, c, x0, w, eng, mode):
            dmas.append(eng)
            return real(src, s, k0, c, x0, w, eng, mode)

        monkeypatch.setattr(dispatch, "_oz_dma", count)
        per_queue = {}
        for dp in (1, 2):
            dmas.clear()
            monkeypatch.setenv(ozaki.DIAG_PASS_ENV, str(dp))
            kernel, _ = dispatch._oz_gemm_loads()
            got = dispatch._simulate_bf16(kernel, at, bt).numpy().view(np.int32)
            assert np.array_equal(got, ozaki.reference_from_digits(at, bt, dp).view(np.int32))
            per_queue[dp] = len(dmas) // 4  # 2 programs x 2 queues, equal shares
            assert len(dmas) == 4 * per_queue[dp]
        # per program and queue. 0.20.0: 36 pairs x (two 32-tile groups in
        # 16-tile chunks + a 2-tile remainder) = 180. Passes: chunks of the
        # D + 1 slices, ceil(66 / C) x (D + 1) for D = 7, 5, 3, 1 = 548.
        assert per_queue == {1: 36 * 5, 2: 33 * 8 + 33 * 6 + 17 * 4 + 9 * 2}

    @pytest.mark.parametrize("case", [(256, 33 * 128, 490, 8), (384, 40 * 128, 700, 7)])
    def test_psum_fallback_same_bits(self, case, monkeypatch):
        """Without PSUM room for one open group per diagonal the tile computes
        the same groups in the same order, each pair loaded on its own: the
        same bits as the shared loads, and the reference. The fallback reads
        each pair's slices on its own, so it loads more K tiles of slices
        (the shared pass reads A_0..A_D and B_0..B_D once)."""
        import numpy as np

        from trnblas import ozaki
        from trnblas.nki import dispatch

        monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "1")
        at, bt = self._digits(*case)
        ref = ozaki.reference_from_digits(at, bt, 2).view(np.int32)
        dmas: list = []
        real = dispatch._oz_dma

        def count(src, s, k0, c, x0, w, eng, mode):
            dmas.append(c)  # K tiles of one slice in this DMA
            return real(src, s, k0, c, x0, w, eng, mode)

        monkeypatch.setattr(dispatch, "_oz_dma", count)
        got = {}
        for banks in (8, 1):  # 1: not even TM 1 x one sub-tile shares
            dmas.clear()
            monkeypatch.setattr(dispatch, "_OZ_PSUM_BANKS", banks)
            assert dispatch._oz_pass_shared(1, 1, "hwdge") == (banks == 8)
            out = dispatch._simulate_bf16(dispatch._ozaki_gemm_kernel, at, bt).numpy()
            got[banks] = (out.view(np.int32), sum(dmas))
        assert np.array_equal(got[8][0], ref) and np.array_equal(got[1][0], ref)
        assert got[1][1] > got[8][1]  # the fallback really ran: no shared loads

    @pytest.mark.parametrize("N", [490, 700], ids=["8banks", "16banks"])
    def test_tm4_tile(self, N):
        """One M block of 4 row tiles: 8 PSUM banks for two open groups with
        one sub-tile (loads shared), 16 with two (the fallback)."""
        import numpy as np

        from trnblas import ozaki
        from trnblas.nki import dispatch

        assert dispatch._oz_pass_shared(4, 1, "hwdge") and not dispatch._oz_pass_shared(
            4, 2, "hwdge"
        )
        at, bt = self._digits(512, 34 * 128, N, 8)
        for kernel, dp in ((_oz_tm4_kernel, 2), (_oz_tm4_dp1_kernel, 1)):
            got = dispatch._simulate_bf16(kernel, at, bt).numpy()
            ref = ozaki.reference_from_digits(at, bt, dp)
            assert np.array_equal(got.view(np.int32), ref.view(np.int32)), dp

    @pytest.mark.parametrize("dp", ["1", "2"])
    def test_gemm_fp64_end_to_end(self, dp, monkeypatch):
        """gemm_fp64 through the simulator under TRNBLAS_OZAKI_DIAG_PASS: the
        host reference of the same schedule, at K = 4300 (34 K tiles)."""
        from trnblas import gemm_fp64, ozaki

        monkeypatch.setenv(ozaki.DIAG_PASS_ENV, dp)
        g = torch.Generator().manual_seed(4300)
        A = torch.randn(150, 4300, generator=g, dtype=torch.float64)
        B = torch.randn(4300, 90, generator=g, dtype=torch.float64)
        C = gemm_fp64(A, B, slices=8)
        assert torch.equal(C, ozaki.reference_gemm(A, B, 8, diag_pass=int(dp)))
        assert not torch.equal(C, ozaki.reference_gemm(A, B, 8, diag_pass=3 - int(dp)))
        err = ((C - A @ B).abs() / (A.abs() @ B.abs())).max().item()
        assert err < 2e-15


class TestOzakiDeviceSplitSim:
    """The device split kernels (#123) under nki.simulate: the digits and
    exponents of `ozaki.split`, bit for bit, per row and per column."""

    @staticmethod
    def _data(kind, shape, per, seed):
        import numpy as np

        rng = np.random.default_rng(seed)
        if kind == "normal":
            return rng.standard_normal(shape)
        if kind == "wide":
            return rng.standard_normal(shape) * 10.0 ** rng.uniform(-30, 30, shape)
        bits = rng.integers(0, 2**63, shape, dtype=np.uint64)
        sub = (slice(None), slice(1, None, 3)) if per == "row" else (slice(1, None, 3), slice(None))
        bits[sub] &= ~np.uint64(0x7FF0000000000000)  # subnormal / zero elements
        X = bits.view(np.float64).copy()
        X[~np.isfinite(X)] = 1.0
        X[::2] *= -1
        return X

    @pytest.mark.parametrize(
        "kind,shape,k,per",
        [
            ("normal", (130, 600), 8, "row"),
            ("normal", (700, 241), 8, "col"),
            ("wide", (70, 129), 3, "row"),
            ("wide", (129, 70), 7, "col"),
            ("bits", (128, 513), 12, "row"),
            ("bits", (300, 130), 5, "col"),
            ("normal", (1, 1), 1, "row"),
        ],
    )
    @pytest.mark.parametrize("engines", ["balanced", "vector"])
    def test_digits_equal_host_split(self, kind, shape, k, per, engines, monkeypatch):
        import numpy as np

        from trnblas import ozaki
        from trnblas.nki import dispatch

        monkeypatch.setenv("TRNBLAS_OZAKI_SPLIT_ENGINES", engines)
        X = torch.from_numpy(self._data(kind, shape, per, k))
        d, e = dispatch._oz_device_split(X, k, per)
        ref, e_ref = ozaki.split(X, k, per=per, pad=(128, 128))
        assert np.array_equal(d.float().numpy(), ref.float().numpy())
        assert np.array_equal(e, e_ref)

    @pytest.mark.parametrize(
        "kind,shape,k,per,lnc",
        [
            ("bits", (3 * 128 + 5, 1206), 8, "col", "2"),
            ("bits", (3 * 128 + 5, 1030), 8, "row", "2"),
            ("wide", (300, 700), 4, "col", "1"),
            ("wide", (260, 600), 7, "row", "1"),
            ("bits", (200, 241), 12, "col", "1"),
            ("normal", (130, 140), 1, "row", "1"),
        ],
    )
    def test_split_engines_bitwise(self, kind, shape, k, per, lnc, monkeypatch):
        """#186: the engine-balanced split kernels give the 0.19.1 kernels'
        digits bit for bit (signed zeros too), and the host split's: k with
        and without a rest field, both directions, tails, LNC 1 and 2."""
        import numpy as np

        from trnblas import ozaki
        from trnblas.nki import dispatch

        monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", lnc)
        X = torch.from_numpy(self._data(kind, shape, per, k))
        got = {}
        for engines in ("balanced", "vector"):
            monkeypatch.setenv("TRNBLAS_OZAKI_SPLIT_ENGINES", engines)
            got[engines] = dispatch._oz_device_split(X, k, per)
        (d, e), (d0, e0) = got["balanced"], got["vector"]
        assert torch.equal(d.view(torch.int16), d0.view(torch.int16))
        assert np.array_equal(e, e0)
        ref, e_ref = ozaki.split(X, k, per=per, pad=(128, 128))
        assert torch.equal(d.float(), ref.float())
        assert np.array_equal(e, e_ref)

    @pytest.mark.parametrize("lnc", ["1", "2"])
    @pytest.mark.parametrize("C", [8, 520, 1000, 1024, 1030, 1206, 1536, 2047])
    def test_split_col_program_split(self, C, lnc, monkeypatch):
        """#166, #168: the split-col kernel's LNC=2 program split (a share of
        the full column tiles each, then the row tiles of a full tile left
        over and of the tail) gives the host split's digits at either LNC: an
        odd row-tile count (the middle tile shared) and a row tail."""
        import numpy as np

        from trnblas import ozaki
        from trnblas.nki import dispatch

        monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", lnc)
        X = torch.from_numpy(self._data("bits", (3 * 128 + 5, C), "col", C))
        d, e = dispatch._oz_device_split(X, 8, "col")
        ref, e_ref = ozaki.split(X, 8, per="col", pad=(128, 128))
        assert np.array_equal(d.float().numpy(), ref.float().numpy())
        assert np.array_equal(e, e_ref)

    @pytest.mark.parametrize("lnc", ["1", "2"])
    @pytest.mark.parametrize("C", [8, 520, 1030, 1206])
    def test_split_row_tail(self, C, lnc, monkeypatch):
        """#170: the per-row split kernel's column tail at its stored width
        gives the host split's digits at either LNC: a partial column tile,
        a tail after one or two full ones; an odd row-tile count and a row
        tail."""
        import numpy as np

        from trnblas import ozaki
        from trnblas.nki import dispatch

        monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", lnc)
        X = torch.from_numpy(self._data("bits", (3 * 128 + 5, C), "row", C))
        d, e = dispatch._oz_device_split(X, 8, "row")
        ref, e_ref = ozaki.split(X, 8, per="row", pad=(128, 128))
        assert np.array_equal(d.float().numpy(), ref.float().numpy())
        assert np.array_equal(e, e_ref)

    def test_nonfinite_and_subnormal_maximum(self):
        from trnblas.nki import dispatch

        X = torch.randn(10, 12, dtype=torch.float64)
        X[2, 3] = float("nan")
        with pytest.raises(dispatch._OzNonFinite):
            dispatch._oz_device_split(X, 4, "row")
        X = torch.randn(10, 12, dtype=torch.float64)
        X[:, 5] = 1e-310  # column 5's maximum is subnormal; no row's is
        assert dispatch._oz_device_split(X, 4, "col") is None
        assert dispatch._oz_device_split(X, 4, "row") is not None

    @pytest.mark.parametrize("transA,transB", [(False, False), (True, True)])
    def test_gemm_fp64_device_split_end_to_end(self, transA, transB):
        from trnblas import gemm_fp64, ozaki

        g = torch.Generator().manual_seed(2)
        A = torch.randn(140, 300, generator=g, dtype=torch.float64)
        B = torch.randn(300, 70, generator=g, dtype=torch.float64)
        a = A.T.contiguous() if transA else A
        b = B.T.contiguous() if transB else B
        C = gemm_fp64(a, b, slices=6, transA=transA, transB=transB)
        assert torch.equal(C, ozaki.reference_gemm(A, B, 6))


class TestOzaki2Sim:
    """Ozaki II prototype kernels (#132) against their host references, bit
    for bit: the residue GEMM of every family (K over several groups plus a
    remainder, operands at the residue bound, an odd M-tile count, an N tail)
    and the device CRT. Set NEURON_LOGICAL_NC_CONFIG=2 to simulate the LNC=2
    program split; the results must not change."""

    @pytest.mark.parametrize(
        "fam,n,M,K,N",
        [
            ("b7", 3, 384, 4096 + 384, 300),
            ("b7", 2, 130, 100, 1),
            ("b8", 3, 130, 1100, 520),
            ("b9", 2, 256, 700, 64),
        ],
    )
    def test_residue_gemm_bitwise(self, fam, n, M, K, N):
        import numpy as np

        from trnblas import ozaki2
        from trnblas.nki import dispatch, ozaki2_kernels

        g = torch.Generator().manual_seed(K)
        A = torch.randn(M, K, generator=g, dtype=torch.float64)
        B = torch.randn(K, N, generator=g, dtype=torch.float64)
        ra, rb = ozaki2.split_ab(A, B, n, fam)
        at, bt = ra.d.clone(), rb.d[:, :, :N].contiguous()
        r = float(ozaki2.FAMILIES[fam].rmax)
        at[:, :K, :128] = r  # products at the bound in the first M tile
        bt[:, :K, :1] = r
        got = dispatch._simulate_bf16(ozaki2_kernels.GEMM_KERNELS[fam], at, bt).numpy()
        assert np.array_equal(got, ozaki2.reference_residue_gemm(at, bt, fam))

    @pytest.mark.parametrize("fam,n", [("b7", 16), ("b7", 28), ("b8", 14), ("b9", 12)])
    def test_crt_bitwise(self, fam, n):
        import nki
        import numpy as np

        from trnblas import ozaki2
        from trnblas.nki import ozaki2_kernels

        c = ozaki2.crt(fam, n)
        rng = np.random.default_rng(n)
        res = np.stack([rng.integers(-(m // 2), m // 2 + 1, (256, 700)) for m in c.moduli]).astype(
            np.float32
        )
        res[:, 0, :] = [[m // 2] for m in c.moduli]  # every residue at its bound
        got = np.asarray(nki.simulate(ozaki2_kernels.CRT_KERNELS[fam])(res))
        assert np.array_equal(got, ozaki2.crt_device(res, c))

    @pytest.mark.parametrize("crt_mode", ["device", "host"])
    def test_gemm_end_to_end(self, crt_mode):
        from trnblas import ozaki2
        from trnblas.nki import ozaki2_kernels

        g = torch.Generator().manual_seed(3)
        A = torch.randn(150, 500, generator=g, dtype=torch.float64)
        B = torch.randn(500, 90, generator=g, dtype=torch.float64)
        C = ozaki2_kernels.gemm(A, B, 16, "b7", crt_mode)
        assert torch.equal(C, ozaki2.reference_gemm(A, B, 16, "b7", crt_mode))
        err = ((C - A @ B).abs() / (A.abs() @ B.abs())).max().item()
        assert err < 2e-15

    def test_gemm_fp64_scheme_ozaki2(self):
        from trnblas import gemm_fp64, ozaki2

        g = torch.Generator().manual_seed(4)
        A = torch.randn(200, 300, generator=g, dtype=torch.float64)
        B = torch.randn(300, 600, generator=g, dtype=torch.float64)
        C = gemm_fp64(A.T.contiguous(), B, transA=True, scheme="ozaki2", moduli=12)
        assert torch.equal(C, ozaki2.reference_gemm(A, B, 12))


class TestOzaki2FusedSim:
    """The fused kernel (residue GEMMs + device CRT in one launch) gives the
    bits of the residue kernel followed by the CRT kernel."""

    @pytest.mark.parametrize("fam,n,M,K,N", [("b7", 17, 256, 700, 600), ("b8", 6, 130, 1100, 64)])
    def test_fused_bitwise(self, fam, n, M, K, N):
        from trnblas import ozaki2
        from trnblas.nki import dispatch, ozaki2_kernels

        g = torch.Generator().manual_seed(n)
        A = torch.randn(M, K, generator=g, dtype=torch.float64)
        B = torch.randn(K, N, generator=g, dtype=torch.float64)
        ra, rb = ozaki2.split_ab(A, B, n, fam)
        at, bt = ra.d, rb.d[:, :, :N].contiguous()
        got = dispatch._simulate_bf16(ozaki2_kernels.FUSED_KERNELS[fam], at, bt).numpy()
        res = ozaki2.reference_residue_gemm(at, bt, fam)
        assert (got == ozaki2.crt_device(res, ozaki2.crt(fam, n))).all()

    def test_fused_end_to_end(self):
        from trnblas import ozaki2
        from trnblas.nki import ozaki2_kernels

        g = torch.Generator().manual_seed(5)
        A = torch.randn(140, 400, generator=g, dtype=torch.float64)
        B = torch.randn(400, 80, generator=g, dtype=torch.float64)
        C = ozaki2_kernels.gemm(A, B, 17, "b7", "fused")
        assert torch.equal(C, ozaki2.reference_gemm(A, B, 17, "b7", "device"))
