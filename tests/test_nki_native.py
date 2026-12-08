"""
Native TorchNeuron dispatch on hardware (Trn2/Trn3, torch-neuronx 2.14+).

Skipped unless the dispatch path resolves to "native": these do not run on
the XLA lineage (Trn1) or off-hardware. The existing kernel suites
(test_nki_gemm, test_nki_syrk, test_nki_mp2_energy, ...) also exercise the
native path automatically on a TorchNeuron host; this file covers what is
specific to it: custom-op registration, no torch_xla, eager op calls,
torch.compile, and the path-aware batched-pair routing.

Inputs are created on the host and copied to the device: on-device
`torch.randn` is shape-sensitive (aws-neuron/aws-neuron-sdk#1439) and would
skew any timing or first-call behaviour.
"""

import sys

import pytest
import torch

import trnblas
from trnblas.nki import HAS_NKI
from trnblas.nki import dispatch as D


def _native() -> bool:
    if not HAS_NKI or D._use_simulator():
        return False
    try:
        return D._get_dispatch_path() == "native"
    except Exception:
        return False


pytestmark = [
    pytest.mark.neuron,
    pytest.mark.skipif(not _native(), reason="requires TorchNeuron (native) dispatch path"),
]

DEV = "neuron"


@pytest.fixture
def require_nki(monkeypatch):
    """nki backend with kernel errors re-raised (no silent torch fallback)."""
    old = trnblas.get_backend()
    trnblas.set_backend("nki")
    monkeypatch.setattr(D, "_REQUIRE_NKI", True)
    yield
    trnblas.set_backend(old)


def _host(*shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=g)


def _rel(out, ref):
    """||out - ref|| / ||ref|| in float64, or complex128 when either is complex
    (`.double()` would drop the imaginary part, #113)."""
    wide = torch.complex128 if (out.is_complex() or ref.is_complex()) else torch.float64
    out, ref = out.cpu().to(wide), ref.cpu().to(wide)
    return ((out - ref).norm() / ref.norm()).item()


def _pair_reference(B, eps_occ, eps_vir):
    return float(D._torch_batched_pair_energy(B.double(), eps_occ.double(), eps_vir.double()))


class TestNativeRegistration:
    def test_launch_does_not_import_torch_xla(self, require_nki):
        trnblas.gemm(1.0, _host(128, 128), _host(128, 128, seed=1))
        assert D._get_dispatch_path() == "native"
        assert "torch_xla" not in sys.modules

    def test_ops_registered_in_torch_ops(self):
        ops = D._get_native_ops()
        for name in ops:
            assert hasattr(torch.ops.trnblas, name), name


class TestNativeOpsEager:
    @pytest.mark.parametrize("M,K,N", [(127, 129, 513), (1000, 1000, 1000), (1, 1, 1)])
    def test_gemm_ragged_op(self, M, K, N):
        A, B = _host(M, K), _host(K, N, seed=1)
        out = torch.ops.trnblas.gemm_ragged(A.to(DEV), B.to(DEV))
        assert out.device.type == "neuron"
        assert _rel(out.cpu(), A.double() @ B.double()) < 1e-5

    def test_gemm_default_tile_op(self):
        A, B = _host(256, 256), _host(256, 1024, seed=1)
        out = torch.ops.trnblas.gemm_128_128_512(A.to(DEV), B.to(DEV)).cpu()
        assert _rel(out, A.double() @ B.double()) < 1e-5

    def test_syrk_op(self):
        A = _host(256, 128)
        out = torch.ops.trnblas.syrk(A.to(DEV)).cpu()
        assert _rel(out, A.double() @ A.double().T) < 1e-5

    def test_public_gemm_on_resident_inputs_stays_on_device(self, require_nki):
        A, B = _host(300, 200), _host(200, 600, seed=1)
        C = trnblas.gemm(1.0, A.to(DEV), B.to(DEV))
        assert C.device.type == "neuron"
        assert _rel(C.cpu(), A.double() @ B.double()) < 1e-5


class TestEagerHandle:
    """Eager calls take the cached handle; results match the custom op."""

    def test_handle_matches_op_and_is_cached(self, monkeypatch):
        monkeypatch.setattr(D, "_eager_handles", {})
        A, B = _host(127, 129), _host(129, 513, seed=1)
        a, b = A.to(DEV), B.to(DEV)
        op = D._get_native_ops()["gemm_ragged"](a, b).cpu()
        for _ in range(3):
            out = D._call_kernel(D._gemm_kernel_ragged, "gemm_ragged", a, b)
            assert out.device.type == "neuron"
            assert torch.equal(out.cpu(), op)
        assert list(D._eager_handles) == [id(D._gemm_kernel_ragged)]
        assert _rel(op, A.double() @ B.double()) < 1e-5

    def test_flag_off_uses_op(self, monkeypatch):
        monkeypatch.setattr(D, "_eager_handles", {})
        monkeypatch.setattr(D, "_EAGER_HANDLE_ENABLED", False)
        A = _host(256, 128)
        out = D._call_kernel(D._syrk_kernel, "syrk", A.to(DEV)).cpu()
        assert D._eager_handles == {}
        assert _rel(out, A.double() @ A.double().T) < 1e-5

    def test_call_kernel_inside_compile_uses_op(self, monkeypatch):
        monkeypatch.setattr(D, "_eager_handles", {})

        @torch.compile(backend="neuron", fullgraph=True)
        def f(a, b):
            return D._call_kernel(D._gemm_kernel_ragged, "gemm_ragged", a, b) * 2.0

        A, B = _host(127, 129), _host(129, 513, seed=1)
        out = f(A.to(DEV), B.to(DEV)).cpu()
        assert D._eager_handles == {}
        assert _rel(out, 2.0 * (A.double() @ B.double())) < 1e-5


class TestNativeTorchCompile:
    def test_gemm_ragged_inside_compile(self):
        gemm_ragged = D._get_native_ops()["gemm_ragged"]

        @torch.compile(backend="neuron", fullgraph=True)
        def scaled(a, b):
            return gemm_ragged(a, b) * 2.0

        A, B = _host(127, 129), _host(129, 513, seed=1)
        out = scaled(A.to(DEV), B.to(DEV)).cpu()
        assert _rel(out, 2.0 * (A.double() @ B.double())) < 1e-5

    def test_syrk_inside_compile(self):
        syrk = D._get_native_ops()["syrk"]

        @torch.compile(backend="neuron", fullgraph=True)
        def f(a):
            return syrk(a) + 1.0

        A = _host(256, 128)
        out = f(A.to(DEV)).cpu()
        assert _rel(out, A.double() @ A.double().T + 1.0) < 1e-5


class TestNativeEnergyKernels:
    def test_batched_pair_routes_chunked_and_matches(self, require_nki, monkeypatch):
        # Forced chunked: the default would take full-batch at this small shape.
        monkeypatch.setenv("TRNBLAS_BATCHED_PAIR_CHUNK_THRESHOLD", "0")
        nocc, nvir, naux = 4, 100, 200
        B = 0.1 * _host(nocc, nvir, naux)
        eps_occ = -1.0 - torch.rand(nocc, generator=torch.Generator().manual_seed(2))
        eps_vir = 0.5 + torch.rand(nvir, generator=torch.Generator().manual_seed(3))
        called = []
        real = D._nki_batched_pair_energy_chunked_impl
        monkeypatch.setattr(
            D,
            "_nki_batched_pair_energy_chunked_impl",
            lambda *a: called.append(1) or real(*a),
        )
        e = float(trnblas.nki.nki_batched_pair_energy(B, eps_occ, eps_vir))
        assert called == [1]
        assert e == pytest.approx(_pair_reference(B, eps_occ, eps_vir), rel=1e-4)

    def test_batched_pair_default_takes_full_batch(self, require_nki, monkeypatch):
        assert D._batched_pair_chunk_threshold() == 3072
        monkeypatch.setattr(
            D,
            "_nki_batched_pair_energy_chunked_impl",
            lambda *a: pytest.fail("est_iters 4 must take the full-batch kernel"),
        )
        nocc, nvir, naux = 2, 128, 128
        B = 0.1 * _host(nocc, nvir, naux)
        eps_occ = torch.tensor([-1.2, -1.0])
        eps_vir = 0.5 + torch.rand(nvir, generator=torch.Generator().manual_seed(3))
        e = float(trnblas.nki.nki_batched_pair_energy(B, eps_occ, eps_vir))
        assert e == pytest.approx(_pair_reference(B, eps_occ, eps_vir), rel=1e-4)

    def test_fused_gemm_energy(self, require_nki):
        nvir, naux = 100, 200
        bi, bj = 0.1 * _host(nvir, naux), 0.1 * _host(nvir, naux, seed=1)
        eps_vir = 0.5 + torch.rand(nvir, generator=torch.Generator().manual_seed(3))
        e = float(trnblas.nki.nki_fused_gemm_energy(bi, bj, -1.1, -1.0, eps_vir))
        ref = float(
            D._torch_fused_pair_energy(bi.double(), bj.double(), -1.1, -1.0, eps_vir.double())
        )
        assert e == pytest.approx(ref, rel=1e-4)

    def test_mp2_energy(self, require_nki):
        ic, nocc, nvir = 2, 3, 128
        T = 0.1 * _host(ic * nvir, nocc * nvir)
        eo_c = torch.tensor([-1.2, -1.1])
        eo_f = torch.tensor([-1.2, -1.1, -1.0])
        ev = 0.5 + torch.rand(nvir, generator=torch.Generator().manual_seed(3))
        e = float(trnblas.nki.nki_mp2_energy(T, eo_c, eo_f, ev))
        ref = float(D._torch_mp2_energy(T.double(), eo_c.double(), eo_f.double(), ev.double()))
        assert e == pytest.approx(ref, rel=1e-4)


class TestNativeDevicePolicy:
    """Device-resident operands: GEMM-family → aten, large pair energy → sym kernel."""

    def test_resident_gemm_skips_nki_kernel(self, require_nki, monkeypatch):
        monkeypatch.delenv("TRNBLAS_NATIVE_GEMM", raising=False)
        monkeypatch.setattr(D, "_backend", "auto")
        monkeypatch.setattr(D, "_nki_gemm_impl", lambda *a: pytest.fail("NKI GEMM launched"))
        A, B = _host(300, 200), _host(200, 600, seed=1)
        C = trnblas.gemm(1.0, A.to(DEV), B.to(DEV))
        assert C.device.type == "neuron"
        assert _rel(C.cpu(), A.double() @ B.double()) < 1e-5

    def test_resident_gemm_env_nki_runs_kernel(self, require_nki, monkeypatch):
        monkeypatch.setenv("TRNBLAS_NATIVE_GEMM", "nki")
        called = []
        real = D._nki_gemm_impl
        monkeypatch.setattr(D, "_nki_gemm_impl", lambda *a: called.append(1) or real(*a))
        A, B = _host(300, 200), _host(200, 600, seed=1)
        C = trnblas.gemm(1.0, A.to(DEV), B.to(DEV))
        assert called == [1]
        assert _rel(C.cpu(), A.double() @ B.double()) < 1e-5

    @pytest.mark.parametrize(
        "nocc,nvir,naux", [(1, 19, 71), (2, 128, 128), (5, 19, 71), (4, 130, 129), (7, 256, 384)]
    )
    def test_pair_energy_sym_kernel(self, require_nki, monkeypatch, nocc, nvir, naux):
        monkeypatch.setenv("TRNBLAS_PAIR_ENERGY", "sym")
        B = 0.1 * _host(nocc, nvir, naux)
        eps_occ = -1.0 - torch.rand(nocc, generator=torch.Generator().manual_seed(2))
        eps_vir = 0.5 + torch.rand(nvir, generator=torch.Generator().manual_seed(3))
        called = []
        real = D._nki_pair_energy_sym_impl
        monkeypatch.setattr(D, "_nki_pair_energy_sym_impl", lambda *a: called.append(1) or real(*a))
        e = trnblas.nki.nki_batched_pair_energy(B.to(DEV), eps_occ.to(DEV), eps_vir.to(DEV))
        assert called == [1]
        assert float(e) == pytest.approx(_pair_reference(B, eps_occ, eps_vir), rel=1e-5)

    @pytest.mark.parametrize(
        "nocc,nvir,naux", [(5, 19, 71), (4, 130, 129), (7, 256, 384), (64, 512, 2048)]
    )
    def test_pair_energy_sym_linear_scan_is_bitwise(
        self, require_nki, monkeypatch, nocc, nvir, naux
    ):
        """#148: `pair_energy_sym` defaults to NKI linear-scan allocation; its
        energy step (one launch per row through the custom op) and a single
        eager launch give the bits of the shipped (neuronx-cc) allocation."""
        import warnings

        from trnblas.nki import allocator

        monkeypatch.setenv("TRNBLAS_PAIR_ENERGY", "sym")
        B = 0.1 * _host(nocc, nvir, naux)
        eps_occ = -1.0 - torch.rand(nocc, generator=torch.Generator().manual_seed(2))
        eps_vir = 0.5 + torch.rand(nvir, generator=torch.Generator().manual_seed(3))
        Bd, eod, evd = B.to(DEV), eps_occ.to(DEV), eps_vir.to(DEV)
        dims = D._pair_sym_dims(nocc, nvir, naux)
        Bt, Bx, eo2, ex, evc, evr = D._pair_sym_feeds(Bd, eod, evd, dims)
        nd = dims["nd_pad"]
        one = (Bt[0], Bx[0:nd], eo2[:, 0:1].contiguous(), ex[:, 0:nd].contiguous(), evc, evr)
        k = D._pair_energy_sym_kernel
        out = {}
        try:
            for policy in ("neuronx-cc", "auto"):
                trnblas.set_allocator(policy)
                with warnings.catch_warnings():
                    warnings.simplefilter("error", allocator.AllocatorFallbackWarning)
                    step = D._nki_pair_energy_sym_impl(Bd, eod, evd).cpu()
                    launch = D._call_kernel(k, "pair_energy_sym", *one).cpu()
                out[policy] = (step, launch, allocator.resolve(k)[1])
        finally:
            trnblas.reset_allocator()
        assert out["neuronx-cc"][2] is None and out["auto"][2] == allocator.LINEAR_MODE
        for a, b in zip(out["neuronx-cc"][:2], out["auto"][:2], strict=True):
            assert torch.equal(a.view(torch.int32), b.view(torch.int32))
        ref = _pair_reference(B, eps_occ, eps_vir)
        assert float(out["auto"][0]) == pytest.approx(ref, rel=1e-5)

    def test_pair_energy_small_resident_goes_to_aten(self, require_nki, monkeypatch):
        monkeypatch.delenv("TRNBLAS_PAIR_ENERGY", raising=False)
        monkeypatch.setattr(
            D, "_nki_pair_energy_sym_impl", lambda *a: pytest.fail("sym kernel below crossover")
        )
        nocc, nvir, naux = 5, 19, 71
        B = 0.1 * _host(nocc, nvir, naux)
        eps_occ = -1.0 - torch.rand(nocc, generator=torch.Generator().manual_seed(2))
        eps_vir = 0.5 + torch.rand(nvir, generator=torch.Generator().manual_seed(3))
        e = trnblas.nki.nki_batched_pair_energy(B.to(DEV), eps_occ.to(DEV), eps_vir.to(DEV))
        assert float(e) == pytest.approx(_pair_reference(B, eps_occ, eps_vir), rel=1e-5)


def _visible_cores() -> int:
    try:
        import torch_neuronx

        return int(torch_neuronx.device_count())
    except Exception:
        return 0


class TestNativeMultiCorePairEnergy:
    """The #24 row split; needs NEURON_RT_VISIBLE_CORES covering 2+ logical cores."""

    @pytest.fixture(autouse=True)
    def _cores(self):
        if _visible_cores() < 2:
            pytest.skip("needs 2+ visible logical NeuronCores")
        yield
        trnblas.set_cores(None)

    @pytest.mark.parametrize("route", ["sym", "aten"])
    @pytest.mark.parametrize("nocc,nvir,naux", [(5, 19, 71), (9, 130, 129), (16, 256, 384)])
    def test_split_matches_single_core(self, require_nki, monkeypatch, route, nocc, nvir, naux):
        monkeypatch.setenv("TRNBLAS_PAIR_ENERGY", route)
        B = 0.1 * _host(nocc, nvir, naux)
        eps_occ = -1.0 - torch.rand(nocc, generator=torch.Generator().manual_seed(2))
        eps_vir = 0.5 + torch.rand(nvir, generator=torch.Generator().manual_seed(3))
        args = (B.to(DEV), eps_occ.to(DEV), eps_vir.to(DEV))
        ref = _pair_reference(B, eps_occ, eps_vir)
        for k in sorted({2, min(4, _visible_cores())}):
            trnblas.set_cores(k)
            e = trnblas.nki.nki_batched_pair_energy(*args)
            assert e.device == args[0].device
            assert float(e) == pytest.approx(ref, rel=1e-5)


class TestNativeAutoRouting:
    """`auto` on host inputs: small → host CPU, large → upload + aten (#62, #63);
    an explicit `set_backend("nki")` still runs the kernel."""

    @pytest.fixture
    def auto(self, require_nki, monkeypatch):
        monkeypatch.delenv("TRNBLAS_NATIVE_GEMM", raising=False)
        monkeypatch.setattr(D, "_backend", "auto")
        monkeypatch.setattr(D, "_nki_gemm_impl", lambda *a: pytest.fail("NKI GEMM launched"))
        monkeypatch.setattr(D, "_nki_syrk_impl", lambda *a, **k: pytest.fail("NKI SYRK launched"))

    def test_small_host_gemm_stays_on_host(self, auto, monkeypatch):
        monkeypatch.setattr(D, "_upload", lambda t: pytest.fail("uploaded"))
        A, B = _host(64, 64), _host(64, 64, seed=1)
        C = trnblas.gemm(1.0, A, B)
        assert C.device.type == "cpu"
        assert _rel(C, A.double() @ B.double()) < 1e-5

    def test_large_host_wrappers_run_aten(self, auto):
        A, B = _host(1024, 1024), _host(1024, 1024, seed=1)
        C = trnblas.gemm(1.0, A, B, transA=True)
        assert C.device.type == "cpu" and C.is_pinned()
        assert _rel(C, A.double().T @ B.double()) < 1e-5
        S = trnblas.syrk(1.0, A)
        assert torch.equal(S, S.T) and _rel(S, A.double() @ A.double().T) < 1e-5
        # Batch-broadcast left operand, as in the DF-MP2 example's half-transform.
        Cv = _host(256, 224, seed=2)
        X = _host(8, 256, 768, seed=3)
        Z = trnblas.batched_gemm(1.0, Cv.T.unsqueeze(0).expand(8, -1, -1), X)
        assert _rel(Z, Cv.double().T @ X.double()) < 1e-5
        n = 1024
        L = torch.tril(_host(n, n)) * 0.01 + 3 * torch.eye(n)
        R = _host(n, 2048, seed=4)
        T = trnblas.trsm(1.0, L, R, uplo="lower", trans=True)
        assert _rel(L.double().T @ T.double(), R.double()) < 1e-5
        Sy = A + A.T
        Y = trnblas.symm(1.0, Sy, B)
        assert _rel(Y, Sy.double() @ B.double()) < 1e-5

    def test_explicit_nki_runs_kernel_on_resident_and_host(self, require_nki, monkeypatch):
        monkeypatch.delenv("TRNBLAS_NATIVE_GEMM", raising=False)
        called = []
        real = D._nki_gemm_impl
        monkeypatch.setattr(D, "_nki_gemm_impl", lambda *a: called.append(1) or real(*a))
        A, B = _host(300, 200), _host(200, 600, seed=1)
        C = trnblas.gemm(1.0, A.to(DEV), B.to(DEV))
        C2 = trnblas.gemm(1.0, A, B)
        assert called == [1, 1]
        assert _rel(C.cpu(), A.double() @ B.double()) < 1e-5
        assert _rel(C2, A.double() @ B.double()) < 1e-5


class TestNativeLncGemm:
    """The LNC-split GEMM kernels (#79) against a float64 product, at sizes
    that hit every edge tile: M/N/K remainders, the odd row/column split of
    an LNC=2 core (both programs store the shared row), the small-M column
    split with 2048-wide B loads, and K chunk boundaries of the staged rows."""

    SHAPES = [
        (1, 1, 1),
        (5, 7, 3),
        (127, 129, 513),
        (257, 640, 2049),
        (1023, 1025, 1031),
        (17, 130, 2051),
        (64, 512, 4099),
        (300, 4097, 200),
        (129, 8193, 257),
    ]

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize("M,K,N", SHAPES)
    def test_kernels_match_fp64(self, M, K, N, dtype):
        ops = D._get_native_ops()
        A, B = _host(M, K).to(dtype), _host(K, N, seed=1).to(dtype)
        ref = A.double() @ B.double()
        a, b = A.to(DEV), B.to(DEV)
        at = A.T.contiguous().to(DEV)
        tol = 1e-5 if dtype == torch.float32 else 1e-2
        for out in (ops["gemm_lnc"](a, b), ops["gemm_lnc_tn"](at, b)):
            assert out.shape == (M, N) and out.dtype == dtype
            assert _rel(out.cpu(), ref) < tol

    def test_auto_routes_half_transform_to_kernel(self, monkeypatch):
        """DF-MP2 half-transform (C_occ.T @ eri), fp32 device-resident: the
        measured win region, so `auto` runs `_gemm_lnc_tn_kernel`."""
        monkeypatch.delenv("TRNBLAS_NATIVE_GEMM", raising=False)
        monkeypatch.setattr(D, "_backend", "auto")
        monkeypatch.setattr(D, "_REQUIRE_NKI", True)
        calls = []
        real = D._nki_gemm_lnc
        monkeypatch.setattr(D, "_nki_gemm_lnc", lambda *a: calls.append(1) or real(*a))
        C_occ, eri = _host(256, 32), _host(256, 196608, seed=1)
        out = trnblas.gemm(1.0, C_occ.to(DEV), eri.to(DEV), transA=True)
        assert calls == [1]
        assert _rel(out.cpu(), C_occ.double().T @ eri.double()) < 1e-5
        # bf16 and row-major A stay on aten.
        trnblas.gemm(1.0, C_occ.to(DEV).bfloat16(), eri.to(DEV).bfloat16(), transA=True)
        trnblas.gemm(1.0, C_occ.T.contiguous().to(DEV), eri.to(DEV))
        assert calls == [1]

    def test_env_lnc_forces_row_major_kernel(self, monkeypatch):
        monkeypatch.setenv("TRNBLAS_NATIVE_GEMM", "lnc")
        monkeypatch.setattr(D, "_backend", "auto")
        monkeypatch.setattr(D, "_REQUIRE_NKI", True)
        A, B = _host(301, 200), _host(200, 613, seed=1)
        out = trnblas.gemm(1.0, A.to(DEV), B.to(DEV))
        assert _rel(out.cpu(), A.double() @ B.double()) < 1e-5


class TestNativeMetricInvHalf:
    """`metric_inv_half` on a device-resident J: host LAPACK route vs device route."""

    @staticmethod
    def _spd(n):
        R = _host(n, n, seed=5).double()
        return (R @ R.T / n + torch.eye(n, dtype=torch.float64)).float()

    @pytest.mark.parametrize("route", ["host", "device"])
    @pytest.mark.parametrize("n", [71, 300])
    def test_route_on_device(self, require_nki, monkeypatch, route, n):
        monkeypatch.setenv("TRNBLAS_METRIC_SOLVE", route)
        called = []
        real = D._host_inv_chol_factor
        monkeypatch.setattr(D, "_host_inv_chol_factor", lambda J: called.append(1) or real(J))
        J = self._spd(n)
        X = trnblas.metric_inv_half(J.to(DEV))
        assert X.device.type == "neuron" and X.dtype == torch.float32
        assert called == ([1] if route == "host" else [])
        Xd, Jd = X.cpu().double(), J.double()
        resid = (Xd.T @ Jd @ Xd - torch.eye(n, dtype=torch.float64)).abs().max().item()
        assert resid < 1e-4

    def test_auto_takes_host_below_crossover(self, require_nki, monkeypatch):
        monkeypatch.delenv("TRNBLAS_METRIC_SOLVE", raising=False)
        assert D._metric_solve_route(torch.eye(71).to(DEV)) == "host"


class TestNativeHostOutput:
    """Host results come from the caching host allocator, fresh per call (#61)."""

    def test_large_host_gemm_result_is_cached_host_memory(self, require_nki, monkeypatch):
        monkeypatch.delenv("TRNBLAS_PINNED_OUTPUT", raising=False)
        A, B = _host(1024, 512), _host(512, 1024, seed=1)  # 4 MiB result
        C1 = trnblas.gemm(1.0, A, B)
        C2 = trnblas.gemm(2.0, A, B)
        assert C1.device.type == "cpu" and C1.is_pinned() and C1.is_contiguous()
        assert C1.data_ptr() != C2.data_ptr()
        ref = A.double() @ B.double()
        assert _rel(C1, ref) < 1e-5
        assert _rel(C2, 2.0 * ref) < 1e-5
        # A freed result's block is recycled, and the live one is untouched.
        del C2
        C3 = trnblas.gemm(3.0, A, B)
        assert _rel(C1, ref) < 1e-5
        assert _rel(C3, 3.0 * ref) < 1e-5

    def test_env_off_returns_pageable(self, require_nki, monkeypatch):
        monkeypatch.setenv("TRNBLAS_PINNED_OUTPUT", "0")
        A, B = _host(1024, 512), _host(512, 1024, seed=1)
        C = trnblas.gemm(1.0, A, B)
        assert not C.is_pinned()
        assert _rel(C, A.double() @ B.double()) < 1e-5

    def test_small_result_skips_cache(self, require_nki):
        A, B = _host(64, 64), _host(64, 64, seed=1)
        assert not trnblas.gemm(1.0, A, B).is_pinned()

    def test_host_syrk_batched_trsm(self, require_nki):
        A = _host(1024, 256)
        S = trnblas.syrk(1.0, A)
        assert S.is_pinned() and torch.equal(S, S.T)
        assert _rel(S, A.double() @ A.double().T) < 1e-5
        X, Y = _host(4, 512, 256), _host(4, 256, 512, seed=1)
        Z = trnblas.batched_gemm(0.5, X, Y)
        assert Z.is_pinned()
        assert _rel(Z, 0.5 * (X.double() @ Y.double())) < 1e-5
        n = 512
        L = torch.tril(_host(n, n)) * 0.01 + 3 * torch.eye(n)
        R = _host(n, 1024, seed=2)
        T = trnblas.trsm(1.0, L, R, uplo="lower")
        assert _rel(L.double() @ T.double(), R.double()) < 1e-5


class TestNativeAutoAutograd:
    """Under the default `auto` backend the host routes keep autograd (#101).

    In 0.9.0-0.11.0 `_trsm_on_host` detached host operands (and since 0.8.0
    `_host_inv_chol_factor` detached J), so `trsm` and trnsolver's
    `eigh_generalized` returned results without a graph on a Neuron host.
    No custom op runs on these routes (NKI kernels are not differentiable).
    """

    @pytest.fixture
    def auto(self, monkeypatch):
        old = trnblas.get_backend()
        trnblas.set_backend("auto")
        monkeypatch.delenv("TRNBLAS_NATIVE_GEMM", raising=False)
        monkeypatch.delenv("TRNBLAS_METRIC_SOLVE", raising=False)
        monkeypatch.setattr(D, "_nki_gemm_impl", lambda *a: pytest.fail("NKI GEMM launched"))
        yield
        trnblas.set_backend(old)

    @staticmethod
    def _ref_trsm(alpha, A, B, uplo, trans):
        tri = torch.tril(A) if uplo == "lower" else torch.triu(A)
        mat = tri.T if trans else tri
        return alpha * torch.linalg.solve_triangular(mat, B, upper=(uplo == "upper") != trans)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize(("uplo", "trans"), [("lower", False), ("upper", True)])
    def test_trsm_host_operands_keep_grad(self, auto, dtype, uplo, trans):
        n, k = 64, 16
        A0 = (torch.tril(_host(n, n)) * 0.05 + 3 * torch.eye(n)).to(dtype)
        if uplo == "upper":
            A0 = A0.T.contiguous()
        B0, W = _host(n, k, seed=1).to(dtype), _host(n, k, seed=2).to(dtype)
        assert D._trsm_route(A0, B0) == "host"
        A, B = A0.clone().requires_grad_(True), B0.clone().requires_grad_(True)
        X = trnblas.trsm(0.5, A, B, uplo=uplo, trans=trans)
        assert X.requires_grad and X.device.type == "cpu"
        (X * W).sum().backward()
        Ar, Br = A0.clone().requires_grad_(True), B0.clone().requires_grad_(True)
        (self._ref_trsm(0.5, Ar, Br, uplo, trans) * W).sum().backward()
        tol = {"atol": 1e-5, "rtol": 1e-4} if dtype == torch.float32 else {}
        torch.testing.assert_close(A.grad, Ar.grad, **tol)
        torch.testing.assert_close(B.grad, Br.grad, **tol)

    def test_trsm_host_gradcheck(self, auto):
        A = (_host(6, 6).double() + 4 * torch.eye(6, dtype=torch.float64)).requires_grad_(True)
        B = _host(6, 3, seed=1).double().requires_grad_(True)
        assert D._trsm_route(A, B) == "host"

        def f(a, b):
            return trnblas.trsm(1.0, a, b, side="left", uplo="lower")

        assert torch.autograd.gradcheck(f, (A, B))
        assert torch.autograd.gradgradcheck(f, (A, B))

    def test_metric_inv_half_device_J_keeps_grad(self, auto):
        n = 71
        R = _host(n, n, seed=5).double()
        J0 = (R @ R.T / n + torch.eye(n, dtype=torch.float64)).float()
        W = _host(n, n, seed=6)
        J = J0.to(DEV).requires_grad_(True)
        assert D._metric_solve_route(J) == "host"
        X = trnblas.metric_inv_half(J)
        assert X.requires_grad and X.device.type == DEV
        (X * W.to(DEV)).sum().backward()
        assert J.grad is not None and J.grad.device.type == DEV
        Jr = J0.detach().double().requires_grad_(True)
        Lr = torch.linalg.cholesky(Jr)
        Xr = torch.linalg.solve_triangular(Lr.T, torch.eye(n, dtype=torch.float64), upper=True)
        (Xr * W.double()).sum().backward()
        assert _rel(J.grad.cpu(), Jr.grad) < 1e-5

    def test_trnsolver_eigh_generalized_grad(self, auto):
        trnsolver = pytest.importorskip("trnsolver")
        n = 5
        R, S = _host(n, n, seed=7).double(), _host(n, n, seed=8).double()
        A = (0.5 * (R + R.T)).requires_grad_(True)
        B = (S @ S.T / n + torch.eye(n, dtype=torch.float64)).requires_grad_(True)
        w = trnsolver.eigh_generalized(A, B)[0]
        assert w.requires_grad, "eigh_generalized output detached from its inputs"

        def f(a, b):
            return trnsolver.eigh_generalized(0.5 * (a + a.T), 0.5 * (b + b.T))[0]

        assert torch.autograd.gradcheck(f, (A, B))

        def fr(a, b):  # torch: eigenvalues of L^-1 A L^-T
            L = torch.linalg.cholesky(0.5 * (b + b.T))
            Li = torch.linalg.solve_triangular(L, torch.eye(n, dtype=b.dtype), upper=False)
            return torch.linalg.eigvalsh(Li @ (0.5 * (a + a.T)) @ Li.T)

        gw = torch.arange(1.0, n + 1, dtype=torch.float64)
        w, wr = f(A, B), fr(A, B)
        torch.testing.assert_close(w, wr)
        ga, gb = torch.autograd.grad((w * gw).sum(), (A, B))
        gar, gbr = torch.autograd.grad((wr * gw).sum(), (A, B))
        torch.testing.assert_close(ga, gar)
        torch.testing.assert_close(gb, gbr)


class TestNativeNoKernelFloat64Warning:
    """Explicit `nki`, ops with no kernel, float64 on the device: device aten at
    fp32 precision with one UserWarning per op (probe table on #91)."""

    @pytest.fixture
    def nki_backend(self, monkeypatch):
        old = trnblas.get_backend()
        trnblas.set_backend("nki")
        monkeypatch.setattr(D, "_fp32_cast_warned", set())
        monkeypatch.setattr(D, "_fp64_host_warned", set())
        yield
        trnblas.set_backend(old)

    @staticmethod
    def _cases():
        S = _host(64, 64, seed=3).double()
        return {
            "symm": (
                lambda A, B: trnblas.symm(1.0, A, B),
                (S + S.T, _host(64, 32, seed=4).double()),
            ),
            "dot": (trnblas.dot, (_host(4096, seed=5).double(), _host(4096, seed=6).double())),
        }

    @pytest.mark.parametrize("name", ["symm", "dot"])
    def test_device_float64_warns_once(self, nki_backend, name):
        import warnings

        fn, args = self._cases()[name]
        ref = fn(*args)
        dev = [a.to(DEV) for a in args]
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            outs = [fn(*dev) for _ in range(3)]
        msgs = [w for w in rec if "precision is reduced to float32" in str(w.message)]
        assert len(msgs) == 1, [str(w.message) for w in rec]
        assert f"trnblas {name}:" in str(msgs[0].message)
        for got in outs:
            assert got.device.type == "neuron" and got.dtype == torch.float64
            assert _rel(got.cpu(), ref) < 1e-5  # fp32 precision, as the warning says

    @pytest.mark.parametrize("name", ["symm", "dot"])
    def test_require_nki_still_raises(self, nki_backend, monkeypatch, name):
        monkeypatch.setattr(D, "_REQUIRE_NKI", True)
        fn, args = self._cases()[name]
        with pytest.raises(NotImplementedError, match="TRNBLAS_REQUIRE_NKI"):
            fn(*[a.to(DEV) for a in args])

    @pytest.mark.parametrize("name", ["symm", "dot"])
    def test_host_float64_and_auto_unchanged(self, nki_backend, name):
        import warnings

        fn, args = self._cases()[name]
        ref = fn(*args)
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            got_host = fn(*args)  # host float64 under nki: torch at float64
            trnblas.set_backend("auto")
            got_auto = fn(*[a.to(DEV) for a in args])  # host route, its own warning
        assert not [w for w in rec if "precision is reduced to float32" in str(w.message)]
        torch.testing.assert_close(got_host, ref, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(got_auto.cpu(), ref, rtol=1e-12, atol=1e-12)


class TestNativeKernelOpOffCastFloat64Warning:
    """Explicit `nki`, ops WITH a kernel, float64 / complex128 on the device that
    does not take the kernel's float32 cast (#103): device aten at fp32
    precision with one UserWarning per op; REQUIRE_NKI raises; left trsm on
    complex128 solves on the host at full precision with no warning.

    Device complex128 support in aten is not probed yet: a case the device
    rejects is skipped with the error, which is itself the probe result.
    """

    MSG = "on the neuron device run on device aten; precision is reduced to float32"

    @pytest.fixture
    def nki_backend(self, monkeypatch):
        old = trnblas.get_backend()
        trnblas.set_backend("nki")
        monkeypatch.setattr(D, "_fp32_cast_warned", set())
        monkeypatch.setattr(D, "_fp64_host_warned", set())
        yield
        trnblas.set_backend(old)

    @staticmethod
    def _cases():
        L = torch.tril(_host(256, 256, seed=7).double() * 0.01) + 4 * torch.eye(256).double()
        X = _host(512, 512, seed=8).double()
        J = X @ X.T / 512 + torch.eye(512).double()
        A64, B64 = _host(256, 192, seed=1).double(), _host(192, 128, seed=2).double()
        # Genuinely complex operands: `A64.to(c)` has a zero imaginary part, so
        # an error in the imaginary part of the result could not show (#113).
        Ac = torch.complex(A64, _host(256, 192, seed=11).double())
        Bc = torch.complex(B64, _host(192, 128, seed=12).double())
        return {
            "gemm-c128": ("gemm", lambda A, B: trnblas.gemm(1.0, A, B), (Ac, Bc)),
            "gemm-3d-f64": (
                "gemm",
                lambda A, B: trnblas.gemm(1.0, A, B),
                (A64.reshape(2, 128, 192), B64.reshape(1, 192, 128)),
            ),
            "gemm-f32-C_f64": (
                "gemm",
                lambda A, B, C: trnblas.gemm(1.0, A, B, beta=1.0, C=C),
                (A64.float(), B64.float(), _host(256, 128, seed=3).double()),
            ),
            "syrk-c128": ("syrk", lambda A: trnblas.syrk(1.0, A), (Ac,)),
            "trsm-right-f64": (
                "trsm",
                lambda A, B: trnblas.trsm(1.0, A, B, side="right", uplo="lower"),
                (L, _host(64, 256, seed=4).double()),
            ),
            "metric_inv_half-device-f64": ("metric_inv_half", trnblas.metric_inv_half, (J,)),
            "batched_pair_energy-aten-f64": (
                "batched_pair_energy",
                trnblas.nki.nki_batched_pair_energy,
                (
                    _host(8, 64, 128, seed=5).double() * 0.1,
                    -torch.linspace(1.0, 2.0, 8).double(),
                    torch.linspace(0.5, 1.5, 64).double(),
                ),
            ),
        }

    CASES = [
        "gemm-c128",
        "gemm-3d-f64",
        "gemm-f32-C_f64",
        "syrk-c128",
        "trsm-right-f64",
        "metric_inv_half-device-f64",
        "batched_pair_energy-aten-f64",
    ]

    def _setup(self, monkeypatch, case):
        if case == "metric_inv_half-device-f64":
            monkeypatch.setenv("TRNBLAS_METRIC_SOLVE", "device")
        if case.startswith("batched_pair_energy"):
            monkeypatch.setenv("TRNBLAS_PAIR_ENERGY", "aten")

    @pytest.mark.parametrize("case", CASES)
    def test_device_float64_off_the_cast_warns_once(self, nki_backend, monkeypatch, case):
        import warnings

        self._setup(monkeypatch, case)
        op, fn, args = self._cases()[case]
        trnblas.set_backend("pytorch")
        ref = fn(*args)  # host float64 reference
        trnblas.set_backend("nki")
        dev = [a.to(DEV) for a in args]
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            try:
                outs = [fn(*dev) for _ in range(3)]
            except RuntimeError as exc:
                pytest.skip(f"{case}: the neuron device rejects it: {exc}")
        msgs = [w for w in rec if f"trnblas {op}:" in str(w.message) and self.MSG in str(w.message)]
        assert len(msgs) == 1, [str(w.message) for w in rec]
        for got in outs:
            assert got.device.type == "neuron" and got.dtype == ref.dtype
            assert _rel(got.cpu(), ref) < 1e-4  # fp32 precision, as the warning says

    @pytest.mark.parametrize("case", CASES)
    def test_require_nki_raises(self, nki_backend, monkeypatch, case):
        self._setup(monkeypatch, case)
        monkeypatch.setattr(D, "_REQUIRE_NKI", True)
        _, fn, args = self._cases()[case]
        with pytest.raises(NotImplementedError, match="TRNBLAS_REQUIRE_NKI"):
            fn(*[a.to(DEV) for a in args])

    def test_left_trsm_complex128_solves_on_host_quietly(self, nki_backend):
        import warnings

        c = torch.complex128
        L = torch.tril(_host(256, 256, seed=7).double() * 0.01) + 4 * torch.eye(256).double()
        Li = torch.tril(_host(256, 256, seed=13).double() * 0.01)  # complex diagonal too
        A = torch.complex(L, Li)
        B = torch.complex(_host(256, 32, seed=9).double(), _host(256, 32, seed=14).double())
        assert A.dtype == B.dtype == c
        ref = torch.linalg.solve_triangular(A, B, upper=False)
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            got = trnblas.trsm(1.0, A.to(DEV), B.to(DEV), uplo="lower")
        assert not [w for w in rec if "precision is reduced to float32" in str(w.message)]
        assert got.device.type == "neuron" and got.dtype == c
        torch.testing.assert_close(got.cpu(), ref, rtol=1e-10, atol=1e-10)
