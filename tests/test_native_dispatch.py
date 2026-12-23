"""
Dispatch-path selection (native TorchNeuron vs XLA vs CPU), launch routing,
lazy registration of the `trnblas::` custom ops, and the dormant XLA
deprecation hook.

CPU-only: `torch_neuronx` and `torch_xla` are replaced with stand-ins via
`sys.modules` / `find_spec` monkeypatching, so these run in the default
`pytest -m "not neuron"` job on any host.
"""

import importlib.util
import os
import subprocess
import sys
import types
import warnings

import pytest
import torch
from _ozaki_ref import DEVICE_SPLIT_KERNELS, device_split_ops

import trnblas
import trnblas.nki
from trnblas import fp64, ozaki, ozaki2
from trnblas.nki import dispatch, fp64_kernels

_REAL_FIND_SPEC = importlib.util.find_spec

GEMM_OPS = {f"gemm_{tm}_{tk}_{tn}" for tm, tk, tn in dispatch._TILE_CANDIDATES}
EXPECTED_OPS = GEMM_OPS | {
    "gemm_ragged",
    "gemm_lnc",
    "gemm_lnc_tn",
    "syrk",
    "mp2_energy",
    "fused_gemm_energy",
    "batched_pair",
    "j_batched",
    "pair_energy_sym",
    "ozaki_gemm",
    "ozaki_gemm_auto",
    "ozaki_gemm_tile",
    "ozaki_gemm_dp1",
    "ozaki_gemm_auto_dp1",
    "ozaki_gemm_tile_dp1",
    "ozaki_emax",
    "ozaki_emax_col",
    "ozaki_split",
    "ozaki_split_col",
    "ozaki_split_vec",
    "ozaki_split_col_vec",
    *(f"ozaki2_{kind}_{fam}" for kind in ("gemm", "crt", "fused") for fam in ("b7", "b8", "b9")),
}


@pytest.fixture(autouse=True)
def reset_dispatch_state(monkeypatch):
    """Each test sees an undetected path and an unregistered op table."""
    monkeypatch.setattr(dispatch, "_dispatch_path", None)
    monkeypatch.setattr(dispatch, "_native_ops", None)
    monkeypatch.setattr(dispatch, "_xla_deprecation_warned", False)
    monkeypatch.delenv("TRNSCI_NKI_DISPATCH", raising=False)
    monkeypatch.delenv("TRNSCI_XLA_DEPRECATION", raising=False)
    monkeypatch.delenv("TRNBLAS_BATCHED_PAIR_CHUNK_THRESHOLD", raising=False)
    monkeypatch.delenv("TRNBLAS_PAIR_ENERGY", raising=False)
    monkeypatch.delenv("TRNBLAS_NATIVE_GEMM", raising=False)
    monkeypatch.delenv("TRNBLAS_METRIC_SOLVE", raising=False)
    # Drop any `_native` left by an earlier test so registration re-runs.
    monkeypatch.delitem(sys.modules, "trnblas.nki._native", raising=False)
    monkeypatch.delattr(trnblas.nki, "_native", raising=False)
    yield


def _fake_native_torch_neuronx(device_count=1, recorded=None):
    """Stand-in for the TorchNeuron `torch_neuronx` (exports `nki_op`)."""
    mod = types.ModuleType("torch_neuronx")

    def nki_op(name, fn=None, mutates_args={}, fake_fn=None):  # noqa: B006
        def dec(f):
            if recorded is not None:
                recorded[name] = (f, mutates_args, fake_fn)
            return f

        return dec if fn is None else dec(fn)

    mod.nki_op = nki_op
    mod.device_count = lambda: device_count
    return mod


def _fake_xla_torch_neuronx():
    """Stand-in for the XLA-lineage `torch_neuronx` (no `nki_op`)."""
    mod = types.ModuleType("torch_neuronx")
    mod.trace = lambda *a, **k: None
    return mod


def _set_torch_xla_present(monkeypatch, present: bool):
    def find_spec(name, *args, **kwargs):
        if name == "torch_xla":
            return object() if present else None
        return _REAL_FIND_SPEC(name, *args, **kwargs)

    monkeypatch.setattr(dispatch.importlib.util, "find_spec", find_spec)


def _accept_neuron_device(monkeypatch):
    # Off-hardware, "neuron" is not a registered torch device type.
    real_device = torch.device

    def device(spec, *args, **kwargs):
        if spec == dispatch._NEURON_DEVICE:
            return real_device("cpu")
        return real_device(spec, *args, **kwargs)

    monkeypatch.setattr(dispatch.torch, "device", device)


class TestDispatchPathSelection:
    def test_native_when_nki_op_and_device(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "torch_neuronx", _fake_native_torch_neuronx())
        _accept_neuron_device(monkeypatch)
        _set_torch_xla_present(monkeypatch, True)
        assert dispatch._get_dispatch_path() == "native"

    def test_native_probe_does_not_touch_torch_xla(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "torch_neuronx", _fake_native_torch_neuronx())
        _accept_neuron_device(monkeypatch)
        # Any import of torch_xla would raise ImportError; any spec lookup
        # would fail the test.
        monkeypatch.setitem(sys.modules, "torch_xla", None)

        def find_spec(name, *args, **kwargs):
            assert name != "torch_xla", "native probe must not look up torch_xla"
            return _REAL_FIND_SPEC(name, *args, **kwargs)

        monkeypatch.setattr(dispatch.importlib.util, "find_spec", find_spec)
        assert dispatch._get_dispatch_path() == "native"

    def test_xla_when_torch_neuronx_has_no_nki_op(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "torch_neuronx", _fake_xla_torch_neuronx())
        _set_torch_xla_present(monkeypatch, True)
        assert dispatch._get_dispatch_path() == "xla"

    def test_xla_when_native_has_no_device(self, monkeypatch):
        monkeypatch.setitem(
            sys.modules, "torch_neuronx", _fake_native_torch_neuronx(device_count=0)
        )
        _accept_neuron_device(monkeypatch)
        _set_torch_xla_present(monkeypatch, True)
        assert dispatch._get_dispatch_path() == "xla"

    def test_not_native_when_neuron_device_type_unregistered(self, monkeypatch):
        # torch_neuronx imported but "neuron" is not a torch device type
        # (e.g. another backend owns PrivateUse1).
        monkeypatch.setitem(sys.modules, "torch_neuronx", _fake_native_torch_neuronx())
        _set_torch_xla_present(monkeypatch, False)
        assert dispatch._get_dispatch_path() == "cpu"

    def test_not_native_when_device_count_raises(self, monkeypatch):
        mod = _fake_native_torch_neuronx()

        def boom():
            raise RuntimeError("no runtime")

        mod.device_count = boom
        monkeypatch.setitem(sys.modules, "torch_neuronx", mod)
        _accept_neuron_device(monkeypatch)
        _set_torch_xla_present(monkeypatch, False)
        assert dispatch._get_dispatch_path() == "cpu"

    def test_cpu_when_nothing_installed(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "torch_neuronx", None)  # import raises
        _set_torch_xla_present(monkeypatch, False)
        assert dispatch._get_dispatch_path() == "cpu"

    def test_detection_is_cached(self, monkeypatch):
        calls = []

        def detect():
            calls.append(1)
            return "xla"

        monkeypatch.setattr(dispatch, "_detect_dispatch_path", detect)
        assert dispatch._get_dispatch_path() == "xla"
        assert dispatch._get_dispatch_path() == "xla"
        assert len(calls) == 1


class TestDispatchOverride:
    """TRNSCI_NKI_DISPATCH=auto|native|xla (suite-wide) pins the path."""

    def _both_lineages(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "torch_neuronx", _fake_native_torch_neuronx())
        _accept_neuron_device(monkeypatch)
        _set_torch_xla_present(monkeypatch, True)

    def test_auto_prefers_native(self, monkeypatch):
        self._both_lineages(monkeypatch)
        monkeypatch.setenv("TRNSCI_NKI_DISPATCH", "auto")
        assert dispatch._get_dispatch_path() == "native"

    def test_force_xla_when_both_available(self, monkeypatch):
        self._both_lineages(monkeypatch)
        monkeypatch.setenv("TRNSCI_NKI_DISPATCH", "XLA")
        assert dispatch._get_dispatch_path() == "xla"

    def test_force_native_without_backend_raises(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "torch_neuronx", _fake_xla_torch_neuronx())
        _set_torch_xla_present(monkeypatch, True)
        monkeypatch.setenv("TRNSCI_NKI_DISPATCH", "native")
        with pytest.raises(RuntimeError, match="TRNSCI_NKI_DISPATCH=native"):
            dispatch._get_dispatch_path()

    def test_force_xla_without_torch_xla_raises(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "torch_neuronx", _fake_native_torch_neuronx())
        _accept_neuron_device(monkeypatch)
        _set_torch_xla_present(monkeypatch, False)
        monkeypatch.setenv("TRNSCI_NKI_DISPATCH", "xla")
        with pytest.raises(RuntimeError, match="TRNSCI_NKI_DISPATCH=xla"):
            dispatch._get_dispatch_path()

    def test_unknown_value_raises(self, monkeypatch):
        monkeypatch.setenv("TRNSCI_NKI_DISPATCH", "cuda")
        with pytest.raises(ValueError, match="auto, native, or xla"):
            dispatch._get_dispatch_path()


class TestXlaDeprecationHook:
    """Dormant until TorchNeuron GA (trnsci/trnsci#35): off unless
    TRNSCI_XLA_DEPRECATION=1, then a single DeprecationWarning."""

    def _xla_only(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "torch_neuronx", _fake_xla_torch_neuronx())
        _set_torch_xla_present(monkeypatch, True)

    def test_off_by_default(self, monkeypatch):
        self._xla_only(monkeypatch)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert dispatch._get_dispatch_path() == "xla"

    def test_fires_once_when_enabled(self, monkeypatch):
        self._xla_only(monkeypatch)
        monkeypatch.setenv("TRNSCI_XLA_DEPRECATION", "1")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            assert dispatch._get_dispatch_path() == "xla"
            # Re-detection in the same process must not warn again.
            dispatch._dispatch_path = None
            assert dispatch._get_dispatch_path() == "xla"
        dep = [w for w in caught if issubclass(w.category, DeprecationWarning)]
        assert len(dep) == 1
        assert str(dep[0].message) == (
            "the PyTorch/XLA path is deprecated on Trn2/Trn3; use TorchNeuron (native). "
            "Trn1/Inf2 remain supported in maintenance mode."
        )

    def test_never_fires_on_native(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "torch_neuronx", _fake_native_torch_neuronx())
        _accept_neuron_device(monkeypatch)
        _set_torch_xla_present(monkeypatch, True)
        monkeypatch.setenv("TRNSCI_XLA_DEPRECATION", "1")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert dispatch._get_dispatch_path() == "native"


class TestLaunchRouting:
    def test_native_launch_uses_custom_op_not_xla(self, monkeypatch):
        monkeypatch.setattr(dispatch, "_dispatch_path", "native")
        monkeypatch.setattr(dispatch, "_NEURON_DEVICE", "cpu")
        seen = {}

        def op(a, b):
            seen["args"] = (a, b)
            return a + b

        monkeypatch.setattr(dispatch, "_native_ops", {"gemm_ragged": op})

        def no_xla(*t):
            raise AssertionError("_to_xla must not run on the native path")

        def no_kernel(*t):
            raise AssertionError("raw kernel must not be called on the native path")

        monkeypatch.setattr(dispatch, "_to_xla", no_xla)
        out = dispatch._launch(no_kernel, "gemm_ragged", torch.ones(2, 1), torch.ones(2, 1))
        assert torch.equal(out, torch.full((2, 1), 2.0))
        assert out.device.type == "cpu"

    def test_xla_launch_calls_kernel_via_to_xla(self, monkeypatch):
        monkeypatch.setattr(dispatch, "_dispatch_path", "xla")
        moved = []

        def fake_to_xla(*tensors):
            moved.append(len(tensors))
            return list(tensors), tensors[0].device

        monkeypatch.setattr(dispatch, "_to_xla", fake_to_xla)

        def no_ops():
            raise AssertionError("native ops must not load on the XLA path")

        monkeypatch.setattr(dispatch, "_get_native_ops", no_ops)
        out = dispatch._launch(lambda x: x * 3, "syrk", torch.ones(4, 1))
        assert moved == [1]
        assert torch.equal(out, torch.full((4, 1), 3.0))

    def test_cpu_launch_keeps_pre_native_behaviour(self, monkeypatch):
        # No device path: the launch goes through `_to_xla`, which raises
        # when torch_xla is absent, the same failure as before.
        monkeypatch.setattr(dispatch, "_dispatch_path", "cpu")
        monkeypatch.setitem(sys.modules, "torch_xla", None)
        with pytest.raises(ImportError):
            dispatch._launch(lambda x: x, "syrk", torch.ones(1, 1))


class _FakeKernel:
    """Stands in for an `@nki.jit` kernel (has `.func`)."""

    func = None


class TestEagerHandle:
    """Eager native calls go through a cached handle, not the custom op.

    The op name is a real kernel ("syrk"): `_call_kernel` refuses names with
    no `_KERNEL_DTYPES` entry (trnsci/trnsci#35)."""

    @pytest.fixture
    def eager(self, monkeypatch):
        monkeypatch.setattr(dispatch, "_dispatch_path", "native")
        monkeypatch.setattr(dispatch, "_eager_handles", {})
        monkeypatch.setattr(dispatch, "_eager_call_ok", lambda tensors: True)
        built = []

        def wrap(kernel):
            built.append(kernel)
            return lambda *t: ("handle", t)

        monkeypatch.setattr(dispatch, "_wrap_nki", wrap)

        def op(*t):
            return ("op", t)

        monkeypatch.setattr(dispatch, "_native_ops", {"syrk": op})
        return built

    def test_handle_built_once_and_skips_op(self, eager):
        k = _FakeKernel()
        x = torch.ones(1)
        for _ in range(3):
            assert dispatch._call_kernel(k, "syrk", x)[0] == "handle"
        assert eager == [k]

    def test_one_handle_per_kernel(self, eager):
        k1, k2 = _FakeKernel(), _FakeKernel()
        dispatch._call_kernel(k1, "syrk", torch.ones(1))
        dispatch._call_kernel(k2, "syrk", torch.ones(1))
        dispatch._call_kernel(k1, "syrk", torch.ones(1))
        assert eager == [k1, k2]

    def test_non_jit_callable_uses_op(self, eager):
        assert dispatch._call_kernel(lambda x: x, "syrk", torch.ones(1))[0] == "op"
        assert eager == []

    def test_no_handle_api_uses_op(self, eager, monkeypatch):
        monkeypatch.setattr(dispatch, "_wrap_nki", False)
        assert dispatch._call_kernel(_FakeKernel(), "syrk", torch.ones(1))[0] == "op"

    def test_missing_nki_api_resolves_to_unavailable(self, monkeypatch):
        monkeypatch.setattr(dispatch, "_eager_handles", {})
        monkeypatch.setattr(dispatch, "_wrap_nki", None)
        monkeypatch.setitem(sys.modules, "torch_neuronx", types.ModuleType("torch_neuronx"))
        assert dispatch._eager_handle(_FakeKernel()) is None
        assert dispatch._wrap_nki is False

    def test_torch_neuronx_missing_resolves_to_unavailable(self, monkeypatch):
        monkeypatch.setattr(dispatch, "_eager_handles", {})
        monkeypatch.setattr(dispatch, "_wrap_nki", None)
        monkeypatch.setitem(sys.modules, "torch_neuronx", None)
        assert dispatch._eager_handle(_FakeKernel()) is None
        assert dispatch._wrap_nki is False


class TestEagerCallOk:
    """Only plain, grad-free, non-int64 neuron tensors outside compile qualify."""

    @pytest.fixture
    def cpu_is_kernel_device(self, monkeypatch):
        monkeypatch.setattr(dispatch, "_NEURON_DEVICE", "cpu")

    def test_plain_tensors_accepted(self, cpu_is_kernel_device):
        assert dispatch._eager_call_ok([torch.ones(2), torch.ones(3, dtype=torch.bfloat16)])

    def test_requires_grad_rejected(self, cpu_is_kernel_device):
        assert not dispatch._eager_call_ok([torch.ones(2), torch.ones(2, requires_grad=True)])

    def test_int64_rejected(self, cpu_is_kernel_device):
        assert not dispatch._eager_call_ok([torch.ones(2, dtype=torch.int64)])

    def test_subclass_rejected(self, cpu_is_kernel_device):
        assert not dispatch._eager_call_ok([torch.nn.Parameter(torch.ones(2), False)])

    def test_cpu_tensors_rejected(self):
        assert not dispatch._eager_call_ok([torch.ones(1)])

    def test_flag_off(self, monkeypatch):
        monkeypatch.setattr(dispatch, "_EAGER_HANDLE_ENABLED", False)
        assert not dispatch._eager_call_ok([])

    def test_compiling(self, monkeypatch):
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
        assert not dispatch._eager_call_ok([])

    def test_no_tensors_outside_compile(self):
        assert dispatch._eager_call_ok([])

    def test_flag_parsed_from_env(self):
        code = "import trnblas.nki.dispatch as d; print(d._EAGER_HANDLE_ENABLED)"
        for value, expect in (("0", "False"), ("off", "False"), ("1", "True"), ("", "True")):
            out = subprocess.run(
                [sys.executable, "-c", code],
                env={**os.environ, "TRNBLAS_NKI_EAGER_HANDLE": value},
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            assert out.splitlines()[-1] == expect, value


@pytest.fixture
def native_stub(monkeypatch):
    """Native path on CPU: every op is a torch stand-in that records its name.

    The raw kernels are sentinels that fail if called, so a host wrapper that
    bypasses the custom op (or `_to_xla`) fails the test.
    """
    calls: list[str] = []
    monkeypatch.setattr(dispatch, "HAS_NKI", True)
    monkeypatch.setattr(dispatch, "_REQUIRE_NKI", True)
    monkeypatch.setattr(dispatch, "_USE_SIMULATOR", False)
    monkeypatch.setattr(dispatch, "_AUTOTUNE_ENABLED", False)
    monkeypatch.setattr(dispatch, "_RAGGED_ENABLED", True)
    monkeypatch.setattr(dispatch, "_dispatch_path", "native")
    monkeypatch.setattr(dispatch, "_NEURON_DEVICE", "cpu")

    def no_xla(*t):
        raise AssertionError("_to_xla must not run on the native path")

    monkeypatch.setattr(dispatch, "_to_xla", no_xla)

    def sentinel(name):
        def k(*a):
            raise AssertionError(f"raw kernel {name} called on the native path")

        return k

    for name in (
        "_gemm_kernel_ragged",
        "_gemm_lnc_kernel",
        "_gemm_lnc_tn_kernel",
        "_syrk_kernel",
        "_mp2_energy_kernel",
        "_fused_gemm_energy_kernel",
        "_batched_pair_kernel",
        "_j_batched_kernel",
        "_ozaki_gemm_kernel",
        "_ozaki_gemm_auto_kernel",
        "_ozaki_gemm_tile_kernel",
        "_ozaki_gemm_dp1_kernel",
        "_ozaki_gemm_auto_dp1_kernel",
        "_ozaki_gemm_tile_dp1_kernel",
        *DEVICE_SPLIT_KERNELS,
    ):
        monkeypatch.setattr(dispatch, name, sentinel(name), raising=False)
    monkeypatch.setattr(
        dispatch,
        "_gemm_kernel_registry",
        {t: sentinel(str(t)) for t in dispatch._TILE_CANDIDATES},
    )

    def rec(name, fn):
        def op(*a):
            calls.append(name)
            return fn(*a)

        return op

    pair = 128
    ops = {n: rec(n, lambda a, b: a @ b) for n in GEMM_OPS | {"gemm_ragged", "gemm_lnc"}}
    ops["gemm_lnc_tn"] = rec("gemm_lnc_tn", lambda at, b: at.T @ b)
    ops["syrk"] = rec("syrk", lambda a: a @ a.T)
    ops["mp2_energy"] = rec(
        "mp2_energy", lambda t, ec, ef, vc, vr: torch.zeros(1, ec.shape[1] * ef.shape[1])
    )
    ops["fused_gemm_energy"] = rec(
        "fused_gemm_energy", lambda bi, bj, eo, vc, vr: torch.zeros(bi.shape[0], 1)
    )
    ops["batched_pair"] = rec(
        "batched_pair", lambda B, eo, vc, vr: torch.zeros(pair, B.shape[0] ** 2)
    )
    ops["j_batched"] = rec(
        "j_batched", lambda bi, B, eoi, eor, vc, vr: torch.zeros(pair, B.shape[0])
    )
    ops["pair_energy_sym"] = rec(
        "pair_energy_sym", lambda bi, Bw, eoi, eow, vc, vr: torch.zeros(pair, Bw.shape[0])
    )
    for name in ("ozaki_gemm", "ozaki_gemm_auto", "ozaki_gemm_tile"):  # slice loads, #182
        for dp, suffix in ((2, ""), (1, "_dp1")):  # and schedules, #192: each op its own
            ops[name + suffix] = rec(
                name + suffix,
                lambda at, b, dp=dp: torch.from_numpy(ozaki.reference_from_digits(at, b, dp)),
            )
    for name, fn in device_split_ops().items():
        ops[name] = rec(name, fn)
    # the gemm_fp64 device combine (#125) launches through fp64_kernels.call
    ff_bits = rec("fp64_ff_bits", lambda *t: torch.from_numpy(fp64.ff_bits_kernel_reference(*t)))

    def fp64_call(name, *t, simulate=False):
        assert name == "_fp64_ff_bits_kernel" and not simulate
        return ff_bits(*t)

    monkeypatch.setattr(fp64_kernels, "call", fp64_call)
    for fam in ("b7", "b8", "b9"):  # Ozaki II (#132): the kernels' host references
        ops[f"ozaki2_gemm_{fam}"] = rec(
            f"ozaki2_gemm_{fam}",
            lambda at, b, f=fam: torch.from_numpy(ozaki2.reference_residue_gemm(at, b, f)),
        )
        ops[f"ozaki2_fused_{fam}"] = rec(
            f"ozaki2_fused_{fam}",
            lambda at, b, f=fam: torch.from_numpy(
                ozaki2.crt_device(
                    ozaki2.reference_residue_gemm(at, b, f), ozaki2.crt(f, at.shape[0])
                )
            ),
        )
        ops[f"ozaki2_crt_{fam}"] = rec(
            f"ozaki2_crt_{fam}",
            lambda r, f=fam: torch.from_numpy(
                ozaki2.crt_device(r.numpy(), ozaki2.crt(f, r.shape[0]))
            ),
        )
    assert set(ops) == EXPECTED_OPS
    monkeypatch.setattr(dispatch, "_native_ops", ops)
    return calls


class TestHostWrappersOnNativePath:
    """Every host wrapper reaches its `trnblas::` op, never `_to_xla`.

    Under an explicit `set_backend("nki")`; `auto` routes host GEMMs to the
    host or to aten (see TestNativeGemmPolicy).
    """

    @pytest.fixture(autouse=True)
    def explicit_nki(self, monkeypatch):
        monkeypatch.setattr(dispatch, "_backend", "nki")

    def test_gemm_aligned_uses_default_tile_op(self, native_stub):
        A, B = torch.randn(256, 128), torch.randn(128, 512)
        out = dispatch.nki_gemm(A, B)
        assert native_stub == ["gemm_128_128_512"]
        torch.testing.assert_close(out, A @ B)

    def test_gemm_ragged_uses_ragged_op_without_pad(self, native_stub, monkeypatch):
        pads = []
        orig_pad = dispatch._pad_gemm_operands
        monkeypatch.setattr(
            dispatch, "_pad_gemm_operands", lambda *a: pads.append(1) or orig_pad(*a)
        )
        A, B = torch.randn(127, 129), torch.randn(129, 513)
        out = dispatch.nki_gemm(A, B)
        assert native_stub == ["gemm_ragged"]
        assert pads == [], "native ragged path must not pad in torch"
        torch.testing.assert_close(out, A @ B)

    def test_batched_gemm(self, native_stub):
        A, B = torch.randn(3, 128, 128), torch.randn(3, 128, 128)
        out = dispatch.nki_batched_gemm(A, B)
        assert native_stub == ["gemm_128_128_512"] * 3
        torch.testing.assert_close(out, torch.bmm(A, B))

    def test_syrk(self, native_stub):
        A = torch.randn(256, 128)
        out = dispatch.nki_syrk(A)
        assert native_stub == ["syrk"]
        torch.testing.assert_close(out, A @ A.T)

    def test_gemm_fp64_uses_ozaki_op(self, native_stub):
        A = torch.randn(130, 300, dtype=torch.float64)
        B = torch.randn(300, 70, dtype=torch.float64)
        out = trnblas.gemm_fp64(A, B)
        # A split per row and B per column on the device (#123), then the GEMM
        split = ["ozaki_emax", "ozaki_split", "ozaki_emax_col", "ozaki_split_col"]
        assert native_stub == [*split, "ozaki_gemm", "fp64_ff_bits"]
        assert torch.equal(out, ozaki.reference_gemm(A, B))

    @pytest.mark.parametrize(
        "env,sfx", [("", ""), ("balanced", ""), (" Vector ", "_vec"), ("vector", "_vec")]
    )
    def test_gemm_fp64_split_engines_env_picks_the_ops(self, native_stub, monkeypatch, env, sfx):
        """TRNBLAS_OZAKI_SPLIT_ENGINES (#186): the balanced split ops by
        default, the 0.19.1 ones under "vector"; the same digits."""
        monkeypatch.setenv("TRNBLAS_OZAKI_SPLIT_ENGINES", env)
        A = torch.randn(130, 300, dtype=torch.float64)
        B = torch.randn(300, 70, dtype=torch.float64)
        out = trnblas.gemm_fp64(A, B)
        split = ["ozaki_emax", f"ozaki_split{sfx}", "ozaki_emax_col", f"ozaki_split_col{sfx}"]
        assert native_stub == [*split, "ozaki_gemm", "fp64_ff_bits"]
        assert torch.equal(out, ozaki.reference_gemm(A, B))

    def test_split_engines_env_rejects_unknown(self, monkeypatch):
        monkeypatch.setenv("TRNBLAS_OZAKI_SPLIT_ENGINES", "gpsimd")
        with pytest.raises(ValueError, match="TRNBLAS_OZAKI_SPLIT_ENGINES"):
            dispatch._oz_split_kernel(True)

    @pytest.mark.parametrize(
        "value,op",
        [
            ("", "ozaki_gemm"),
            ("hwdge", "ozaki_gemm"),
            (" Auto ", "ozaki_gemm_auto"),
            ("tile", "ozaki_gemm_tile"),
        ],
    )
    def test_gemm_fp64_loads_env_picks_the_kernel(self, native_stub, monkeypatch, value, op):
        """TRNBLAS_OZAKI_GEMM_LOADS (#182) picks the slice-load variant per launch."""
        monkeypatch.setenv("TRNBLAS_OZAKI_GEMM_LOADS", value)
        A = torch.randn(130, 300, dtype=torch.float64)
        B = torch.randn(300, 70, dtype=torch.float64)
        out = trnblas.gemm_fp64(A, B)
        assert [c for c in native_stub if c.startswith("ozaki_gemm")] == [op]
        assert torch.equal(out, ozaki.reference_gemm(A, B))

    def test_gemm_fp64_loads_env_rejects_unknown(self, native_stub, monkeypatch):
        monkeypatch.setenv("TRNBLAS_OZAKI_GEMM_LOADS", "chunk")
        with pytest.raises(ValueError, match="TRNBLAS_OZAKI_GEMM_LOADS"):
            dispatch._oz_gemm_loads()

    @pytest.mark.parametrize("loads", ["hwdge", "auto", "tile"])
    @pytest.mark.parametrize("value,dp", [("", 2), ("2", 2), (" 1 ", 1)])
    def test_gemm_fp64_diag_pass_env_picks_the_kernel(
        self, native_stub, monkeypatch, loads, value, dp
    ):
        """TRNBLAS_OZAKI_DIAG_PASS (#192) picks the schedule's kernels (the
        `_dp1` ops run the 0.20.0 one), read at each call, and the result is
        the host reference under the same setting. K = 4200 is 33 K tiles,
        where the two schedules give different bits."""
        monkeypatch.setenv("TRNBLAS_OZAKI_GEMM_LOADS", loads)
        monkeypatch.setenv(ozaki.DIAG_PASS_ENV, value)
        A = torch.randn(130, 4200, dtype=torch.float64)
        B = torch.randn(4200, 70, dtype=torch.float64)
        out = trnblas.gemm_fp64(A, B)
        op = "ozaki_gemm" if loads == "hwdge" else f"ozaki_gemm_{loads}"
        want = op + ("_dp1" if dp == 1 else "")
        assert [c for c in native_stub if c.startswith("ozaki_gemm")] == [want]
        assert torch.equal(out, ozaki.reference_gemm(A, B))
        assert torch.equal(out, ozaki.reference_gemm(A, B, diag_pass=dp))
        assert not torch.equal(out, ozaki.reference_gemm(A, B, diag_pass=3 - dp))

    def test_gemm_fp64_diag_pass_is_read_once_per_call(self, native_stub, monkeypatch):
        """One gemm_fp64 call keeps one schedule over all its launches, and
        the next call reads the variable again."""
        from trnblas import ozaki as oz

        monkeypatch.setattr(oz, "LAUNCH_M", 128)  # several M blocks: several launches
        A = torch.randn(300, 4200, dtype=torch.float64)
        B = torch.randn(4200, 600, dtype=torch.float64)
        real = dispatch._oz_gemm_loads
        seen: list = []

        def flip(dp=None):  # change the variable under a running call
            seen.append(dp)
            monkeypatch.setenv(oz.DIAG_PASS_ENV, "2" if len(seen) % 2 else "1")
            return real(dp)

        monkeypatch.setenv(oz.DIAG_PASS_ENV, "1")
        monkeypatch.setattr(dispatch, "_oz_gemm_loads", flip)
        out = trnblas.gemm_fp64(A, B)
        assert len(seen) >= 3 and set(seen) == {1}
        assert set(c for c in native_stub if c.startswith("ozaki_gemm")) == {"ozaki_gemm_dp1"}
        assert torch.equal(out, ozaki.reference_gemm(A, B, diag_pass=1))

    def test_gemm_fp64_diag_pass_env_rejects_unknown(self, native_stub, monkeypatch):
        monkeypatch.setenv(ozaki.DIAG_PASS_ENV, "3")
        with pytest.raises(ValueError, match=ozaki.DIAG_PASS_ENV):
            dispatch._oz_gemm_loads()
        with pytest.raises(ValueError, match=ozaki.DIAG_PASS_ENV):
            dispatch._ozaki_launcher()

    def test_gemm_fp64_ozaki2_uses_residue_and_crt_ops(self, native_stub):
        A = torch.randn(130, 300, dtype=torch.float64)
        B = torch.randn(300, 70, dtype=torch.float64)
        out = trnblas.gemm_fp64(A, B, scheme="ozaki2", moduli=12)
        assert native_stub == ["ozaki2_gemm_b7", "ozaki2_crt_b7"]
        assert torch.equal(out, ozaki2.reference_gemm(A, B, 12))

    def test_trsm_rides_gemm_op(self, native_stub):
        n = 256
        L = torch.tril(torch.randn(n, n)) + n * torch.eye(n)
        B = torch.randn(n, 128)
        X = dispatch.nki_trsm(L, B, uplo="lower")
        assert native_stub and set(native_stub) <= GEMM_OPS | {"gemm_ragged"}
        torch.testing.assert_close(L @ X, B, atol=1e-3, rtol=1e-4)

    def test_mp2_energy(self, native_stub):
        ic, nocc, nvir = 2, 3, 8
        dispatch.nki_mp2_energy(
            torch.randn(ic * nvir, nocc * nvir),
            -torch.rand(ic),
            -torch.rand(nocc),
            torch.rand(nvir),
        )
        assert native_stub == ["mp2_energy"]

    def test_fused_gemm_energy(self, native_stub):
        dispatch.nki_fused_gemm_energy(
            torch.randn(100, 200), torch.randn(100, 200), -0.5, -0.4, torch.rand(100)
        )
        assert native_stub == ["fused_gemm_energy"]

    def test_batched_pair_small_takes_full_batch_on_native(self, native_stub):
        # est_iters = 32^2 * 1 * 3 = 3072 <= native threshold: one launch.
        nocc = 32
        dispatch.nki_batched_pair_energy(
            torch.randn(nocc, 128, 384), -torch.rand(nocc), torch.rand(128)
        )
        assert native_stub == ["batched_pair"]

    def test_batched_pair_large_takes_chunked_on_native(self, native_stub):
        # est_iters = 64^2 * 1 * 1 = 4096 > 3072: one j_batched launch per i
        # (still full-batch on XLA, whose threshold is 4096).
        nocc = 64
        dispatch.nki_batched_pair_energy(
            torch.randn(nocc, 128, 128), -torch.rand(nocc), torch.rand(128)
        )
        assert native_stub == ["j_batched"] * nocc

    def test_batched_pair_threshold_env_override(self, native_stub, monkeypatch):
        monkeypatch.setenv("TRNBLAS_BATCHED_PAIR_CHUNK_THRESHOLD", "0")
        dispatch.nki_batched_pair_energy(torch.randn(3, 128, 128), -torch.rand(3), torch.rand(128))
        assert native_stub == ["j_batched"] * 3

    def test_autotune_sweep_launches_ops(self, native_stub, monkeypatch, tmp_path):
        monkeypatch.setattr(dispatch, "_AUTOTUNE_ENABLED", True)
        monkeypatch.setattr(dispatch, "_autotune_mem", {})
        monkeypatch.setattr(dispatch, "_autotune_loaded", True)
        monkeypatch.setattr(dispatch, "_AUTOTUNE_CACHE_FILE", tmp_path / "c.json")
        synced = []
        monkeypatch.setattr(dispatch, "_device_synchronize", lambda: synced.append(1))
        A, B = torch.randn(128, 128), torch.randn(128, 512)
        out = dispatch.nki_gemm(A, B)
        torch.testing.assert_close(out, A @ B)
        assert set(native_stub) <= GEMM_OPS
        assert len(set(native_stub)) == len(dispatch._TILE_CANDIDATES)
        assert synced, "native sweep timing must synchronize the device"


class TestBatchedPairThreshold:
    def test_xla_value_unchanged(self, monkeypatch):
        monkeypatch.setattr(dispatch, "_dispatch_path", "xla")
        assert dispatch._batched_pair_chunk_threshold() == 4096

    def test_native_value(self, monkeypatch):
        monkeypatch.setattr(dispatch, "_dispatch_path", "native")
        monkeypatch.setattr(dispatch, "_USE_SIMULATOR", False)
        assert dispatch._batched_pair_chunk_threshold() == 3072

    def test_simulator_keeps_xla_value_without_detection(self, monkeypatch):
        monkeypatch.setattr(dispatch, "_USE_SIMULATOR", True)
        monkeypatch.setattr(dispatch, "HAS_NKI", True)

        def no_detect():
            raise AssertionError("simulator mode must not probe the device")

        monkeypatch.setattr(dispatch, "_get_dispatch_path", no_detect)
        assert dispatch._batched_pair_chunk_threshold() == 4096

    def test_env_override(self, monkeypatch):
        monkeypatch.setattr(dispatch, "_dispatch_path", "xla")
        monkeypatch.setenv("TRNBLAS_BATCHED_PAIR_CHUNK_THRESHOLD", "12")
        assert dispatch._batched_pair_chunk_threshold() == 12


class TestLazyRegistration:
    def test_import_does_not_register_ops(self):
        # Fresh interpreter: importing trnblas (and the dispatch module)
        # must not load `_native` or import torch_neuronx / torch_xla.
        code = (
            "import sys, trnblas, trnblas.nki.dispatch; "
            "bad = [m for m in ('trnblas.nki._native', 'torch_neuronx', 'torch_xla') "
            "if m in sys.modules]; "
            "assert not bad, bad"
        )
        subprocess.run([sys.executable, "-c", code], check=True)

    def test_ops_registered_on_first_native_use(self, monkeypatch):
        recorded = {}
        monkeypatch.setitem(
            sys.modules, "torch_neuronx", _fake_native_torch_neuronx(recorded=recorded)
        )
        assert "trnblas.nki._native" not in sys.modules
        assert recorded == {}

        ops = dispatch._get_native_ops()

        assert set(ops) == EXPECTED_OPS
        assert set(recorded) == {f"trnblas::{name}" for name in EXPECTED_OPS}
        assert all(mutates == {} for _, mutates, _ in recorded.values())
        assert all(fake is not None for _, _, fake in recorded.values())

        # Second call reuses the table; no re-registration.
        recorded.clear()
        assert dispatch._get_native_ops() is ops
        assert recorded == {}

    def test_op_signatures_build_a_schema(self, monkeypatch):
        # nki_op derives the schema with torch.library.infer_schema; check
        # every wrapper is fully annotated (Tensor args, Tensor return).
        recorded = {}
        monkeypatch.setitem(
            sys.modules, "torch_neuronx", _fake_native_torch_neuronx(recorded=recorded)
        )
        dispatch._get_native_ops()
        assert len(recorded) == len(EXPECTED_OPS)
        for name, (fn, mutates, _) in recorded.items():
            schema = torch.library.infer_schema(fn, mutates_args=mutates)
            assert schema.endswith("-> Tensor"), (name, schema)
            assert "Tensor" in schema.split("->")[0], (name, schema)

    def test_fake_fns_give_kernel_output_shapes(self, monkeypatch):
        recorded = {}
        monkeypatch.setitem(
            sys.modules, "torch_neuronx", _fake_native_torch_neuronx(recorded=recorded)
        )
        dispatch._get_native_ops()

        def meta(*shape):
            return torch.empty(shape, dtype=torch.float32, device="meta")

        def fake(name):
            return recorded[f"trnblas::{name}"][2]

        for name in GEMM_OPS | {"gemm_ragged"}:
            out = fake(name)(meta(300, 200), meta(200, 600))
            assert out.shape == (300, 600) and out.device.type == "meta", name
        assert fake("syrk")(meta(256, 128)).shape == (256, 256)
        # mp2: (P_TILE, IC*NOCC), P_TILE = largest divisor of NVIR <= 128.
        ic, nocc = 2, 3
        for nvir, p_tile in ((128, 128), (200, 100), (24, 24), (131, 1)):
            out = fake("mp2_energy")(
                meta(ic * nvir, nocc * nvir),
                meta(1, ic),
                meta(1, nocc),
                meta(nvir, 1),
                meta(1, nvir),
            )
            assert out.shape == (p_tile, ic * nocc), nvir
        assert fake("fused_gemm_energy")(
            meta(256, 128), meta(256, 128), meta(1, 1), meta(256, 1), meta(1, 256)
        ).shape == (256, 1)
        assert fake("batched_pair")(
            meta(5, 128, 256), meta(1, 5), meta(128, 1), meta(1, 128)
        ).shape == (128, 25)
        assert fake("pair_energy_sym")(
            meta(256, 128), meta(4, 256, 128), meta(1, 1), meta(1, 4), meta(128, 1), meta(1, 128)
        ).shape == (128, 4)
        assert fake("ozaki_gemm")(meta(8, 256, 384), meta(8, 256, 241)).shape == (2, 384, 241)
        assert fake("ozaki_emax")(meta(300, 482)).shape == (300, 1)
        assert fake("ozaki_emax_col")(meta(300, 482)).shape == (1, 241)
        assert fake("ozaki_split")(meta(300, 482), meta(384, 8)).shape == (8, 384, 256)
        assert fake("ozaki_split_col")(meta(300, 482), meta(8, 256)).shape == (8, 384, 256)
        assert fake("ozaki_split_vec")(meta(300, 482), meta(384, 8)).shape == (8, 384, 256)
        assert fake("ozaki_split_col_vec")(meta(300, 482), meta(8, 256)).shape == (8, 384, 256)
        assert fake("ozaki2_gemm_b7")(meta(16, 256, 384), meta(16, 256, 241)).shape == (
            16,
            384,
            241,
        )
        keep = ozaki2.crt("b8", 14).keep
        assert fake("ozaki2_crt_b8")(meta(14, 384, 241)).shape == (keep, 384, 241)
        assert fake("ozaki2_fused_b8")(meta(14, 256, 384), meta(14, 256, 241)).shape == (
            keep,
            384,
            241,
        )
        assert fake("j_batched")(
            meta(128, 256), meta(4, 128, 256), meta(1, 1), meta(1, 4), meta(128, 1), meta(1, 128)
        ).shape == (128, 4)


class TestNativeGemmPolicy:
    """`auto` routing of plain GEMM-family calls on the native path (#62, #63).

    CPU tensors stand in for `neuron` tensors by patching `_on_neuron_device`
    and `_on_host`.
    """

    @pytest.fixture
    def nki_backend(self, monkeypatch):
        monkeypatch.setattr(dispatch, "HAS_NKI", True)
        monkeypatch.setattr(dispatch, "_backend", "auto")
        monkeypatch.setattr(dispatch, "_use_simulator", lambda: False)
        monkeypatch.setattr(dispatch, "_get_dispatch_path", lambda: "native")
        monkeypatch.delenv("TRNBLAS_NATIVE_GEMM", raising=False)

        def boom(*a, **k):
            raise AssertionError("NKI GEMM kernel launched")

        monkeypatch.setattr(dispatch, "_nki_gemm_impl", boom)
        monkeypatch.setattr(dispatch, "_nki_syrk_impl", boom)

    def test_device_resident_goes_to_aten(self, monkeypatch, nki_backend):
        monkeypatch.setattr(dispatch, "_on_neuron_device", lambda *t: True)
        monkeypatch.setattr(dispatch, "_on_host", lambda *t: False)
        monkeypatch.setattr(dispatch, "_upload", lambda t: t)
        A, B = torch.randn(7, 5), torch.randn(5, 3)
        torch.testing.assert_close(dispatch.nki_gemm(A, B), A @ B)
        torch.testing.assert_close(dispatch.nki_syrk(A), A @ A.T)
        Ab, Bb = torch.randn(4, 7, 5), torch.randn(4, 5, 3)
        torch.testing.assert_close(dispatch.nki_batched_gemm(Ab, Bb), torch.bmm(Ab, Bb))
        L = torch.tril(torch.randn(300, 300)) + 300 * torch.eye(300)
        X = dispatch.nki_trsm(L, torch.eye(300), uplo="lower", trans=True)
        torch.testing.assert_close(L.T @ X, torch.eye(300), atol=1e-5, rtol=0)

    def test_explicit_nki_backend_forces_kernel(self, monkeypatch, nki_backend):
        monkeypatch.setattr(dispatch, "_backend", "nki")
        for resident in (True, False):
            monkeypatch.setattr(dispatch, "_on_neuron_device", lambda *t, r=resident: r)
            monkeypatch.setattr(dispatch, "_on_host", lambda *t, r=resident: not r)
            with pytest.raises(AssertionError, match="NKI GEMM kernel launched"):
                dispatch.nki_gemm(torch.randn(4, 4), torch.randn(4, 4))
            with pytest.raises(AssertionError, match="NKI GEMM kernel launched"):
                dispatch.nki_syrk(torch.randn(4, 4))

    def test_env_nki_forces_kernel(self, monkeypatch, nki_backend):
        monkeypatch.setattr(dispatch, "_on_neuron_device", lambda *t: True)
        monkeypatch.setattr(dispatch, "_on_host", lambda *t: False)
        monkeypatch.setenv("TRNBLAS_NATIVE_GEMM", "nki")
        with pytest.raises(AssertionError, match="NKI GEMM kernel launched"):
            dispatch.nki_gemm(torch.randn(4, 4), torch.randn(4, 4))

    def test_small_host_gemm_stays_on_host(self, monkeypatch, nki_backend):
        monkeypatch.setattr(dispatch, "_upload", lambda t: pytest.fail("uploaded"))
        A, B = torch.randn(64, 64), torch.randn(64, 64)
        assert dispatch._gemm_route(A, B) == "host"
        torch.testing.assert_close(dispatch.nki_gemm(A, B), A @ B)
        torch.testing.assert_close(dispatch.nki_syrk(A, symmetrize=True), A @ A.T)
        Ab, Bb = torch.randn(4, 16, 8), torch.randn(4, 8, 16)
        torch.testing.assert_close(dispatch.nki_batched_gemm(Ab, Bb), torch.bmm(Ab, Bb))
        L = torch.tril(torch.randn(200, 200)) + 200 * torch.eye(200)
        X = dispatch.nki_trsm(L, torch.eye(200), uplo="lower", trans=True)
        torch.testing.assert_close(L.T @ X, torch.eye(200), atol=1e-5, rtol=0)

    def test_large_host_gemm_uploads_to_aten(self, monkeypatch, nki_backend):
        uploads = []
        monkeypatch.setattr(dispatch, "_upload", lambda t: uploads.append(t.shape) or t)
        monkeypatch.setattr(dispatch, "_host_gemm_wins", lambda *a: False)
        A, B = torch.randn(64, 32), torch.randn(32, 48)
        assert dispatch._gemm_route(A, B) == "aten"
        torch.testing.assert_close(dispatch.nki_gemm(A, B), A @ B)
        assert uploads == [(64, 32), (32, 48)]
        uploads.clear()
        torch.testing.assert_close(dispatch.nki_syrk(A, symmetrize=True), A @ A.T)
        assert uploads == [(64, 32)]

    def test_trsm_routes(self, monkeypatch, nki_backend):
        L = torch.tril(torch.randn(300, 300)) + 300 * torch.eye(300)
        eye = torch.eye(300)
        # auto: host operands → LAPACK on the host; resident → blocked aten.
        assert dispatch._trsm_route(L, eye) == "host"
        monkeypatch.setattr(dispatch, "_on_host", lambda *t: False)
        assert dispatch._trsm_route(L, eye) == "aten"
        monkeypatch.undo()
        # TRNBLAS_NATIVE_GEMM=aten: the whole blocked solve on the device,
        # each operand uploaded once (not per block).
        monkeypatch.setattr(dispatch, "HAS_NKI", True)
        monkeypatch.setattr(dispatch, "_backend", "auto")
        monkeypatch.setattr(dispatch, "_use_simulator", lambda: False)
        monkeypatch.setattr(dispatch, "_get_dispatch_path", lambda: "native")
        monkeypatch.setenv("TRNBLAS_NATIVE_GEMM", "aten")
        uploads = []
        monkeypatch.setattr(dispatch, "_upload", lambda t: uploads.append(t.shape) or t)
        X = dispatch.nki_trsm(L, eye, uplo="lower", trans=True)
        torch.testing.assert_close(L.T @ X, eye, atol=1e-5, rtol=0)
        assert uploads == [(300, 300), (300, 300)]

    def test_trsm_bf16_on_host_solves_in_fp32(self, nki_backend):
        L = (torch.tril(torch.randn(64, 64)) * 0.1 + 4 * torch.eye(64)).bfloat16()
        B = torch.randn(64, 8).bfloat16()
        X = dispatch.nki_trsm(L, B, uplo="lower")
        assert X.dtype == torch.bfloat16
        ref = torch.linalg.solve_triangular(L.float(), B.float(), upper=False)
        torch.testing.assert_close(X.float(), ref, atol=2e-2, rtol=2e-2)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize("uplo", ["lower", "upper"])
    @pytest.mark.parametrize("trans", [False, True])
    @pytest.mark.parametrize("diag", ["nonunit", "unit"])
    def test_trsm_host_route_keeps_autograd(self, nki_backend, dtype, uplo, trans, diag):
        """Native `auto` host route: gradients reach A and B and match torch (#101).

        `_trsm_on_host` used to detach both operands (0.9.0-0.11.0), so
        `trsm` and trnsolver's `eigh_generalized` lost their gradients on a
        Neuron host.
        """
        g = torch.Generator().manual_seed(101)
        n, k = 9, 4
        A0 = torch.randn(n, n, generator=g, dtype=dtype) * 0.3 + 3 * torch.eye(n, dtype=dtype)
        B0 = torch.randn(n, k, generator=g, dtype=dtype)
        W = torch.randn(n, k, generator=g, dtype=dtype)
        assert dispatch._trsm_route(A0, B0) == "host"

        A, B = A0.clone().requires_grad_(True), B0.clone().requires_grad_(True)
        X = trnblas.trsm(0.7, A, B, uplo=uplo, trans=trans, diag=diag)
        assert X.requires_grad and X.grad_fn is not None
        (X * W).sum().backward()

        Ar, Br = A0.clone().requires_grad_(True), B0.clone().requires_grad_(True)
        tri = torch.triu(Ar) if uplo == "upper" else torch.tril(Ar)
        if diag == "unit":
            tri = tri - torch.diag(torch.diag(tri)) + torch.eye(n, dtype=dtype)
        mat = tri.T if trans else tri
        upper = (uplo == "upper") != trans
        Xr = 0.7 * torch.linalg.solve_triangular(mat, Br, upper=upper)
        (Xr * W).sum().backward()

        tol = {"atol": 1e-5, "rtol": 1e-5} if dtype == torch.float32 else {}
        torch.testing.assert_close(X, Xr, **tol)
        torch.testing.assert_close(A.grad, Ar.grad, **tol)
        torch.testing.assert_close(B.grad, Br.grad, **tol)

    def test_trsm_host_route_gradcheck(self, nki_backend):
        """float64 gradcheck / gradgradcheck through the native `auto` host route (#101)."""
        g = torch.Generator().manual_seed(7)
        n = 5
        A = torch.randn(n, n, generator=g, dtype=torch.float64) + 4 * torch.eye(
            n, dtype=torch.float64
        )
        B = torch.randn(n, 3, generator=g, dtype=torch.float64)
        assert dispatch._trsm_route(A, B) == "host"
        A.requires_grad_(True)
        B.requires_grad_(True)

        def f(a, b):
            return trnblas.trsm(1.0, a, b, side="left", uplo="lower")

        assert torch.autograd.gradcheck(f, (A, B))
        assert torch.autograd.gradgradcheck(f, (A, B))

    def test_trsm_host_route_bf16_keeps_autograd(self, nki_backend):
        """bf16 host operands solve in fp32 and still carry gradients (#101)."""
        L = (torch.tril(torch.randn(16, 16)) * 0.1 + 4 * torch.eye(16)).bfloat16()
        B = torch.randn(16, 3).bfloat16()
        L.requires_grad_(True)
        B.requires_grad_(True)
        X = dispatch.nki_trsm(L, B, uplo="lower")
        assert X.dtype == torch.bfloat16 and X.requires_grad
        X.float().sum().backward()
        assert L.grad is not None and L.grad.dtype == torch.bfloat16
        assert B.grad is not None and B.grad.dtype == torch.bfloat16

    def test_trsm_host_route_no_grad_unchanged(self, nki_backend):
        """Operands without requires_grad: same values, no graph."""
        L = torch.tril(torch.randn(32, 32)) + 32 * torch.eye(32)
        B = torch.randn(32, 5)
        X = trnblas.trsm(1.0, L, B, uplo="lower")
        assert not X.requires_grad
        torch.testing.assert_close(L @ X, B, atol=1e-5, rtol=1e-5)

    def test_env_overrides(self, monkeypatch, nki_backend):
        A, B = torch.randn(64, 64), torch.randn(64, 64)
        monkeypatch.setenv("TRNBLAS_NATIVE_GEMM", "aten")
        assert dispatch._gemm_route(A, B) == "aten"
        monkeypatch.setenv("TRNBLAS_NATIVE_GEMM", "host")
        assert dispatch._gemm_route(A, B) == "host"
        monkeypatch.setattr(dispatch, "_on_host", lambda *t: False)
        assert dispatch._gemm_route(A, B) == "aten"  # `host` applies to host inputs only

    def test_host_threshold_scales_with_threads(self, monkeypatch, nki_backend):
        fixed, per_byte = dispatch._HOST_GEMM_MODEL[("gemm", "fp32")]
        macs = 1.5 * fixed
        monkeypatch.setattr(dispatch.torch, "get_num_threads", lambda: 2)
        assert not dispatch._host_gemm_wins("gemm", macs, 0, torch.float32)
        monkeypatch.setattr(dispatch.torch, "get_num_threads", lambda: 4)
        assert dispatch._host_gemm_wins("gemm", macs, 0, torch.float32)

    def test_pytorch_backend_and_xla_path_unchanged(self, monkeypatch, nki_backend):
        A, B = torch.randn(8, 8), torch.randn(8, 8)
        monkeypatch.setattr(dispatch, "_get_dispatch_path", lambda: "xla")
        assert dispatch._gemm_route(A, B) == "nki"
        monkeypatch.setattr(dispatch, "_backend", "pytorch")
        assert dispatch._gemm_route(A, B) == "torch"

    def test_upload_sends_dense_bases(self, monkeypatch):
        sent = []
        real_to = torch.Tensor.to

        def fake_to(self, *a, **k):
            sent.append((tuple(self.shape), self.is_contiguous()))
            return real_to(self, "cpu")

        monkeypatch.setattr(torch.Tensor, "to", fake_to)
        A = torch.randn(6, 4)
        t = dispatch._upload(A.T)
        assert torch.equal(t, A.T) and sent == [((6, 4), True)]
        sent.clear()
        E = A.T.unsqueeze(0).expand(5, -1, -1)
        t = dispatch._upload(E)
        assert torch.equal(t, E) and sent == [((6, 4), True)]
        assert dispatch._upload_nbytes(E) == A.numel() * 4

    def test_env_rejects_unknown(self, monkeypatch, nki_backend):
        monkeypatch.setattr(dispatch, "_on_neuron_device", lambda *t: True)
        monkeypatch.setenv("TRNBLAS_NATIVE_GEMM", "fast")
        with pytest.raises(ValueError, match="TRNBLAS_NATIVE_GEMM"):
            dispatch.nki_gemm(torch.randn(4, 4), torch.randn(4, 4))

    def test_simulator_keeps_nki(self, monkeypatch, nki_backend):
        monkeypatch.setattr(dispatch, "_on_neuron_device", lambda *t: True)
        monkeypatch.setattr(dispatch, "_use_simulator", lambda: True)
        assert not dispatch._gemm_via_aten(torch.randn(2, 2))


class TestLncGemmRouting:
    """`auto` takes the LNC-split GEMM (#79) only in its measured win region:
    device-resident fp32, A a transposed view, 16 <= M <= 64, 128 <= K <= 512,
    N >= 256 K, K * N >= 2^24."""

    @pytest.fixture
    def resident(self, monkeypatch, native_stub):
        monkeypatch.setattr(dispatch, "_backend", "auto")
        monkeypatch.delenv("TRNBLAS_NATIVE_GEMM", raising=False)
        monkeypatch.setattr(dispatch, "_on_neuron_device", lambda *t: True)
        monkeypatch.setattr(dispatch, "_on_host", lambda *t: False)
        monkeypatch.setattr(dispatch, "_upload", lambda t: t)
        return native_stub

    @staticmethod
    def _half_transform(nocc=32, nao=256, n=1 << 17, dtype=torch.float32):
        # C_occ.T @ eri_flat: a transposed (nocc, nao) view and a wide B.
        # K * N = nao * n; B is a zero-stride expand so the test stays small.
        c_occ = torch.randn(nao, nocc, dtype=dtype)
        return c_occ.T, torch.randn(nao, 1, dtype=dtype).expand(nao, n)

    def test_win_region_routes_to_tn_kernel(self, resident, monkeypatch):
        A, B = self._half_transform()
        assert dispatch._lnc_gemm_wins(A, B)
        assert dispatch._gemm_route(A, B) == "lnc"
        # Run it at a size a unit test can hold.
        monkeypatch.setattr(dispatch, "_LNC_GEMM_N_PER_K", 0)
        monkeypatch.setattr(dispatch, "_LNC_GEMM_MIN_KN", 0)
        A, B = torch.randn(256, 32).T, torch.randn(256, 64)
        torch.testing.assert_close(dispatch.nki_gemm(A, B), A @ B)
        assert resident == ["gemm_lnc_tn"]

    def test_tn_kernel_gets_dense_base(self, resident, monkeypatch):
        monkeypatch.setattr(dispatch, "_LNC_GEMM_N_PER_K", 0)
        monkeypatch.setattr(dispatch, "_LNC_GEMM_MIN_KN", 0)
        A, B = torch.randn(256, 32).T, torch.randn(256, 64)
        seen = []
        ops = dict(dispatch._native_ops)
        ops["gemm_lnc_tn"] = lambda at, b: seen.append((at.is_contiguous(), at.shape)) or at.T @ b
        monkeypatch.setattr(dispatch, "_native_ops", ops)
        dispatch.nki_gemm(A, B)
        assert seen == [(True, (256, 32))]

    def test_outside_win_region_stays_aten(self, resident):
        A, B = self._half_transform()
        # contiguous A, bf16, M > 128, small K * N
        assert dispatch._gemm_route(A.contiguous(), B) == "aten"
        Ab, Bb = self._half_transform(dtype=torch.bfloat16)
        assert dispatch._gemm_route(Ab, Bb) == "aten"
        for nocc, nao, n in ((8, 256, 1 << 17), (65, 256, 1 << 17), (32, 64, 1 << 17)):
            A2, B2 = self._half_transform(nocc=nocc, nao=nao, n=n)
            assert dispatch._gemm_route(A2, B2) == "aten", (nocc, nao, n)
        A3, B3 = self._half_transform(nao=512, n=256 * 512 - 1)  # N < 256 K
        assert dispatch._gemm_route(A3, B3) == "aten"
        A3, B3 = self._half_transform(nao=128, n=(1 << 17) - 1)  # K * N < 2^24
        assert dispatch._gemm_route(A3, B3) == "aten"
        A4, B4 = self._half_transform(nao=640, n=1 << 18)  # K > 512
        assert dispatch._gemm_route(A4, B4) == "aten"
        # DF-MP2 half-transform ladder (nocc, nao, nao * naux): m stays on
        # aten, l / xl / xxl take the kernel.
        for nocc, nao, naux, want in (
            (16, 128, 384, "aten"),
            (32, 256, 768, "lnc"),
            (48, 384, 1152, "lnc"),
            (64, 512, 1536, "lnc"),
        ):
            A5, B5 = self._half_transform(nocc=nocc, nao=nao, n=nao * naux)
            assert dispatch._gemm_route(A5, B5) == want, (nocc, nao)
        assert resident == []

    def test_only_plain_gemm_routes_to_lnc(self, resident):
        A, B = self._half_transform()
        assert dispatch._gemm_route(A, B, op="batched_gemm") == "aten"
        assert dispatch._gemm_route(A, B, op="syrk") == "aten"

    def test_host_operands_unaffected(self, resident, monkeypatch):
        monkeypatch.setattr(dispatch, "_on_neuron_device", lambda *t: False)
        monkeypatch.setattr(dispatch, "_on_host", lambda *t: True)
        A, B = self._half_transform()
        assert dispatch._gemm_route(A, B) in ("aten", "host")

    def test_env_lnc_forces_kernel(self, resident, monkeypatch):
        monkeypatch.setenv("TRNBLAS_NATIVE_GEMM", "lnc")
        A, B = torch.randn(300, 70), torch.randn(70, 50)
        assert dispatch._gemm_route(A, B) == "lnc"
        torch.testing.assert_close(dispatch.nki_gemm(A, B), A @ B)
        assert resident == ["gemm_lnc"]
        assert dispatch._gemm_route(A, B, op="syrk") == "aten"
        assert dispatch._gemm_route(A.double(), B.double()) == "aten"

    def test_kernel_failure_falls_back_to_aten(self, resident, monkeypatch):
        monkeypatch.setattr(dispatch, "_REQUIRE_NKI", False)
        ops = dict(dispatch._native_ops)

        def broken(at, b):
            raise RuntimeError("compile failed")

        ops["gemm_lnc_tn"] = broken
        monkeypatch.setattr(dispatch, "_native_ops", ops)
        monkeypatch.setattr(dispatch, "_LNC_GEMM_N_PER_K", 0)
        monkeypatch.setattr(dispatch, "_LNC_GEMM_MIN_KN", 0)
        A, B = torch.randn(256, 32).T, torch.randn(256, 64)
        with pytest.warns(dispatch.NkiFallbackWarning):
            out = dispatch.nki_gemm(A, B)
        torch.testing.assert_close(out, A @ B)


class TestPairEnergySym:
    """Host-side logic of the native LNC=2 symmetric pair-energy kernel."""

    @pytest.mark.parametrize("nocc", range(1, 10))
    def test_window_weights_cover_every_ordered_pair_once(self, nocc):
        dims = dispatch._pair_sym_dims(nocc, 128, 128)
        cover = torch.zeros(nocc, nocc, dtype=torch.float64)
        for i in range(nocc):
            for d, w in enumerate(dims["weights"]):
                j = (i + d) % nocc
                cover[i, j] += w / 2
                cover[j, i] += w / 2
        torch.testing.assert_close(cover, torch.ones(nocc, nocc, dtype=torch.float64))
        assert dims["nd_pad"] % 2 == 0

    @pytest.mark.parametrize("shape", [(1, 3, 5), (2, 7, 9), (5, 19, 71), (4, 130, 129)])
    def test_reference_walk_matches_pair_loop(self, shape):
        g = torch.Generator().manual_seed(0)
        nocc, nvir, naux = shape
        B = 0.1 * torch.randn(nocc, nvir, naux, generator=g)
        eo = -0.5 - torch.rand(nocc, generator=g)
        ev = 0.2 + torch.rand(nvir, generator=g)
        ref = dispatch._torch_batched_pair_energy(B.double(), eo.double(), ev.double())
        got = dispatch._pair_sym_reference(B, eo, ev)
        torch.testing.assert_close(got, ref, rtol=1e-5, atol=0)

    def test_chunked_aten_energy_matches_pair_loop(self):
        g = torch.Generator().manual_seed(1)
        B = 0.1 * torch.randn(6, 11, 17, generator=g, dtype=torch.float64)
        eo = -0.5 - torch.rand(6, generator=g, dtype=torch.float64)
        ev = 0.2 + torch.rand(11, generator=g, dtype=torch.float64)
        ref = dispatch._torch_batched_pair_energy(B, eo, ev)
        # A budget of two i-rows forces three chunks.
        got = dispatch._torch_chunked_pair_energy(B, eo, ev, mem_budget_bytes=2 * 4 * 11 * 6 * 11)
        torch.testing.assert_close(got, ref)

    @pytest.fixture
    def native_device(self, monkeypatch):
        monkeypatch.setattr(dispatch, "_use_simulator", lambda: False)
        monkeypatch.setattr(dispatch, "_on_neuron_device", lambda *t: True)
        monkeypatch.setattr(dispatch, "_dispatch_path", "native")

    def test_route_by_work(self, native_device):
        assert dispatch._pair_energy_route(torch.empty(20, 200, 555)) == "aten"
        assert dispatch._pair_energy_route(torch.empty(64, 448, 1536)) == "sym"

    def test_route_aten_when_sbuf_too_small(self, native_device):
        # nvir_pad 1024, naux_pad 4096: 4 * 1024 * (2 * 32 + 8) bytes per partition.
        assert dispatch._pair_energy_route(torch.empty(64, 1000, 4000)) == "aten"

    def test_route_env_override(self, native_device, monkeypatch):
        monkeypatch.setenv("TRNBLAS_PAIR_ENERGY", "legacy")
        assert dispatch._pair_energy_route(torch.empty(64, 448, 1536)) == "legacy"
        monkeypatch.setenv("TRNBLAS_PAIR_ENERGY", "sym")
        assert dispatch._pair_energy_route(torch.empty(2, 8, 8)) == "sym"
        monkeypatch.setenv("TRNBLAS_PAIR_ENERGY", "bogus")
        with pytest.raises(ValueError, match="TRNBLAS_PAIR_ENERGY"):
            dispatch._pair_energy_route(torch.empty(2, 8, 8))

    def test_route_legacy_off_native(self, monkeypatch):
        monkeypatch.setattr(dispatch, "_use_simulator", lambda: False)
        monkeypatch.setattr(dispatch, "_on_neuron_device", lambda *t: False)
        assert dispatch._pair_energy_route(torch.empty(64, 448, 1536)) == "legacy"


class TestMetricInvHalf:
    """`metric_inv_half`: host LAPACK (float64) vs device Cholesky + TRSM routing.

    CPU tensors stand in for `neuron` tensors by patching `_on_neuron_device`.
    """

    @staticmethod
    def _spd(n, seed=0, dtype=torch.float32):
        g = torch.Generator().manual_seed(seed)
        R = torch.randn(n, n, generator=g, dtype=torch.float64)
        return (R @ R.T / n + torch.eye(n, dtype=torch.float64)).to(dtype)

    @pytest.fixture
    def native_nki(self, monkeypatch):
        monkeypatch.setattr(dispatch, "HAS_NKI", True)
        monkeypatch.setattr(dispatch, "_backend", "nki")
        monkeypatch.setattr(dispatch, "_use_simulator", lambda: False)
        monkeypatch.setattr(dispatch, "_on_neuron_device", lambda *t: True)

    def test_route_host_up_to_crossover(self, native_nki):
        n = dispatch._METRIC_HOST_MAX_NAUX
        assert dispatch._metric_solve_route(torch.empty(n, n)) == "host"
        assert dispatch._metric_solve_route(torch.empty(n + 1, n + 1)) == "device"

    @pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
    def test_integer_metric_raises_on_the_host_route(self, native_nki, dtype):
        """The host route used to truncate the float64 factor to J's int dtype (#86)."""
        J = (torch.eye(4) * 10 + 1).to(dtype)
        assert dispatch._metric_solve_route(J) == "host"
        with pytest.raises(NotImplementedError, match="floating point"):
            trnblas.metric_inv_half(J)

    def test_route_env_override(self, native_nki, monkeypatch):
        monkeypatch.setenv("TRNBLAS_METRIC_SOLVE", "device")
        assert dispatch._metric_solve_route(torch.empty(8, 8)) == "device"
        monkeypatch.setenv("TRNBLAS_METRIC_SOLVE", "host")
        assert dispatch._metric_solve_route(torch.empty(10**4, 1)) == "host"
        monkeypatch.setenv("TRNBLAS_METRIC_SOLVE", "gpu")
        with pytest.raises(ValueError, match="TRNBLAS_METRIC_SOLVE"):
            dispatch._metric_solve_route(torch.empty(8, 8))

    def test_route_device_off_native(self, monkeypatch):
        """Host tensors, XLA tensors, the simulator and the pytorch backend keep the old path."""
        monkeypatch.setattr(dispatch, "HAS_NKI", True)
        monkeypatch.setattr(dispatch, "_backend", "nki")
        monkeypatch.setattr(dispatch, "_use_simulator", lambda: False)
        monkeypatch.setenv("TRNBLAS_METRIC_SOLVE", "host")
        assert dispatch._metric_solve_route(torch.empty(8, 8)) == "device"  # cpu tensor
        monkeypatch.setattr(dispatch, "_on_neuron_device", lambda *t: True)
        monkeypatch.setattr(dispatch, "_use_simulator", lambda: True)
        assert dispatch._metric_solve_route(torch.empty(8, 8)) == "device"
        monkeypatch.setattr(dispatch, "_use_simulator", lambda: False)
        monkeypatch.setattr(dispatch, "_backend", "pytorch")
        assert dispatch._metric_solve_route(torch.empty(8, 8)) == "device"

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_host_route_keeps_autograd(self, native_nki, dtype):
        """The host metric factor is differentiable in J and matches torch (#101).

        `_host_inv_chol_factor` used to detach J (0.8.0-0.11.0).
        """
        n = 7
        J0 = self._spd(n, seed=3, dtype=dtype)
        W = torch.randn(n, n, generator=torch.Generator().manual_seed(4), dtype=dtype)
        assert dispatch._metric_solve_route(J0) == "host"

        J = J0.clone().requires_grad_(True)
        X = trnblas.metric_inv_half(J)
        assert X.requires_grad and X.dtype == dtype
        (X * W).sum().backward()

        Jr = J0.clone().requires_grad_(True)
        Lr = torch.linalg.cholesky(Jr.double())
        Xr = torch.linalg.solve_triangular(Lr.T, torch.eye(n, dtype=torch.float64), upper=True)
        (Xr.to(dtype) * W).sum().backward()

        tol = {"atol": 1e-5, "rtol": 1e-5} if dtype == torch.float32 else {}
        torch.testing.assert_close(X, Xr.to(dtype), **tol)
        torch.testing.assert_close(J.grad, Jr.grad, **tol)

    def test_host_route_gradcheck(self, native_nki):
        J = self._spd(5, seed=5, dtype=torch.float64).requires_grad_(True)
        assert dispatch._metric_solve_route(J) == "host"
        # Cholesky reads one triangle; check through a symmetric parametrisation.
        assert torch.autograd.gradcheck(lambda a: trnblas.metric_inv_half(0.5 * (a + a.T)), (J,))

    @pytest.mark.parametrize("n", [1, 7, 71, 300])
    def test_host_factor_is_inverse_cholesky(self, n):
        J = self._spd(n, dtype=torch.float64)
        X = dispatch._host_inv_chol_factor(J)
        assert X.dtype == torch.float64
        assert X.is_contiguous()  # a strided upload is ~60x slower on trn2
        torch.testing.assert_close(X, torch.triu(X))
        L = torch.linalg.cholesky(J)
        torch.testing.assert_close(X, torch.linalg.inv(L).T, rtol=1e-10, atol=1e-12)
        torch.testing.assert_close(X.T @ J @ X, torch.eye(n, dtype=torch.float64))

    def test_host_factor_rejects_indefinite(self):
        J = -torch.eye(4, dtype=torch.float64)
        with pytest.raises(torch.linalg.LinAlgError):
            dispatch._host_inv_chol_factor(J)

    def test_public_host_route_keeps_dtype_and_matches_device_route(self, native_nki, monkeypatch):
        J = self._spd(300, seed=3)
        monkeypatch.setattr(dispatch, "_trsm_route", lambda *t: "aten")
        monkeypatch.setenv("TRNBLAS_METRIC_SOLVE", "host")
        X_host = trnblas.metric_inv_half(J)
        monkeypatch.setenv("TRNBLAS_METRIC_SOLVE", "device")
        X_dev = trnblas.metric_inv_half(J)
        assert X_host.dtype == J.dtype and X_host.device == J.device
        torch.testing.assert_close(X_host, X_dev, rtol=1e-4, atol=1e-5)

    def test_pytorch_backend_equals_old_df_mp2_step(self, monkeypatch):
        monkeypatch.setattr(dispatch, "_backend", "pytorch")
        J = self._spd(200, seed=4)
        L = torch.linalg.cholesky(J)
        ref = trnblas.trsm(1.0, L, torch.eye(200), uplo="lower", trans=True)
        torch.testing.assert_close(trnblas.metric_inv_half(J), ref, rtol=0, atol=0)


class TestNeuronMmLhsWorkaround:
    """Strided lhs @ >4 GiB rhs aborts on the neuron device; gemm copies the lhs first."""

    class _Big:
        """Stands in for a >4 GiB rhs without allocating one."""

        def numel(self):
            return 1 << 31

        def element_size(self):
            return 4

    def test_contiguous_copy_only_when_needed(self, monkeypatch):
        monkeypatch.setattr(dispatch, "_on_neuron_device", lambda *t: True)
        a = torch.randn(8, 4).T
        out = dispatch._neuron_mm_lhs(a, self._Big())
        assert out.is_contiguous()
        torch.testing.assert_close(out, a)
        assert dispatch._neuron_mm_lhs(a, torch.randn(8, 3)) is a  # small rhs
        c = torch.randn(4, 8)
        assert dispatch._neuron_mm_lhs(c, self._Big()) is c  # already contiguous

    def test_host_tensors_untouched(self):
        a = torch.randn(8, 4).T
        assert dispatch._neuron_mm_lhs(a, self._Big()) is a

    def test_gemm_routes_lhs_through_workaround(self, monkeypatch):
        seen = []
        real = dispatch._neuron_mm_lhs
        monkeypatch.setattr(
            dispatch, "_neuron_mm_lhs", lambda a, b: seen.append(a.shape) or real(a, b)
        )
        A, B = torch.randn(6, 3), torch.randn(6, 5)
        torch.testing.assert_close(trnblas.gemm(1.0, A, B, transA=True), A.T @ B)
        assert seen == [torch.Size([3, 6])]


class TestKernelDtypes:
    """Float64 never reaches the FP32 NKI kernels (#68). Under
    set_backend("nki") they returned non-finite values on Trn2 for gemm,
    syrk and trsm with float64 operands."""

    @pytest.fixture
    def poisoned_kernels(self, monkeypatch):
        from trnblas.nki import dispatch

        seen = []

        def gemm_impl(A, B):
            seen.append(A.dtype)
            assert A.dtype == B.dtype == torch.float32, "float64 reached the NKI GEMM kernel"
            return A @ B

        def syrk_impl(A, symmetrize=False):
            seen.append(A.dtype)
            assert A.dtype == torch.float32, "float64 reached the NKI SYRK kernel"
            C = A @ A.T
            return 0.5 * (C + C.T) if symmetrize else C

        monkeypatch.setattr(dispatch, "_backend", "nki")
        monkeypatch.setattr(dispatch, "_nki_gemm_impl", gemm_impl)
        monkeypatch.setattr(dispatch, "_nki_syrk_impl", syrk_impl)
        return seen

    @staticmethod
    def _float64_calls(trnblas):
        g = torch.Generator().manual_seed(0)
        A = torch.randn(150, 140, generator=g, dtype=torch.float64)
        B = torch.randn(140, 130, generator=g, dtype=torch.float64)
        C = torch.randn(150, 130, generator=g, dtype=torch.float64)
        S = torch.randn(150, 150, generator=g, dtype=torch.float64)
        S = S + S.T
        T = torch.randn(300, 300, generator=g, dtype=torch.float64) * 0.05 + 2 * torch.eye(
            300, dtype=torch.float64
        )
        R = torch.randn(300, 20, generator=g, dtype=torch.float64)
        return [
            (trnblas.gemm(0.7, A, B, beta=0.5, C=C), 0.7 * A @ B + 0.5 * C),
            (
                trnblas.syrk(0.7, A, beta=0.5, C=S, uplo="lower").tril(),
                (0.7 * A @ A.T + 0.5 * S).tril(),
            ),
            (torch.tril(T) @ trnblas.trsm(0.7, T, R, side="left", uplo="lower"), 0.7 * R),
        ]

    def test_float64_under_auto_runs_torch(self, poisoned_kernels, monkeypatch):
        """`auto` (XLA / simulator / forced-kernel paths): float64 in torch at
        float64 accuracy, no kernel (trnblas#89)."""
        import trnblas
        from trnblas.nki import dispatch

        monkeypatch.setattr(dispatch, "_backend", "auto")
        monkeypatch.setattr(dispatch, "HAS_NKI", True)
        monkeypatch.setattr(dispatch, "_dispatch_path", "xla")
        for got, want in self._float64_calls(trnblas):
            assert got.dtype == torch.float64
            torch.testing.assert_close(got, want)
        assert poisoned_kernels == []

    def test_float64_under_nki_casts_to_float32(self, poisoned_kernels, monkeypatch):
        """Explicit `nki`: float64 runs the FP32 kernels on float32 copies,
        returns float64, and warns once per op (trnblas#89)."""
        import trnblas
        from trnblas.nki import dispatch

        monkeypatch.setattr(dispatch, "_fp32_cast_warned", set())
        with pytest.warns(UserWarning, match="precision is reduced to float32") as rec:
            results = self._float64_calls(trnblas)
            self._float64_calls(trnblas)
        for got, want in results:
            assert got.dtype == torch.float64
            torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)
        assert poisoned_kernels and set(poisoned_kernels) == {torch.float32}
        ops = sorted(str(w.message).split(":")[0] for w in rec if "reduced" in str(w.message))
        assert ops == ["trnblas gemm", "trnblas syrk", "trnblas trsm"]

    def test_float32_still_uses_kernels(self, poisoned_kernels):
        import trnblas

        A, B = torch.randn(150, 140), torch.randn(140, 130)
        torch.testing.assert_close(trnblas.gemm(1.0, A, B), A @ B)
        assert poisoned_kernels == [torch.float32]

    def test_require_nki_raises(self, poisoned_kernels, monkeypatch):
        import trnblas
        from trnblas.nki import dispatch

        monkeypatch.setattr(dispatch, "_REQUIRE_NKI", True)
        A = torch.randn(150, 140, dtype=torch.float64)
        with pytest.raises(NotImplementedError, match="float64"):
            trnblas.gemm(1.0, A, A.T)


class TestMixedDtypeOperands:
    """Mixed GEMM operands (fp32 @ bf16) raise torch.matmul's error on every
    route, before any kernel (#90). Each operand used to be checked on its
    own, so a mixed call took the NKI GEMM route under set_backend("nki")."""

    @pytest.fixture
    def nki_backend(self, monkeypatch):
        from trnblas.nki import dispatch

        seen = []

        def gemm_impl(A, B):
            seen.append((A.dtype, B.dtype))
            return A @ B.to(A.dtype)

        monkeypatch.setattr(dispatch, "_backend", "nki")
        monkeypatch.setattr(dispatch, "_nki_gemm_impl", gemm_impl)
        return seen

    @staticmethod
    def _torch_error(fn):
        with pytest.raises(RuntimeError) as exc:
            fn()
        return str(exc.value)

    @pytest.mark.parametrize("require_nki", [False, True])
    def test_gemm_raises_like_torch(self, nki_backend, monkeypatch, require_nki):
        import trnblas
        from trnblas.nki import dispatch

        monkeypatch.setattr(dispatch, "_REQUIRE_NKI", require_nki)
        A = torch.randn(150, 140)
        B = torch.randn(140, 130, dtype=torch.bfloat16)
        msg = self._torch_error(lambda: torch.matmul(A, B))
        with pytest.raises(RuntimeError) as exc:
            trnblas.gemm(1.0, A, B)
        assert str(exc.value) == msg
        msg = self._torch_error(lambda: torch.matmul(A[None], B[None]))
        with pytest.raises(RuntimeError) as exc:
            trnblas.batched_gemm(1.0, A[None], B[None])
        assert str(exc.value) == msg
        assert nki_backend == []

    def test_trsm_matches_pytorch_backend(self, nki_backend):
        import trnblas

        g = torch.Generator().manual_seed(0)
        T = torch.randn(300, 300, generator=g) * 0.05 + 2 * torch.eye(300)
        R = torch.randn(300, 20, generator=g).to(torch.bfloat16)
        X = trnblas.trsm(0.7, T, R, side="left", uplo="lower")
        trnblas.set_backend("pytorch")
        try:
            ref = trnblas.trsm(0.7, T, R, side="left", uplo="lower")
        finally:
            trnblas.set_backend("auto")
        assert X.dtype == ref.dtype
        torch.testing.assert_close(X, ref)
        assert nki_backend == []

    @pytest.mark.parametrize("policy", ["nki", "lnc", "aten", "host", "auto"])
    def test_native_route_is_torch(self, monkeypatch, policy):
        from trnblas.nki import dispatch

        monkeypatch.setattr(dispatch, "_use_nki", lambda: True)
        monkeypatch.setattr(dispatch, "_get_dispatch_path", lambda: "native")
        monkeypatch.setattr(dispatch, "_native_gemm_policy", lambda: policy)
        A = torch.randn(64, 64)
        B = torch.randn(64, 64, dtype=torch.bfloat16)
        assert dispatch._gemm_route(A, B) == "torch"
        assert dispatch._trsm_route(A, B) == "torch"
