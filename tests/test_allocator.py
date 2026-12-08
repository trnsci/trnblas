"""Per-kernel NKI allocator selection (#148), on the CPU.

The policy resolution, the launch object and compile mode of each policy,
the fallback when a linear-scan launch fails, and the wiring of every native
launch route: the eager handle (`dispatch._call_kernel`, `fp64_kernels.call`)
and the `trnblas::` custom-op bodies (`_native`, `_native_fp64`), with
stand-in kernels that record the NKI_COMPILE_MODE they were launched under.
"""

from __future__ import annotations

import os
import sys
import types
import warnings

import pytest
import torch

import trnblas
import trnblas.nki
from trnblas.nki import allocator as A
from trnblas.nki import dispatch, fp64_kernels


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.delenv(A.ENV_VAR, raising=False)
    monkeypatch.delenv(A.MODE_ENV, raising=False)
    monkeypatch.setattr(A, "_module", A._Setting())
    monkeypatch.setattr(A, "_variants", {})
    monkeypatch.setattr(A, "_resolved", {})
    monkeypatch.setattr(A, "_failed", set())
    monkeypatch.setattr(A, "_env_cache", {})
    monkeypatch.setattr(A, "_warned_unsupported", False)
    yield


class FakeKernel:
    """An `@nki.jit` kernel stand-in: `.func`, `__name__`, the nki >= 0.7
    `disable_nki_alloc_fallback`, and a call that records the compile mode."""

    func = None

    def __init__(self, name, log=None, fallback=True, fail_linear=False):
        self.__name__ = name
        self.log = [] if log is None else log
        self.nki_alloc_fallback = fallback
        self.fail_linear = fail_linear

    def disable_nki_alloc_fallback(self):
        return FakeKernel(self.__name__, self.log, False, self.fail_linear)

    def __call__(self, *args):
        mode = os.environ.get(A.MODE_ENV)
        self.log.append((self.nki_alloc_fallback, mode))
        if self.fail_linear and mode == A.LINEAR_MODE:
            raise RuntimeError("LinearScanAllocation failed: SBUF out of memory\nmore")
        return args[0] * 2 if args else None


# ── policy resolution ────────────────────────────────────────────────────────


def test_defaults_table():
    assert A.get_allocator() == "auto"
    assert A.get_allocator("pair_energy_sym_kernel") == "linear"
    assert A.get_allocator("_pair_energy_sym_kernel") == "linear"
    for name in (
        "syrk_kernel",
        "gemm_kernel_128_128_512",
        "fused_gemm_energy_kernel",
        "ozaki_gemm_kernel",
        "fp64_ff_bits_kernel",
        "batched_pair_kernel",
    ):
        assert A.get_allocator(name) == "neuronx-cc", name
    assert A.get_allocator(FakeKernel("_pair_energy_sym_kernel")) == "linear"
    assert trnblas.get_allocator("pair_energy_sym_kernel") == "linear"


@pytest.mark.parametrize(
    "env,name,want",
    [
        ("neuronx-cc", "pair_energy_sym_kernel", "neuronx-cc"),
        ("NEURONX-CC", "pair_energy_sym_kernel", "neuronx-cc"),
        ("linear", "syrk_kernel", "linear"),
        ("auto", "pair_energy_sym_kernel", "linear"),
        ("auto,syrk_kernel=linear", "syrk_kernel", "linear"),
        ("auto,syrk_kernel=linear", "pair_energy_sym_kernel", "linear"),
        ("auto,syrk_kernel=linear", "gemm_lnc_kernel", "neuronx-cc"),
        ("pair_energy_sym_kernel=neuronx-cc", "pair_energy_sym_kernel", "neuronx-cc"),
        ("linear, gemm_*=neuronx-cc", "gemm_kernel_64_128_128", "neuronx-cc"),
        ("linear, gemm_*=neuronx-cc", "syrk_kernel", "linear"),
        ("gemm_*=linear,gemm_lnc*=auto", "gemm_lnc_kernel", "neuronx-cc"),
        ("", "pair_energy_sym_kernel", "linear"),
    ],
)
def test_env_variable(monkeypatch, env, name, want):
    monkeypatch.setenv(A.ENV_VAR, env)
    assert A.get_allocator(name) == want


@pytest.mark.parametrize("env", ["fast", "linear,syrk_kernel=ring", "=linear"])
def test_env_variable_errors(monkeypatch, env):
    monkeypatch.setenv(A.ENV_VAR, env)
    with pytest.raises(ValueError):
        A.get_allocator("syrk_kernel")


def test_set_allocator_beats_env_and_resets(monkeypatch):
    monkeypatch.setenv(A.ENV_VAR, "linear")
    trnblas.set_allocator("neuronx-cc")
    assert A.get_allocator("syrk_kernel") == "neuronx-cc"
    assert A.get_allocator("pair_energy_sym_kernel") == "neuronx-cc"
    trnblas.set_allocator("linear", kernels=["syrk_*"])
    assert A.get_allocator("syrk_kernel") == "linear"
    trnblas.set_allocator("auto")  # the table, whatever the variable says
    assert A.get_allocator("syrk_kernel") == "neuronx-cc"
    assert A.get_allocator("pair_energy_sym_kernel") == "linear"
    trnblas.reset_allocator()
    assert A.get_allocator("syrk_kernel") == "linear"  # the variable again
    with pytest.raises(ValueError):
        trnblas.set_allocator("ring")
    with pytest.raises(ValueError):
        trnblas.set_allocator("linear", kernels=[])


# ── launch objects, compile mode, fallback ───────────────────────────────────


def test_resolve_linear_variant_is_cached():
    k = FakeKernel("_pair_energy_sym_kernel")
    v, mode = A.resolve(k)
    assert mode == A.LINEAR_MODE and v is not k and v.nki_alloc_fallback is False
    assert A.resolve(k) == (v, mode)
    assert A._linear_variant(k) is v
    s = FakeKernel("_syrk_kernel")
    assert A.resolve(s) == (s, None)
    assert A.resolve(None) == (None, None)


def test_resolve_follows_policy_changes(monkeypatch):
    k = FakeKernel("_pair_energy_sym_kernel")
    assert A.resolve(k)[1] == A.LINEAR_MODE
    monkeypatch.setenv(A.ENV_VAR, "neuronx-cc")
    assert A.resolve(k) == (k, None)
    monkeypatch.delenv(A.ENV_VAR)
    trnblas.set_allocator("neuronx-cc", kernels="pair_energy_sym_kernel")
    assert A.resolve(k) == (k, None)
    trnblas.reset_allocator()
    assert A.resolve(k)[1] == A.LINEAR_MODE


def test_resolve_under_torch_compile_launches_as_is(monkeypatch):
    k = FakeKernel("_pair_energy_sym_kernel")
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    assert A.resolve(k) == (k, None)


class FakeKernel08(FakeKernel):
    """nki >= 0.8: `with_allocation`, fallback off by default."""

    def __init__(self, name, log=None, allocation=None):
        super().__init__(name, log, fallback=False)
        self.allocation = allocation

    def with_allocation(self, allocation):
        return FakeKernel08(self.__name__, self.log, allocation)

    def disable_nki_alloc_fallback(self):
        return self  # already off

    def __eq__(self, other):
        return isinstance(other, FakeKernel08) and (self.__name__, self.allocation) == (
            other.__name__,
            other.allocation,
        )

    __hash__ = None

    def __call__(self, *args):
        self.log.append((self.allocation, os.environ.get(A.MODE_ENV)))
        return args[0] * 2 if args else None


def test_nki08_route_uses_with_allocation_and_no_env(monkeypatch):
    LINEAR = object()
    monkeypatch.setattr(A, "_allocation_linear", lambda: LINEAR)
    log: list = []
    k = FakeKernel08("_pair_energy_sym_kernel", log)
    v, mode, env = A._resolve(k)
    assert mode == A.LINEAR_MODE and env is None and v.allocation is LINEAR
    A.run(k, torch.ones(1))
    assert log == [(LINEAR, None)]  # the kernel selects the mode; no env variable


def test_nki07_fallback_already_off_is_not_distinct_and_warns():
    class Same(FakeKernel):
        def disable_nki_alloc_fallback(self):
            return self

    k = Same("_pair_energy_sym_kernel")
    with pytest.warns(RuntimeWarning, match="distinct"):
        assert A.resolve(k) == (k, None)


def test_old_nki_without_the_variant_warns_once():
    class Old:
        __name__ = "_pair_energy_sym_kernel"
        func = None

    k = Old()
    with pytest.warns(RuntimeWarning, match="needs nki >= 0.7"):
        assert A.resolve(k) == (k, None)
    other = Old()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert A.resolve(other) == (other, None)


@pytest.mark.parametrize("saved", [None, "enable-alloc=legacy"])
def test_compile_mode_sets_and_restores(monkeypatch, saved):
    if saved is not None:
        monkeypatch.setenv(A.MODE_ENV, saved)
    with A.compile_mode(A.LINEAR_MODE):
        assert os.environ[A.MODE_ENV] == A.LINEAR_MODE
    assert os.environ.get(A.MODE_ENV) == saved
    with pytest.raises(KeyError), A.compile_mode(A.LINEAR_MODE):
        raise KeyError("x")
    assert os.environ.get(A.MODE_ENV) == saved
    with A.compile_mode(None):
        assert os.environ.get(A.MODE_ENV) == saved


def test_run_sets_the_mode_only_for_linear_kernels():
    log: list = []
    x = torch.ones(3)
    assert torch.equal(A.run(FakeKernel("_pair_energy_sym_kernel", log), x), 2 * x)
    assert torch.equal(A.run(FakeKernel("_syrk_kernel", log), x), 2 * x)
    assert log == [(False, A.LINEAR_MODE), (True, None)]
    assert A.MODE_ENV not in os.environ


def test_linear_failure_falls_back_once_per_shape():
    log: list = []
    k = FakeKernel("_pair_energy_sym_kernel", log, fail_linear=True)
    x, y = torch.ones(3), torch.ones(4)
    with pytest.warns(A.AllocatorFallbackWarning, match="linear-scan allocation failed"):
        assert torch.equal(A.run(k, x), 2 * x)
    assert log == [(False, A.LINEAR_MODE), (True, None)]
    log.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert torch.equal(A.run(k, x), 2 * x)  # no new linear attempt for this shape
    assert log == [(True, None)]
    log.clear()
    with pytest.warns(A.AllocatorFallbackWarning):
        A.run(k, y)  # another shape tries again
    assert log == [(False, A.LINEAR_MODE), (True, None)]


def test_neuronx_cc_failure_is_not_caught():
    class Boom(FakeKernel):
        def __call__(self, *args):
            raise ValueError("kernel bug")

    with pytest.raises(ValueError, match="kernel bug"):
        A.run(Boom("_syrk_kernel"), torch.ones(1))


# ── wiring: every native launch route ────────────────────────────────────────


@pytest.fixture
def eager(monkeypatch):
    """Native path with eager handles that record the kernel object and the
    compile mode of each call."""
    monkeypatch.setattr(dispatch, "_dispatch_path", "native")
    monkeypatch.setattr(dispatch, "_NEURON_DEVICE", "cpu")
    monkeypatch.setattr(dispatch, "_eager_handles", {})
    calls: list = []

    def wrap(kernel):
        def handle(*t):
            calls.append((kernel, os.environ.get(A.MODE_ENV)))
            return t[0] + 1

        return handle

    monkeypatch.setattr(dispatch, "_wrap_nki", wrap)
    monkeypatch.setattr(dispatch, "_native_ops", {})
    return calls


def test_call_kernel_eager_handle_uses_the_allocator(eager):
    pk, sk = FakeKernel("_pair_energy_sym_kernel"), FakeKernel("_syrk_kernel")
    x = torch.ones(2)
    dispatch._call_kernel(pk, "pair_energy_sym", x)
    dispatch._call_kernel(sk, "syrk", x)
    dispatch._call_kernel(pk, "pair_energy_sym", x)
    (k1, m1), (k2, m2), (k3, m3) = eager
    assert m1 == m3 == A.LINEAR_MODE and k1 is k3 and k1 is A._linear_variant(pk)
    assert (k2, m2) == (sk, None)
    assert A.MODE_ENV not in os.environ
    # one handle per launch object, built once
    assert set(dispatch._eager_handles) == {id(k1), id(sk)}


def test_call_kernel_eager_handle_neuronx_cc_env(eager, monkeypatch):
    monkeypatch.setenv(A.ENV_VAR, "neuronx-cc")
    pk = FakeKernel("_pair_energy_sym_kernel")
    dispatch._call_kernel(pk, "pair_energy_sym", torch.ones(2))
    assert eager == [(pk, None)]


def test_fp64_call_eager_handle_uses_the_allocator(eager, monkeypatch):
    k = FakeKernel("_fp64_ff_bits_kernel")
    monkeypatch.setattr(fp64_kernels, "kernel", lambda name: k)
    monkeypatch.setenv(A.ENV_VAR, "fp64_ff_bits_kernel=linear")
    fp64_kernels.call("_fp64_ff_bits_kernel", torch.ones(2, dtype=torch.float32))
    ((kk, mode),) = eager
    assert mode == A.LINEAR_MODE and kk is A._linear_variant(k)


def _fake_torch_neuronx(recorded):
    mod = types.ModuleType("torch_neuronx")

    def nki_op(name, fn=None, mutates_args={}, fake_fn=None):  # noqa: B006
        def dec(f):
            recorded[name] = f
            return f

        return dec if fn is None else dec(fn)

    mod.nki_op = nki_op
    mod.device_count = lambda: 1
    return mod


@pytest.fixture
def op_bodies(monkeypatch):
    """The `trnblas::` custom-op bodies, registered against a stand-in
    `torch_neuronx.nki_op`."""
    recorded: dict = {}
    monkeypatch.setitem(sys.modules, "torch_neuronx", _fake_torch_neuronx(recorded))
    for name in ("_native", "_native_fp64"):
        monkeypatch.delitem(sys.modules, f"trnblas.nki.{name}", raising=False)
        monkeypatch.delattr(trnblas.nki, name, raising=False)
    monkeypatch.setattr(dispatch, "_native_ops", None)
    dispatch._get_native_ops()
    from trnblas.nki import _native_fp64  # noqa: F401  (registers the fp64 ops)

    return recorded


def test_custom_op_bodies_use_the_allocator(op_bodies, monkeypatch):
    """`_nki_pair_energy_sym_impl` and `multicore.sym_rows` launch the op;
    its body launches the linear-scan kernel; other bodies launch as is."""
    log: list = []
    monkeypatch.setattr(
        dispatch,
        "_pair_energy_sym_kernel",
        FakeKernel("_pair_energy_sym_kernel", log),
        raising=False,
    )
    monkeypatch.setattr(dispatch, "_syrk_kernel", FakeKernel("_syrk_kernel", log), raising=False)
    x = torch.ones(2)
    op_bodies["trnblas::pair_energy_sym"](x, x, x, x, x, x)
    op_bodies["trnblas::syrk"](x)
    assert log == [(False, A.LINEAR_MODE), (True, None)]
    log.clear()
    k = FakeKernel("_fp64_ff_bits_kernel", log)
    monkeypatch.setattr(fp64_kernels, "kernel", lambda name: k)
    op_bodies["trnblas::fp64_ff_bits"](x, x, x)
    assert log == [(True, None)]
    monkeypatch.setenv(A.ENV_VAR, "linear")
    log.clear()
    op_bodies["trnblas::fp64_ff_bits"](x, x, x)
    assert log == [(False, A.LINEAR_MODE)]


def test_every_custom_op_body_goes_through_the_allocator(op_bodies, monkeypatch):
    """With TRNBLAS_ALLOCATOR=linear every op body launches the variant
    under the linear compile mode (no body calls a kernel directly)."""
    import inspect

    from trnblas.nki import _native, _native_fp64

    for mod in (_native, _native_fp64):
        src = inspect.getsource(mod)
        for line in src.splitlines():
            s = line.strip()
            if (
                s.startswith("return _d._")
                or s.startswith("return _k.kernel(")
                or (s.startswith("return _k2.") and "KERNELS[" in s)
            ):
                pytest.fail(f"{mod.__name__}: kernel launched outside the allocator: {s}")
    assert len(op_bodies) >= 15


# ── the real nki (CI nki-simulator job; no device, no compile) ───────────────


@pytest.mark.nki_simulator
def test_real_nki_kernel_gets_linear_scan_compile_options():
    """With the nki wheel (CI installs the newest; the window-9 box has
    0.7.0): the shipped `_pair_energy_sym_kernel` launches as a distinct
    kernel object whose compile options, read inside the launch, select
    linear-scan allocation (ring) with the silent fallback off; the kernel
    as shipped keeps neuronx-cc allocation (#147's host check)."""
    if not dispatch.HAS_NKI:
        pytest.skip("nki not importable")
    try:
        from nki.framework.compiled import CompileKernel
    except ImportError:
        pytest.skip("this nki has no nki.framework.compiled.CompileKernel")
    k = dispatch._pair_energy_sym_kernel
    v, mode, env = A._resolve(k)
    assert mode == A.LINEAR_MODE and v is not k and v != k
    # nki >= 0.8: the kernel selects the mode itself; nki 0.7: NKI_COMPILE_MODE
    assert env == (None if hasattr(k, "with_allocation") else A.LINEAR_MODE)

    def opts(kern):
        return kern._to_subclass(CompileKernel, target="trn2")._compile_opts()

    base = opts(k)
    with A.compile_mode(env):
        lin = opts(v)
    assert "enable-linear-scan-allocation=false" in base.nki_opt_pipeline_options
    assert "enable-linear-scan-allocation=true" in lin.nki_opt_pipeline_options
    assert "nisa-allocation-mode=ring" in lin.nki_opt_pipeline_options
    assert lin.nki_alloc_fallback is False  # a failed allocation raises (trnblas falls back)
    assert A.resolve(dispatch._syrk_kernel) == (dispatch._syrk_kernel, None)


def test_probe_allocator_selftest(tmp_path, monkeypatch, capsys):
    """`scripts/probe_allocator.py` (the window probe of #148) end to end on
    CPU stand-ins: both arms on every route, bitwise, the linear arm under
    the linear-scan compile mode and the shipped arm without it."""
    import importlib.util
    import json
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "probe_allocator.py"
    spec = importlib.util.spec_from_file_location("probe_allocator", path)
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    for name in (
        "HAS_NKI",
        "_USE_SIMULATOR",
        "_dispatch_path",
        "_NEURON_DEVICE",
        "_native_ops",
        "_wrap_nki",
        "_eager_handles",
    ):
        monkeypatch.setattr(dispatch, name, getattr(dispatch, name))
    monkeypatch.setattr(dispatch, "_pair_energy_sym_kernel", None, raising=False)
    out = tmp_path / "res.jsonl"
    rc = probe.main(["run", "6x128x256", "--repeats", "2", "--selftest", "--out", str(out)])
    assert rc == 0
    (rec,) = [json.loads(x) for x in out.read_text().splitlines()]
    assert rec["ok"] and set(rec["routes"]) == {"launch", "op", "step"}
    assert rec["resolved"] == {"shipped": "neuronx-cc", "linear": A.LINEAR_MODE}
    assert rec["cache_key_differs"]
    modes = dispatch._pair_energy_sym_kernel.modes
    assert set(modes) == {None, A.LINEAR_MODE}
    assert all(r["bitwise"] for r in rec["routes"].values())
    assert A.MODE_ENV not in os.environ and A.get_allocator() == "auto"
    assert probe.main(["summary", str(out)]) == 0
    assert "| 6x128x256 (6x128x256) |" in capsys.readouterr().out
