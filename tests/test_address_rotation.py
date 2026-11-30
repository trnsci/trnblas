"""The address-rotation knob (#143): policy resolution, kernel variants, the
launch wiring, and that the CPU / reference paths never see it.

CPU-only except the `nki_simulator` class, which checks the knob against the
real nki `Kernel` objects (no trace, no compile) where nki is importable.
"""

import dataclasses
import json
import sys
import types
import warnings
from pathlib import Path

import pytest
import torch

import trnblas
import trnblas.nki
from trnblas import fp64
from trnblas.nki import dispatch, rotation


@pytest.fixture(autouse=True)
def clean_policy(monkeypatch):
    monkeypatch.delenv(rotation.ENV_VAR, raising=False)
    rotation.reset_address_rotation()
    monkeypatch.setattr(rotation, "_variants", {})
    monkeypatch.setattr(rotation, "_warned_unsupported", False)
    yield
    rotation.reset_address_rotation()


@dataclasses.dataclass(frozen=True)
class _Kernel:
    """Mimics nki's frozen `Kernel`: `__name__` and `with_address_rotation`."""

    name: str
    address_rotation: str = "auto"
    func: object = None

    @property
    def __name__(self):
        return self.name

    def with_address_rotation(self, mode):
        return dataclasses.replace(self, address_rotation=mode)


@pytest.fixture
def plain_enum(monkeypatch):
    """No nki on CPU: stand the enum in with the policy string."""
    monkeypatch.setattr(rotation, "_enum", lambda policy: policy)


class TestPolicy:
    def test_default_is_auto(self):
        assert rotation.get_address_rotation() == "auto"
        assert rotation.get_address_rotation("_gemm_lnc_kernel") == "auto"

    @pytest.mark.parametrize("value", ["enable", "ENABLE", " disable ", "auto"])
    def test_env(self, monkeypatch, value):
        monkeypatch.setenv(rotation.ENV_VAR, value)
        assert rotation.get_address_rotation() == value.strip().lower()

    def test_empty_env_is_auto(self, monkeypatch):
        monkeypatch.setenv(rotation.ENV_VAR, "")
        assert rotation.get_address_rotation() == "auto"

    def test_bad_env_raises(self, monkeypatch):
        monkeypatch.setenv(rotation.ENV_VAR, "on")
        with pytest.raises(ValueError, match=rotation.ENV_VAR):
            rotation.get_address_rotation()

    @pytest.mark.parametrize("bad", ["on", "", None, True, 1])
    def test_bad_policy_raises(self, bad):
        with pytest.raises(ValueError):
            rotation.set_address_rotation(bad)
        with pytest.raises(ValueError), rotation.address_rotation(bad):
            pass

    def test_module_beats_env_and_reset_returns_to_env(self, monkeypatch):
        monkeypatch.setenv(rotation.ENV_VAR, "enable")
        rotation.set_address_rotation("auto")
        assert rotation.get_address_rotation() == "auto"
        rotation.reset_address_rotation()
        assert rotation.get_address_rotation() == "enable"

    def test_per_kernel_patterns(self):
        rotation.set_address_rotation("enable", kernels=["gemm_kernel_*", "_syrk_kernel"])
        assert rotation.get_address_rotation("_gemm_kernel_128_128_512") == "enable"
        assert rotation.get_address_rotation("syrk_kernel") == "enable"
        assert rotation.get_address_rotation("_gemm_lnc_kernel") == "auto"
        # last matching pattern wins; a default clears the overrides
        rotation.set_address_rotation("disable", kernels="gemm_kernel_64_*")
        assert rotation.get_address_rotation("_gemm_kernel_64_128_256") == "disable"
        assert rotation.get_address_rotation("_gemm_kernel_128_128_256") == "enable"
        rotation.set_address_rotation("disable")
        assert rotation.get_address_rotation("_gemm_kernel_128_128_512") == "disable"

    def test_patterns_fall_back_to_the_next_source(self, monkeypatch):
        monkeypatch.setenv(rotation.ENV_VAR, "disable")
        rotation.set_address_rotation("enable", kernels="syrk_kernel")
        assert rotation.get_address_rotation("syrk_kernel") == "enable"
        assert rotation.get_address_rotation("gemm_lnc_kernel") == "disable"

    def test_empty_pattern_list_raises(self):
        with pytest.raises(ValueError):
            rotation.set_address_rotation("enable", kernels=[])

    def test_scope_beats_module_and_restores(self):
        rotation.set_address_rotation("disable")
        with rotation.address_rotation("enable"):
            assert rotation.get_address_rotation("syrk_kernel") == "enable"
            with rotation.address_rotation("auto", kernels="syrk_kernel"):
                assert rotation.get_address_rotation("syrk_kernel") == "auto"
                assert rotation.get_address_rotation("gemm_lnc_kernel") == "enable"
            assert rotation.get_address_rotation("syrk_kernel") == "enable"
        assert rotation.get_address_rotation("syrk_kernel") == "disable"

    def test_scope_restores_on_error(self):
        with pytest.raises(RuntimeError), rotation.address_rotation("enable"):
            raise RuntimeError
        assert rotation.get_address_rotation() == "auto"

    def test_public_api(self):
        for name in (
            "set_address_rotation",
            "get_address_rotation",
            "reset_address_rotation",
            "address_rotation",
        ):
            assert getattr(trnblas, name) is getattr(rotation, name)
            assert name in trnblas.__all__ and name in trnblas.nki.__all__


class TestApply:
    def test_auto_is_identity(self):
        k = _Kernel("_syrk_kernel")
        assert rotation.apply(k) is k
        assert rotation.apply(None) is None

    def test_enable_variant_cached_per_policy(self, plain_enum):
        k = _Kernel("_syrk_kernel")
        rotation.set_address_rotation("enable")
        v1 = rotation.apply(k)
        assert v1 is not k and v1.address_rotation == "enable"
        assert rotation.apply(k) is v1
        with rotation.address_rotation("disable"):
            v2 = rotation.apply(k)
        assert v2.address_rotation == "disable" and v2 is not v1
        assert rotation.apply(k) is v1
        assert k.address_rotation == "auto"  # the shipped kernel is untouched

    def test_patterns_select_kernels(self, plain_enum):
        a, b = _Kernel("_gemm_lnc_kernel"), _Kernel("_syrk_kernel")
        rotation.set_address_rotation("enable", kernels="gemm_lnc*")
        assert rotation.apply(a).address_rotation == "enable"
        assert rotation.apply(b) is b

    def test_kernel_without_api_warns_once(self):
        rotation.set_address_rotation("enable")
        k = types.SimpleNamespace(__name__="_old_kernel", func=None)
        with pytest.warns(RuntimeWarning, match="with_address_rotation"):
            assert rotation.apply(k) is k
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert rotation.apply(k) is k

    def test_kernel_name(self):
        assert rotation.kernel_name(_Kernel("__x_kernel")) == "x_kernel"
        f = types.SimpleNamespace(func=types.SimpleNamespace(__name__="_f_kernel"))
        assert rotation.kernel_name(f) == "f_kernel"


class _Recorder:
    """`rotation.apply` stand-in: records the kernel, returns a callable."""

    def __init__(self):
        self.seen = []

    def __call__(self, kernel):
        self.seen.append(kernel)
        return lambda *args: ("launched", kernel, len(args))


@pytest.fixture
def fresh_native(monkeypatch):
    """Register the native ops afresh with a stand-in `nki_op` (returns the
    function itself), and drop that registration again afterwards."""
    mods = ("trnblas.nki._native", "trnblas.nki._native_fp64")

    def drop():
        for m in mods:
            sys.modules.pop(m, None)
            if hasattr(trnblas.nki, m.rsplit(".", 1)[1]):
                delattr(trnblas.nki, m.rsplit(".", 1)[1])

    drop()
    monkeypatch.setattr(dispatch, "_native_ops", None)
    mod = types.ModuleType("torch_neuronx")
    mod.nki_op = lambda name, fn=None, mutates_args={}, fake_fn=None: (  # noqa: B006
        (lambda f: f) if fn is None else fn
    )
    monkeypatch.setitem(sys.modules, "torch_neuronx", mod)
    yield
    drop()


class TestLaunchWiring:
    """Every device launch goes through `rotation.apply`."""

    def test_xla_call(self, monkeypatch):
        rec = _Recorder()
        monkeypatch.setattr(rotation, "apply", rec)
        monkeypatch.setattr(dispatch, "_dispatch_path", "xla")
        k = _Kernel("_syrk_kernel")
        out = dispatch._call_kernel(k, "syrk", torch.ones(2, 2))
        assert out == ("launched", k, 1) and rec.seen == [k]

    def test_eager_handle_uses_variant(self, monkeypatch, plain_enum):
        monkeypatch.setattr(dispatch, "_eager_handles", {})
        built = []
        monkeypatch.setattr(dispatch, "_wrap_nki", lambda k: built.append(k) or (lambda *t: k))
        k = _Kernel("_syrk_kernel")
        assert dispatch._eager_handle(k)() is k
        rotation.set_address_rotation("enable")
        v = dispatch._eager_handle(k)()
        assert v.address_rotation == "enable" and v is not k
        assert dispatch._eager_handle(k)() is v
        assert built == [k, v]  # one handle per variant

    def test_native_ops(self, monkeypatch, fresh_native):
        # Give every kernel the ops look up a fake object, and check each op
        # body launches it through apply.
        from trnblas.nki import ozaki2_kernels as k2

        expected = {}
        for tile in dispatch._TILE_CANDIDATES:
            k = _Kernel(f"_gemm_kernel_{'_'.join(map(str, tile))}")
            monkeypatch.setitem(dispatch._gemm_kernel_registry, tile, k)
            expected[dispatch._gemm_op_name(*tile)] = k
        simple = {
            "gemm_ragged": "_gemm_kernel_ragged",
            "gemm_lnc": "_gemm_lnc_kernel",
            "gemm_lnc_tn": "_gemm_lnc_tn_kernel",
            "syrk": "_syrk_kernel",
            "mp2_energy": "_mp2_energy_kernel",
            "fused_gemm_energy": "_fused_gemm_energy_kernel",
            "batched_pair": "_batched_pair_kernel",
            "j_batched": "_j_batched_kernel",
            "pair_energy_sym": "_pair_energy_sym_kernel",
            "ozaki_gemm": "_ozaki_gemm_kernel",
            "ozaki_emax": "_ozaki_emax_kernel",
            "ozaki_split": "_ozaki_split_kernel",
            "ozaki_emax_col": "_ozaki_emax_col_kernel",
            "ozaki_split_col": "_ozaki_split_col_kernel",
        }
        for op, attr in simple.items():
            k = _Kernel(attr)
            monkeypatch.setattr(dispatch, attr, k, raising=False)
            expected[op] = k
        for table, kind in ((k2.GEMM_KERNELS, "gemm"), (k2.CRT_KERNELS, "crt")):
            for fam in ("b7", "b8", "b9"):
                k = _Kernel(f"_ozaki2_{kind}_{fam}_kernel")
                monkeypatch.setitem(table, fam, k)
                expected[f"ozaki2_{kind}_{fam}"] = k
        for fam in ("b7", "b8", "b9"):
            k = _Kernel(f"_ozaki2_fused_{fam}_kernel")
            monkeypatch.setitem(k2.FUSED_KERNELS, fam, k)
            expected[f"ozaki2_fused_{fam}"] = k

        ops = dispatch._get_native_ops()
        assert set(ops) == set(expected)
        rec = _Recorder()
        monkeypatch.setattr(rotation, "apply", rec)
        x = torch.ones(1)
        for name, op in ops.items():
            raw = op.op  # skip the operand-dtype check
            nargs = raw.__code__.co_argcount
            assert raw(*([x] * nargs)) == ("launched", expected[name], nargs), name
        assert rec.seen == [expected[name] for name in ops]

    def test_native_fp64_ops(self, monkeypatch, fresh_native):
        from trnblas.nki import _native_fp64, fp64_kernels

        fakes = {name: _Kernel(name) for name in _native_fp64.OPS}
        monkeypatch.setattr(fp64_kernels, "kernel", lambda name: fakes[name])
        rec = _Recorder()
        monkeypatch.setattr(rotation, "apply", rec)
        x = torch.ones(1)
        for name, op in _native_fp64.OPS.items():
            nargs = op.__code__.co_argcount
            assert op(*([x] * nargs)) == ("launched", fakes[name], nargs), name
        assert rec.seen == [fakes[name] for name in _native_fp64.OPS]


def _boom(kernel):
    raise AssertionError(f"rotation.apply reached on a CPU path ({kernel!r})")


@pytest.mark.parametrize("policy", ["enable", "disable"])
def test_cpu_and_reference_paths_ignore_the_knob(monkeypatch, policy):
    """The knob changes nothing off the device: with it set (env, module and
    scope) and `apply` booby-trapped, the CPU results are bitwise the
    default ones."""
    g = torch.Generator().manual_seed(143)
    A = torch.randn(96, 80, generator=g)
    B = torch.randn(80, 72, generator=g)
    S = torch.randn(64, 48, generator=g)
    A64, B64 = A.double(), B.double()
    x = torch.randn(5000, dtype=torch.float64, generator=g)
    y = torch.randn(5000, dtype=torch.float64, generator=g)

    def results():
        return [
            trnblas.gemm(1.0, A, B),
            trnblas.gemm(1.0, A.T.contiguous(), B, transA=True),
            trnblas.syrk(1.0, S),
            trnblas.gemm_fp64(A64, B64),
            torch.as_tensor(fp64.dot(x, y)),
            torch.as_tensor(fp64.nrm2(x)),
            torch.as_tensor(fp64.sum(x)),
        ]

    base = results()
    monkeypatch.setenv(rotation.ENV_VAR, policy)
    rotation.set_address_rotation(policy)
    monkeypatch.setattr(rotation, "apply", _boom)
    with rotation.address_rotation(policy):
        knob = results()
    for a, b in zip(base, knob, strict=True):
        assert a.dtype == b.dtype and torch.equal(a, b)


@pytest.mark.nki_simulator
class TestRealKernels:
    """Against the installed nki's `Kernel` objects (no trace, no compile)."""

    @pytest.fixture(autouse=True)
    def _nki(self):
        if not dispatch.HAS_NKI:
            pytest.skip("nki not importable")

    def _kernels(self):
        from trnblas.nki import fp64_kernels, ozaki2_kernels

        ks = list(dispatch._gemm_kernel_registry.values())
        ks += [
            dispatch._gemm_kernel_ragged,
            dispatch._gemm_lnc_kernel,
            dispatch._gemm_lnc_tn_kernel,
            dispatch._syrk_kernel,
            dispatch._mp2_energy_kernel,
            dispatch._fused_gemm_energy_kernel,
            dispatch._batched_pair_kernel,
            dispatch._j_batched_kernel,
            dispatch._pair_energy_sym_kernel,
            dispatch._ozaki_gemm_kernel,
            dispatch._ozaki_emax_kernel,
            dispatch._ozaki_split_kernel,
            dispatch._ozaki_emax_col_kernel,
            dispatch._ozaki_split_col_kernel,
            fp64_kernels.kernel("_fp64_ff_bits_kernel"),
        ]
        ks += [fp64_kernels.kernel(n) for n in fp64_kernels.REDUCE_KERNELS.values()]
        for table in (
            ozaki2_kernels.GEMM_KERNELS,
            ozaki2_kernels.CRT_KERNELS,
            ozaki2_kernels.FUSED_KERNELS,
        ):
            ks += list(table.values())
        return ks

    def test_variants(self):
        ks = self._kernels()
        if not hasattr(ks[0], "with_address_rotation"):
            pytest.skip("this nki has no Kernel.with_address_rotation (nki < 0.7)")
        auto, enable, disable = (rotation._enum(p) for p in rotation.POLICIES)
        for k in ks:
            assert rotation.apply(k) is k
            assert k.address_rotation == auto, k.__name__
        with rotation.address_rotation("enable"):
            for k in ks:
                v = rotation.apply(k)
                assert v.address_rotation == enable, k.__name__
                assert v.func is k.func and v[2].address_rotation == enable
        with rotation.address_rotation("disable"):
            assert rotation.apply(ks[0]).address_rotation == disable


def test_probe_script_selftest(tmp_path):
    """scripts/probe_rotation.py end to end on CPU stand-in launches: run,
    resume (nothing left), summary."""
    import subprocess

    script = Path(__file__).resolve().parents[1] / "scripts" / "probe_rotation.py"
    out = tmp_path / "r.jsonl"
    cmd = [sys.executable, "-P", str(script), "run", "--selftest", "--repeats", "2"]
    cmd += ["--cases", "preflight,syrk,energy,fp64vec", "--out", str(out), "--tag", "t"]
    for _ in range(2):
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        assert r.returncode == 0, r.stdout + r.stderr
    assert "0 to do" in r.stdout
    recs = [json.loads(line) for line in out.read_text().splitlines()]
    res = [x for x in recs if x["event"] == "result"]
    assert len(res) == 9 and all(x["bitwise"] for x in res)
    assert sum(x["event"] == "case_done" and x["status"] == "ok" for x in recs) == 8
    r = subprocess.run(
        [sys.executable, "-P", str(script), "summary", str(out)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 0 and "| syrk |" in r.stdout, r.stdout + r.stderr
