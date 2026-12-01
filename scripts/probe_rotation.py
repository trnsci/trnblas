#!/usr/bin/env python
"""Address rotation on the trnblas NKI kernels: NKI's default (AUTO) against
ENABLE, per kernel and shape, on a Trainium device (#143).

For each case the probe builds device-resident operands, launches the kernel
once per arm (compile, then a bitwise check of the outputs), then times warm
calls with the arms interleaved, and appends one JSON line per launch to
``--out``. The policy goes through `trnblas.nki.rotation`, so the probe
exercises the same launch path as the library (the cached eager handle by
default, the ``trnblas::`` custom op with ``--route op``).

Arms (``ARM_SPECS``): ``auto`` (the shipped launch), ``enable``, the two
policies under NKI's linear-scan allocator in ring mode, ``linear`` /
``linear_enable`` (``NKI_COMPILE_MODE=enable-alloc=linear``), and the two
policies under the standalone-build pipeline, ``bopt`` / ``bopt_enable``
(eager handle built with ``_enable_backend_opt=True``). On the TorchNeuron path NKI
compiles with neuronx-cc allocation unless NKI_COMPILE_MODE is set, so no
memloc has a fixed address and ``enable`` should give the same BIR (and NEFF)
as ``auto``; the window-9 3-4x was measured on standalone `CompileOptions`
builds, whose default is the linear-scan allocator.

    probe_rotation.py list                                # cases and groups
    probe_rotation.py run --cases gemm,lnc --out r.jsonl  # resumable; exit 3 = more to do
    probe_rotation.py run --cases all --compile-only --out c.jsonl
    probe_rotation.py summary r.jsonl [more.jsonl ...]    # markdown table
    probe_rotation.py run --cases preflight --dry-run     # plan only, no device

Recorded per launch and policy: the first call (s, compile included), the
warm median / min over ``--repeats`` single calls with a device synchronize
each (ms), the steady-state time of back-to-back calls with one synchronize
(``pipe_ms``), a SHA-256 prefix of the output bytes (first and last call),
and the NKI BIR cache hash (it differs between the policies when the policy
reached the compiler). ``speedup`` = AUTO median / ENABLE median; the other
arms against AUTO are under ``vs_auto``.

`run` skips cases already finished in ``--out`` (same LNC and tag), stops
starting cases ``--deadline`` seconds after it began and exits 3 so the
caller can re-run it in a fresh process; a case that was started twice
without finishing is recorded as given up. Run with ``python -P``, one
logical core (``NEURON_RT_VISIBLE_CORES``); LNC comes from
``NEURON_LOGICAL_NC_CONFIG``. ``--selftest`` exercises the harness on CPU
with stand-in launches (no nki, no device).
"""

from __future__ import annotations

import argparse
import contextlib
import fnmatch
import gc
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

import trnblas
from trnblas import fp64
from trnblas.nki import dispatch as D
from trnblas.nki import rotation

ARMS = ("auto", "enable", "linear", "linear_enable", "bopt", "bopt_enable")  # see ARM_SPECS
DEV = "neuron"
SELFTEST = False
REPO = Path(__file__).resolve().parents[1]

# ── shapes (M, K, N) ─────────────────────────────────────────────────────────
GEMM_SHAPES = {
    "sq1024": (1024, 1024, 1024),
    "sq4096": (4096, 4096, 4096),
    "df1": (3267, 8400, 241),  # DF-MP2 blocks of trnblas#125 / CHANGELOG 0.13
    "df2": (8192, 3508, 241),
}
SMALL = {"sq1024": (256, 256, 256), "sq4096": (512, 512, 512), "df1": (300, 520, 41)}


def sync() -> None:
    if not SELFTEST:
        D._device_synchronize()


def _seed(tag: str) -> torch.Generator:
    return torch.Generator().manual_seed(int(hashlib.sha256(tag.encode()).hexdigest()[:8], 16))


def _randn(tag: str, *shape, dtype=torch.float32, scale=1.0) -> torch.Tensor:
    # Host RNG, then copied to the device (never device randn: aws-neuron-sdk#1439).
    return (torch.randn(*shape, generator=_seed(tag), dtype=torch.float64) * scale).to(dtype)


def _dev(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous() if SELFTEST else t.contiguous().to(DEV)


# ── launches ─────────────────────────────────────────────────────────────────


@dataclass
class Launch:
    """One kernel launch on fixed device operands. kind "d": a dispatch
    kernel through `dispatch._call_kernel`; kind "f": a `trnblas.fp64`
    kernel (by name) through `fp64_kernels.call`."""

    label: str
    kind: str
    kernel: Any
    op: str
    args: list

    def kernel_obj(self):
        if self.kind == "f":
            from trnblas.nki import fp64_kernels as K

            return K.kernel(self.kernel)
        return self.kernel

    def __call__(self):
        if SELFTEST:
            return _selftest_kernel(self.op, self.args)
        if self.kind == "f":
            from trnblas.nki import fp64_kernels as K

            return K.call(self.kernel, *self.args)
        return D._call_kernel(self.kernel, self.op, *self.args)

    def name(self) -> str:
        if self.kind == "f":
            return str(self.kernel).strip("_")
        return rotation.kernel_name(self.kernel) or self.op

    def sig(self) -> list:
        return [[list(t.shape), str(t.dtype).replace("torch.", "")] for t in self.args]


@dataclass
class Case:
    id: str
    group: str
    est_s: int  # time to budget for compile + timing of every launch
    build: Callable[[], tuple[list[Launch], Callable | None]]
    note: str = ""
    lnc1: bool = False  # in the LNC=1 spot-check group


def _gemm_tile_case(tile, sname, shape):
    def build():
        M, K, N = shape
        A = _randn(f"A{shape}", M, K)
        B = _randn(f"B{shape}", K, N)
        a, b, _ = D._pad_gemm_operands(A, B, *tile)
        op = D._gemm_op_name(*tile)
        k = op if SELFTEST else D._get_gemm_kernel(*tile)
        return [Launch(op, "d", k, op, [_dev(a), _dev(b)])], None

    t = "_".join(map(str, tile))
    return Case(f"gemm_{t}@{sname}", "gemm", 180 if sname in ("sq4096", "df2") else 90, build)


def _gemm_plain_case(which, sname, shape):
    def build():
        M, K, N = shape
        A = _randn(f"A{shape}", M, K)
        B = _randn(f"B{shape}", K, N)
        if which == "gemm_lnc_tn":
            args = [_dev(A.T), _dev(B)]
        else:
            args = [_dev(A), _dev(B)]
        attr = {
            "gemm_ragged": "_gemm_kernel_ragged",
            "gemm_lnc": "_gemm_lnc_kernel",
            "gemm_lnc_tn": "_gemm_lnc_tn_kernel",
        }[which]
        k = which if SELFTEST else getattr(D, attr)
        return [Launch(which, "d", k, which, args)], None

    grp = "gemm" if which == "gemm_ragged" else "lnc"
    return Case(f"{which}@{sname}", grp, 180 if sname in ("sq4096", "df2") else 90, build)


def _syrk_case(M, K):
    def build():
        A = _randn(f"syrk{M}x{K}", M, K)
        k = "syrk" if SELFTEST else D._syrk_kernel
        return [Launch("syrk", "d", k, "syrk", [_dev(A)])], None

    return Case(f"syrk@{M}x{K}", "syrk", 120, build, lnc1=True)


def _mp2_inputs(nocc, nvir, naux):
    B = _randn(f"B{nocc}x{nvir}x{naux}", nocc, nvir, naux, scale=0.05)
    g = _seed(f"eps{nocc}x{nvir}")
    eo = -(0.3 + torch.rand(nocc, generator=g, dtype=torch.float64)).to(torch.float32)
    ev = (0.2 + 2.0 * torch.rand(nvir, generator=g, dtype=torch.float64)).to(torch.float32)
    return B, eo, ev


def _pair_sym_case(nocc, nvir, naux):
    def build():
        B, eo, ev = _mp2_inputs(nocc, nvir, naux)
        dims = D._pair_sym_dims(nocc, nvir, naux)
        Bd, eod, evd = _dev(B), _dev(eo), _dev(ev)
        Bt, Bx, eo2, ex, evc, evr = D._pair_sym_feeds(Bd, eod, evd, dims)
        nd = dims["nd_pad"]
        args = [Bt[0], Bx[0:nd], eo2[:, 0:1].contiguous(), ex[:, 0:nd].contiguous(), evc, evr]
        k = "pair_energy_sym" if SELFTEST else D._pair_energy_sym_kernel
        launch = Launch("pair_energy_sym", "d", k, "pair_energy_sym", args)

        def e2e():  # the whole energy step: one launch per occupied row
            if SELFTEST:
                return torch.stack([_selftest_kernel("x", [Bd[i]]) for i in range(nocc)])
            return D._nki_pair_energy_sym_impl(Bd, eod, evd)

        return [launch], e2e

    return Case(
        f"pair_energy_sym@{nocc}x{nvir}x{naux}",
        "energy",
        360,
        build,
        note="launch = row i=0; e2e = all rows",
        lnc1=True,
    )


def _fused_case(nvir, naux):
    def build():
        B, eo, ev = _mp2_inputs(2, nvir, naux)
        eo_sum = torch.tensor([[float(eo[0] + eo[1])]], dtype=torch.float32)
        args = [
            _dev(B[0]),
            _dev(B[1]),
            _dev(eo_sum),
            _dev(ev.reshape(-1, 1)),
            _dev(ev.reshape(1, -1)),
        ]
        k = "fused_gemm_energy" if SELFTEST else D._fused_gemm_energy_kernel
        return [Launch("fused_gemm_energy", "d", k, "fused_gemm_energy", args)], None

    return Case(f"fused_gemm_energy@{nvir}x{naux}", "energy", 240, build)


def _fp64vec_case(kind, n):
    name = {
        "dot32": "_fp64_dot32_accurate_kernel",
        "dotff": "_fp64_dotff_accurate_kernel",
        "nrm32": "_fp64_nrm32_accurate_kernel",
        "nrmff": "_fp64_nrmff_accurate_kernel",
    }[kind]

    def build():
        dt = torch.float32 if kind.endswith("32") else torch.float64
        xs = [_randn(f"x{n}", n, dtype=dt)]
        if kind.startswith("dot"):
            xs.append(_randn(f"y{n}", n, dtype=dt))
        if dt == torch.float64:
            parts = []
            for x in xs:
                f = fp64.as_ff(x)
                parts += [f.hi, f.lo]
            xs = parts
        pl = fp64.plan(n)
        rows = [_dev(fp64.layout(t, pl)) for t in xs]
        return [Launch(kind, "f", name, name.strip("_"), rows)], None

    return Case(
        f"fp64_{kind}@{n:.0e}".replace("+0", ""), "fp64vec", 120, build, lnc1=kind == "dotff"
    )


@contextlib.contextmanager
def _capture():
    """Record the first launch of each (op, operand signature) that a public
    call makes, with a device copy of its operands, while it runs normally."""
    from trnblas.nki import fp64_kernels as K

    seen: dict = {}
    orig_ck, orig_call = D._call_kernel, K.call

    def keep(kind, kernel, op, ts):
        key = (kind, op, tuple((tuple(t.shape), t.dtype) for t in ts))
        if key not in seen:
            seen[key] = Launch(op, kind, kernel, op, [_dev(t.detach()).clone() for t in ts])

    def ck(kernel, op_name, *ts):
        keep("d", kernel, op_name, ts)
        return orig_ck(kernel, op_name, *ts)

    def call(name, *ts, simulate=False):
        if not simulate:
            keep("f", name, name.strip("_"), ts)
        return orig_call(name, *ts, simulate=simulate)

    D._call_kernel, K.call = ck, call
    try:
        yield seen
    finally:
        D._call_kernel, K.call = orig_ck, orig_call


def _gemm_fp64_case(n, k, scheme="ozaki1"):
    def build():
        A = _randn(f"fA{n}", n, n, dtype=torch.float64)
        B = _randn(f"fB{n}", n, n, dtype=torch.float64)
        kw = {"slices": k} if scheme == "ozaki1" else {"scheme": scheme}

        def e2e():
            if SELFTEST:
                return A[:4, :4] @ B[:4, :4]
            return trnblas.gemm_fp64(A, B, **kw)

        if SELFTEST:
            return [Launch("ozaki_gemm", "d", "ozaki_gemm", "ozaki_gemm", [_dev(A[:8, :8])])], e2e
        with arm_scope("auto"), _capture() as seen:
            e2e()
            sync()
        return list(seen.values()), e2e

    tag = f"k{k}" if scheme == "ozaki1" else scheme
    grp = "fp64gemm" if scheme == "ozaki1" else "oz2"
    return Case(
        f"gemm_fp64_{tag}@{n}",
        grp,
        600,
        build,
        note="launches captured from one trnblas.gemm_fp64 call; e2e = the public call",
        lnc1=scheme == "ozaki1",
    )


def all_cases(small: bool = False) -> list[Case]:
    shapes = dict(GEMM_SHAPES)
    if small:
        shapes = {k: SMALL.get(k, v) for k, v in shapes.items() if k in SMALL}
    cs: list[Case] = []
    pre = _gemm_tile_case((128, 128, 512), "pre256", (256, 256, 512))
    pre.group = "preflight"
    pre.id = "preflight_" + pre.id
    cs.append(pre)
    for sname, shape in shapes.items():
        for tile in D._TILE_CANDIDATES:
            c = _gemm_tile_case(tile, sname, shape)
            c.lnc1 = tile == (128, 128, 512) and sname in ("sq1024", "df1")
            cs.append(c)
        if sname.startswith("df"):
            cs.append(_gemm_plain_case("gemm_ragged", sname, shape))
    for sname, shape in shapes.items():
        for which in ("gemm_lnc", "gemm_lnc_tn"):
            c = _gemm_plain_case(which, sname, shape)
            c.lnc1 = which == "gemm_lnc_tn" and sname == "df1"
            cs.append(c)
    if small:
        cs += [_syrk_case(256, 512), _pair_sym_case(8, 128, 256), _fused_case(128, 256)]
        cs += [_gemm_fp64_case(256, 8)]
        cs += [_fp64vec_case(kd, 10000) for kd in ("dot32", "dotff", "nrm32", "nrmff")]
        cs += [_gemm_fp64_case(256, 8, "ozaki2")]
    else:
        cs += [_syrk_case(2048, 4096), _pair_sym_case(64, 512, 2048), _fused_case(512, 2048)]
        cs += [_gemm_fp64_case(4096, 8)]
        cs += [_fp64vec_case(kd, 1000000) for kd in ("dot32", "dotff", "nrm32", "nrmff")]
        cs += [_gemm_fp64_case(4096, 8, "ozaki2")]
    return cs


GROUP_ORDER = ("preflight", "gemm", "lnc", "syrk", "energy", "fp64gemm", "fp64vec", "oz2")


def select(cases: list[Case], spec: str, small: bool = False) -> list[Case]:
    """Comma list of groups, case ids, `all` (every group but preflight and
    oz2), `lnc1` (the LNC=1 spot checks) or fnmatch patterns of ids
    (`gemm_*@df1`). An unknown token exits 2 (with `small`, where some
    shapes are absent, it is skipped)."""
    out: list[Case] = []
    for tok in [s.strip() for s in spec.split(",") if s.strip()]:
        if tok == "all":
            got = [c for c in cases if c.group not in ("preflight", "oz2")]
        elif tok == "lnc1":
            got = [c for c in cases if c.lnc1]
        elif tok in GROUP_ORDER:
            got = [c for c in cases if c.group == tok]
        elif any(ch in tok for ch in "*?["):
            got = [c for c in cases if fnmatch.fnmatchcase(c.id, tok)]
        else:
            got = [c for c in cases if c.id == tok]
        if not got:
            print(f"probe_rotation: no case matches {tok!r} (see `list`)")
            if not small:
                raise SystemExit(2)
        out += [c for c in got if c not in out]
    return out


# ── measurement ──────────────────────────────────────────────────────────────


def digest(t) -> str:
    if not isinstance(t, torch.Tensor):
        t = torch.as_tensor(t)
    h = t.detach().to("cpu").contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(h).hexdigest()[:20]


# Arms: (address-rotation policy, NKI_COMPILE_MODE). On the TorchNeuron path
# NKI compiles with neuronx-cc allocation and scheduling (`CompileKernel`
# applies `disable_backend_optimizations()` unless NKI_COMPILE_MODE is set);
# there no memloc has a fixed address, so AUTO already leaves rotation on and
# ENABLE gives the same BIR. The `linear` arms select NKI's linear-scan
# allocator (the default of a standalone `CompileOptions` build, as in the
# window-9 measurement), where AUTO opts the fixed addresses out of rotation.
# They also disable the allocator's silent fallback to neuronx-cc allocation
# (a failure is recorded), which makes them distinct kernel objects for the
# torch-neuronx kernel registry and its eager dispatch cache.
# The `bopt` arms compile as a standalone `CompileOptions(target, lnc)` build
# does (the window-9 #143 measurement): the eager handle is built with
# `torch_neuronx.wrap_nki(kernel, _enable_backend_opt=True)`, so NKI keeps
# its default pipeline (linear-scan allocation, its default allocation mode)
# instead of `disable_backend_optimizations()`. They exist on the eager-handle
# route only (not `--route op`, not e2e rows, where they are skipped).
ARM_SPECS = {
    "auto": ("auto", None),
    "enable": ("enable", None),
    "linear": ("auto", "enable-alloc=linear"),
    "linear_enable": ("enable", "enable-alloc=linear"),
    "bopt": ("auto", "bopt"),
    "bopt_enable": ("enable", "bopt"),
}
_nofallback: dict = {}
_bopt_handles: dict = {}


def _no_fallback(k):
    if not hasattr(k, "disable_nki_alloc_fallback"):
        return k
    v = _nofallback.get(id(k))
    if v is None or v[0] is not k:
        v = _nofallback[id(k)] = (k, k.disable_nki_alloc_fallback())
    return v[1]


@contextlib.contextmanager
def arm_scope(arm: str):
    """The policy of `arm` for every launch inside, and its compile mode."""
    policy, mode = ARM_SPECS[arm]
    saved = os.environ.get("NKI_COMPILE_MODE")
    orig_apply = rotation.apply
    saved_wrap, saved_handles = D._wrap_nki, D._eager_handles
    if mode:
        rotation.apply = lambda k: _no_fallback(orig_apply(k))
    if mode and mode != "bopt":
        os.environ["NKI_COMPILE_MODE"] = mode
    else:
        os.environ.pop("NKI_COMPILE_MODE", None)
    if mode == "bopt" and not SELFTEST:
        import torch_neuronx

        wrap = torch_neuronx.wrap_nki
        D._wrap_nki = lambda k: wrap(k, _enable_backend_opt=True)
        D._eager_handles = _bopt_handles
    try:
        with rotation.address_rotation(policy):
            yield
    finally:
        rotation.apply = orig_apply
        D._wrap_nki, D._eager_handles = saved_wrap, saved_handles
        if saved is None:
            os.environ.pop("NKI_COMPILE_MODE", None)
        else:
            os.environ["NKI_COMPILE_MODE"] = saved


def bir_hash(launch: Launch, arm: str):
    """The NKI BIR cache hash of the launch's kernel under `arm` (the same
    in-memory compile the launch used, so normally a cache hit)."""
    if SELFTEST:
        return f"selftest-{ARM_SPECS[arm][0]}-{ARM_SPECS[arm][1]}"
    try:
        from nki.framework.torch_native import TorchNativeKernel
        from torch_neuronx.utils import get_platform_target

        with arm_scope(arm):
            k = rotation.apply(launch.kernel_obj())
            kw = {"_enable_backend_opt": True} if ARM_SPECS[arm][1] == "bopt" else {}
            tk = k._to_subclass(TorchNativeKernel, target=get_platform_target(), **kw)
            return str(tk.get_cache_key(*launch.args))[:20]
    except Exception as exc:  # recorded, not fatal
        return f"error: {type(exc).__name__}: {str(exc)[:160]}"


def _arm_fn(fn: Callable, arm: str) -> Callable:
    def run():
        with arm_scope(arm):
            return fn()

    return run


def measure(fns: dict, repeats: int, compile_only: bool, pipe: bool) -> dict:
    """First call, digests and (unless compile_only) interleaved warm timing
    of each arm's zero-argument callable."""
    res: dict = {}
    for arm, fn in fns.items():
        r = res[arm] = {}
        try:
            sync()
            t0 = time.perf_counter()
            out = fn()
            sync()
            r["first_s"] = round(time.perf_counter() - t0, 3)
            r["digest"] = digest(out)
            r["out"] = [list(out.shape), str(out.dtype).replace("torch.", "")]
            del out
        except Exception as exc:
            r["error"] = f"{type(exc).__name__}: {str(exc)[:400]}"
    ok = [a for a in fns if "error" not in res[a]]
    if compile_only or not ok:
        return res
    for arm in ok:  # one more warm call each
        fns[arm]()
    sync()
    ts: dict = {a: [] for a in ok}
    for i in range(repeats):
        for arm in ok if i % 2 == 0 else ok[::-1]:
            t0 = time.perf_counter()
            out = fns[arm]()
            sync()
            ts[arm].append(time.perf_counter() - t0)
            del out
    for arm in ok:
        v = sorted(ts[arm])
        r = res[arm]
        r["med_ms"] = round(statistics.median(v) * 1e3, 4)
        r["min_ms"] = round(v[0] * 1e3, 4)
        r["p90_ms"] = round(v[min(len(v) - 1, int(0.9 * len(v)))] * 1e3, 4)
        r["n"] = len(v)
    if pipe:
        for arm in ok:
            n = max(5, min(50, int(0.3 / max(res[arm]["med_ms"] / 1e3, 1e-5))))
            sync()
            t0 = time.perf_counter()
            for _ in range(n):
                fns[arm]()
            sync()
            res[arm]["pipe_ms"] = round((time.perf_counter() - t0) / n * 1e3, 4)
            res[arm]["pipe_n"] = n
    for arm in ok:  # determinism: the last output against the first
        out = fns[arm]()
        res[arm]["det"] = digest(out) == res[arm]["digest"]
        del out
    return res


def _compare(rec: dict) -> None:
    """auto vs enable as `bitwise` / `speedup` / `pipe_speedup` /
    `bir_differs`; every other arm against auto in `vs_auto`."""
    arms = rec["arms"]
    a = arms.get("auto", {})
    for arm, e in arms.items():
        if arm == "auto":
            continue
        c: dict = {}
        if "digest" in a and "digest" in e:
            c["bitwise"] = a["digest"] == e["digest"]
        if "med_ms" in a and "med_ms" in e and e["med_ms"] > 0:
            c["speedup"] = round(a["med_ms"] / e["med_ms"], 3)
        if "pipe_ms" in a and "pipe_ms" in e and e["pipe_ms"] > 0:
            c["pipe_speedup"] = round(a["pipe_ms"] / e["pipe_ms"], 3)
        ha, he = a.get("bir"), e.get("bir")
        if ha and he and not ha.startswith("error") and not he.startswith("error"):
            c["bir_differs"] = ha != he
        if arm == "enable":
            rec.update(c)
        else:
            rec.setdefault("vs_auto", {})[arm] = c


# ── bookkeeping ──────────────────────────────────────────────────────────────


def _lnc() -> int:
    return int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2"))


def _env() -> dict:
    env = {
        "lnc": _lnc(),
        "cores": os.environ.get("NEURON_RT_VISIBLE_CORES", ""),
        "host": platform.node(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "trnblas": trnblas.__version__,
    }
    for mod in ("nki", "torch_neuronx", "neuronxcc"):
        try:
            env[mod] = getattr(__import__(mod), "__version__", "?")
        except Exception:
            env[mod] = None
    try:
        env["git"] = subprocess.run(
            ["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
    except Exception:
        env["git"] = None
    return env


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            with contextlib.suppress(json.JSONDecodeError):  # a line cut by a kill
                out.append(json.loads(line))
    return out


def _append(path: Path, rec: dict) -> None:
    with path.open("a") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()
        os.fsync(f.fileno())


def run(args) -> int:
    global SELFTEST, DEV
    SELFTEST = args.selftest
    small = args.small or args.selftest
    cases = select(all_cases(small=small), args.cases, small)
    out = Path(args.out)
    lnc, tag = _lnc(), args.tag
    old = [r for r in _load(out) if r.get("lnc") == lnc and r.get("tag") == tag]
    done = {r["case"] for r in old if r.get("event") == "case_done"}
    starts: dict = {}
    for r in old:
        if r.get("event") == "start":
            starts[r["case"]] = starts.get(r["case"], 0) + 1
    todo = [c for c in cases if c.id not in done]
    print(f"probe_rotation: {len(cases)} cases, {len(todo)} to do (LNC {lnc}, tag {tag!r})")
    if args.dry_run:
        for c in todo:
            prev = starts.get(c.id, 0)
            print(f"  {c.id:40s} group={c.group:9s} est {c.est_s:4d}s starts={prev} {c.note}")
        return 0
    if not SELFTEST:
        if D._get_dispatch_path() != "native":
            print("probe_rotation: needs the native TorchNeuron path (neuron device)")
            return 2
        D._REQUIRE_NKI = True
        trnblas.set_backend("auto")
        if args.route == "op":
            D._EAGER_HANDLE_ENABLED = False
    env = _env()
    t_start = time.time()
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    bad = [a for a in arms if a not in ARM_SPECS] or ([] if "auto" in arms else ["(no auto)"])
    if bad:
        print(f"probe_rotation: bad --arms {bad}; arms: {sorted(ARM_SPECS)}, auto required")
        return 2
    for c in todo:
        left = args.deadline - (time.time() - t_start)
        need = 1 if SELFTEST else c.est_s
        if left < need:
            print(f"probe_rotation: {left:.0f}s left < {need}s for {c.id}: exit 3 (re-run)")
            return 3
        base = {"case": c.id, "group": c.group, "lnc": lnc, "tag": tag, "route": args.route}
        if starts.get(c.id, 0) >= 2:
            _append(out, {**base, "event": "case_done", "status": "gave_up", "t": _now()})
            print(f"  {c.id}: gave up (started twice without finishing)")
            continue
        _append(out, {**base, "event": "start", "t": _now()})
        t0 = time.time()
        status = "ok"
        try:
            launches, e2e = c.build()
            items = [(ln.label, ln) for ln in launches]
            if e2e is not None and not args.no_e2e:
                items.append(("e2e", e2e))
            for label, item in items:
                use = arms
                if not isinstance(item, Launch) or args.route == "op":  # bopt: eager handle only
                    use = [a for a in arms if ARM_SPECS[a][1] != "bopt"]
                fns = {a: _arm_fn(item, a) for a in use}
                res = measure(fns, args.repeats, args.compile_only, not args.no_pipe)
                rec = {**base, "event": "result", "launch": label, "t": _now(), "arms": res}
                if isinstance(item, Launch):
                    rec["kernel"], rec["op"], rec["inputs"] = item.name(), item.op, item.sig()
                    for a in use:
                        if "error" not in res[a]:
                            res[a]["bir"] = bir_hash(item, a)
                else:
                    rec["kernel"] = "e2e:" + c.id.split("@")[0]
                _compare(rec)
                _append(out, rec)
                print(_line(rec), flush=True)
                if any("error" in res[a] for a in use):
                    status = "arm_error"
            del launches, items
        except Exception as exc:
            status = "error"
            _append(
                out,
                {
                    **base,
                    "event": "result",
                    "status": "error",
                    "t": _now(),
                    "error": repr(exc)[:600],
                },
            )
            print(f"  {c.id}: ERROR {exc!r}"[:400], flush=True)
        gc.collect()
        _append(
            out,
            {
                **base,
                "event": "case_done",
                "status": status,
                "seconds": round(time.time() - t0, 1),
                "env": env,
                "t": _now(),
            },
        )
    return 0


def _line(rec: dict) -> str:
    def ms(r):
        return f"{r['med_ms']:.3f}" if "med_ms" in r else ("ERR" if "error" in r else "-")

    extra = ""
    for arm, c in rec.get("vs_auto", {}).items():
        extra += f"  {arm} {ms(rec['arms'][arm])} x{c.get('speedup', '-')} bw={c.get('bitwise')}"
    a, e = rec["arms"].get("auto", {}), rec["arms"].get("enable", {})
    return (
        f"  {rec['case']:36s} {rec.get('launch', ''):22s} auto {ms(a):>9s} enable {ms(e):>9s} ms"
        f"  x{rec.get('speedup', '-')}  bitwise={rec.get('bitwise')}"
        f"  bir_differs={rec.get('bir_differs')}{extra}"
    )


# ── summary ──────────────────────────────────────────────────────────────────


def summary(args) -> int:
    rows = []
    for f in args.files:
        rows += [r for r in _load(Path(f)) if r.get("event") == "result" and "arms" in r]
    if args.tag:
        rows = [r for r in rows if r.get("tag") in args.tag.split(",")]
    latest: dict = {}
    for r in rows:  # last record per (case, launch, lnc, tag)
        latest[(r["case"], r.get("launch"), r["lnc"], r["tag"])] = r

    def ms(r, arm):
        return r["arms"].get(arm, {}).get("med_ms", "-")

    def vs(r, arm, key):
        return r.get("vs_auto", {}).get(arm, {}).get(key, "-")

    others = [a for a in ARM_SPECS if a != "auto"]
    print(
        "| case | launch | LNC | tag | auto ms | "
        + " | ".join(f"{a} × / bitwise" for a in others)
        + " | ENABLE BIR differs | errors |"
    )
    print("|---|---|---|---|---|" + "---|" * len(others) + "---|---|")
    for (case, launch, lnc, tag), r in sorted(latest.items(), key=lambda kv: kv[0]):
        err = "; ".join(f"{k}: {v['error'][:60]}" for k, v in r["arms"].items() if "error" in v)
        cells = []
        for a in others:
            c = {"speedup": r.get("speedup"), "bitwise": r.get("bitwise")}
            if a != "enable":
                c = r.get("vs_auto", {}).get(a, {})
            sp = c.get("speedup")
            cells.append("-" if sp is None else f"{sp} / {_yn(c.get('bitwise'))}")
        print(
            f"| {case} | {launch} | {lnc} | {tag} | {ms(r, 'auto')} | "
            + " | ".join(cells)
            + f" | {_yn(r.get('bir_differs'))} | {err} |"
        )
    # Per kernel and arm (against auto, the shipped launch): an arm qualifies
    # as a default when every measured shape is bitwise and at least
    # --min-speedup faster.
    per: dict = {}
    for (_, launch, lnc, tag), r in latest.items():
        per.setdefault((r.get("kernel") or launch, lnc, tag), []).append(r)
    print()
    print(
        "| kernel | LNC | tag | shapes | arm | speed-up vs auto min-max | all bitwise | qualifies |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for (kern, lnc, tag), rs in sorted(per.items()):
        for arm in [a for a in ARM_SPECS if a != "auto"]:
            cs = [r if arm == "enable" else r.get("vs_auto", {}).get(arm) for r in rs]
            if arm != "enable" and not any(cs):
                continue
            cs = [c or {} for c in cs]
            sp = [c["speedup"] for c in cs if "speedup" in c]
            bw = all(c.get("bitwise") is True for c in cs)
            rng = f"{min(sp):.2f}-{max(sp):.2f}" if sp else "-"
            ok = bw and len(sp) == len(cs) and min(sp) >= args.min_speedup
            print(
                f"| {kern} | {lnc} | {tag} | {len(rs)} | {arm} | {rng} | {_yn(bw)} "
                f"| {'yes' if ok else 'no'} |"
            )
    if args.json:
        Path(args.json).write_text(json.dumps([latest[k] for k in sorted(latest)], indent=1))
    return 0


def _yn(v) -> str:
    return {True: "yes", False: "NO", None: "-"}.get(v, str(v))


# ── selftest (CPU, no nki) ───────────────────────────────────────────────────


def _selftest_kernel(op: str, args: list) -> torch.Tensor:
    if op.startswith("gemm") and len(args) == 2:
        a, b = args
        return (a.T if op == "gemm_lnc_tn" else a) @ b
    if op == "syrk":
        return args[0] @ args[0].T
    return torch.stack([t.float().sum() for t in args])


def list_cases(args) -> int:
    cases = all_cases(small=args.small)
    for g in GROUP_ORDER:
        for c in [c for c in cases if c.group == g]:
            print(f"{c.id:40s} group={c.group:9s} est {c.est_s:4d}s lnc1={int(c.lnc1)} {c.note}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("run")
    pr.add_argument("--cases", default="all", help="groups / ids / id patterns / all / lnc1")
    pr.add_argument("--out", required=True, help="JSONL file (appended; resume state)")
    pr.add_argument("--tag", default="run", help="label of this pass (resume key with LNC)")
    pr.add_argument("--arms", default=",".join(ARMS), help=f"of {sorted(ARM_SPECS)}")
    pr.add_argument("--repeats", type=int, default=20)
    pr.add_argument("--deadline", type=float, default=1080.0, help="s before exit 3")
    pr.add_argument("--compile-only", action="store_true", help="first call + digests only")
    pr.add_argument("--no-e2e", action="store_true")
    pr.add_argument("--no-pipe", action="store_true")
    pr.add_argument("--route", default="eager", choices=("eager", "op"))
    pr.add_argument("--small", action="store_true", help="small shapes")
    pr.add_argument("--selftest", action="store_true", help="CPU stand-in launches")
    pr.add_argument("--dry-run", action="store_true", help="print the plan only")
    ps = sub.add_parser("summary")
    ps.add_argument("files", nargs="+")
    ps.add_argument("--tag", default=None, help="comma list of tags to keep")
    ps.add_argument("--min-speedup", type=float, default=1.05)
    ps.add_argument("--json", default=None)
    pl = sub.add_parser("list")
    pl.add_argument("--small", action="store_true")
    args = ap.parse_args(argv)
    if args.cmd == "list":
        return list_cases(args)
    if args.cmd == "summary":
        return summary(args)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
