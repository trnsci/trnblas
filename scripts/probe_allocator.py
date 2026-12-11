"""Device probe for trnblas#148: per-kernel NKI linear-scan allocation.

`pair_energy_sym` defaults to NKI's linear-scan allocator (`auto`, see
`trnblas/nki/allocator.py`); every other kernel keeps neuronx-cc allocation.
Per case, in one process, the arms

- ``shipped``: ``set_allocator("neuronx-cc")`` (what 0.16.0 launched),
- ``linear``: ``set_allocator("auto")`` (the new default for this kernel),

are timed interleaved, on device-resident operands:

- ``launch``: one ``pair_energy_sym`` launch (row 0) on the eager handle
  (`dispatch._call_kernel`);
- ``op``: the same launch through the ``trnblas::pair_energy_sym`` custom op;
- ``step``: the DF-MP2 energy step, ``_nki_pair_energy_sym_impl`` (one op
  launch per occupied row; window 9: 127.1 ms shipped at LNC=2, 242.1 ms
  at LNC=1, for (64, 512, 2048));
- ``public``: ``trnblas.nki.nki_batched_pair_energy`` (with ``--cores N``,
  `set_cores` splits the rows over N logical cores).

For each arm and route it records the first call (compile), the digest of
the output, interleaved warm medians, a back-to-back steady state and a
determinism check. It also records the NKI compile-cache key of the
kernel under each arm, which differs when the allocator setting reached
the compiler, and any linear-scan fallback warning (there must be none).
One JSON line per case goes to --out. Run one LNC per process:

    python scripts/probe_allocator.py run sym --out res.jsonl          # LNC=2
    NEURON_LOGICAL_NC_CONFIG=1 python scripts/probe_allocator.py run sym --out res.jsonl
    python scripts/probe_allocator.py summary res.jsonl

``--selftest`` runs the probe on the CPU with stand-in kernels (the CPU
test of this script; no timing meaning).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
import warnings
from pathlib import Path

import torch

CASES = {
    "sym": (64, 512, 2048),  # the window-9 shape (#147)
    "sym128": (128, 512, 4096),
    "sym32": (32, 384, 1024),
}
ARMS = {"shipped": "neuronx-cc", "linear": "auto"}
BASELINE_STEP_MS = {"2": 127.146, "1": 242.1}  # window 9, (64, 512, 2048), shipped
SELFTEST = False


def _digest(t) -> str:
    t = t.detach().to("cpu").contiguous()
    return hashlib.sha256(t.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()[:20]


def _inputs(nocc, nvir, naux):
    g = torch.Generator().manual_seed(nocc * 1000003 + nvir * 1009 + naux)
    B = (0.05 * torch.randn(nocc, nvir, naux, generator=g, dtype=torch.float64)).float()
    eo = -(0.3 + torch.rand(nocc, generator=g, dtype=torch.float64)).float()
    ev = (0.2 + 2.0 * torch.rand(nvir, generator=g, dtype=torch.float64)).float()
    return B, eo, ev


def _selftest_setup(D, A):
    """CPU stand-ins: the native path on the CPU, a `pair_energy_sym` kernel
    object with the nki >= 0.7 variant method, and an op that launches it
    through the allocator, as `_native.pair_energy_sym` does."""
    global SELFTEST
    SELFTEST = True

    class Kernel:
        __name__ = "_pair_energy_sym_kernel"
        func = None
        nki_alloc_fallback = True
        modes: list = []

        def disable_nki_alloc_fallback(self):
            k = Kernel()
            k.nki_alloc_fallback = False
            return k

        def __call__(self, bt_i, Bw, eo_i, eo_w, evc, evr):
            Kernel.modes.append(os.environ.get(A.MODE_ENV))
            T = torch.einsum("kv,jkw->jvw", bt_i, Bw)
            return (T * T).sum(dim=(1, 2)).reshape(1, -1).expand(128, -1) / 128

    D.HAS_NKI = True
    D._USE_SIMULATOR = False
    D._dispatch_path = "native"
    D._NEURON_DEVICE = "cpu"
    D._pair_energy_sym_kernel = Kernel()
    D._native_ops = {"pair_energy_sym": lambda *a: A.run(D._pair_energy_sym_kernel, *a)}
    D._wrap_nki = lambda k: k
    D._eager_handles = {}
    return Kernel.modes


def _sync(D):
    if not SELFTEST:
        D._device_synchronize()


def _cache_key(D, A, kernel, args, policy):
    """The NKI compile-cache key of `kernel` on `args` under `policy`."""
    if SELFTEST:
        k, mode = A.resolve(kernel)
        return f"selftest-{mode}"
    try:
        from nki.framework.torch_native import TorchNativeKernel
        from torch_neuronx.utils import get_platform_target

        k, _mode, env = A._resolve(kernel)
        with A.compile_mode(env):
            tk = k._to_subclass(TorchNativeKernel, target=get_platform_target())
            return str(tk.get_cache_key(*args))[:20]
    except Exception as exc:  # recorded, not fatal
        return f"error: {type(exc).__name__}: {str(exc)[:160]}"


def measure(fns: dict, D, repeats: int) -> dict:
    """First call, digest, interleaved warm medians, steady state and a
    determinism check of each arm's zero-argument callable."""
    res: dict = {}
    for arm, fn in fns.items():
        r = res[arm] = {}
        try:
            _sync(D)
            t0 = time.perf_counter()
            out = fn()
            _sync(D)
            r["first_s"] = round(time.perf_counter() - t0, 3)
            r["digest"] = _digest(out)
        except Exception as exc:
            r["error"] = f"{type(exc).__name__}: {str(exc)[:400]}"
    ok = [a for a in fns if "error" not in res[a]]
    for arm in ok:
        fns[arm]()
    _sync(D)
    ts: dict = {a: [] for a in ok}
    for i in range(repeats):
        for arm in ok if i % 2 == 0 else ok[::-1]:
            t0 = time.perf_counter()
            fns[arm]()
            _sync(D)
            ts[arm].append(time.perf_counter() - t0)
    for arm in ok:
        v = sorted(ts[arm])
        res[arm]["med_ms"] = round(statistics.median(v) * 1e3, 4)
        res[arm]["min_ms"] = round(v[0] * 1e3, 4)
        n = max(3, min(30, int(0.5 / max(res[arm]["med_ms"] / 1e3, 1e-5))))
        _sync(D)
        t0 = time.perf_counter()
        for _ in range(n):
            fns[arm]()
        _sync(D)
        res[arm]["pipe_ms"] = round((time.perf_counter() - t0) / n * 1e3, 4)
        res[arm]["det"] = _digest(fns[arm]()) == res[arm]["digest"]
    return res


def run_case(name, shape, args, D, A) -> dict:
    import trnblas
    from trnblas.nki import multicore

    nocc, nvir, naux = shape
    dev = "cpu" if SELFTEST else D._NEURON_DEVICE
    B, eo, ev = _inputs(*shape)
    Bd, eod, evd = B.to(dev), eo.to(dev), ev.to(dev)
    dims = D._pair_sym_dims(nocc, nvir, naux)
    Bt, Bx, eo2, ex, evc, evr = D._pair_sym_feeds(Bd, eod, evd, dims)
    nd = dims["nd_pad"]
    launch_args = [Bt[0], Bx[0:nd], eo2[:, 0:1].contiguous(), ex[:, 0:nd].contiguous(), evc, evr]
    kernel = D._pair_energy_sym_kernel

    routes = {
        "launch": lambda: D._call_kernel(kernel, "pair_energy_sym", *launch_args),
        "op": lambda: D._get_native_ops()["pair_energy_sym"](*launch_args),
        "step": lambda: D._nki_pair_energy_sym_impl(Bd, eod, evd),
        "public": lambda: trnblas.nki.nki_batched_pair_energy(Bd, eod, evd),
    }
    rec: dict = {
        "case": name,
        "shape": list(shape),
        "lnc": os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2"),
        "visible_cores": os.environ.get("NEURON_RT_VISIBLE_CORES", ""),
        "cores": args.cores or 1,
        "routes": {},
    }
    saved_cores = multicore.get_cores()
    try:
        if args.cores:
            multicore.set_cores(args.cores)
        rec["cache_key"] = {}
        for arm, policy in ARMS.items():
            trnblas.set_allocator(policy)
            rec["cache_key"][arm] = _cache_key(D, A, kernel, launch_args, policy)
            rec.setdefault("resolved", {})[arm] = A.resolve(kernel)[1] or "neuronx-cc"
        for route in args.routes.split(","):
            if route not in routes:
                continue

            def arm_fn(policy, fn=routes[route]):
                def go():
                    trnblas.set_allocator(policy)
                    return fn()

                return go

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                res = measure({a: arm_fn(p) for a, p in ARMS.items()}, D, args.repeats)
            s, lin = res.get("shipped", {}), res.get("linear", {})
            if "digest" in s and "digest" in lin:
                res["bitwise"] = s["digest"] == lin["digest"]
            if s.get("med_ms") and lin.get("med_ms"):
                res["speedup"] = round(s["med_ms"] / lin["med_ms"], 3)
                res["pipe_speedup"] = round(s["pipe_ms"] / lin["pipe_ms"], 3)
            res["warnings"] = [
                f"{w.category.__name__}: {str(w.message)[:200]}"
                for w in caught
                if issubclass(w.category, UserWarning)
            ]
            rec["routes"][route] = res
        base = BASELINE_STEP_MS.get(rec["lnc"]) if tuple(shape) == CASES["sym"] else None
        step = rec["routes"].get("step", {})
        if base and step.get("linear", {}).get("med_ms"):
            rec["step_vs_window9_baseline"] = round(base / step["linear"]["med_ms"], 3)
            rec["window9_baseline_ms"] = base
    finally:
        trnblas.reset_allocator()
        if args.cores:
            multicore.set_cores(saved_cores)
    keys = rec.get("cache_key", {})
    rec["cache_key_differs"] = len(set(keys.values())) == len(ARMS)
    rec["ok"] = all(
        r.get("bitwise") and not r.get("warnings") for r in rec["routes"].values()
    ) and bool(rec["routes"])
    return rec


def cmd_run(args) -> int:
    import trnblas
    from trnblas.nki import allocator as A
    from trnblas.nki import dispatch as D

    if args.selftest:
        _selftest_setup(D, A)
    elif D._get_dispatch_path() != "native":
        print("probe_allocator: needs the native TorchNeuron path (or --selftest)")
        return 2
    meta = {"torch": torch.__version__, "trnblas": trnblas.__version__, "selftest": SELFTEST}
    for mod in () if SELFTEST else ("nki", "torch_neuronx", "neuronxcc"):
        try:
            meta[mod] = getattr(__import__(mod), "__version__", "?")
        except Exception:
            meta[mod] = None
    failed = False
    t_start = time.time()
    for name in args.cases:
        if args.budget_s and time.time() - t_start > args.budget_s:
            print(f"budget: skipping {name}")
            continue
        shape = CASES[name] if name in CASES else tuple(int(x) for x in name.split("x"))
        rec = run_case(name, shape, args, D, A)
        rec.update(meta)
        print(json.dumps(rec), flush=True)
        if args.out:
            with open(args.out, "a") as f:
                f.write(json.dumps(rec) + "\n")
        failed |= not rec["ok"]
    return 1 if failed else 0


def cmd_summary(args) -> int:
    rows = [
        json.loads(line)
        for p in args.files
        for line in Path(p).read_text().splitlines()
        if line.strip()
    ]
    print(
        "| case | LNC | cores | route | shipped ms | linear ms | speed-up | steady speed-up "
        "| bitwise | first call s (shipped / linear) | cache key differs | warnings |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        for route, res in r["routes"].items():
            s, lin = res.get("shipped", {}), res.get("linear", {})
            err = s.get("error") or lin.get("error")
            print(
                f"| {r['case']} ({'x'.join(map(str, r['shape']))}) | {r['lnc']} | {r['cores']} | "
                f"{route} | {s.get('med_ms', '-')} | {lin.get('med_ms', '-')} | "
                f"{res.get('speedup', '-')}x | {res.get('pipe_speedup', '-')}x | "
                f"{res.get('bitwise', '-')} | {s.get('first_s', '-')} / {lin.get('first_s', '-')} | "
                f"{r.get('cache_key_differs')} | {len(res.get('warnings', []))}"
                f"{' ERROR ' + err[:80] if err else ''} |"
            )
        if "step_vs_window9_baseline" in r:
            print(
                f"| {r['case']} | {r['lnc']} | | step vs window-9 baseline "
                f"{r['window9_baseline_ms']} ms | | | {r['step_vs_window9_baseline']}x | | | | | |"
            )
    # every arm, LNC and run of one (shape, route) should give the same bits
    seen: dict = {}
    for r in rows:
        for route, res in r["routes"].items():
            for arm in ARMS:
                d = res.get(arm, {}).get("digest")
                if d:
                    seen.setdefault((tuple(r["shape"]), route), set()).add(d)
    for (shape, route), ds in sorted(seen.items()):
        verdict = "same bits" if len(ds) == 1 else f"DIFFERENT BITS {sorted(ds)}"
        print(f"digests {'x'.join(map(str, shape))} {route}: {verdict} across arms, LNC and runs")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("run")
    pr.add_argument("cases", nargs="+", help=f"of {sorted(CASES)} or NOCCxNVIRxNAUX")
    pr.add_argument("--routes", default="launch,op,step")
    pr.add_argument("--repeats", type=int, default=20)
    pr.add_argument("--cores", type=int, default=0, help="set_cores(N) for the public route")
    pr.add_argument("--budget-s", type=float, default=1000.0)
    pr.add_argument("--out", default=None)
    pr.add_argument("--selftest", action="store_true")
    ps = sub.add_parser("summary")
    ps.add_argument("files", nargs="+")
    args = ap.parse_args(argv)
    return cmd_run(args) if args.cmd == "run" else cmd_summary(args)


if __name__ == "__main__":
    sys.exit(main())
