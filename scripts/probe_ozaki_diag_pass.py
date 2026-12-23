"""Device probe for trnblas#192: the gemm_fp64 slice-product kernel under both
accumulation schedules, at the DF-SCF K calls (K = Ym^T Ym).

`TRNBLAS_OZAKI_DIAG_PASS=2` (the pass schedule: two diagonals per K stream,
40 slice reads for 72 at 8 slices) against `=1` (the 0.20.0 schedule). Per
case, in one process, for each arm (schedule x slice loads):

1. the first launch of the kernel (trace + compile, or the NEFF load when the
   caches are warm);
2. the warm median of the kernel launch alone: the case's one launch on
   device-resident digits (`dispatch._ozaki_launcher(keep_on_device=True)`,
   uploads cached), device-synchronized, the arms interleaved;
3. the warm median of `gemm_fp64` end to end (split, launch, combine);
4. bits: the sha256 of each arm's (hi, lo) and of its `gemm_fp64` result.
   Within a schedule all loads agree and equal `ozaki.reference_from_digits` /
   `ozaki.reference_gemm` of that schedule (unless --no-reference); the two
   schedules differ (at K >= 4096). Run at LNC=2 and LNC=1 into one --out
   file: `summary` flags any digest that differs across LNC.

One JSON line per case goes to --out (appended):

    export TRNBLAS_REQUIRE_NKI=1
    python scripts/probe_ozaki_diag_pass.py run a20 a40 --out $W/dp.jsonl
    NEURON_LOGICAL_NC_CONFIG=1 python scripts/probe_ozaki_diag_pass.py run a20 a40 --out $W/dp.jsonl
    python scripts/probe_ozaki_diag_pass.py summary $W/dp.jsonl

`--arms` picks the arms (default `2:hwdge,1:hwdge`; loads `hwdge`, `auto` or
`tile`, TRNBLAS_OZAKI_GEMM_LOADS). For a profiler capture run one arm with
`--reps 1 --no-e2e --no-reference` under the capture tool. `--selftest` runs
the probe on the CPU with stand-ins for the kernels (the CPU test of this
script; no timing meaning).
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

# K = Ym^T Ym of the DF-SCF exemplar (#173): (M, K, N); one launch each,
# (8, 42240, 512) x (8, 42240, 490) at alkane20, (8, 21376, 1024) x
# (8, 21376, 970) at alkane40.
CASES = {
    "a20": (490, 42120, 490),
    "a40": (970, 21252, 970),
}

SELFTEST = False


def _digest(t: torch.Tensor) -> str:
    t = t.detach().to("cpu").contiguous()
    bits = t.view(torch.int32 if t.element_size() == 4 else torch.int64)
    return hashlib.sha256(bits.numpy().tobytes()).hexdigest()[:20]


def _ym(K, N, seed):
    """Ym (K, N): synthetic fp64, so op(A) = Ym.mT and op(B) = Ym (one split)."""
    return torch.from_numpy(np.random.default_rng(seed).standard_normal((K, N)))


def _arms(spec: str) -> list:
    out = []
    for item in spec.split(","):
        dp, _, loads = item.strip().partition(":")
        out.append((int(dp), loads.strip() or "hwdge"))
    return out


def _selftest_setup(D, ozaki, fp64, fp64_kernels):
    """CPU stand-ins: the native route, each Ozaki op the host reference of its
    own schedule, the CPU twin of the combine kernel, the host split."""
    global SELFTEST
    D.HAS_NKI = True
    D._USE_SIMULATOR = False
    D._dispatch_path = "native"
    D._NEURON_DEVICE = "cpu"
    D._OZ_DEVICE_SPLIT = False
    ops = {}
    for base in ("ozaki_gemm", "ozaki_gemm_auto", "ozaki_gemm_tile"):
        for dp, sfx in ((2, ""), (1, "_dp1")):
            ops[base + sfx] = lambda at, b, dp=dp: torch.from_numpy(
                ozaki.reference_from_digits(at, b, dp)
            )
            setattr(D, f"_{base}{sfx}_kernel", object())
    D._native_ops = ops
    D._wrap_nki = False  # no torch_neuronx import (and no runtime) in the selftest
    fp64_kernels.call = lambda name, *ts, simulate=False: torch.from_numpy(
        fp64.ff_bits_kernel_reference(*ts)
    )
    SELFTEST = True


def _sync(D):
    if not SELFTEST:
        D._device_synchronize()


@contextlib.contextmanager
def _env(dp, loads, ozaki):
    old = {k: os.environ.get(k) for k in (ozaki.DIAG_PASS_ENV, "TRNBLAS_OZAKI_GEMM_LOADS")}
    os.environ[ozaki.DIAG_PASS_ENV] = str(dp)
    os.environ["TRNBLAS_OZAKI_GEMM_LOADS"] = loads
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def run_case(name, M, K, N, args, D, ozaki) -> dict:
    import trnblas

    k = args.slices
    Ym = _ym(K, N, seed=192 + M)
    A, B = Ym.mT, Ym
    arms = _arms(args.arms)
    rec: dict = {
        "case": name,
        "M": M,
        "K": K,
        "N": N,
        "slices": k,
        "lnc": os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2"),
        "arms": [f"{dp}:{loads}" for dp, loads in arms],
    }
    try:
        da, db = ozaki.split_a(A, k), ozaki.split_b(B, k)  # the device split's digits
        m, kk, n = (0, da.xp), (0, da.kp), (0, N)
        rec["launch"] = [list(da.d.shape), [k, da.kp, N]]
        rec["kt"] = da.kp // ozaki.TILE_K
        rec["groups"] = {str(dp): ozaki.n_groups(k, rec["kt"], dp) for dp in (1, 2)}
        launchers = {arm: D._ozaki_launcher(keep_on_device=True, diag_pass=arm[0]) for arm in arms}

        def launch(arm):
            with _env(*arm, ozaki):
                t0 = time.perf_counter()
                hilo = launchers[arm](da, db, m, kk, n)
                _sync(D)
                return hilo, time.perf_counter() - t0

        def e2e(arm):
            with _env(*arm, ozaki):
                t0 = time.perf_counter()
                C = trnblas.gemm_fp64(A, B, slices=k)
                _sync(D)
                return C, time.perf_counter() - t0

        first, hilo_d, kern = {}, {}, {}
        for arm in arms:  # first launches: trace + compile / NEFF load
            hilo, t = launch(arm)
            first[arm], hilo_d[arm], kern[arm] = t, _digest(hilo), []
        for _ in range(args.reps):  # interleaved warm launches
            for arm in arms:
                hilo, t = launch(arm)
                kern[arm].append(t)
                assert _digest(hilo) == hilo_d[arm], f"{arm}: launch not repeatable"
        c_d, e2e_t = {}, {}
        if args.e2e:
            for arm in arms:
                C, _ = e2e(arm)
                c_d[arm], e2e_t[arm] = _digest(C), []
            for _ in range(args.reps):
                for arm in arms:
                    C, t = e2e(arm)
                    e2e_t[arm].append(t)
                    assert _digest(C) == c_d[arm], f"{arm}: gemm_fp64 not repeatable"
        rec["per_arm"] = {}
        for arm in arms:
            key = f"{arm[0]}:{arm[1]}"
            rec["per_arm"][key] = {
                "first_launch_s": round(first[arm], 3),
                "kernel_ms": round(1e3 * statistics.median(kern[arm]), 3) if kern[arm] else None,
                "kernel_ms_min": round(1e3 * min(kern[arm]), 3) if kern[arm] else None,
                "e2e_ms": round(1e3 * statistics.median(e2e_t[arm]), 3) if e2e_t.get(arm) else None,
                "hilo_digest": hilo_d[arm],
                "gemm_digest": c_d.get(arm),
            }
        ok = True
        for dp in sorted({a[0] for a in arms}):
            same = {hilo_d[a] for a in arms if a[0] == dp}
            rec[f"loads_agree_dp{dp}"] = len(same) == 1
            ok &= len(same) == 1
        if args.reference:
            at, bt = ozaki.host_blocks(da, db, m, kk, n)
            for dp in sorted({a[0] for a in arms}):
                t0 = time.perf_counter()
                ref = torch.from_numpy(ozaki.reference_from_digits(at, bt, dp))
                arm = next(a for a in arms if a[0] == dp)
                rec[f"bitwise_hilo_vs_reference_dp{dp}"] = _digest(ref) == hilo_d[arm]
                ok &= rec[f"bitwise_hilo_vs_reference_dp{dp}"]
                if args.e2e:
                    C_ref = ozaki.reference_gemm(A, B, k, diag_pass=dp)
                    rec[f"bitwise_gemm_vs_reference_dp{dp}"] = _digest(C_ref) == c_d[arm]
                    ok &= rec[f"bitwise_gemm_vs_reference_dp{dp}"]
                rec[f"reference_s_dp{dp}"] = round(time.perf_counter() - t0, 3)
        dps = sorted({a[0] for a in arms})
        if len(dps) == 2:
            a1 = next(a for a in arms if a[0] == 1)
            a2 = next(a for a in arms if a[0] == 2)
            rec["schedules_differ"] = hilo_d[a1] != hilo_d[a2]
            rec["kernel_speedup_dp2"] = (
                round(statistics.median(kern[a1]) / statistics.median(kern[a2]), 4)
                if kern[a1] and kern[a2]
                else None
            )
            ok &= rec["schedules_differ"] or rec["kt"] < ozaki.GROUP_TILES
        rec["ok"] = bool(ok)
    except Exception as exc:
        msg = str(exc).splitlines()[0][:400] if str(exc) else ""
        rec["error"] = f"{type(exc).__name__}: {msg}"
        rec["ok"] = False
    return rec


def cmd_run(args) -> int:
    from trnblas import fp64, ozaki
    from trnblas.nki import dispatch as D
    from trnblas.nki import fp64_kernels

    if args.selftest:
        _selftest_setup(D, ozaki, fp64, fp64_kernels)
    elif D._get_dispatch_path() != "native":
        print("probe_ozaki_diag_pass: needs the native TorchNeuron path (or --selftest)")
        return 2
    meta = {"torch": torch.__version__, "selftest": bool(args.selftest)}
    for mod in () if args.selftest else ("nki", "torch_neuronx", "neuronxcc"):
        with contextlib.suppress(Exception):
            meta[mod] = getattr(__import__(mod), "__version__", "?")
    failed = False
    for name in args.cases:
        M, K, N = CASES[name] if name in CASES else tuple(int(x) for x in name.split("x"))
        if M != N:
            print(f"probe_ozaki_diag_pass: {name}: K = Ym^T Ym needs M == N")
            return 2
        rec = run_case(name, M, K, N, args, D, ozaki)
        rec.update(meta)
        print(json.dumps(rec), flush=True)
        if args.out:
            with open(args.out, "a") as f:
                f.write(json.dumps(rec) + "\n")
        failed |= not rec["ok"]
    return 1 if failed else 0


def cmd_summary(args) -> int:
    rows = []
    for p in args.files:
        for line in Path(p).read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    print(
        "| case | LNC | arm | groups | first launch (s) | kernel ms (median / min) | "
        "gemm_fp64 ms | bitwise vs reference | hilo digest |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    digests: dict = {}
    for r in rows:
        if "error" in r:
            print(f"| {r['case']} | {r.get('lnc')} | | | ERROR {r['error'][:120]} | | | | |")
            continue
        for arm, a in r["per_arm"].items():
            dp = arm.split(":")[0]
            bits = r.get(f"bitwise_hilo_vs_reference_dp{dp}", "-")
            print(
                f"| {r['case']} | {r['lnc']} | {arm} | {r['groups'][dp]} | {a['first_launch_s']} | "
                f"{a['kernel_ms']} / {a['kernel_ms_min']} | {a['e2e_ms']} | {bits} | "
                f"{a['hilo_digest']} |"
            )
            digests.setdefault((r["case"], r["slices"], dp), set()).add(a["hilo_digest"])
        if r.get("kernel_speedup_dp2") is not None:
            print(
                f"| {r['case']} | {r['lnc']} | dp1 / dp2 kernel time | | | {r['kernel_speedup_dp2']}x | | | |"
            )
    for (case, k, dp), ds in sorted(digests.items()):
        if len(ds) > 1:
            print(f"DIGEST MISMATCH across runs (LNC or loads): {case} k={k} dp={dp}: {sorted(ds)}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("run")
    pr.add_argument("cases", nargs="+", help=f"of {sorted(CASES)} or NxKxN (K = Ym^T Ym)")
    pr.add_argument("--slices", type=int, default=8)
    pr.add_argument("--reps", type=int, default=5)
    pr.add_argument("--arms", default="2:hwdge,1:hwdge")
    pr.add_argument("--no-reference", dest="reference", action="store_false")
    pr.add_argument("--no-e2e", dest="e2e", action="store_false")
    pr.add_argument("--out", default=None)
    pr.add_argument("--selftest", action="store_true")
    ps = sub.add_parser("summary")
    ps.add_argument("files", nargs="+")
    args = ap.parse_args(argv)
    return cmd_run(args) if args.cmd == "run" else cmd_summary(args)


if __name__ == "__main__":
    sys.exit(main())
