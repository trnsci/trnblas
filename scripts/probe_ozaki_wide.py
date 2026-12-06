"""Device probe for trnblas#146: `gemm_fp64` at wide N (24k-64k columns).

Through 0.16.0 the device combine (`_fp64_ff_bits_kernel`) did not compile
above N ~ 24k (an 8 N-byte SBUF tile), and every 1024-column B block of a
wide product compiled its own copy kernel (one cache key per block offset).
This probe checks the fix on Trn2: per case, in one process,

1. the device-combine route, first call (compile, or NEFF load when the
   caches are warm) and the new files it leaves in the compile caches;
2. warm medians of the device-combine and host-combine routes
   (TRNBLAS_OZAKI_DEVICE_COMBINE=0), interleaved;
3. bitwise equality of the two routes, and with `ozaki.reference_gemm`
   (host reference of the kernel arithmetic) unless --no-reference;
4. the launch counts: Ozaki GEMM launch shapes, combine launch shapes, and
   the device block copies (`_oz_tiles` / `_oz_slice`), plus any
   NkiFallbackWarning (there must be none: run with
   TRNBLAS_OZAKI_DEVICE_COMBINE=require so a failed combine raises).

One JSON line per case goes to --out (appended). Run each step as a fresh
process; with fresh cache directories the first call is the cold compile,
with the caches of an earlier step it is the NEFF load:

    export TRNBLAS_REQUIRE_NKI=1 TRNBLAS_OZAKI_DEVICE_COMBINE=require
    export TORCH_NEURONX_NEFF_CACHE_DIR=$W/neff TORCH_NEURONX_HLO_CACHE_DIR=$W/hlo
    python scripts/probe_ozaki_wide.py run n24k n32k n64k --out $W/res.jsonl
    python scripts/probe_ozaki_wide.py summary $W/res.jsonl

`--combine-cols C` sets TRNBLAS_OZAKI_COMBINE_COLS (0: one combine launch
per band, the 0.16 layout, now compilable at any N). `--selftest` runs the
whole probe on the CPU with stand-ins for the kernels (the CPU test of this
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
import warnings
from pathlib import Path

import numpy as np
import torch

CASES = {
    # (M, K, N)
    "n24k": (128, 128, 24576),
    "n32k": (128, 128, 32768),
    "n64k": (128, 128, 65536),
    # trnsci#196 benzene: the DF exchange half-transform Y = Lt @ square
    # (r = 21, n_ao = 114, naux chunk 558: N = 114 * 558)
    "benzene": (21, 114, 63612),
    # full 1024-row bands (8 row tiles), two bands
    "band32k": (2048, 128, 32768),
}


def _cache_dirs() -> list[Path]:
    dirs = [
        os.environ.get("TORCH_NEURONX_NEFF_CACHE_DIR", "/tmp/neff_cache"),
        os.environ.get("TORCH_NEURONX_HLO_CACHE_DIR", "/tmp/hlo_cache"),
    ]
    return [Path(d) for d in dirs]


def _count_files() -> dict:
    out = {}
    for d in _cache_dirs():
        n = 0
        if d.is_dir():
            for _root, _dirs, files in os.walk(d):
                n += len(files)
        out[str(d)] = n
    return out


def _digest(t: torch.Tensor) -> str:
    return hashlib.sha256(t.contiguous().view(torch.int64).numpy().tobytes()).hexdigest()[:20]


def _inputs(M, K, N, seed):
    rng = np.random.default_rng(seed)
    A = torch.from_numpy(rng.standard_normal((M, K)))
    B = torch.from_numpy(rng.standard_normal((K, N)))
    return A, B


def _selftest_setup(D, ozaki, fp64, fp64_kernels):
    """CPU stand-ins: the native route with the host reference of the Ozaki
    kernel, the CPU twin of the combine kernel and the host split."""
    D.HAS_NKI = True
    D._USE_SIMULATOR = False
    D._dispatch_path = "native"
    D._NEURON_DEVICE = "cpu"
    D._OZ_DEVICE_SPLIT = False
    D._native_ops = {
        "ozaki_gemm": lambda at, b: torch.from_numpy(ozaki.reference_from_digits(at, b))
    }
    D._ozaki_gemm_kernel = object()
    D._wrap_nki = False  # no torch_neuronx import (and no runtime) in the selftest
    fp64_kernels.call = lambda name, *ts, simulate=False: torch.from_numpy(
        fp64.ff_bits_kernel_reference(*ts)
    )
    global SELFTEST
    SELFTEST = True


SELFTEST = False


def _sync(D):
    if not SELFTEST:
        D._device_synchronize()


def run_case(name, M, K, N, args, D, ozaki, fp64_kernels) -> dict:
    import trnblas

    A, B = _inputs(M, K, N, seed=M * 7 + N)
    gemm_shapes: set = set()
    combine_shapes: list = []
    copies: list = []
    real_call, real_tiles, real_slice = fp64_kernels.call, D._oz_tiles, D._oz_slice
    real_launcher = D._ozaki_launcher

    def call(kname, *ts, simulate=False):
        if kname == "_fp64_ff_bits_kernel":
            combine_shapes.append(tuple(ts[0].shape))
        return real_call(kname, *ts, simulate=simulate)

    def tiles(blk, kmajor, k0, kb, w, nt):
        copies.append(["tiles", tuple(blk.shape), w, nt])
        return real_tiles(blk, kmajor, k0, kb, w, nt)

    def one(blk, kmajor, k0, kb, x0, xb):
        copies.append(["slice", tuple(blk.shape), x0, xb])
        return real_slice(blk, kmajor, k0, kb, x0, xb)

    def launcher(keep_on_device=False):
        inner = real_launcher(keep_on_device)

        def launch(da, db, m, kk, n):
            gemm_shapes.add((m[1], kk[1], n[1]))
            return inner(da, db, m, kk, n)

        return launch

    fp64_kernels.call, D._oz_tiles, D._oz_slice = call, tiles, one
    D._ozaki_launcher = launcher

    def gemm(device_combine: bool):
        D._OZ_DEVICE_COMBINE = device_combine
        t0 = time.perf_counter()
        C = trnblas.gemm_fp64(A, B, slices=args.slices)
        _sync(D)
        return C, time.perf_counter() - t0

    rec: dict = {
        "case": name,
        "M": M,
        "K": K,
        "N": N,
        "slices": args.slices,
        "combine_cols": fp64_kernels.combine_cols(),
        "lnc": os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2"),
        "combine_env": os.environ.get("TRNBLAS_OZAKI_DEVICE_COMBINE", "1"),
    }
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            before = _count_files()
            C_dev, first = gemm(True)
            after = _count_files()
            rec["first_s"] = round(first, 3)
            rec["new_cache_files"] = {d: after[d] - before[d] for d in after}
            rec["combine_launches_per_call"] = len(combine_shapes)
            rec["combine_shapes"] = sorted({list(s)[2] for s in combine_shapes})
            rec["gemm_launch_shapes"] = sorted(gemm_shapes)
            rec["device_block_copies"] = copies[:]
            C_host, first_host = gemm(False)
            rec["host_first_s"] = round(first_host, 3)
            t_dev, t_host = [], []
            for _ in range(args.reps):
                C, t = gemm(True)
                t_dev.append(t)
                assert torch.equal(C.view(torch.int64), C_dev.view(torch.int64)), "not repeatable"
                _, t = gemm(False)
                t_host.append(t)
            rec["warm_ms_device_combine"] = round(1e3 * statistics.median(t_dev), 3)
            rec["warm_ms_host_combine"] = round(1e3 * statistics.median(t_host), 3)
            rec["digest"] = _digest(C_dev)
            rec["bitwise_vs_host_combine"] = bool(
                torch.equal(C_dev.view(torch.int64), C_host.view(torch.int64))
            )
            if args.reference:
                t0 = time.perf_counter()
                ref = ozaki.reference_gemm(A, B, args.slices)
                rec["reference_s"] = round(time.perf_counter() - t0, 3)
                rec["bitwise_vs_reference"] = bool(
                    torch.equal(C_dev.view(torch.int64), ref.view(torch.int64))
                )
            rec["max_rel_vs_host_fp64"] = float(((C_dev - A @ B).abs() / (A.abs() @ B.abs())).max())
        rec["warnings"] = [
            f"{w.category.__name__}: {str(w.message)[:240]}"
            for w in caught
            if issubclass(w.category, UserWarning)
        ]
        rec["ok"] = rec["bitwise_vs_host_combine"] and rec.get("bitwise_vs_reference", True)
    except Exception as exc:
        rec["error"] = f"{type(exc).__name__}: {str(exc).splitlines()[0][:400] if str(exc) else ''}"
        rec["ok"] = False
    finally:
        fp64_kernels.call, D._oz_tiles, D._oz_slice = real_call, real_tiles, real_slice
        D._ozaki_launcher = real_launcher
        D._OZ_DEVICE_COMBINE = True
    return rec


def cmd_run(args) -> int:
    if args.combine_cols is not None:
        os.environ["TRNBLAS_OZAKI_COMBINE_COLS"] = str(args.combine_cols)
    from trnblas import fp64, ozaki
    from trnblas.nki import dispatch as D
    from trnblas.nki import fp64_kernels

    if args.selftest:
        _selftest_setup(D, ozaki, fp64, fp64_kernels)
    elif D._get_dispatch_path() != "native":
        print("probe_ozaki_wide: needs the native TorchNeuron path (or --selftest)")
        return 2
    meta = {"torch": torch.__version__, "selftest": bool(args.selftest)}
    for mod in () if args.selftest else ("nki", "torch_neuronx", "neuronxcc"):
        with contextlib.suppress(Exception):
            meta[mod] = getattr(__import__(mod), "__version__", "?")
    t_start = time.time()
    failed = False
    for name in args.cases:
        if args.budget_s and time.time() - t_start > args.budget_s:
            print(f"budget: skipping {name}")
            continue
        M, K, N = CASES[name] if name in CASES else tuple(int(x) for x in name.split("x"))
        rec = run_case(name, M, K, N, args, D, ozaki, fp64_kernels)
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
        "| case | M x K x N | cols | LNC | first call (s) | new cache files | combine launches "
        "(widths) | copies | warm ms device / host combine | bitwise host / ref | digest |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        if "error" in r:
            print(
                f"| {r['case']} | {r['M']}x{r['K']}x{r['N']} | {r.get('combine_cols')} | "
                f"{r.get('lnc')} | ERROR {r['error'][:120]} | | | | | | |"
            )
            continue
        files = sum((r.get("new_cache_files") or {}).values())
        print(
            f"| {r['case']} | {r['M']}x{r['K']}x{r['N']} | {r['combine_cols']} | {r['lnc']} | "
            f"{r['first_s']} | {files} | {r['combine_launches_per_call']} "
            f"({','.join(map(str, r['combine_shapes']))}) | {len(r['device_block_copies'])} | "
            f"{r['warm_ms_device_combine']} / {r['warm_ms_host_combine']} | "
            f"{r['bitwise_vs_host_combine']} / {r.get('bitwise_vs_reference', '-')} | "
            f"{r['digest']} |"
        )
    by_case: dict = {}
    for r in rows:
        if "digest" in r:
            by_case.setdefault((r["case"], r["slices"]), set()).add(r["digest"])
    for (case, k), ds in sorted(by_case.items()):
        if len(ds) > 1:
            print(f"DIGEST MISMATCH across runs: {case} k={k}: {sorted(ds)}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("run")
    pr.add_argument("cases", nargs="+", help=f"of {sorted(CASES)} or MxKxN")
    pr.add_argument("--slices", type=int, default=8)
    pr.add_argument("--reps", type=int, default=5)
    pr.add_argument("--combine-cols", type=int, default=None)
    pr.add_argument("--no-reference", dest="reference", action="store_false")
    pr.add_argument("--budget-s", type=float, default=1000.0)
    pr.add_argument("--out", default=None)
    pr.add_argument("--selftest", action="store_true")
    ps = sub.add_parser("summary")
    ps.add_argument("files", nargs="+")
    args = ap.parse_args(argv)
    return cmd_run(args) if args.cmd == "run" else cmd_summary(args)


if __name__ == "__main__":
    sys.exit(main())
