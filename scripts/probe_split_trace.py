#!/usr/bin/env python
"""Trace cost of `_ozaki_split_col_kernel` per specialization (#162).

With ``NKI_ENABLE_TRACE_CACHE=0`` a fresh process re-traces every NKI kernel
specialization inside ``CompileKernel.get_cache_key``, even with a warm NEFF
cache: the key comes from a full trace plus the minimal MLIR -> BIR pipeline
(trnsci/trnsci#219). This probe lists the distinct split-col specializations
of one DF-SCF iteration (the exemplar's J/K and DIIS-commutator products,
mapped to kernel inputs by the real `dispatch._ozaki_split_ab`) and, for each,
times the trace and the cache key:

    python scripts/probe_split_trace.py --system alkane10 [--slices 8] [--lnc 2]
    python scripts/probe_split_trace.py --system alkane10 --unrolled
    python scripts/probe_split_trace.py --system alkane10 --tiles-per-trip 2
    python scripts/probe_split_trace.py --system alkane20 --list
    python scripts/probe_split_trace.py --system alkane20 --stub

``--unrolled`` replaces ``nl.fori_loop`` with a Python loop over int indices,
which reproduces the trace before #162 (every tile at static offsets, in the
same order for every ``--tiles-per-trip``). ``--tiles-per-trip T`` (1, 2 or
4; default ``TRNBLAS_OZS_TILES_PER_TRIP``, else 1) takes the kernel with T
tiles per rolled-loop trip and sets ``TRNBLAS_OZS_TILES_PER_TRIP`` to match.
Each specialization prints one line,

    SPLIT_COL R=<rows> C=<cols> k=<slices> lnc=<lnc> tpt=<T> tiles=<traced tile bodies>
        ir_lines=<printed MLIR lines> trace_s=<source_to_mlir> key_s=<get_cache_key>

and the run ends with a ``TOTAL`` line. A phase that fails prints ``ERROR`` in
its field. Tracing needs nki (linux x86_64), but no Neuron device and no
neuronx-cc: on the Trn2 box it measures what a fresh SCF process pays per
specialization. ``--list`` needs no nki. ``--stub`` needs no nki either: it
runs the kernel's Python against a recording stand-in for ``nki`` (Python
ranges unroll, ``nl.fori_loop`` traces its body once) and reports
``ops=<instructions>`` instead of the MLIR size and times (no timing meaning;
the CPU test of the loop structure).

``--run N`` also launches the kernel on each specialization: one first call
(``first_s``: trace, cache key and compile or NEFF load), then N timed calls
on device-resident inputs (``run_ms``, the median, and ``ns_el`` per fp64
element), and checks the digits against the host ``ozaki.split``
(``digits=ok``). It launches at the process's LNC, so set
``NEURON_LOGICAL_NC_CONFIG`` to ``--lnc``. Off the device, with
``TRNBLAS_USE_SIMULATOR=1``, it runs under ``nki.simulate`` (digits only; the
times mean nothing). For the run time before #162, run the same command with
``--unrolled`` in a second process, and each ``--tiles-per-trip`` in its own:

    export NEURON_LOGICAL_NC_CONFIG=2 TRNBLAS_REQUIRE_NKI=1
    python scripts/probe_split_trace.py --system alkane10 --run 20 --no-trace
    python scripts/probe_split_trace.py --system alkane10 --run 20 --no-trace --unrolled
    python scripts/probe_split_trace.py --system alkane10 --run 20 --no-trace --tiles-per-trip 2
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time

SYSTEMS = {  # (n_ao, naux, nocc): the DF-SCF exemplar's cc-pVDZ / cc-pvdz-jkfit alkanes
    "alkane10": (250, 1206, 41),
    "alkane20": (490, 2366, 81),
}


def scf_products(n: int, naux: int, nocc: int, chunk_gb: float = 1.0):
    """(A, B) of one DF-SCF iteration's gemm_fp64 calls, as meta tensors in
    the exemplar's layouts: per aux chunk of w columns of B (npair, naux),
    d = Bc^T (2P packed), J += Bc d, Y = L^T B_c (unpacked, n x n w), and
    K += Ym^T Ym (Ym = Y regrouped, nocc w x n); then the commutator's S X,
    F X, P (S X) and (F X)^T (P S X). SP2 purification adds n x n products,
    the same specializations as the commutator's."""
    import torch

    meta = {"device": "meta", "dtype": torch.float64}
    npair = n * (n + 1) // 2
    w = max(1, min(naux, int(chunk_gb * 1e9 // (8 * n * n))))
    out = []
    for q0 in range(0, naux, w):
        wc = min(naux, q0 + w) - q0
        Bc = torch.empty(npair, wc, **meta)
        Ym = torch.empty(nocc * wc, n, **meta)
        out += [
            (Bc.mT, torch.empty(npair, 1, **meta)),
            (Bc, torch.empty(wc, 1, **meta)),
            (torch.empty(nocc, n, **meta), torch.empty(n, n * wc, **meta)),
            (Ym.mT, Ym),
        ]
    S = torch.empty(n, n, **meta)
    return out + [(S, S)] * 3 + [(S.mT, S)]


def split_col_shapes(products, k: int) -> list[tuple[int, int]]:
    """Distinct (R, C) of the fp64 operands `_ozaki_split_col_kernel` gets
    for `products`, in first-call order, from `_ozaki_split_ab` itself."""
    from trnblas.nki import dispatch as D

    seen: dict = {}
    real = D._oz_device_split

    def record(X, kk, per):
        if per == "col":
            seen.setdefault(tuple(X.shape), None)
        return None, None

    D._oz_device_split = record
    try:
        split_ab = D._ozaki_split_ab(True)
        for A, B in products:
            split_ab(A, B, k, None)
    finally:
        D._oz_device_split = real
    return list(seen)


# ── recording stand-in for nki (--stub) ──────────────────────────────────────

_STUB = {"ops": 0, "pid": 0, "lnc": 1}


class _Scalar:
    """A rolled loop's runtime index: arithmetic is one scalar instruction."""

    def _op(self, *_):
        _STUB["ops"] += 1
        return _Scalar()

    __add__ = __radd__ = __sub__ = __rsub__ = __mul__ = __rmul__ = _op


class _Tensor:
    def __init__(self, shape=(128, 1)):
        self.shape = tuple(shape)
        self.ndim = len(self.shape)

    def __getitem__(self, key):
        return _Tensor(self.shape)

    def view(self, *_):
        return self

    def broadcast(self, *_):
        return self

    def ap(self, **_):
        return _Tensor(self.shape)


class _Opaque:
    def __init__(self, *a, **k):
        pass

    def __call__(self, *a, **k):
        return _Opaque()

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _Opaque()

    def __getitem__(self, key):
        return _Opaque()

    def __iter__(self):
        return iter(())

    def __int__(self):
        return 128

    __index__ = __int__

    def __bool__(self):
        return True


def _instruction(*a, **k):
    _STUB["ops"] += 1
    return _Tensor()


def _stub_fori_loop(lower, upper, body, step=1, unroll=None):
    _STUB["ops"] += 1
    body(_Scalar())


_STUB_NL = {
    "ndarray": lambda shape, dtype=None, buffer=None: _Tensor(shape),
    "load": _instruction,
    "store": _instruction,
    "ds": lambda start, size: (start, size),
    "program_id": lambda axis=0: _STUB["pid"],
    "num_programs": lambda axes=0: _STUB["lnc"],
    "program_ndim": lambda: 1 if _STUB["lnc"] > 1 else 0,
    "affine_range": lambda *a: range(*a),
    "sequential_range": lambda *a: range(*a),
    "static_range": lambda *a: range(*a),
    "fori_loop": _stub_fori_loop,
}


def _install_stub_nki():
    import importlib.abc
    import importlib.machinery
    import types

    class Module(types.ModuleType):
        __path__ = []

        def __getattr__(self, name):
            if name.startswith("__"):
                raise AttributeError(name)
            if self.__name__ == "nki.language" and name in _STUB_NL:
                return _STUB_NL[name]
            if self.__name__ == "nki.isa":
                return _instruction
            return _Opaque()

    class Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        def find_spec(self, name, path=None, target=None):
            if name == "nki" or name.startswith("nki."):
                return importlib.machinery.ModuleSpec(name, self, is_package=True)

        def create_module(self, spec):
            m = Module(spec.name)
            if spec.name == "nki":
                m.jit = lambda fn=None, **kw: fn if fn is not None else (lambda f: f)
            return m

        def exec_module(self, module):
            pass

    if "trnblas.nki.dispatch" in sys.modules:
        raise RuntimeError("--stub must run in a fresh process (dispatch is already imported)")
    sys.meta_path.insert(0, Finder())


# ── main ─────────────────────────────────────────────────────────────────────


def _timed(fn):
    t = time.perf_counter()
    try:
        out = fn()
    except Exception as e:  # report and keep going
        lines = str(e).strip().splitlines()
        return None, f"ERROR {type(e).__name__}: {lines[0][:200] if lines else ''}"
    return out, f"{time.perf_counter() - t:.3f}"


def _run_split(D, kernel, R: int, C: int, k: int, reps: int, seed: int = 0):
    """(first-call s, median s of `reps` calls, digits == host split) of the
    split-col `kernel` on a random (R, C) operand: inputs resident on the
    device, or `nki.simulate` under TRNBLAS_USE_SIMULATOR."""
    import numpy as np
    import torch

    from trnblas import ozaki

    X = torch.randn(R, C, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    ref, e = ozaki.split(X, k, per="col", pad=(128, 128))
    Cp = -(-C // 128) * 128
    rc = torch.full((k, Cp), 1003.0, dtype=torch.float32)  # as `_oz_device_split` builds it
    rc[0, :C] = torch.from_numpy((1003 + e).astype(np.float32))
    bits = X.view(torch.int32)
    if D._use_simulator():

        def launch():
            out = D._oz_simulate(kernel, bits.numpy(), rc.numpy())
            return torch.from_numpy(np.ascontiguousarray(out).view(np.int16)).view(torch.bfloat16)

        def sync():
            pass

    else:
        xw, rcd = D._to_device(bits)[0][0], D._to_device(rc)[0][0]

        def launch():
            return D._call_kernel(kernel, "ozaki_split_col", xw, rcd)

        sync = D._device_synchronize

    t = time.perf_counter()
    out = launch()
    sync()
    first = time.perf_counter() - t
    ok = bool(np.array_equal(out.cpu().float().numpy(), ref.float().numpy()))
    times = []
    for _ in range(reps):
        t = time.perf_counter()
        launch()
        sync()
        times.append(time.perf_counter() - t)
    return first, float(np.median(times)), ok


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--system", choices=sorted(SYSTEMS), default="alkane10")
    ap.add_argument("--n", type=int, help="n_ao (overrides --system)")
    ap.add_argument("--naux", type=int)
    ap.add_argument("--nocc", type=int)
    ap.add_argument("--chunk-gb", type=float, default=1.0, help="J/K aux chunk operand size")
    ap.add_argument("--slices", type=int, default=8)
    ap.add_argument("--lnc", type=int, default=2, choices=(1, 2))
    ap.add_argument("--target", default="trn2")
    ap.add_argument("--unrolled", action="store_true", help="the pre-#162 trace (Python loops)")
    ap.add_argument(
        "--tiles-per-trip",
        type=int,
        choices=(1, 2, 4),
        help="tiles per rolled-loop trip (default: TRNBLAS_OZS_TILES_PER_TRIP, else 1)",
    )
    ap.add_argument("--no-key", action="store_true", help="skip get_cache_key (trace only)")
    ap.add_argument("--no-trace", action="store_true", help="skip the trace and key timing")
    ap.add_argument("--run", type=int, default=0, metavar="N", help="launch, N timed calls")
    ap.add_argument("--list", action="store_true", help="only list the specializations")
    ap.add_argument("--stub", action="store_true", help="trace against a stand-in for nki")
    args = ap.parse_args(argv)

    if args.stub:
        _install_stub_nki()
    from trnblas.nki import dispatch as D

    tpt = args.tiles_per_trip or D._ozs_tiles_per_trip()
    os.environ["TRNBLAS_OZS_TILES_PER_TRIP"] = str(tpt)  # the native op picks the same kernel
    n, naux, nocc = SYSTEMS[args.system]
    n, naux, nocc = args.n or n, args.naux or naux, args.nocc or nocc
    k = args.slices
    shapes = split_col_shapes(scf_products(n, naux, nocc, args.chunk_gb), k)
    print(
        f"INFO n={n} naux={naux} nocc={nocc} k={k} lnc={args.lnc} target={args.target} "
        f"unrolled={args.unrolled} tiles_per_trip={tpt} stub={args.stub} "
        f"specializations={len(shapes)}",
        flush=True,
    )
    if args.list:
        for R, C in shapes:
            print(f"SPLIT_COL R={R} C={C} k={k}", flush=True)
        return 0
    if not D.HAS_NKI:
        print("tracing needs nki (linux x86_64); --list and --stub work without it")
        return 2
    if not args.stub:  # a fresh process's cost: no trace cache, an empty compile cache
        os.environ["NKI_ENABLE_TRACE_CACHE"] = "0"
        os.environ["NKI_DISABLE_TRACE_CACHE"] = "1"  # also after `import torch_neuronx`
        os.environ.setdefault("NKI_COMPILE_CACHE_URL", tempfile.mkdtemp(prefix="probe_split_"))

    if args.unrolled:

        def _python_loop(lower, upper, body, step=1, unroll=None):
            for i in range(lower, upper, step):
                body(i)

        if args.stub:
            _STUB_NL["fori_loop"] = _python_loop
        else:
            import nki.language

            nki.language.fori_loop = _python_loop

    tiles = [0]
    real_tile = D._ozs_split_tile

    def counting_tile(*a, **kw):
        tiles[0] += 1
        return real_tile(*a, **kw)

    D._ozs_split_tile = counting_tile
    kernel = D._ozaki_split_col_kernel_for(tpt)
    tot = {"tiles": 0, "ops": 0, "trace": 0.0, "key": 0.0}
    for R, C in shapes:
        Cp = -(-C // 128) * 128
        tiles[0] = 0
        if args.stub:
            _STUB.update(ops=0, lnc=args.lnc)
            for pid in range(args.lnc):  # NKI traces each program of an LNC=2 grid
                _STUB["pid"] = pid
                kernel(_Tensor((R, 2 * C)), _Tensor((k, Cp)))
            print(
                f"SPLIT_COL R={R} C={C} k={k} lnc={args.lnc} tpt={tpt} tiles={tiles[0]} "
                f"ops={_STUB['ops']}"
            )
            tot["tiles"] += tiles[0]
            tot["ops"] += _STUB["ops"]
            continue
        fields = []
        if not args.no_trace:
            import numpy as np
            from nki.compiler.frontend import FrontendKind, source_to_mlir
            from nki.framework.compiled import StandaloneKernel

            xw = np.zeros((R, 2 * C), dtype=np.int32)  # calloc: shape and dtype only
            rcs = np.zeros((k, Cp), dtype=np.float32)
            res, trace_s = _timed(
                lambda xw=xw, rcs=rcs: source_to_mlir(
                    kernel, xw, rcs, target=args.target, lnc=args.lnc, frontend=FrontendKind.TRACER
                )
            )
            lines = str(res).count("\n") if res is not None else -1
            del res
            ntiles = tiles[0] if trace_s[0].isdigit() else -1
            key_s = "skipped"
            if not args.no_key:
                getattr(kernel.func, "_nki_compile_cache", {}).clear()  # a fresh process's miss
                sk = kernel[args.lnc]._to_subclass(StandaloneKernel, target=args.target)
                _, key_s = _timed(lambda sk=sk, xw=xw, rcs=rcs: sk.get_cache_key(xw, rcs))
            fields += [f"tiles={ntiles}", f"ir_lines={lines}", f"trace_s={trace_s}"]
            fields.append(f"key_s={key_s}")
            tot["tiles"] += max(ntiles, 0)
            tot["trace"] += float(trace_s) if trace_s[0].isdigit() else 0.0
            tot["key"] += float(key_s) if key_s[0].isdigit() else 0.0
        if args.run:
            got, err = _timed(lambda R=R, C=C: _run_split(D, kernel, R, C, k, args.run))
            if got is None:
                fields.append(f"run={err}")
            else:
                first, med, ok = got
                fields += [f"first_s={first:.3f}", f"run_ms={1e3 * med:.3f}"]
                fields += [f"ns_el={1e9 * med / (R * C):.3f}", f"digits={'ok' if ok else 'DIFF'}"]
                tot["run"] = tot.get("run", 0.0) + med
                tot["bad"] = tot.get("bad", 0) + (not ok)
        print(
            f"SPLIT_COL R={R} C={C} k={k} lnc={args.lnc} tpt={tpt} " + " ".join(fields), flush=True
        )
    what = (
        f"ops={tot['ops']}" if args.stub else f"trace_s={tot['trace']:.3f} key_s={tot['key']:.3f}"
    )
    if "run" in tot:
        what += f" run_ms={1e3 * tot['run']:.3f} digits_diff={tot['bad']}"
    print(f"TOTAL specializations={len(shapes)} tiles={tot['tiles']} {what}", flush=True)
    return 1 if tot.get("bad") else 0


if __name__ == "__main__":
    sys.exit(main())
