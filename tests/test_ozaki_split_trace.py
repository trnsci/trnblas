"""Trace size of `_ozaki_split_col_kernel` (#162), on the CPU without nki.

NKI 0.8 unrolls `nl.affine_range` at trace time, and with the trace cache
off a fresh process re-traces every kernel specialization for its NEFF-cache
key (trnsci/trnsci#219). A trace that grows with the operand made the split
half of a fresh DF-SCF's warm-up. These tests drive
`scripts/probe_split_trace.py`: its list of one SCF iteration's split-col
specializations (from the real `_ozaki_split_ab`), and its `--stub` trace,
which runs the kernel's Python against a recording stand-in for nki.
`tests/test_nki_compile.py` checks the same property with NKI's tracer.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

PROBE = Path(__file__).resolve().parents[1] / "scripts" / "probe_split_trace.py"


def _probe():
    spec = importlib.util.spec_from_file_location("probe_split_trace", PROBE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _stub(*args, env=None):
    """SPLIT_COL rows of a `--stub` run (a fresh process: the stand-in must be
    imported in place of nki before trnblas)."""
    res = subprocess.run(
        [sys.executable, str(PROBE), "--stub", *args],
        cwd=PROBE.parents[1],
        capture_output=True,
        text=True,
        timeout=600,
        env=None if env is None else {**os.environ, **env},
    )
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-4000:]
    return [
        {key: int(v) for key, v in (f.split("=") for f in line.split()[1:])}
        for line in res.stdout.splitlines()
        if line.startswith("SPLIT_COL")
    ]


def test_scf_split_col_specializations():
    """One DF-SCF iteration gives six split-col specializations at alkane10
    (the six of trnsci#219): B and the J vectors of the density fit, the
    unpacked exchange operand, its regrouped transpose, and n x n. alkane20
    has ten: its aux basis is 4 chunks of 520 plus one of 286."""
    p = _probe()
    assert p.split_col_shapes(p.scf_products(250, 1206, 41), 8) == [
        (31375, 1206),
        (31375, 1),
        (1206, 1),
        (250, 301500),
        (49446, 250),
        (250, 250),
    ]
    assert len(p.split_col_shapes(p.scf_products(490, 2366, 81), 8)) == 10
    assert p.main(["--system", "alkane10", "--list"]) == 0


@pytest.mark.parametrize("tpt", ["1", "2", "4"])
@pytest.mark.parametrize("lnc", ["1", "2"])
@pytest.mark.parametrize("system,slices", [("alkane10", "8"), ("alkane20", "4")])
def test_split_col_trace_is_size_independent(system, slices, lnc, tpt):
    """Each specialization traces at most 4 T tile bodies per program (full
    or partial rows, full or partial columns, T tiles per rolled-loop trip
    plus up to T - 1 at static offsets), whatever its size."""
    rows = _stub("--system", system, "--slices", slices, "--lnc", lnc, "--tiles-per-trip", tpt)
    assert len(rows) == (6 if system == "alkane10" else 10)
    for r in rows:
        assert r["tpt"] == int(tpt)
        assert 1 <= r["tiles"] <= 4 * r["tpt"] * r["lnc"], r


def test_rolled_loops_cut_the_trace():
    """`--unrolled` reproduces the loops before #162: alkane10 at k = 8,
    LNC=2 traced 2816 tile bodies, against 32 now."""
    rolled = _stub("--system", "alkane10")
    unrolled = _stub("--system", "alkane10", "--unrolled")
    assert [r["tiles"] for r in unrolled] == [984, 248, 12, 1180, 388, 4]
    assert sum(r["tiles"] for r in rolled) == 32
    assert sum(r["ops"] for r in unrolled) > 50 * sum(r["ops"] for r in rolled)


def test_tiles_per_trip_trace_counts():
    """Tiles per rolled-loop trip (TRNBLAS_OZS_TILES_PER_TRIP): the traced
    tile bodies of alkane10's six specializations (k = 8, LNC=2) grow from 32
    to 56 at T = 2 and 96 at T = 4, against 2816 unrolled. `--unrolled`
    gives the pre-#162 trace for every T: the T-tile trips and their static
    remainders cover the same tiles."""
    want = {1: [8, 4, 4, 8, 4, 4], 2: [16, 8, 8, 12, 8, 4], 4: [24, 16, 12, 28, 12, 4]}
    for t, tiles in want.items():
        rolled = _stub("--system", "alkane10", "--tiles-per-trip", str(t))
        assert [r["tiles"] for r in rolled] == tiles
        unrolled = _stub("--system", "alkane10", "--unrolled", "--tiles-per-trip", str(t))
        assert [r["tiles"] for r in unrolled] == [984, 248, 12, 1180, 388, 4]
    # the probe's default is the env setting
    rows = _stub("--system", "alkane10", env={"TRNBLAS_OZS_TILES_PER_TRIP": "2"})
    assert [(r["tpt"], r["tiles"]) for r in rows] == [(2, t) for t in want[2]]


def test_tiles_per_trip_setting(monkeypatch):
    """TRNBLAS_OZS_TILES_PER_TRIP picks one of three kernels (1 by default),
    so T is part of every kernel cache key; other values raise."""
    from trnblas.nki import dispatch

    names = {1: "_ozaki_split_col_kernel", 2: "_ozaki_split_col_t2_kernel"}
    names[4] = "_ozaki_split_col_t4_kernel"
    for name in names.values():
        monkeypatch.setattr(dispatch, name, object(), raising=False)
    monkeypatch.delenv("TRNBLAS_OZS_TILES_PER_TRIP", raising=False)
    assert dispatch._ozs_tiles_per_trip() == 1
    assert dispatch._ozaki_split_col_kernel_for() is dispatch._ozaki_split_col_kernel
    for t, name in names.items():
        monkeypatch.setenv("TRNBLAS_OZS_TILES_PER_TRIP", f" {t} ")
        assert dispatch._ozaki_split_col_kernel_for() is getattr(dispatch, name)
        assert dispatch._ozaki_split_col_kernel_for(t) is getattr(dispatch, name)
    for bad in ("3", "8", "two", "0"):
        monkeypatch.setenv("TRNBLAS_OZS_TILES_PER_TRIP", bad)
        with pytest.raises(ValueError, match="TRNBLAS_OZS_TILES_PER_TRIP"):
            dispatch._ozaki_split_col_kernel_for()
