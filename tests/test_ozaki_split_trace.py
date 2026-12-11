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


def _stub(*args):
    """SPLIT_COL rows of a `--stub` run (a fresh process: the stand-in must be
    imported in place of nki before trnblas)."""
    res = subprocess.run(
        [sys.executable, str(PROBE), "--stub", *args],
        cwd=PROBE.parents[1],
        capture_output=True,
        text=True,
        timeout=600,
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


@pytest.mark.parametrize("lnc", ["1", "2"])
@pytest.mark.parametrize("system,slices", [("alkane10", "8"), ("alkane20", "4")])
def test_split_col_trace_is_size_independent(system, slices, lnc):
    """Each specialization traces at most four tile bodies per program (full
    or partial rows, full or partial columns), whatever its size."""
    rows = _stub("--system", system, "--slices", slices, "--lnc", lnc)
    assert len(rows) == (6 if system == "alkane10" else 10)
    for r in rows:
        assert 1 <= r["tiles"] <= 4 * r["lnc"], r


def test_rolled_loops_cut_the_trace():
    """`--unrolled` reproduces the loops before #162: alkane10 at k = 8,
    LNC=2 traced 2816 tile bodies, against 32 now."""
    rolled = _stub("--system", "alkane10")
    unrolled = _stub("--system", "alkane10", "--unrolled")
    assert [r["tiles"] for r in unrolled] == [984, 248, 12, 1180, 388, 4]
    assert sum(r["tiles"] for r in rolled) == 32
    assert sum(r["ops"] for r in unrolled) > 50 * sum(r["ops"] for r in rolled)
