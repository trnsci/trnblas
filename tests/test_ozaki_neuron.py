"""fp64-class Ozaki GEMM (#22) on Trainium (native TorchNeuron path).

Accuracy against an independent fp64 reference, bitwise equality with the
host reference of the kernel arithmetic (`ozaki.reference_gemm`), and the
LNC check: every element is a fixed sequence of exact integer group sums and
fp32 TwoSums, so the result must not depend on the LNC split. Run the suite
at LNC=2 (default) and at LNC=1 (`NEURON_LOGICAL_NC_CONFIG=1`); both runs
must equal the host reference bit for bit, and with TRNBLAS_LNC_DIGEST_DIR
set the second run also compares its digests with the first run's directly.
The device split (#123) is checked the same way: its digits are those of
`ozaki.split`, bit for bit, at any LNC.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from _ozaki_ref import inputs, max_cw

import trnblas
from trnblas import ozaki
from trnblas.nki import HAS_NKI
from trnblas.nki import dispatch as D


def _native() -> bool:
    if not HAS_NKI or D._use_simulator():
        return False
    try:
        return D._get_dispatch_path() == "native"
    except Exception:
        return False


pytestmark = [
    pytest.mark.neuron,
    pytest.mark.skipif(not _native(), reason="requires TorchNeuron (native) dispatch path"),
]


@pytest.fixture
def require_nki(monkeypatch):
    """Kernel errors re-raise (no silent host fallback)."""
    monkeypatch.setattr(D, "_REQUIRE_NKI", True)


# (M, K, N): an odd M-tile count with an N tail and K groups spanning pairs;
# a DF-MP2-like narrow product with K over two 4096-term groups; a square.
SHAPES = [(515, 3000, 241), (300, 8400, 241), (1024, 1024, 1024)]


@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_k8_is_fp64_accurate(require_nki, shape):
    A, B = inputs(*shape)
    C = trnblas.gemm_fp64(A, B)
    assert C.dtype == torch.float64 and C.device.type == "cpu"
    host = max_cw(A @ B, A, B)
    err = max_cw(C, A, B)
    assert err <= 1e-15, (err, host)  # measured 2e-16 to 4e-16 (host fp64 1e-16 to 3e-16)


@pytest.mark.parametrize("k,tol", [(6, 2e-11), (7, 2e-13), (10, 1e-15)])
def test_slices_set_the_accuracy(require_nki, k, tol):
    A, B = inputs(400, 2000, 300, seed=1)
    assert max_cw(trnblas.gemm_fp64(A, B, slices=k), A, B) <= tol


def test_wide_range_data_at_k10(require_nki):
    A, B = inputs(256, 3000, 200, dist="logu4", seed=2)
    host = max_cw(A @ B, A, B)
    assert max_cw(trnblas.gemm_fp64(A, B, slices=10), A, B) <= max(4 * host, 4e-15)


@pytest.mark.parametrize(
    "shape,k", [((515, 3000, 241), 8), ((256, 1000, 1000), 6), ((130, 128, 1), 3)]
)
def test_bitwise_equals_host_reference(require_nki, shape, k):
    """At any LNC: the device result is the host reference, bit for bit
    (N = 1 on the Ozaki route: `vector="ozaki"`, #174)."""
    A, B = inputs(*shape, seed=3)
    C = trnblas.gemm_fp64(A, B, slices=k, vector="ozaki")
    assert torch.equal(C, ozaki.reference_gemm(A, B, k))


def test_vector_placement(require_nki, monkeypatch):
    """#174: a matrix-vector product of host operands is host fp64 and never
    reaches the device route; `vector="ozaki"` still gives the Ozaki bits;
    a device-resident one stays on the device route."""

    def device_route(*a, **k):
        raise AssertionError("a host matrix-vector product reached the device route")

    A, B = inputs(520, 3000, 1, seed=12)
    At = A.T.contiguous()
    with monkeypatch.context() as m:
        m.setattr(D, "nki_gemm_fp64", device_route)
        assert torch.equal(trnblas.gemm_fp64(A, B), A @ B)
        assert torch.equal(trnblas.gemm_fp64(At, B, transA=True), At.mT @ B)
        assert torch.equal(trnblas.gemm_fp64(B.T, At), B.T @ At)
    ref = ozaki.reference_gemm(A, B, 8)
    C = trnblas.gemm_fp64(A, B, vector="ozaki")
    assert torch.equal(C, ref) and max_cw(C, A, B) <= 4e-15
    try:
        Ad, Bd = A.to("neuron"), B.to("neuron")
    except Exception as exc:  # pragma: no cover - fp64 storage on the device
        pytest.skip(f"no float64 device tensors: {exc}")
    Cd = trnblas.gemm_fp64(Ad, Bd)
    assert Cd.device.type == "neuron" and torch.equal(Cd.cpu(), ref)


def test_launch_views_bitwise(require_nki, monkeypatch):
    """#178: the Y-like product (small M x K, wide N) launched as strided views
    of B's digit stack, in 2048-column launches, is bitwise `reference_gemm`
    and the 0.19 blocking (TRNBLAS_OZAKI_LAUNCH_VIEWS=0)."""
    A, B = inputs(81, 490, 9000, seed=21)
    monkeypatch.setattr(ozaki, "LAUNCH_VOLUME", 128 * 512 * 2048)
    monkeypatch.setattr(D, "_OZ_LAUNCH_VIEWS", True)
    views = trnblas.gemm_fp64(A, B)
    monkeypatch.setattr(D, "_OZ_LAUNCH_VIEWS", False)
    blocks = trnblas.gemm_fp64(A, B)
    ref = ozaki.reference_gemm(A, B, 8)
    assert torch.equal(views.view(torch.int64), ref.view(torch.int64))
    assert torch.equal(blocks.view(torch.int64), ref.view(torch.int64))
    _digest_check(
        "ozaki_launch_views_81x490x9000", hashlib.sha256(views.numpy().tobytes()).hexdigest()
    )


def test_transposed_operands(require_nki):
    A, B = inputs(300, 700, 260, seed=4)
    ref = ozaki.reference_gemm(A, B, 8)
    At, Bt = A.T.contiguous(), B.T.contiguous()
    assert torch.equal(trnblas.gemm_fp64(At, B, transA=True), ref)
    assert torch.equal(trnblas.gemm_fp64(A, Bt, transB=True), ref)


def test_lnc_digest(require_nki):
    """sha256 of the kernel's (hi, lo) for a fixed problem; with
    TRNBLAS_LNC_DIGEST_DIR, written per LNC and compared with the other LNC's."""
    A, B = inputs(1000, 5000, 700, seed=5)
    da, db = ozaki.split_a(A, 8), ozaki.split_b(B, 8)
    hilo = D._ozaki_launcher()(da, db, (0, da.xp), (0, da.kp), (0, db.xp))
    digest = hashlib.sha256(hilo.numpy().tobytes()).hexdigest()
    ref = ozaki.reference_from_digits(ozaki.kmajor(da.d, da.kmajor), ozaki.kmajor(db.d, db.kmajor))
    assert digest == hashlib.sha256(ref.tobytes()).hexdigest()
    out = os.environ.get("TRNBLAS_LNC_DIGEST_DIR")
    if not out:
        return
    lnc = os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2")
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / f"ozaki_lnc{lnc}.sha256").write_text(digest)
    other = Path(out) / f"ozaki_lnc{'1' if lnc == '2' else '2'}.sha256"
    if other.exists():
        assert other.read_text() == digest


# ── the pass schedule (#192) at the DF-SCF K calls ───────────────────────────

# K = Ym^T Ym (#173), (K, N) of Ym: alkane20 is one launch (8, 42240, 512) x
# (8, 42240, 490), alkane40 (8, 21376, 1024) x (8, 21376, 970).
K_CALLS = {"a20": (42120, 490), "a40": (21252, 970)}


@pytest.mark.parametrize("dp", ["2", "1"])
@pytest.mark.parametrize("case", sorted(K_CALLS))
def test_diag_pass_k_call_bitwise(require_nki, monkeypatch, case, dp):
    """#192 acceptance: the K call under TRNBLAS_OZAKI_DIAG_PASS=dp. gemm_fp64
    is bitwise `reference_gemm` of that schedule and fp64-class accurate; the
    kernel's (hi, lo) equals `reference_from_digits` of that schedule and not
    the other's. Run the module at LNC=2 and LNC=1 with a fresh
    TRNBLAS_LNC_DIGEST_DIR: the second run compares the digests with the
    first's (LNC=1 and LNC=2 bitwise equal)."""
    K, N = K_CALLS[case]
    dpi = int(dp)
    monkeypatch.setenv(ozaki.DIAG_PASS_ENV, dp)
    Ym = torch.from_numpy(np.random.default_rng(192).standard_normal((K, N)))
    A, B = Ym.mT, Ym  # one split (#184)
    C = trnblas.gemm_fp64(A, B)
    assert torch.equal(
        C.view(torch.int64), ozaki.reference_gemm(A, B, 8, diag_pass=dpi).view(torch.int64)
    )
    # Gram diagonals (no cancellation, K ~ 4e4): the double-fp32 (hi, lo)
    # sets the error, ~3.8e-15 of |A||B| for 0.20.0's schedule and ~2e-15 for
    # the pass schedule at a20, against ~1.8e-14 for host fp64
    err = max_cw(C, A, B)
    assert err <= 5e-15 and err <= max_cw(A @ B, A, B), err
    da, db = ozaki.split_a(A, 8), ozaki.split_b(B, 8)
    blk = ((0, da.xp), (0, da.kp), (0, N))
    hilo = D._ozaki_launcher(diag_pass=dpi)(da, db, *blk)
    at, bt = ozaki.host_blocks(da, db, *blk)
    bits = hilo.numpy().view(np.int32)
    for d in (1, 2):
        assert np.array_equal(bits, ozaki.reference_from_digits(at, bt, d).view(np.int32)) == (
            d == dpi
        )
    _digest_check(f"ozaki_k_{case}_dp{dp}", hashlib.sha256(hilo.numpy().tobytes()).hexdigest())
    _digest_check(f"ozaki_k_{case}_dp{dp}_gemm", hashlib.sha256(C.numpy().tobytes()).hexdigest())


def test_diag_pass_k_a20_time(require_nki):
    """The #192 timing harness (`scripts/probe_ozaki_diag_pass.py`) at the
    alkane20 K call: kernel and gemm_fp64 medians per schedule (printed; the
    full matrix is the script). The gate is bits; the times are for the record."""
    import argparse
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "scripts" / "probe_ozaki_diag_pass.py"
    spec = importlib.util.spec_from_file_location("probe_ozaki_diag_pass", path)
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    args = argparse.Namespace(slices=8, reps=3, arms="2:hwdge,1:hwdge", reference=True, e2e=True)
    rec = probe.run_case("a20", *probe.CASES["a20"], args, D, ozaki)
    print(
        "\n#192 K a20:",
        {k: (v["kernel_ms"], v["e2e_ms"]) for k, v in rec.get("per_arm", {}).items()},
    )
    assert rec["ok"], rec
    assert rec["schedules_differ"] and rec["groups"] == {"1": 396, "2": 394}


def _digest_check(name: str, digest: str) -> None:
    out = os.environ.get("TRNBLAS_LNC_DIGEST_DIR")
    if not out:
        return
    lnc = os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2")
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / f"{name}_lnc{lnc}.sha256").write_text(digest)
    other = Path(out) / f"{name}_lnc{'1' if lnc == '2' else '2'}.sha256"
    if other.exists():
        assert other.read_text() == digest


def _split_inputs(kind, shape, per, seed):
    rng = np.random.default_rng(seed)
    if kind == "normal":
        return rng.standard_normal(shape)
    if kind == "wide":
        return rng.standard_normal(shape) * 10.0 ** rng.uniform(-30, 30, shape)
    if kind == "ties":  # half-way cases on the k = 8 digit grid of a row max ~ 1
        T = rng.integers(-(2**20), 2**20, shape).astype(np.float64)
        T += rng.choice([0.0, 0.5, -0.5, 0.25], shape)
        T *= 2.0**-63
        T[:, 0] = T[0, :] = 1.0 - 2.0**-52
        return T
    bits = rng.integers(0, 2**63, shape, dtype=np.uint64)  # every exponent and sign
    sub = (slice(None), slice(1, None, 3)) if per == "row" else (slice(1, None, 3), slice(None))
    bits[sub] &= ~np.uint64(0x7FF0000000000000)  # subnormal / zero elements
    X = bits.view(np.float64).copy()
    X[~np.isfinite(X)] = 1.0
    X[::2] *= -1
    return X


@pytest.mark.parametrize(
    "kind,shape,k",
    [
        ("normal", (515, 3000), 8),
        ("wide", (300, 700), 3),
        ("bits", (256, 1100), 12),
        ("ties", (200, 640), 8),
    ],
)
@pytest.mark.parametrize("per", ["row", "col"])
def test_device_split_digits_are_the_host_split(require_nki, kind, shape, k, per):
    """The device split (#123) gives `ozaki.split`'s digits and exponents bit
    for bit, per row and per column, at any LNC."""
    X = torch.from_numpy(_split_inputs(kind, shape, per, seed=k))
    d, e = D._oz_device_split(X, k, per)
    ref, e_ref = ozaki.split(X, k, per=per, pad=(ozaki.TILE_K, ozaki.TILE_K))
    got = d.cpu()
    assert np.array_equal(got.float().numpy(), ref.float().numpy())
    assert np.array_equal(e, e_ref)
    _digest_check(
        f"ozaki_split_{kind}_{per}", hashlib.sha256(got.view(torch.int16).numpy()).hexdigest()
    )


@pytest.mark.parametrize("C", [8, 520, 1000, 1024, 1030, 1206, 1536, 2047])
def test_device_split_col_program_split(require_nki, C):
    """#166, #168: the split-col kernel's LNC=2 program split (a share of
    the full column tiles each, then the row tiles of a full tile left over
    and of the tail) changes no digit: `ozaki.split`'s digits bit for bit at
    any LNC, with a digest per LNC. 1000 rows: an odd row-tile count (the
    middle tile shared) and a tail."""
    X = torch.from_numpy(_split_inputs("bits", (1000, C), "col", seed=C))
    d, e = D._oz_device_split(X, 8, "col")
    ref, e_ref = ozaki.split(X, 8, per="col", pad=(ozaki.TILE_K, ozaki.TILE_K))
    got = d.cpu()
    assert np.array_equal(got.float().numpy(), ref.float().numpy())
    assert np.array_equal(e, e_ref)
    _digest_check(
        f"ozaki_split_col_c{C}", hashlib.sha256(got.view(torch.int16).numpy()).hexdigest()
    )


@pytest.mark.parametrize("C", [8, 520, 1030, 1206])
def test_device_split_row_tail(require_nki, C):
    """#170: the per-row split kernel's column tail at its stored width (C
    past the last full 512 rounded up to 128) changes no digit:
    `ozaki.split`'s digits bit for bit at any LNC, with a digest per LNC.
    1000 rows: an odd row-tile count (the middle tile shared) and a tail."""
    X = torch.from_numpy(_split_inputs("bits", (1000, C), "row", seed=C))
    d, e = D._oz_device_split(X, 8, "row")
    ref, e_ref = ozaki.split(X, 8, per="row", pad=(ozaki.TILE_K, ozaki.TILE_K))
    got = d.cpu()
    assert np.array_equal(got.float().numpy(), ref.float().numpy())
    assert np.array_equal(e, e_ref)
    _digest_check(
        f"ozaki_split_row_c{C}", hashlib.sha256(got.view(torch.int16).numpy()).hexdigest()
    )


def test_device_split_falls_back(require_nki):
    A, B = inputs(130, 300, 70, seed=7)
    A[4] = 1e-310  # a subnormal row maximum: the host splits A
    assert torch.equal(trnblas.gemm_fp64(A, B, slices=5), ozaki.reference_gemm(A, B, 5))
    B[3, 3] = float("inf")  # inf / nan: host fp64
    C = trnblas.gemm_fp64(A, B)
    assert torch.equal(C.isnan(), (A @ B).isnan())


def test_device_resident_operands(require_nki):
    A, B = inputs(200, 600, 150, seed=6)
    try:
        Ad, Bd = A.to("neuron"), B.to("neuron")
    except Exception as exc:  # pragma: no cover - fp64 storage on the device
        pytest.skip(f"no float64 device tensors: {exc}")
    C = trnblas.gemm_fp64(Ad, Bd)
    assert C.device.type == "neuron" and C.dtype == torch.float64
    assert torch.equal(C.cpu(), ozaki.reference_gemm(A, B, 8))


# ── device combine (#125) ────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "shape,k",
    [((2100, 1000, 1500), 6), ((3267, 2000, 241), 8), ((300, 700, 2600), 4)],
    ids=["bands", "narrow", "wide"],
)
def test_device_combine_equals_host_combine(require_nki, monkeypatch, shape, k):
    """The combine on the device (`_fp64_ff_bits_kernel`, one launch per band
    of output rows) gives the host combine's bits, at any LNC; rows with
    results outside the normal float64 range are flagged and recombined on
    the host."""
    A, B = inputs(*shape, seed=8)
    A[3] *= 1e300
    B[:, 8] *= 1e10  # C[3, 8] overflows
    A[4] *= 1e-300
    B[:, 9] *= 1e-12  # C[4, 9] is subnormal
    with np.errstate(all="ignore"):
        dev = trnblas.gemm_fp64(A, B, slices=k)
        monkeypatch.setattr(D, "_OZ_DEVICE_COMBINE", False)
        host = trnblas.gemm_fp64(A, B, slices=k)
        ref = ozaki.reference_gemm(A, B, k)
    assert torch.equal(dev.view(torch.int64), host.view(torch.int64))
    assert torch.equal(dev.view(torch.int64), ref.view(torch.int64))
    assert dev[3, 8].isinf() and 0 < dev[4, 9].abs() < 2.2e-308
    _digest_check(
        f"ozaki_device_combine_{'x'.join(map(str, shape))}",
        hashlib.sha256(dev.numpy().tobytes()).hexdigest(),
    )


@pytest.mark.parametrize("N", [24576, 32768, 65536, 63612], ids=lambda n: f"N{n}")
def test_device_combine_wide_n(require_nki, monkeypatch, N):
    """#146: past N ~ 24k the combine kernel did not compile (an 8 N-byte
    SBUF tile). Now it runs in launches of at most COMBINE_COLS columns, and
    must give the host combine's bits (a failed combine raises here, no
    silent host fallback); 63612 is the trnsci#196 benzene half-transform."""
    monkeypatch.setattr(D, "_OZ_COMBINE_STRICT", True)
    M, K = (21, 114) if N == 63612 else (128, 128)
    A, B = inputs(M, K, N, seed=N)
    dev = trnblas.gemm_fp64(A, B)
    monkeypatch.setattr(D, "_OZ_DEVICE_COMBINE", False)
    host = trnblas.gemm_fp64(A, B)
    assert torch.equal(dev.view(torch.int64), host.view(torch.int64))
    assert torch.equal(dev.view(torch.int64), ozaki.reference_gemm(A, B, 8).view(torch.int64))
    _digest_check(f"ozaki_wide_{M}x{K}x{N}", hashlib.sha256(dev.numpy().tobytes()).hexdigest())


def test_device_combine_live_rows(require_nki, monkeypatch):
    """#177: a band whose padding and flag rows are most of its launch output
    (M = 130 of Rp + 128 = 384 rows, N = 9000: three combine launches)
    downloads only the live rows and the flag columns. Flagged rows in both
    row tiles are recombined on the host; the bits equal the host combine's
    and `reference_gemm`'s (a failed combine raises here)."""
    from trnblas.nki import fp64_kernels

    M, K, N = 130, 700, 9000
    assert 8 * N * (256 + 128 - M) >= fp64_kernels.LIVE_ROWS_MIN_BYTES
    monkeypatch.setattr(D, "_OZ_COMBINE_STRICT", True)
    A, B = inputs(M, K, N, seed=12)
    A[3] *= 1e300
    A[129] *= 1e300
    B[:, 8] *= 1e10  # C[3, 8] and C[129, 8] overflow
    A[4] *= 1e-300
    B[:, 9] *= 1e-12  # C[4, 9] is subnormal
    with np.errstate(all="ignore"):
        dev = trnblas.gemm_fp64(A, B)
        monkeypatch.setattr(D, "_OZ_DEVICE_COMBINE", False)
        host = trnblas.gemm_fp64(A, B)
        ref = ozaki.reference_gemm(A, B, 8)
    assert torch.equal(dev.view(torch.int64), host.view(torch.int64))
    assert torch.equal(dev.view(torch.int64), ref.view(torch.int64))
    assert dev[3, 8].isinf() and dev[129, 8].isinf() and 0 < dev[4, 9].abs() < 2.2e-308
    _digest_check(
        f"ozaki_device_combine_live_{M}x{K}x{N}",
        hashlib.sha256(dev.numpy().tobytes()).hexdigest(),
    )


def test_device_combine_time(require_nki, monkeypatch):
    """End to end at 4096^3 (k = 8), device combine against the host combine
    (printed; the full timing table is `scripts/probe_ozaki2.py e2e`). The
    gate is equality; the times are for the record."""
    import time

    A, B = inputs(4096, 4096, 4096, seed=9)

    def best(reps=3):
        trnblas.gemm_fp64(A, B)
        t = float("inf")
        for _ in range(reps):
            t0 = time.perf_counter()
            C = trnblas.gemm_fp64(A, B)
            t = min(t, time.perf_counter() - t0)
        return C, t * 1e3

    dev, t_dev = best()
    monkeypatch.setattr(D, "_OZ_DEVICE_COMBINE", False)
    host, t_host = best()
    print(f"\n4096^3 k=8 e2e: device combine {t_dev:.1f} ms, host combine {t_host:.1f} ms")
    assert torch.equal(dev, host)
