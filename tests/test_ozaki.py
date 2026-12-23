"""CPU tests for the fp64-class Ozaki GEMM (#22): host split, schedule, plan,
the bit-exact host reference of the kernel arithmetic, and `gemm_fp64`.

Accuracy is checked against an independent near-correctly-rounded reference
(`_ref_exact`: fp64 Ozaki with slices narrow enough that every host fp64 GEMM
is exact, Neumaier-summed), never against the routine itself.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from _ozaki_ref import DEVICE_SPLIT_KERNELS, device_split_ops
from _ozaki_ref import inputs as _inputs
from _ozaki_ref import max_cw as _max_cw

import trnblas
from trnblas import fp64, ozaki
from trnblas.nki import dispatch, fp64_kernels

# ── split ────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("per", ["row", "col"])
@pytest.mark.parametrize("k", [1, 3, 8, 12])
def test_split_digits_exact_and_bounded(per, k):
    torch.manual_seed(0)
    X = torch.randn(150, 300, dtype=torch.float64) * torch.logspace(-5, 5, 300, dtype=torch.float64)
    d, e = ozaki.split(X, k, per=per, pad=(128, 64))
    assert d.dtype == torch.bfloat16 and d.shape == (k, 256, 320)
    D = d.double().numpy()
    assert np.array_equal(D, np.rint(D)) and np.abs(D).max() <= 64
    assert not D[:, 150:].any() and not D[:, :, 300:].any()  # zero padding
    sc = np.ldexp(1.0, e - 6)
    sc = sc[:, None] if per == "row" else sc[None, :]
    rec = sum(D[s, :150, :300] * 2.0 ** (-7 * s) for s in range(k)) * sc
    bound = np.ldexp(1.0, e - 7 * k)
    bound = bound[:, None] if per == "row" else bound[None, :]
    assert (np.abs(rec - X.numpy()) <= bound).all()


def test_split_extreme_and_zero_rows():
    X = torch.zeros(4, 300, dtype=torch.float64)
    X[0] = torch.linspace(-1e300, 1e300, 300, dtype=torch.float64)
    X[1] = torch.linspace(-1e-300, 1e-300, 300, dtype=torch.float64)
    X[2, 5] = 5e-324  # subnormal
    d, e = ozaki.split(X, 8, per="row", pad=(1, 1))
    D = d.double().numpy()
    rec = sum(D[s] * 2.0 ** (-7 * s) for s in range(8))
    for r in range(4):
        got = np.ldexp(rec[r], e[r] - 6)
        assert (np.abs(got - X[r].numpy()) <= np.ldexp(1.0, e[r] - 56)).all(), r
    assert not D[:, 3].any() and e[3] == 0


def _bit_patterns(rng, shape):
    """Finite fp64 from random bit patterns: every exponent, sign and
    mantissa, with a third of the columns subnormal or zero."""
    bits = rng.integers(0, 2**63, shape, dtype=np.uint64)
    bits[:, ::3] &= ~np.uint64(0x7FF0000000000000)
    X = bits.view(np.float64).copy()
    X[~np.isfinite(X)] = 1.0
    X[::2] *= -1
    return X


def _ties(rng, k):
    """Values on the digit grid of a row maximum just under 1, many of them
    exactly half-way: every round-half-even branch of the digit chain."""
    T = rng.integers(-(2**20), 2**20, (40, 300)).astype(np.float64)
    T += rng.choice([0.0, 0.5, -0.5, 0.25], T.shape)
    T *= 2.0 ** (-7 * (k - 1) - 14)
    T[:, 0] = 1.0 - 2.0**-52
    return T


@pytest.mark.parametrize("k", range(1, 13))
def test_split_from_bits_equals_split(k):
    """The device split's arithmetic (#123), op for op on the host: the same
    digits and exponents as `split`, from the raw bits, for every k."""
    rng = np.random.default_rng(k)
    cases = [
        rng.standard_normal((50, 300)),
        rng.standard_normal((30, 129)) * 10.0 ** rng.uniform(-40, 40, (30, 129)),
        rng.standard_normal((8, 70)) * 1e300,
        rng.standard_normal((8, 70)) * 1e-300,
        _bit_patterns(rng, (40, 200)),
        _ties(rng, k),
        np.array([[0.0, -0.0, 0.0], [-0.0, 0.0, 0.0]]),
    ]
    for X in cases:
        d, e = ozaki.split(torch.from_numpy(X), k, per="row", pad=(1, 1))
        D, e2 = ozaki.split_from_bits(X, k)
        assert np.array_equal(D, d.float().numpy()) and np.array_equal(e2, e)


def test_split_from_bits_subnormal_row_maximum_differs():
    """A row whose maximum is subnormal: the exponent field is 0, so the
    device route leaves it to the host split (see `_oz_device_split`)."""
    X = np.full((1, 4), 1e-310)
    assert ozaki.split_from_bits(X, 4)[1][0] == 0
    assert ozaki.split(torch.from_numpy(X), 4, per="row")[1][0] != 0


@pytest.mark.parametrize("bad", [0, 13, 2.0, True, "8"])
def test_slices_validated(bad):
    with pytest.raises((ValueError, TypeError)):
        ozaki.check_slices(bad)


# ── schedule and plan ────────────────────────────────────────────────────────


@pytest.mark.parametrize("dp", [1, 2])
@pytest.mark.parametrize("kt", [1, 7, 8, 31, 32, 33, 66, 100, 330])
@pytest.mark.parametrize("d", [0, 1, 4, 5, 6, 7, 11])
def test_diag_groups_cover_each_tile_once(kt, d, dp):
    """Every (pair, K tile) of diagonal d is in exactly one group, and every
    group holds at most GROUP_TILES K tiles (exact in fp32), in both
    schedules (#192)."""
    groups = ozaki.diag_groups(kt, d, dp)
    flat = [(s, t, k0 + i) for g in groups for s, t, k0, n in g for i in range(n)]
    assert sorted(flat) == [(s, d - s, j) for s in range(d + 1) for j in range(kt)]
    assert all(0 < sum(n for *_, n in g) <= ozaki.GROUP_TILES for g in groups)
    if kt < ozaki.GROUP_TILES:  # whole pairs, as many as fit; both schedules
        assert flat == [(s, d - s, j) for s in range(d + 1) for j in range(kt)]
        per = ozaki.GROUP_TILES // kt
        assert all(len(g) == per for g in groups[:-1]) and all(
            n == kt for g in groups for *_, n in g
        )
        assert groups == ozaki.diag_groups(kt, d, 3 - dp)
    elif dp == 1:  # one pair per group, full groups then the remainder
        assert flat == [(s, d - s, j) for s in range(d + 1) for j in range(kt)]
        assert all(len(g) == 1 for g in groups)
        assert len(groups) == (d + 1) * -(-kt // ozaki.GROUP_TILES)
    else:  # the pass schedule: pass_tiles(d) K tiles of every pair, in K order
        w = ozaki.pass_tiles(d)
        assert w == ozaki.GROUP_TILES // (d + 1) and (d + 1) * w <= ozaki.GROUP_TILES
        assert len(groups) == -(-kt // w)
        for i, g in enumerate(groups):
            assert g == [(s, d - s, i * w, min(w, kt - i * w)) for s in range(d + 1)]


def test_group_bound_is_exact_in_fp32():
    # Every partial sum of a group is an integer of at most 24 bits.
    assert ozaki.GROUP_TERMS * (2 ** (ozaki.SLICE_BITS - 1)) ** 2 <= 2**24
    assert ozaki.GROUP_TILES * ozaki.TILE_K == ozaki.GROUP_TERMS


def test_schedule_order_and_scales():
    sch = ozaki.schedule(4, 3)
    assert [dd for dd, _, _ in sch] == [3, 2, 1, 0]  # smallest first
    assert [sc for _, sc, _ in sch] == [1.0, 128.0, 16384.0, 2097152.0]
    assert ozaki.n_products(8) == 36 and ozaki.exponent_offset(8) == -61


# ── the accumulation schedule (#192) ─────────────────────────────────────────


def _schedule_0_20_0(slices, kt):
    """`ozaki.schedule` as trnblas 0.20.0 shipped it (frozen copy)."""

    def diag_groups(kt, d):
        if kt >= 32:
            return [
                [(s, d - s, k0, min(32, kt - k0))] for s in range(d + 1) for k0 in range(0, kt, 32)
            ]
        per = 32 // kt
        pairs = [(s, d - s) for s in range(d + 1)]
        return [[(s, t, 0, kt) for s, t in pairs[i : i + per]] for i in range(0, d + 1, per)]

    return [
        (d, float(2 ** (7 * (slices - 1 - d))), diag_groups(kt, d))
        for d in range(slices - 1, -1, -1)
    ]


@pytest.mark.parametrize("k", range(1, 13))
def test_schedule_switch_1_is_the_0_20_0_schedule(k):
    """TRNBLAS_OZAKI_DIAG_PASS=1 is the 0.20.0 schedule at every kt, and the
    pass schedule is too below 32 K tiles."""
    for kt in [*range(1, 70), 100, 167, 330]:
        old = _schedule_0_20_0(k, kt)
        assert ozaki.schedule(k, kt, 1) == old
        if kt < ozaki.GROUP_TILES:
            assert ozaki.schedule(k, kt, 2) == old
        else:
            assert ozaki.schedule(k, kt, 2) != old or k == 1


def _digits(seed, k, kt, x):
    rng = np.random.default_rng(seed)
    d = rng.integers(-64, 65, (k, kt * 128, x)).astype(np.float32)
    return torch.from_numpy(d).to(torch.bfloat16)


# sha256 of `reference_from_digits` (hi, lo) bytes as computed by trnblas
# 0.20.0, for digits from `_digits(seed, ...)` / `_digits(seed + 100, ...)`.
_GOLDEN_0_20_0 = {
    (1, 8, 3, 130, 70): "c424f8fdd9930cc8ea8acd38fac62ca18caefb3197235727adf58b39bdf1dde5",
    (2, 8, 33, 128, 64): "14b75a7cf4f7b6b8a19c475de0dddef72215089a689ff7275cc92b35b22f7c1a",
    (3, 3, 70, 128, 20): "43e1ff8628ea0533d10e66777290df6c9b4b99739fde5e013ca68d48c904d40d",
    (4, 7, 64, 128, 40): "8a302e02b5f35f722faaafc9e9318f9ea595514d088d996bd0a96705188d6d6b",
    (5, 8, 100, 64, 64): "d184913097145556e47482fada07b3529abdf227f94864a8df6219b215f6b64c",
    (6, 12, 40, 128, 16): "a7cfd17252cf9c712f0bc6bf66ce2b8a87f541e139297dc047dcceddff919567",
}


@pytest.mark.parametrize("case", sorted(_GOLDEN_0_20_0), ids=lambda c: "x".join(map(str, c)))
def test_reference_switch_1_matches_0_20_0_bits(case, monkeypatch):
    """The host reference under TRNBLAS_OZAKI_DIAG_PASS=1 is 0.20.0's, bit for
    bit; under the default pass schedule it differs exactly at kt >= 32."""
    import hashlib

    seed, k, kt, m, n = case
    at, b = _digits(seed, k, kt, m), _digits(seed + 100, k, kt, n)

    def digest(**kw):
        return hashlib.sha256(ozaki.reference_from_digits(at, b, **kw).tobytes()).hexdigest()

    monkeypatch.setenv(ozaki.DIAG_PASS_ENV, "1")
    assert digest() == _GOLDEN_0_20_0[case] == digest(diag_pass=1)
    monkeypatch.delenv(ozaki.DIAG_PASS_ENV)
    assert (digest() == _GOLDEN_0_20_0[case]) == (kt < ozaki.GROUP_TILES)
    assert digest() == digest(diag_pass=2)


def test_pass_schedule_group_counts():
    """394 groups (TwoSum evictions per output tile) at the DF-SCF K call of
    alkane20 (8 slices, 330 K tiles), against 396 in 0.20.0; 201 against 216
    at alkane40 (167 K tiles); and the count sum_d ceil(kt / (32 // (d+1)))."""
    assert ozaki.n_groups(8, 330, 2) == 394 and ozaki.n_groups(8, 330, 1) == 396
    assert ozaki.n_groups(8, 167, 2) == 201 and ozaki.n_groups(8, 167, 1) == 216
    for k in range(1, 13):
        for kt in (32, 33, 64, 100, 330):
            want = sum(-(-kt // (32 // (d + 1))) for d in range(k))
            assert ozaki.n_groups(k, kt) == ozaki.n_groups(k, kt, 2) == want


def test_diag_passes_pair_the_diagonals():
    assert ozaki.diag_passes(8) == [(7, 6), (5, 4), (3, 2), (1, 0)]
    assert ozaki.diag_passes(7) == [(6, 5), (4, 3), (2, 1), (0,)]  # odd: (0,) alone
    assert ozaki.diag_passes(1) == [(0,)] and ozaki.diag_passes(2) == [(1, 0)]
    for k in range(1, 13):
        assert sorted(d for p in ozaki.diag_passes(k) for d in p) == list(range(k))
    # slice reads per output tile: A_0..A_D and B_0..B_D per pass
    assert sum(2 * (p[0] + 1) for p in ozaki.diag_passes(8)) == 40 == 72 - 32


def test_fold_passes():
    """The (hi, lo) accumulators (#192): one chain of single diagonals for the
    0.20.0 schedule and below 32 K tiles, `diag_passes` for the pass
    schedule; 2 merge TwoSums per two-diagonal pass."""
    for k in range(1, 13):
        single = [(d,) for d in range(k - 1, -1, -1)]
        for kt in (1, 7, 31, 32, 330):
            assert ozaki.fold_passes(k, kt, 1) == single
            want = ozaki.diag_passes(k) if kt >= ozaki.GROUP_TILES else single
            assert ozaki.fold_passes(k, kt, 2) == ozaki.fold_passes(k, kt) == want
            assert ozaki.n_merges(k, kt, 1) == 0
            assert ozaki.n_merges(k, kt, 2) == (2 * (k // 2) if kt >= ozaki.GROUP_TILES else 0)
    assert ozaki.n_merges(8, 330) == 8 and ozaki.n_merges(7, 330) == 6


@pytest.mark.parametrize("k", [1, 2, 3, 7, 8, 12])
@pytest.mark.parametrize("kt", [32, 33, 40, 64, 167, 330])
def test_pass_schedule_fold_order(k, kt):
    """The pass schedule (#192): `schedule` lists each diagonal's groups in K
    order (`diag_groups`); `pass_schedule`, the kernel's walk, interleaves
    the two diagonals of each `diag_passes` pass by the K tile their groups
    end at, the larger diagonal first on a tie, without reordering either
    diagonal's groups; every (pair, K tile) is covered once overall."""
    sch = ozaki.schedule(k, kt, 2)
    assert [d for d, _, _ in sch] == list(range(k - 1, -1, -1))
    groups = {d: gs for d, _, gs in sch}
    passes = ozaki.pass_schedule(k, kt)
    assert [p for p, _ in passes] == ozaki.diag_passes(k) == ozaki.fold_passes(k, kt, 2)
    seq = []
    for diags, order in passes:
        keys = []
        for d, scale, g in order:
            assert d in diags and scale == 2.0 ** (7 * (k - 1 - d))
            k0, n = g[0][2], g[0][3]
            assert g == [(s, d - s, k0, n) for s in range(d + 1)]
            assert (d + 1) * n <= ozaki.GROUP_TILES
            keys.append((k0 + n, diags.index(d)))
        assert keys == sorted(keys) and len(set(keys)) == len(keys)
        for d in diags:  # each diagonal's groups in K order, as `schedule`
            assert [g for dd, _, g in order if dd == d] == groups[d] == ozaki.diag_groups(kt, d)
        seq += order
    cover = sorted((s, t, k0 + i) for _, _, g in seq for s, t, k0, n in g for i in range(n))
    assert cover == sorted((s, d - s, j) for d in range(k) for s in range(d + 1) for j in range(kt))


def _walk(at, b, reverse=False):
    """The kernel's pass walk on the host, as `dispatch._oz_passes`: groups in
    `pass_schedule` order (with `reverse`, all of a pass's second diagonal
    before its first), each diagonal into its own (hi, lo) of the pass, the
    second merged into the first at the end of the pass."""
    k, Kp, _ = at.shape
    A, B = at.to(torch.float64).numpy(), b.to(torch.float64).numpy()
    z = np.zeros((at.shape[2], b.shape[2]), np.float32)
    hi, lo = z, z
    for diags, order in ozaki.pass_schedule(k, Kp // ozaki.TILE_K):
        acc = [(hi, lo)] + [(z, z)] * (len(diags) - 1)
        if reverse:
            order = sorted(order, key=lambda o: (-diags.index(o[0]), o[2][0][2]))
        for d, scale, g in order:
            G = sum(A[s, k0 * 128 : (k0 + n) * 128].T @ B[t, k0 * 128 : (k0 + n) * 128]
                    for s, t, k0, n in g)  # fmt: skip
            i = diags.index(d)
            acc[i] = ozaki._two_sum32(*acc[i], (G * scale).astype(np.float32))
        hi, lo = acc[0]
        if len(acc) > 1:
            h2, l2 = acc[1]
            hi, lo = ozaki._two_sum32(hi, lo, h2)
            hi, lo = ozaki._two_sum32(hi, lo, l2)
    return np.stack([hi, lo])


@pytest.mark.parametrize("k,kt", [(8, 33), (7, 40), (3, 64), (2, 32), (1, 35), (12, 34)])
def test_pass_walk_matches_the_reference(k, kt):
    """The kernel's interleaved walk with one (hi, lo) per diagonal of a pass
    gives the reference's bits, and so does any other interleaving: the bits
    are fixed by the groups and `fold_passes` alone."""
    at, b = _digits(40 + k, k, kt, 128), _digits(140 + k, k, kt, 24)
    ref = ozaki.reference_from_digits(at, b, 2)
    for reverse in (False, True):
        assert np.array_equal(_walk(at, b, reverse).view(np.uint32), ref.view(np.uint32))


def test_pass_schedule_fold_order_at_k_a20():
    """The interleaving spelled out at (8, 330): (7, 6) evict together every 4
    K tiles; (5, 4) at 5, 6, 10, 12, ...; the last groups of each pass end at
    tile 330, the larger diagonal first."""
    (p76, o76), (p54, o54), (p32, o32), (p10, o10) = ozaki.pass_schedule(8, 330)
    head = [(d, g[0][2], g[0][3]) for d, _, g in o76[:4]]
    assert head == [(7, 0, 4), (6, 0, 4), (7, 4, 4), (6, 4, 4)]
    ends = [(g[0][2] + g[0][3], d) for d, _, g in o54[:11]]
    assert ends == [
        (5, 5), (6, 4), (10, 5), (12, 4), (15, 5), (18, 4),
        (20, 5), (24, 4), (25, 5), (30, 5), (30, 4),
    ]  # fmt: skip
    for order, diags in ((o76, p76), (o54, p54), (o32, p32), (o10, p10)):
        assert [d for d, _, g in order if g[0][2] + g[0][3] == 330] == list(diags)
    assert [len(o) for o in (o76, o54, o32, o10)] == [166, 121, 75, 32]


@pytest.mark.parametrize(
    "value,want",
    [(None, 2), ("", 2), ("1", 1), (" 2 ", 2), (1, 1), (2, 2), (np.int64(1), 1)],
)
def test_resolve_diag_pass(value, want, monkeypatch):
    monkeypatch.delenv(ozaki.DIAG_PASS_ENV, raising=False)
    if value is None:
        assert ozaki.resolve_diag_pass() == want == ozaki.DEFAULT_DIAG_PASS
        return
    if isinstance(value, str):
        monkeypatch.setenv(ozaki.DIAG_PASS_ENV, value)
        assert ozaki.resolve_diag_pass() == want
        assert ozaki.resolve_diag_pass(3 - want) == 3 - want  # an argument wins
    else:
        assert ozaki.resolve_diag_pass(value) == want


@pytest.mark.parametrize("bad", ["0", "3", "two", "true", 0, 3, 2.0, True])
def test_resolve_diag_pass_rejects(bad, monkeypatch):
    if isinstance(bad, str):
        monkeypatch.setenv(ozaki.DIAG_PASS_ENV, bad)
        bad = None
    with pytest.raises(ValueError, match=ozaki.DIAG_PASS_ENV):
        ozaki.resolve_diag_pass(bad)


def test_diag_pass_env_is_read_at_each_call(monkeypatch):
    """TRNBLAS_OZAKI_DIAG_PASS is read at each call by the reference (and by
    the kernel route, `test_native_dispatch.py`)."""
    A, B = _inputs(70, 4200, 50, seed=11)
    one, two = (
        ozaki.reference_gemm(A, B, 8, diag_pass=1),
        ozaki.reference_gemm(A, B, 8, diag_pass=2),
    )
    assert not torch.equal(one, two)
    for v, want in (("1", one), ("2", two), ("1", one), ("", two)):
        monkeypatch.setenv(ozaki.DIAG_PASS_ENV, v)
        assert torch.equal(ozaki.reference_gemm(A, B, 8), want)


@pytest.mark.parametrize(
    "shape,dist",
    [
        ((130, 4100, 7), "normal"),
        ((200, 9000, 31), "normal"),
        ((64, 12000, 48), "normal"),
        ((96, 8200, 40), "logu4"),
    ],
)
@pytest.mark.parametrize("k,tol", [(6, 2e-11), (7, 2e-13), (8, 1.5e-15), (10, 1.5e-15)])
def test_pass_schedule_accuracy_class(shape, dist, k, tol):
    """Same fp64-class accuracy under both schedules at K >= 4096 (#192): the
    error against an independent near-exact reference stays within the
    bound, and within a small factor of the 0.20.0 schedule's error."""
    A, B = _inputs(*shape, dist=dist, seed=sum(shape) + k)
    e1 = _max_cw(ozaki.reference_gemm(A, B, k, diag_pass=1), A, B)
    e2 = _max_cw(ozaki.reference_gemm(A, B, k, diag_pass=2), A, B)
    if dist == "logu4":  # per-row/column scaling: wide-range data needs more slices
        tol = {6: 1e-8, 7: 1e-10, 8: 1e-12, 10: 1e-14}[k]
    assert e1 <= tol and e2 <= tol, (e1, e2)
    assert e2 <= 2 * e1 + 1e-17 and e1 <= 2 * e2 + 1e-17, (e1, e2)


@pytest.mark.parametrize("case", ["gram", "positive"])
@pytest.mark.parametrize("K", [8200, 20000])
def test_pass_schedule_accuracy_without_cancellation(case, K):
    """Long K with no cancellation (a Gram matrix's diagonal, positive data),
    where the double-fp32 (hi, lo) sets the error: the pass schedule is at or
    below the 0.20.0 error (its second accumulator; one (hi, lo) for both
    diagonals of a pass was 2-3.5x above it here), and both near the
    double-fp32 floor 2^-48 = 3.6e-15. (Host fp64 is no bound here: its
    error depends on the BLAS's summation order, 2e-16 to 1e-14.)"""
    rng = np.random.default_rng(K + len(case))
    if case == "gram":
        Y = torch.from_numpy(rng.standard_normal((K, 64)))
        A, B = Y.mT, Y
    else:
        A = torch.from_numpy(np.abs(rng.standard_normal((48, K))))
        B = torch.from_numpy(np.abs(rng.standard_normal((K, 40))))
    e1 = _max_cw(ozaki.reference_gemm(A, B, 8, diag_pass=1), A, B)
    e2 = _max_cw(ozaki.reference_gemm(A, B, 8, diag_pass=2), A, B)
    assert e2 <= e1 <= 5e-15, (e1, e2)


def test_pass_schedule_is_bitwise_invariant_to_blocking():
    """The schedule depends on (slices, kt) only: M and N launch blocks give
    the same bits under the pass schedule at K >= 4096."""
    A, B = _inputs(700, 4300, 600, seed=17)
    C = ozaki.reference_gemm(A, B, 4, diag_pass=2)
    assert torch.equal(ozaki.reference_gemm(A, B, 4, max_m=256, max_n=200, diag_pass=2), C)


@pytest.mark.parametrize(
    "Mp,Kp,N,k,limit",
    [
        (4096, 4096, 4096, 8, ozaki.BLOCK_BYTES),
        (16384, 16384, 241, 8, ozaki.BLOCK_BYTES),
        (3328, 8448, 241, 8, ozaki.BLOCK_BYTES),
        (1024, 2048, 3000, 8, 1 << 22),
        (256, 1 << 20, 64, 10, 1 << 26),
    ],
)
def test_plan_respects_launch_limit(Mp, Kp, N, k, limit):
    mbs, kbs, nbs = ozaki.plan(Mp, Kp, N, k, limit)
    for blocks, D in ((mbs, Mp), (kbs, Kp), (nbs, N)):
        assert blocks[0][0] == 0 and sum(sz for _, sz in blocks) == D
        assert all(a + sa == b for (a, sa), (b, _) in zip(blocks, blocks[1:], strict=False))
    assert all(sz % 128 == 0 for _, sz in mbs + kbs)
    Mb, Kb, Nb = mbs[0][1], kbs[0][1], nbs[0][1]
    assert 2 * k * Kb * Mb <= limit and 2 * k * Kb * Nb <= limit and 8 * Mb * Nb <= limit
    assert Mb <= ozaki.LAUNCH_M and Nb <= ozaki.LAUNCH_N
    if limit == ozaki.BLOCK_BYTES and Mp * Kp * 2 * k <= limit:
        assert len(kbs) == 1
    assert all(sz == Mb for _, sz in mbs[:-1]) and all(sz == Nb for _, sz in nbs[:-1])


def test_launch_caps_are_bitwise_invariant():
    A, B = _inputs(700, 900, 600, seed=7)
    C = ozaki.reference_gemm(A, B, 4)
    assert len(ozaki.plan(768, 1024, 600, 4, max_m=256, max_n=200)[0]) == 3
    assert torch.equal(ozaki.reference_gemm(A, B, 4, max_m=256, max_n=200), C)


# ── the kernel arithmetic on the host ───────────────────────────────────────


@pytest.mark.parametrize(
    "shape", [(64, 64, 64), (37, 300, 53), (130, 4100, 7), (200, 9000, 31), (1, 1, 1)]
)
@pytest.mark.parametrize("k,tol", [(6, 2e-11), (7, 2e-13), (8, 1.5e-15)])
def test_reference_accuracy(shape, k, tol):
    A, B = _inputs(*shape)
    C = ozaki.reference_gemm(A, B, k)
    assert C.dtype == torch.float64 and C.shape == (shape[0], shape[2])
    assert _max_cw(C, A, B) <= tol


def test_reference_accuracy_wide_range():
    A, B = _inputs(64, 2000, 48, dist="logu4")
    host = _max_cw(A @ B, A, B)
    assert _max_cw(ozaki.reference_gemm(A, B, 10), A, B) <= max(4 * host, 4e-15)
    assert _max_cw(ozaki.reference_gemm(A, B, 8), A, B) <= 1e-12


def test_reference_k1_is_exact_integer_product():
    rng = np.random.default_rng(3)
    A = torch.from_numpy(rng.integers(-63, 64, (40, 5000)).astype(np.float64) * 2.0**-6)
    B = torch.from_numpy(rng.integers(-63, 64, (5000, 30)).astype(np.float64))
    A[:, 0] = 63 * 2.0**-6  # same row exponent everywhere: digits are A * 2^6 exactly
    B[0] = 63
    assert torch.equal(ozaki.reference_gemm(A, B, 1), A @ B)


def test_reference_independent_of_layout():
    A, B = _inputs(150, 700, 90, seed=1)
    C = ozaki.reference_gemm(A, B, 8)
    At = A.T.contiguous().T  # transposed views split in their own layout
    Bt = B.T.contiguous().T
    assert torch.equal(ozaki.reference_gemm(At, B, 8), C)
    assert torch.equal(ozaki.reference_gemm(A, Bt, 8), C)
    assert torch.equal(ozaki.reference_gemm(At, Bt, 8), C)


def test_reference_mn_blocking_is_bitwise_invariant():
    A, B = _inputs(2300, 500, 1500, seed=2)
    C = ozaki.reference_gemm(A, B, 3)
    limit = 2 * 3 * 512 * 1024  # K whole, M and N in blocks
    mbs, kbs, nbs = ozaki.plan(2304, 512, 1500, 3, limit)
    assert len(mbs) > 1 and len(nbs) > 1 and len(kbs) == 1
    assert torch.equal(ozaki.reference_gemm(A, B, 3, limit=limit), C)


def test_reference_k_blocking_stays_accurate():
    A, B = _inputs(40, 3000, 20, seed=4)
    limit = 2 * 8 * 128 * 1024  # K blocks of 128 rows
    assert len(ozaki.plan(128, 3072, 20, 8, limit)[1]) > 1
    assert _max_cw(ozaki.reference_gemm(A, B, 8, limit=limit), A, B) <= 1.5e-15


def test_reference_from_digits_rejects_unpadded_k():
    with pytest.raises(ValueError):
        ozaki.reference_from_digits(
            torch.zeros(2, 100, 128, dtype=torch.bfloat16),
            torch.zeros(2, 100, 4, dtype=torch.bfloat16),
        )


# ── gemm_fp64 ────────────────────────────────────────────────────────────────


@pytest.fixture
def host_route(monkeypatch):
    monkeypatch.setattr(dispatch, "_dispatch_path", "cpu")
    monkeypatch.setattr(dispatch, "_USE_SIMULATOR", False)
    monkeypatch.setattr(dispatch, "_REQUIRE_NKI", False)


@pytest.mark.parametrize("backend", ["auto", "pytorch"])
def test_gemm_fp64_off_device_is_host_fp64(host_route, backend):
    prev = trnblas.get_backend()
    trnblas.set_backend(backend)
    try:
        A, B = _inputs(33, 70, 21)
        assert torch.equal(trnblas.gemm_fp64(A, B), A @ B)
        assert torch.equal(
            trnblas.gemm_fp64(A.float(), B.float()), A.float().double() @ B.float().double()
        )
        # op(X) is a transposed view, and a BLAS may sum a transposed operand
        # in another order (MKL on Linux does; Accelerate happens not to), so
        # the bitwise reference is the same host matmul on the same views.
        At, Bt = A.T.contiguous(), B.T.contiguous()
        out = trnblas.gemm_fp64(At, B, transA=True)
        assert torch.equal(out, At.mT @ B)
        torch.testing.assert_close(out, A @ B, rtol=1e-12, atol=1e-12)
        out = trnblas.gemm_fp64(A, Bt, transB="T")
        assert torch.equal(out, A @ Bt.mT)
        torch.testing.assert_close(out, A @ B, rtol=1e-12, atol=1e-12)
    finally:
        trnblas.set_backend(prev)


def test_gemm_fp64_off_device_require_nki_raises(host_route, monkeypatch):
    monkeypatch.setattr(dispatch, "_REQUIRE_NKI", True)
    monkeypatch.setattr(dispatch, "HAS_NKI", True)
    A, B = _inputs(8, 8, 8)
    with pytest.raises(RuntimeError, match="native"):
        trnblas.gemm_fp64(A, B)


@pytest.mark.parametrize(
    "A,B,exc",
    [
        (torch.ones(3), torch.ones(3, 2), ValueError),
        (torch.ones(3, 4), torch.ones(5, 2), ValueError),
        (torch.ones(2, 2, 2), torch.ones(2, 2), ValueError),
        (torch.ones(3, 4, dtype=torch.int64), torch.ones(4, 2), TypeError),
        (torch.ones(3, 4, dtype=torch.complex128), torch.ones(4, 2), TypeError),
    ],
)
def test_gemm_fp64_rejects_bad_operands(A, B, exc):
    with pytest.raises(exc):
        trnblas.gemm_fp64(A, B)


def test_gemm_fp64_rejects_bad_slices():
    A = torch.ones(2, 2, dtype=torch.float64)
    with pytest.raises(ValueError):
        trnblas.gemm_fp64(A, A, slices=0)
    with pytest.raises(TypeError):
        trnblas.gemm_fp64(A, A, slices=8.0)


@pytest.fixture
def native_reference(monkeypatch):
    """Native path on CPU: the `ozaki_gemm` op is the host reference of the
    kernel and the device-split ops are their CPU twins, so gemm_fp64 runs
    its whole device route (raw-bit uploads, device split, on-device
    transposes, blocks, combine) and must match reference_gemm bit for bit.
    The list records the `ozaki_gemm` launches; `.split` the split ops."""

    class Calls(list):
        split: list
        combine: list
        storages: list

    calls = Calls()
    storages: list = []

    def op(at, b):
        calls.append((tuple(at.shape), tuple(b.shape), at.is_contiguous(), b.is_contiguous()))
        storages.append((at.untyped_storage().data_ptr(), b.untyped_storage().data_ptr()))
        return torch.from_numpy(ozaki.reference_from_digits(at, b))

    monkeypatch.setattr(dispatch, "HAS_NKI", True)
    monkeypatch.setattr(dispatch, "_REQUIRE_NKI", True)
    monkeypatch.setattr(dispatch, "_USE_SIMULATOR", False)
    monkeypatch.setattr(dispatch, "_dispatch_path", "native")
    monkeypatch.setattr(dispatch, "_NEURON_DEVICE", "cpu")
    split_calls: list = []
    ops = {"ozaki_gemm": op}
    for name, fn in device_split_ops().items():

        def rec(*a, _n=name, _f=fn):
            split_calls.append(_n)
            return _f(*a)

        ops[name] = rec
    monkeypatch.setattr(dispatch, "_native_ops", ops)
    for name in ("_ozaki_gemm_kernel", *DEVICE_SPLIT_KERNELS):
        monkeypatch.setattr(dispatch, name, object(), raising=False)
    monkeypatch.setattr(dispatch, "_OZ_DEVICE_SPLIT", True)
    monkeypatch.setattr(dispatch, "_OZ_DEVICE_COMBINE", True)
    monkeypatch.setattr(dispatch, "_OZ_COMBINE_STRICT", True)  # a combine bug fails the test
    monkeypatch.setattr(dispatch, "_oz_combine_failed", set())
    monkeypatch.delenv("TRNBLAS_OZAKI_COMBINE_COLS", raising=False)
    # the 0.19 blocking (launches of at most LAUNCH_N columns cut from one
    # restacked copy); the launch views (#178) have tests of their own
    monkeypatch.setattr(dispatch, "_OZ_LAUNCH_VIEWS", False)
    combine_calls: list = []

    def ff_bits(name, *ts, simulate=False):
        assert name == "_fp64_ff_bits_kernel" and not simulate
        combine_calls.append(tuple(ts[0].shape))
        return torch.from_numpy(fp64.ff_bits_kernel_reference(*ts))

    monkeypatch.setattr(fp64_kernels, "call", ff_bits)
    calls.split = split_calls
    calls.combine = combine_calls
    calls.storages = storages
    return calls


@pytest.mark.parametrize("transA,transB", [(False, False), (True, False), (False, True)])
def test_gemm_fp64_native_route_matches_reference(native_reference, transA, transB):
    A, B = _inputs(200, 333, 77, seed=5)
    a = A.T.contiguous() if transA else A
    b = B.T.contiguous() if transB else B
    C = trnblas.gemm_fp64(a, b, slices=7, transA=transA, transB=transB)
    assert torch.equal(C, ozaki.reference_gemm(A, B, 7))
    ((sa, sb, ca, cb),) = native_reference
    # N = 77 < SWAP_N: one launch of C^T = B^T A^T, B's slices first
    assert sa == (7, 384, 128) and sb == (7, 384, 200) and ca and cb


def test_gemm_fp64_native_route_wide_n_not_swapped(native_reference):
    A, B = _inputs(130, 200, 600, seed=8)
    assert torch.equal(trnblas.gemm_fp64(A, B, slices=3), ozaki.reference_gemm(A, B, 3))
    ((sa, sb, _, _),) = native_reference
    assert sa == (3, 256, 256) and sb == (3, 256, 600)


def test_gemm_fp64_native_route_nonfinite_takes_host(native_reference):
    A, B = _inputs(10, 20, 5)
    A[3, 4] = float("nan")
    B[0, 0] = float("inf")
    C = trnblas.gemm_fp64(A, B)
    assert torch.equal(torch.isnan(C), torch.isnan(A @ B))
    assert not native_reference


def test_gemm_fp64_native_route_empty(native_reference):
    assert trnblas.gemm_fp64(torch.ones(0, 3), torch.ones(3, 4)).shape == (0, 4)
    assert torch.equal(
        trnblas.gemm_fp64(torch.ones(2, 0), torch.ones(0, 4)),
        torch.zeros(2, 4, dtype=torch.float64),
    )
    assert not native_reference


# ── matrix-vector placement (#174) ───────────────────────────────────────────

# (M, K, N, transA, transB): a column (N = 1) and a row (M = 1) result, a dot
# product, tiny K, and transposed operands; the d / J products of the DF-SCF
# J build (#173) are (w, npair) @ (npair, 1) with A a transposed view and
# (npair, w) @ (w, 1).
VECTOR_CASES = [
    (300, 777, 1, False, False),
    (1, 777, 260, False, False),
    (1, 500, 1, False, False),
    (90, 1, 1, False, False),
    (1, 3, 40, False, False),
    (200, 650, 1, True, False),
    (1, 650, 130, False, True),
    (1, 400, 150, True, True),
]


def _vector_operands(M, K, N, transA, transB, seed=0):
    A, B = _inputs(M, K, N, seed=seed)
    a = A.T.contiguous() if transA else A
    b = B.T.contiguous() if transB else B
    return A, B, a, b


@pytest.mark.parametrize("M,K,N,transA,transB", VECTOR_CASES)
def test_vector_products_are_placed_on_the_host(native_reference, M, K, N, transA, transB):
    """min(M, N) == 1 with host operands: host fp64, no kernel launch, no
    split; bitwise the host matmul on the same views (`vector="host"`, the
    default)."""
    A, B, a, b = _vector_operands(M, K, N, transA, transB, seed=M + N)
    C = trnblas.gemm_fp64(a, b, transA=transA, transB=transB)
    opa = a.mT if transA else a
    opb = b.mT if transB else b
    assert C.dtype == torch.float64 and C.shape == (M, N) and C.device.type == "cpu"
    assert torch.equal(C, torch.matmul(opa, opb))
    torch.testing.assert_close(C, A @ B, rtol=1e-13, atol=1e-13)
    assert not native_reference and not native_reference.split and not native_reference.combine


@pytest.mark.parametrize("M,K,N,transA,transB", VECTOR_CASES)
def test_vector_products_ozaki_route_unchanged(native_reference, M, K, N, transA, transB):
    """`vector="ozaki"` keeps the 0.18 route: the device split, the slice
    products and the combine, bitwise `reference_gemm`, fp64-accurate."""
    A, B, a, b = _vector_operands(M, K, N, transA, transB, seed=M + N)
    C = trnblas.gemm_fp64(a, b, slices=8, transA=transA, transB=transB, vector="ozaki")
    assert torch.equal(C, ozaki.reference_gemm(A, B, 8))
    assert native_reference and native_reference.split
    assert _max_cw(C, A, B) < 2e-15


def test_vector_route_long_k(native_reference):
    """A long K (the alkane20 J build's npair is 120295): host fp64 against
    an exactly rounded reference; the Ozaki route on a shorter K."""
    import math

    A, B = _inputs(7, 120295, 1, seed=3)
    C = trnblas.gemm_fp64(A, B)
    exact = torch.tensor(
        [[math.fsum((A[i] * B[:, 0]).tolist())] for i in range(7)], dtype=torch.float64
    )
    scale = A.abs() @ B.abs()
    assert ((C - exact).abs() / scale).max().item() < 1e-14
    assert not native_reference
    A, B = _inputs(5, 9000, 1, seed=4)
    C = trnblas.gemm_fp64(A, B, vector="ozaki")
    assert torch.equal(C, ozaki.reference_gemm(A, B, 8)) and native_reference


def test_vector_route_keeps_matrices_and_empties(native_reference):
    """min(M, N) > 1 takes the Ozaki route whatever `vector` is; empty
    products are unchanged; a float32 vector product returns float64."""
    A, B = _inputs(2, 300, 3, seed=6)
    for v in ("host", "ozaki", None):
        native_reference.clear()
        assert torch.equal(trnblas.gemm_fp64(A, B, vector=v), ozaki.reference_gemm(A, B, 8))
        assert len(native_reference) == 1
    native_reference.clear()
    assert trnblas.gemm_fp64(torch.ones(0, 3), torch.ones(3, 1)).shape == (0, 1)
    assert torch.equal(
        trnblas.gemm_fp64(torch.ones(1, 0), torch.ones(0, 1)),
        torch.zeros(1, 1, dtype=torch.float64),
    )
    A32, B32 = torch.randn(1, 50), torch.randn(50, 20)
    C = trnblas.gemm_fp64(A32, B32)
    assert C.dtype == torch.float64 and torch.equal(C, A32.double() @ B32.double())
    assert not native_reference


def test_vector_route_nonfinite(native_reference):
    A, B = _inputs(1, 40, 6, seed=7)
    A[0, 3] = float("nan")
    C = trnblas.gemm_fp64(A, B)
    assert torch.equal(C.isnan(), (A @ B).isnan()) and not native_reference


def test_vector_route_env_and_validation(native_reference, monkeypatch):
    """TRNBLAS_GEMM_FP64_VECTOR sets the default; the argument wins; bad
    values raise ValueError (also for matrices, before any work)."""
    A, B = _inputs(64, 200, 1, seed=8)
    monkeypatch.setenv("TRNBLAS_GEMM_FP64_VECTOR", "ozaki")
    assert torch.equal(trnblas.gemm_fp64(A, B), ozaki.reference_gemm(A, B, 8))
    assert len(native_reference) == 1
    assert torch.equal(trnblas.gemm_fp64(A, B, vector="host"), A @ B)
    assert len(native_reference) == 1
    monkeypatch.setenv("TRNBLAS_GEMM_FP64_VECTOR", " Host ")
    assert torch.equal(trnblas.gemm_fp64(A, B), A @ B) and len(native_reference) == 1
    monkeypatch.setenv("TRNBLAS_GEMM_FP64_VECTOR", "device")
    with pytest.raises(ValueError, match="TRNBLAS_GEMM_FP64_VECTOR"):
        trnblas.gemm_fp64(A, B)
    monkeypatch.delenv("TRNBLAS_GEMM_FP64_VECTOR")
    for bad in ("gemv", "", 1, True):
        with pytest.raises(ValueError, match="vector"):
            trnblas.gemm_fp64(A, B, vector=bad)
        with pytest.raises(ValueError, match="vector"):
            trnblas.gemm_fp64(A, A.T, vector=bad)
    assert len(native_reference) == 1


def test_vector_route_scheme_ozaki2(monkeypatch, native_reference):
    """The placement does not depend on `scheme`: an Ozaki II vector product
    of host operands is host fp64 too."""
    A, B = _inputs(1, 120, 30, seed=9)
    assert torch.equal(trnblas.gemm_fp64(A, B, scheme="ozaki2"), A @ B)
    assert not native_reference


def test_vector_route_off_device_unchanged(host_route):
    """Off the device gemm_fp64 was already host fp64: both settings agree."""
    A, B = _inputs(1, 70, 9, seed=10)
    assert torch.equal(trnblas.gemm_fp64(A, B), A @ B)
    assert torch.equal(trnblas.gemm_fp64(A, B, vector="ozaki"), A @ B)


# ── device split route (#123) ────────────────────────────────────────────────


@pytest.mark.parametrize(
    "transA,transB", [(False, False), (True, False), (False, True), (True, True)]
)
def test_device_split_route_splits_in_place(native_reference, transA, transB):
    """Each operand is split on the device in its own layout: per row for a
    row-major A or B^T, per column for A^T or a row-major B (the layouts of
    `split_a` / `split_b`, so the launches see the same K-major slices)."""
    A, B = _inputs(150, 260, 140, seed=11)
    a = A.T.contiguous() if transA else A
    b = B.T.contiguous() if transB else B
    C = trnblas.gemm_fp64(a, b, slices=5, transA=transA, transB=transB)
    assert torch.equal(C, ozaki.reference_gemm(A, B, 5))
    want_a = ["ozaki_emax_col", "ozaki_split_col"] if transA else ["ozaki_emax", "ozaki_split"]
    want_b = ["ozaki_emax", "ozaki_split"] if transB else ["ozaki_emax_col", "ozaki_split_col"]
    assert native_reference.split == want_a + want_b


def test_device_split_route_wide_range_and_ties(native_reference):
    rng = np.random.default_rng(12)
    A = torch.from_numpy(_ties(rng, 8)[:, :256])
    B = torch.from_numpy(rng.standard_normal((256, 90)) * 10.0 ** rng.uniform(-8, 8, (256, 90)))
    assert torch.equal(trnblas.gemm_fp64(A, B), ozaki.reference_gemm(A, B, 8))


def test_device_split_subnormal_maximum_takes_host_split(native_reference):
    A, B = _inputs(40, 60, 30, seed=13)
    A[7] = 1e-310  # a row whose maximum is subnormal
    C = trnblas.gemm_fp64(A, B, slices=6)
    assert torch.equal(C, ozaki.reference_gemm(A, B, 6))
    # A: exponent pass only (host split); B: the full device split
    assert native_reference.split == ["ozaki_emax", "ozaki_emax_col", "ozaki_split_col"]


def test_device_split_nonfinite_found_on_device(native_reference):
    A, B = _inputs(40, 60, 30, seed=14)
    B[5, 6] = float("-inf")
    C = trnblas.gemm_fp64(A, B)
    assert torch.equal(torch.isnan(C), torch.isnan(A @ B)) and torch.equal(
        C.isinf(), (A @ B).isinf()
    )
    assert not native_reference and native_reference.split[-1] == "ozaki_emax_col"


def test_device_split_off_uses_host_split(native_reference, monkeypatch):
    monkeypatch.setattr(dispatch, "_OZ_DEVICE_SPLIT", False)
    A, B = _inputs(40, 60, 30, seed=15)
    assert torch.equal(trnblas.gemm_fp64(A, B, slices=4), ozaki.reference_gemm(A, B, 4))
    assert not native_reference.split and native_reference


def test_device_split_oversize_operand_takes_host_split(native_reference, monkeypatch):
    monkeypatch.setattr(dispatch, "_OZ_RESIDENT_BYTES", 8 * 40 * 60 + 1)
    A, B = _inputs(40, 60, 30, seed=16)
    assert torch.equal(trnblas.gemm_fp64(A, B, slices=3), ozaki.reference_gemm(A, B, 3))
    assert "ozaki_split" not in native_reference.split


# ── split once (#184) ────────────────────────────────────────────────────────


def _gram_forms(Y):
    """(A, B, transA, transB, split ops of one split) of the products whose
    op(A) is op(B)^T on Y's storage: K = Y^T Y two ways (per column of Y),
    and Z Z^T for Z = Y^T row-major (per row of Z)."""
    Z = Y.mT.contiguous()
    col, row = ["ozaki_emax_col", "ozaki_split_col"], ["ozaki_emax", "ozaki_split"]
    return {
        "transA": (Y, Y, True, False, col),
        "view": (Y.mT, Y, False, False, col),
        "transB": (Z, Z, False, True, row),
    }


@pytest.mark.parametrize("form", ["transA", "view", "transB"])
@pytest.mark.parametrize("k", [3, 8])
def test_split_once_is_bitwise_the_two_splits(native_reference, monkeypatch, form, k):
    """K = Ym^T Ym (#173 item 5): B reuses A's split, one device split
    instead of two, and the result is bitwise that of splitting both."""
    Y, _ = _inputs(300, 140, 1, seed=31)
    A, B, ta, tb, one = _gram_forms(Y)[form]
    want = ozaki.reference_gemm(A.mT if ta else A, B.mT if tb else B, k)
    got = {}
    for once in (False, True):
        monkeypatch.setattr(dispatch, "_OZ_SPLIT_ONCE", once)
        native_reference.split.clear()
        got[once] = trnblas.gemm_fp64(A, B, slices=k, transA=ta, transB=tb)
        assert native_reference.split == (one if once else one + one)
    assert torch.equal(got[True], got[False])
    assert torch.equal(got[True], want)


@pytest.mark.parametrize("form", ["transA", "transB"])
def test_split_once_host_split(native_reference, monkeypatch, form):
    """With the device split off, `split_b` is skipped the same way."""
    monkeypatch.setattr(dispatch, "_OZ_DEVICE_SPLIT", False)
    Y, _ = _inputs(260, 130, 1, seed=32)
    A, B, ta, tb, _ = _gram_forms(Y)[form]
    real, n = ozaki.split, []

    def split(*a, **kw):
        n.append(kw.get("per"))
        return real(*a, **kw)

    monkeypatch.setattr(ozaki, "split", split)
    got = {}
    for once in (False, True):
        monkeypatch.setattr(dispatch, "_OZ_SPLIT_ONCE", once)
        n.clear()
        got[once] = trnblas.gemm_fp64(A, B, slices=6, transA=ta, transB=tb)
        assert len(n) == (1 if once else 2) and len(set(n)) == 1
    assert torch.equal(got[True], got[False])
    assert torch.equal(got[True], ozaki.reference_gemm(A.mT if ta else A, B.mT if tb else B, 6))


def test_split_once_only_for_the_same_split(native_reference):
    """Equal values in other storage, a different view of the same storage,
    or the same matrix split both ways (X @ X) still split twice."""
    Y, _ = _inputs(300, 140, 1, seed=33)
    X, _ = _inputs(140, 140, 1, seed=34)
    cases = [
        (Y.mT.contiguous(), Y),  # a copy of Y^T: other storage
        (Y[:, :100].mT, Y[:, :120]),  # same storage, other columns
        (Y[1:].mT, Y[:-1]),  # same storage, other offset
        (X, X),  # per row of X for A, per column for B
    ]
    for A, B in cases:
        native_reference.split.clear()
        C = trnblas.gemm_fp64(A, B, slices=4)
        assert torch.equal(C, ozaki.reference_gemm(A, B, 4))
        assert len(native_reference.split) == 4, native_reference.split


def test_split_views_match_split_a_and_b():
    """`_oz_split_views` reads the matrices `split_a` / `split_b` split, in
    their layouts (the device route's `one` follows it)."""
    Y, _ = _inputs(260, 130, 1, seed=35)
    for A, B in [(Y.mT, Y), (Y, Y.mT), (Y.mT.contiguous(), Y.mT.contiguous().mT)]:
        (Xa, pa, ka), (Xb, pb, kb) = dispatch._oz_split_views(A, B)
        da, db = ozaki.split_a(A, 3), ozaki.split_b(B, 3)
        assert (ka, kb) == (da.kmajor, db.kmajor)
        for X, per, d in ((Xa, pa, da), (Xb, pb, db)):
            dx, ex = ozaki.split(X.contiguous(), 3, per=per, pad=(ozaki.TILE_K, ozaki.TILE_K))
            assert torch.equal(dx.view(torch.int16), d.d.view(torch.int16))
            assert np.array_equal(ex, d.e)


# ── device combine (#125) ────────────────────────────────────────────────────


def test_ff_bits_kernel_reference_equals_ozaki_combine():
    """The CPU stand-in of `_fp64_ff_bits_kernel`, through
    `combine_bits_device`'s host logic (flags, host recombine of flagged
    rows), equals `ozaki.combine` bit for bit, incl. rows leaving the range."""
    rng = np.random.default_rng(3)
    R, N, M = 384, 300, 290
    hi = np.ldexp(np.round(rng.standard_normal((R, N)) * 2.0**30), rng.integers(0, 40, (R, N)))
    hi = hi.astype(np.float32)
    lo = np.round(hi.astype(np.float64) * rng.standard_normal((R, N)) * 2.0**-26)
    hilo = torch.from_numpy(np.stack([hi, lo.astype(np.float32)]))
    eA = rng.integers(-300, 300, R)
    eB = rng.integers(-300, 300, N)
    eA[5], eA[6] = 1000, -1000  # overflow and gradual underflow: flagged rows
    out = fp64.ff_bits_kernel_reference(
        hilo,
        np.pad(eA[:M] + ozaki.exponent_offset(8), (0, R - M)).astype(np.float32)[:, None],
        eB.astype(np.float32)[None, :],
    )
    flags = out[R:, : R // 128].T.reshape(-1)
    assert flags[5] == 1 and flags[6] == 1 and flags[:M].sum() == 2
    with np.errstate(all="ignore"):
        ref = ozaki.combine(hilo, eA, eB, 8, M, N)
        got = fp64_kernels_host_combine(hilo, eA, eB, 8, M, N, None)
    assert torch.equal(got.view(torch.int64), ref.view(torch.int64))


@pytest.mark.parametrize(
    "shape", [(200, 333, 77), (130, 200, 600), (300, 128, 1100), (1100, 64, 40)]
)
def test_device_combine_route_matches_reference(native_reference, shape, monkeypatch):
    """The combine on the device: bitwise `reference_gemm`, one combine per
    band of output rows over all N blocks (C^T bands for narrow N)."""
    monkeypatch.setattr(ozaki, "LAUNCH_M", 256)
    monkeypatch.setattr(ozaki, "LAUNCH_N", 512)
    M, K, N = shape
    A, B = _inputs(M, K, N, seed=M + N)
    C = trnblas.gemm_fp64(A, B, slices=5)
    assert C.shape == (M, N) and C.dtype == torch.float64
    assert torch.equal(C, ozaki.reference_gemm(A, B, 5, max_m=256, max_n=512))
    swap = N < ozaki.SWAP_N and M > N
    rows, cols = (N, M) if swap else (M, N)
    bands = -(-ozaki._round_up(rows, 128) // 256)
    assert len(native_reference.combine) == bands
    assert all(s[0] == 2 and s[2] == cols for s in native_reference.combine)
    assert len(native_reference) == bands * -(-cols // 512)


def test_device_combine_flagged_rows_take_the_host(native_reference):
    A, B = _inputs(150, 90, 700, seed=21)
    A[3] *= 1e300
    A[4] *= 1e-300
    B[:, 8] *= 1e10  # C[3, 8] overflows to inf: row 3 is flagged
    B[:, 9] *= 1e-12  # C[4, 9] is subnormal: row 4 is flagged
    with np.errstate(all="ignore"):
        C = trnblas.gemm_fp64(A, B, slices=6)
        ref = ozaki.reference_gemm(A, B, 6)
    assert torch.equal(C.view(torch.int64), ref.view(torch.int64))
    assert C[3, 8].isinf() and 0 < C[4, 9].abs() < 2.2e-308
    assert native_reference.combine


@pytest.fixture
def broken_combine(native_reference, monkeypatch):
    """The combine kernel fails (#146: a compile error); the list records
    each attempt. Neither TRNBLAS_REQUIRE_NKI nor the strict mode is set."""
    tries: list = []

    def broken(name, *ts, simulate=False):
        tries.append(tuple(ts[0].shape))
        raise RuntimeError("combine kernel failed to compile")

    monkeypatch.setattr(fp64_kernels, "call", broken)
    monkeypatch.setattr(dispatch, "_REQUIRE_NKI", False)
    monkeypatch.setattr(dispatch, "_OZ_COMBINE_STRICT", False)
    return tries


@pytest.mark.parametrize("require_nki,strict", [(True, False), (False, True), (True, True)])
def test_device_combine_failure_raises_when_required(
    broken_combine, monkeypatch, require_nki, strict
):
    """Under TRNBLAS_REQUIRE_NKI (any fallback is an error) or
    TRNBLAS_OZAKI_DEVICE_COMBINE=require, a failed combine raises, on every
    call: no host fallback, no remembered failure."""
    monkeypatch.setattr(dispatch, "_REQUIRE_NKI", require_nki)
    monkeypatch.setattr(dispatch, "_OZ_COMBINE_STRICT", strict)
    A, B = _inputs(130, 90, 600, seed=25)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="compile"):
            trnblas.gemm_fp64(A, B, slices=4)
    assert len(broken_combine) == 2 and not dispatch._oz_combine_failed


def test_device_combine_failure_combines_on_the_host(broken_combine, monkeypatch):
    """Without TRNBLAS_REQUIRE_NKI, a failed combine falls back to the host
    combine for its band, with the same bits and one warning; later calls
    with that band shape go straight to the host combine. Setting
    TRNBLAS_REQUIRE_NKI afterwards raises again (the memo does not hide it)."""
    import warnings

    A, B = _inputs(130, 90, 600, seed=25)
    with pytest.warns(dispatch.NkiFallbackWarning, match="device combine failed.*same bits"):
        C = trnblas.gemm_fp64(A, B, slices=4)
    assert torch.equal(C, ozaki.reference_gemm(A, B, 4))
    assert len(broken_combine) == 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        C2 = trnblas.gemm_fp64(A, B, slices=4)  # no new compile attempt, no warning
    assert torch.equal(C2, C) and len(broken_combine) == 1
    monkeypatch.setattr(dispatch, "_REQUIRE_NKI", True)
    with pytest.raises(RuntimeError, match="compile"):
        trnblas.gemm_fp64(A, B, slices=4)
    assert len(broken_combine) == 2


@pytest.mark.parametrize(
    "value,want",
    [
        ("1", (True, False)),
        ("require", (True, True)),
        ("STRICT", (True, True)),
        ("0", (False, False)),
        ("off", (False, False)),
    ],
)
def test_device_combine_setting(value, want):
    assert dispatch._oz_combine_setting(value) == want


def test_device_combine_off_uses_host_combine(native_reference, monkeypatch):
    monkeypatch.setattr(dispatch, "_OZ_DEVICE_COMBINE", False)
    A, B = _inputs(70, 90, 600, seed=22)
    assert torch.equal(trnblas.gemm_fp64(A, B, slices=4), ozaki.reference_gemm(A, B, 4))
    assert not native_reference.combine and native_reference


def test_device_combine_several_k_blocks_keep_host_combine(native_reference, monkeypatch):
    """K split across launches: the parts are summed in fp64 on the host."""
    real_plan = ozaki.plan
    monkeypatch.setattr(ozaki, "plan", lambda Mp, Kp, N, k, *a: real_plan(Mp, Kp, N, k, 1 << 18))
    A, B = _inputs(130, 1100, 600, seed=23)
    C = trnblas.gemm_fp64(A, B, slices=3)
    assert torch.equal(C, ozaki.reference_gemm(A, B, 3, limit=1 << 18))
    assert not native_reference.combine


def test_run_bands_writes_in_place():
    """`ozaki.run` with a host stand-in of the device combine: the result is
    a float64 view of the words buffer (no copy), equal to `reference_gemm`."""
    A, B = _inputs(300, 200, 700, seed=24)

    def comb(hilo, ea, eb, k, rows, N, out):
        return fp64_kernels_host_combine(hilo, ea, eb, k, rows, N, out)

    C = ozaki.run(A, B, 4, ozaki.reference_launch, max_m=128, max_n=256, device_combine=comb)
    assert torch.equal(C, ozaki.reference_gemm(A, B, 4, max_m=128, max_n=256))
    assert C.untyped_storage().nbytes() == 8 * (384 + 128) * 700


class _DeviceOut(torch.Tensor):
    """CPU stand-in for the combine kernel's device output: records the shape
    of every copy out of it (`to`, `copy_`), i.e. what would be downloaded."""

    copies: list = []

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        name = getattr(func, "__name__", "")
        if name in ("to", "copy_"):
            cls.copies.append(tuple((args[0] if name == "to" else args[1]).shape))
        out = super().__torch_function__(func, types, args, kwargs or {})
        if name in ("to", "copy_") and isinstance(out, torch.Tensor):
            return out.as_subclass(torch.Tensor)
        return out


@pytest.mark.parametrize("cols,launches", [(0, 1), (128, 3)])
@pytest.mark.parametrize("with_out", [True, False])
@pytest.mark.parametrize("live", [True, False])
def test_device_combine_downloads_live_rows(cols, launches, with_out, live, monkeypatch):
    """#177: when that saves `LIVE_ROWS_MIN_BYTES`, the device combine
    downloads the M live rows of words and each launch's flag columns, not
    its Rp + 128 rows (and a host buffer's rows past M are not written);
    otherwise everything, once. Either way the bits equal `ozaki.combine`,
    flagged rows (recombined on the host) included."""
    rng = np.random.default_rng(3)
    R, N, M = 384, 300, 290  # rt = 3 row tiles, 94 padding rows
    hi = np.ldexp(np.round(rng.standard_normal((R, N)) * 2.0**30), rng.integers(0, 40, (R, N)))
    hi = hi.astype(np.float32)
    lo = np.round(hi.astype(np.float64) * rng.standard_normal((R, N)) * 2.0**-26)
    hilo = torch.from_numpy(np.stack([hi, lo.astype(np.float32)]))
    eA = rng.integers(-300, 300, R)
    eB = rng.integers(-300, 300, N)
    eA[5], eA[6] = 1000, -1000  # overflow and gradual underflow: flagged rows
    parts = [hilo[:, :, 0:128].contiguous(), hilo[:, :, 128:256].contiguous(), hilo[:, :, 256:]]
    monkeypatch.setattr(
        fp64_kernels,
        "call",
        lambda name, *ts, simulate=False: torch.from_numpy(
            fp64.ff_bits_kernel_reference(*ts)
        ).as_subclass(_DeviceOut),
    )
    monkeypatch.setattr(_DeviceOut, "copies", [])
    # this band saves 8 N (R + 128 - M) = 532800 bytes
    monkeypatch.setattr(fp64_kernels, "LIVE_ROWS_MIN_BYTES", 532800 if live else 532801)
    buf = torch.full((R + 128 + 3, 2 * N), -1, dtype=torch.int32) if with_out else None
    with np.errstate(all="ignore"):
        got = fp64_kernels.combine_bits_device(parts, eA, eB, 8, M, N, out=buf, cols=cols)
        ref = ozaki.combine(hilo, eA, eB, 8, M, N)
    assert type(got) is torch.Tensor and got.shape == (M, N)
    assert torch.equal(got.view(torch.int64), ref.view(torch.int64))
    want = [(M, 2 * N), (128, 3 * launches)] if live else [(R + 128, 2 * N)]
    assert _DeviceOut.copies == want
    if with_out:
        assert got.data_ptr() == buf.data_ptr()
        assert (buf[M if live else R + 128 :] == -1).all()


# ── wide products (#146) ─────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "widths,cols,rt,want",
    [
        ([1024] * 5, 4096, 8, [(0, 4096, 0, 4), (4096, 1024, 4, 5)]),
        ([1024] * 4 + [3], 4096, 8, [(0, 4099, 0, 5)]),  # 3 columns: too few flag columns
        ([1024] * 4 + [4], 4096, 8, [(0, 4096, 0, 4), (4096, 4, 4, 5)]),
        ([1024] * 3 + [124], 4096, 1, [(0, 3196, 0, 4)]),
        ([1024] * 3, 0, 8, [(0, 3072, 0, 3)]),  # 0: one launch
        ([1024] * 3, 512, 8, [(0, 1024, 0, 1), (1024, 1024, 1, 2), (2048, 1024, 2, 3)]),
        ([5000], 4096, 8, [(0, 5000, 0, 1)]),  # one block wider than cols
        ([300, 300, 300], 600, 1, [(0, 600, 0, 2), (600, 300, 2, 3)]),
    ],
)
def test_combine_groups(widths, cols, rt, want):
    got = fp64_kernels.combine_groups(widths, cols, rt)
    assert got == want
    assert sum(w for _, w, _, _ in got) == sum(widths)


@pytest.mark.parametrize(
    "M,K,N",
    [(21, 114, 63612), (130, 128, 24577), (128, 64, 32768), (300, 50, 65536)],
    ids=["benzene_Y", "24k", "32k", "64k"],
)
def test_wide_n_device_combine_route(native_reference, M, K, N):
    """gemm_fp64 at N >= 24k on the device route (#146): the combine runs in
    launches of at most COMBINE_COLS columns (two widths per band height),
    the Ozaki launches see 1024-column B blocks cut from one copy, and the
    result is `reference_gemm` bit for bit."""
    A, B = _inputs(M, K, N, seed=N)
    C = trnblas.gemm_fp64(A, B, slices=3)
    assert C.shape == (M, N) and C.is_contiguous()
    assert torch.equal(C, ozaki.reference_gemm(A, B, 3))
    cols = fp64_kernels.COMBINE_COLS
    Mp = ozaki._round_up(M, 128)
    assert len(native_reference.combine) == -(-N // cols)
    assert {s[2] for s in native_reference.combine} <= {cols, N % cols or cols}
    assert all(s == (2, Mp, s[2]) for s in native_reference.combine)
    nb = -(-N // ozaki.LAUNCH_N)
    assert len(native_reference) == nb
    # every full 1024-column B block is a view of one stack; the last its own copy
    b_storages = {b for _, b in native_reference.storages}
    assert len(b_storages) == (1 if N % ozaki.LAUNCH_N == 0 else 2)
    assert {s[1][2] for s in native_reference} <= {ozaki.LAUNCH_N, N % ozaki.LAUNCH_N}


def test_wide_n_combine_whole_band(native_reference, monkeypatch):
    """TRNBLAS_OZAKI_COMBINE_COLS=0: one combine launch per band (0.16's layout)."""
    monkeypatch.setenv("TRNBLAS_OZAKI_COMBINE_COLS", "0")
    A, B = _inputs(130, 70, 24577, seed=31)
    assert torch.equal(trnblas.gemm_fp64(A, B, slices=2), ozaki.reference_gemm(A, B, 2))
    assert native_reference.combine == [(2, 256, 24577)]


@pytest.mark.filterwarnings("ignore:overflow encountered:RuntimeWarning")  # host threads
def test_wide_n_flagged_rows_per_group(native_reference):
    """Flagged rows are recombined on the host for the columns of their own
    combine launch only; results stay bitwise."""
    A, B = _inputs(140, 60, 9000, seed=32)
    A[3] *= 1e300
    B[:, 8] *= 1e10  # C[3, 8] overflows: flags row 3 in the first launch
    A[130] *= 1e-300
    B[:, 8500] *= 1e-12  # C[130, 8500] is subnormal: flags row 130 in the third launch
    with np.errstate(all="ignore"):
        C = trnblas.gemm_fp64(A, B, slices=4)
        ref = ozaki.reference_gemm(A, B, 4)
    assert torch.equal(C.view(torch.int64), ref.view(torch.int64))
    assert C[3, 8].isinf() and 0 < C[130, 8500].abs() < 2.2e-308
    assert len(native_reference.combine) == 3


def test_tiny_last_block_joins_the_previous_launch(native_reference):
    """N = 4097 with 1024-row bands: the 1-column last block has too few flag
    columns for 8 row tiles, so it joins the launch before it."""
    A, B = _inputs(1024, 40, 4097, seed=33)
    assert torch.equal(trnblas.gemm_fp64(A, B, slices=2), ozaki.reference_gemm(A, B, 2))
    assert native_reference.combine == [(2, 1024, 4097)]


def test_device_blocks_copy_once_per_width(native_reference, monkeypatch):
    """A resident operand's launch blocks: one stacked copy for the blocks
    of the first width and one copy for a narrower last block, however many
    blocks (#146: one copy per block compiled one kernel per offset)."""
    copies: list = []
    real_tiles, real_slice = dispatch._oz_tiles, dispatch._oz_slice

    def tiles(blk, kmajor, k0, kb, w, nt):
        copies.append(("tiles", kmajor, w, nt))
        return real_tiles(blk, kmajor, k0, kb, w, nt)

    def one(blk, kmajor, k0, kb, x0, xb):
        copies.append(("slice", kmajor, x0, xb))
        return real_slice(blk, kmajor, k0, kb, x0, xb)

    monkeypatch.setattr(dispatch, "_oz_tiles", tiles)
    monkeypatch.setattr(dispatch, "_oz_slice", one)
    A, B = _inputs(2500, 100, 5000, seed=34)  # A row-major: (k, Mp, Kp), not K-major
    assert torch.equal(trnblas.gemm_fp64(A, B, slices=2), ozaki.reference_gemm(A, B, 2))
    assert sorted(copies) == sorted(
        [
            ("tiles", False, 1024, 2),  # A: 2 full M blocks, transposed in the copy
            ("slice", False, 2048, 512),  # A: the last (padded) M block, 2560 - 2048
            ("tiles", True, 1024, 4),  # B: 4 full N blocks
            ("slice", True, 4096, 904),  # B: the last N block
        ]
    )


@pytest.mark.parametrize("kmajor", [True, False])
def test_oz_tiles_are_the_blocks(kmajor):
    """`_oz_tiles` entry j is block j of the operand, K-major."""
    g = torch.Generator().manual_seed(5)
    k, Kp, X = 3, 256, 700
    blk = torch.randn((k, Kp, X) if kmajor else (k, X, Kp), generator=g).to(torch.bfloat16)
    t = dispatch._oz_tiles(blk, kmajor, 128, 128, 200, 3)
    assert t.shape == (3, k, 128, 200) and t.is_contiguous()
    for j in range(3):
        ref = dispatch._oz_slice(blk, kmajor, 128, 128, 200 * j, 200)
        assert torch.equal(t[j], ref) and t[j].is_contiguous()


# ── launch views (#178) ──────────────────────────────────────────────────────


def test_plan_launch_volume():
    """`plan` with max_volume: launches of a small M x K block are wider than
    max_n, in multiples of it, up to max_volume / (Mb Kb) columns and at most
    max_wide; large M x K blocks and `plan` without it are unchanged."""
    V, W, n = ozaki.LAUNCH_VOLUME, ozaki.LAUNCH_N_WIDE, ozaki.LAUNCH_N
    # the DF-SCF Y calls: alkane20 (Mp 128, Kp 512), alkane40 (256, 1024)
    _, _, nb = ozaki.plan(128, 512, 254800, 8, max_volume=V, max_wide=W)
    assert [w for _, w in nb[:-1]] == [4096] * 62 and nb[-1] == (253952, 848)
    _, _, nb = ozaki.plan(256, 1024, 128040, 8, max_volume=V, max_wide=W)
    assert [w for _, w in nb[:-1]] == [4096] * 31 and nb[-1] == (126976, 1064)
    # no cap (max_wide None or <= 0): the volume alone
    for cap in (None, 0):
        _, _, nb = ozaki.plan(128, 512, 254800, 8, max_volume=V, max_wide=cap)
        assert [w for _, w in nb[:-1]] == [32768] * 7 and nb[-1] == (229376, 25424)
    _, _, nb = ozaki.plan(256, 1024, 128040, 8, max_volume=V)
    assert {w for _, w in nb[:-1]} == {8192} and len(nb) == 16
    # a cap that is not a multiple of max_n rounds down to one; below max_n: max_n
    _, _, nb = ozaki.plan(128, 512, 254800, 8, max_volume=V, max_wide=5000)
    assert {w for _, w in nb[:-1]} == {4096}
    _, _, nb = ozaki.plan(128, 512, 254800, 8, max_volume=V, max_wide=100)
    assert {w for _, w in nb[:-1]} == {n}
    # the volume still bounds a mid-size block under the cap: 1024 x 1024 -> 2048
    _, _, nb = ozaki.plan(1024, 1024, 9000, 8, max_volume=V, max_wide=W)
    assert {w for _, w in nb[:-1]} == {2048}
    # K = Ym^T Ym (Mp 512, Kp 42240): one launch either way
    assert ozaki.plan(512, 42240, 490, 8, max_volume=V) == ozaki.plan(512, 42240, 490, 8)
    _, _, nb = ozaki.plan(1024, 4096, 9000, 8, max_volume=V)  # 1024 x 4096: max_n
    assert {w for _, w in nb[:-1]} == {n}
    _, _, nb = ozaki.plan(128, 512, 254800, 8)
    assert {w for _, w in nb[:-1]} == {n} and len(nb) == 249
    # the block bytes stay within `limit`
    _, _, nb = ozaki.plan(128, 512, 254800, 8, limit=1 << 26, max_volume=V)
    assert max(w for _, w in nb) * 512 * 2 * 8 <= 1 << 26


@pytest.mark.parametrize("env,want", [(None, 4096), ("8192", 8192), ("0", 0)])
def test_launch_cols_env(monkeypatch, env, want):
    """`_oz_launch_cols`: TRNBLAS_OZAKI_LAUNCH_COLS, else LAUNCH_N_WIDE."""
    if env is None:
        monkeypatch.delenv("TRNBLAS_OZAKI_LAUNCH_COLS", raising=False)
    else:
        monkeypatch.setenv("TRNBLAS_OZAKI_LAUNCH_COLS", env)
    assert dispatch._oz_launch_cols() == want


@pytest.mark.parametrize(
    "M,K,N,layout",
    [
        (81, 490, 9000, "row"),  # the Y shape: K-major B, cut into views
        (1300, 300, 700, "a_t"),  # A^T view: K-major A, two M blocks as views
        (81, 490, 9000, "b_t"),  # B^T view: B is not K-major, copied blocks
    ],
)
def test_launch_views_route_matches_reference(native_reference, monkeypatch, M, K, N, layout):
    """#178: a resident K-major operand of one K block is launched as strided
    views of its digit stack (no `_oz_tiles` restack, one storage), in wider
    launches (`LAUNCH_VOLUME`); the result is `reference_gemm` bit for bit."""
    monkeypatch.setattr(dispatch, "_OZ_LAUNCH_VIEWS", True)
    monkeypatch.setattr(ozaki, "LAUNCH_VOLUME", 128 * 512 * 2048)  # 2048-column launches
    real_tiles = dispatch._oz_tiles
    tiles: list = []

    def rec_tiles(*a):
        tiles.append(a[1:])
        return real_tiles(*a)

    monkeypatch.setattr(dispatch, "_oz_tiles", rec_tiles)
    A, B = _inputs(M, K, N, seed=M + K)
    a = A.T.contiguous().T if layout == "a_t" else A
    b = B.T.contiguous().T if layout == "b_t" else B
    C = trnblas.gemm_fp64(a, b)
    assert torch.equal(C, ozaki.reference_gemm(A, B, 8))
    if layout == "row":
        assert [c[1][2] for c in native_reference] == [2048] * 4 + [808]
        assert all(not c[3] for c in native_reference)  # B blocks: strided views
        assert len({s[1] for s in native_reference.storages}) == 1 and not tiles
    elif layout == "a_t":
        assert [c[0][2] for c in native_reference] == [1024, 384]  # A^T's M blocks
        assert all(not c[2] for c in native_reference)
        assert tiles == [(True, 0, 384, 700, 1)]  # B: one block, its one copy as before
        assert len({s[0] for s in native_reference.storages}) == 1
    else:  # B not K-major: 2048-column blocks cut from one restack, as before
        assert [c[1][2] for c in native_reference] == [2048] * 4 + [808]
        assert all(c[3] for c in native_reference) and len(tiles) == 1


@pytest.mark.parametrize(
    "cols,want", [(None, [4096, 4096, 808]), ("0", [9000]), ("2048", [2048] * 4 + [808])]
)
def test_launch_views_width_cap(native_reference, monkeypatch, cols, want):
    """The views route's launches are at most LAUNCH_N_WIDE columns
    (TRNBLAS_OZAKI_LAUNCH_COLS; 0: the volume alone, one 9000-column launch
    here), the same bits at any width."""
    monkeypatch.setattr(dispatch, "_OZ_LAUNCH_VIEWS", True)
    if cols is None:
        monkeypatch.delenv("TRNBLAS_OZAKI_LAUNCH_COLS", raising=False)
    else:
        monkeypatch.setenv("TRNBLAS_OZAKI_LAUNCH_COLS", cols)
    A, B = _inputs(81, 490, 9000, seed=571)
    C = trnblas.gemm_fp64(A, B)
    assert torch.equal(C, ozaki.reference_gemm(A, B, 8))
    assert [c[1][2] for c in native_reference] == want


def test_launch_views_off_is_the_019_blocking(native_reference, monkeypatch):
    """TRNBLAS_OZAKI_LAUNCH_VIEWS=0 (`_OZ_LAUNCH_VIEWS` False): launches of at
    most LAUNCH_N columns, contiguous blocks from one restack, same bits."""
    A, B = _inputs(81, 490, 3000, seed=7)
    C = trnblas.gemm_fp64(A, B)
    assert torch.equal(C, ozaki.reference_gemm(A, B, 8))
    assert [c[1][2] for c in native_reference] == [1024, 1024, 952]
    assert all(c[3] for c in native_reference)


def fp64_kernels_host_combine(hilo, ea, eb, k, rows, N, out):
    """combine_bits_device's host logic around the CPU stand-in kernel."""
    import unittest.mock

    with unittest.mock.patch.object(
        fp64_kernels,
        "call",
        lambda name, *ts, simulate=False: torch.from_numpy(fp64.ff_bits_kernel_reference(*ts)),
    ):
        return fp64_kernels.combine_bits_device(hilo, ea, eb, k, rows, N, out=out)


def test_probe_ozaki_wide_selftest(tmp_path, monkeypatch, capsys):
    """`scripts/probe_ozaki_wide.py` (the window probe of #146) end to end on
    the CPU stand-ins: a JSON line per case with the checks passing, and the
    summary table."""
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "probe_ozaki_wide.py"
    spec = importlib.util.spec_from_file_location("probe_ozaki_wide", path)
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    for name in (
        "HAS_NKI",
        "_USE_SIMULATOR",
        "_dispatch_path",
        "_NEURON_DEVICE",
        "_OZ_DEVICE_SPLIT",
        "_OZ_DEVICE_COMBINE",
        "_native_ops",
        "_wrap_nki",
    ):
        monkeypatch.setattr(dispatch, name, getattr(dispatch, name))
    monkeypatch.setattr(dispatch, "_OZ_LAUNCH_VIEWS", False)  # the #146 blocking
    monkeypatch.setattr(dispatch, "_ozaki_gemm_kernel", None, raising=False)
    monkeypatch.setattr(fp64_kernels, "call", fp64_kernels.call)
    monkeypatch.setenv("TRNBLAS_OZAKI_COMBINE_COLS", "4096")
    out = tmp_path / "res.jsonl"
    rc = probe.main(
        ["run", "130x64x5000", "--selftest", "--slices", "2", "--reps", "1", "--out", str(out)]
    )
    assert rc == 0
    (rec,) = [__import__("json").loads(x) for x in out.read_text().splitlines()]
    assert rec["ok"] and rec["bitwise_vs_host_combine"] and rec["bitwise_vs_reference"]
    assert rec["combine_shapes"] == [904, 4096] and rec["combine_launches_per_call"] == 2
    assert not rec["warnings"]
    assert probe.main(["summary", str(out)]) == 0
    assert "| 130x64x5000 |" in capsys.readouterr().out


def test_probe_ozaki_diag_pass_selftest(tmp_path, monkeypatch, capsys):
    """The #192 device probe (both schedules at the K calls) runs end to end
    on the CPU stand-ins: each arm bitwise its schedule's reference, the
    schedules differ, and the summary table prints."""
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "probe_ozaki_diag_pass.py"
    spec = importlib.util.spec_from_file_location("probe_ozaki_diag_pass", path)
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    for name in (
        "HAS_NKI",
        "_USE_SIMULATOR",
        "_dispatch_path",
        "_NEURON_DEVICE",
        "_OZ_DEVICE_SPLIT",
        "_native_ops",
        "_wrap_nki",
        *(f"_ozaki_gemm{v}{s}_kernel" for v in ("", "_auto", "_tile") for s in ("", "_dp1")),
    ):
        monkeypatch.setattr(dispatch, name, getattr(dispatch, name, None), raising=False)
    monkeypatch.setattr(fp64_kernels, "call", fp64_kernels.call)
    monkeypatch.setattr(dispatch, "_OZ_LAUNCH_VIEWS", False)
    out = tmp_path / "dp.jsonl"
    argv = ["run", "130x4224x130", "--selftest", "--slices", "3", "--reps", "1", "--out", str(out)]
    assert probe.main([*argv, "--arms", "2:hwdge,1:hwdge,2:tile"]) == 0
    (rec,) = [__import__("json").loads(x) for x in out.read_text().splitlines()]
    assert rec["ok"] and rec["schedules_differ"] and rec["loads_agree_dp2"]
    assert rec["bitwise_hilo_vs_reference_dp2"] and rec["bitwise_gemm_vs_reference_dp1"]
    assert rec["kt"] == 33 and rec["groups"] == {"1": 12, "2": 9}
    assert rec["launch"] == [[3, 4224, 256], [3, 4224, 130]]
    assert probe.main(["summary", str(out)]) == 0
    table = capsys.readouterr().out
    assert "| 130x4224x130 | 2 | 2:hwdge | 9 |" in table and "MISMATCH" not in table
    assert probe.main(["run", "130x4224x7", "--selftest"]) == 2  # not a Gram product


# ── slice loads of the Ozaki kernel (#182) ───────────────────────────────────


def test_slice_load_plan_at_the_scf_shapes():
    """The kernel's load plan (`_oz_keep`, `_oz_chunk`) at the DF-SCF launch
    shapes of #173, per LNC=2 program: (keep a, keep b) and K tiles per
    streamed chunk. Bytes are per partition: 256 TM per K tile of a, 2 W of b."""
    keep, chunk = dispatch._oz_keep, dispatch._oz_chunk
    # K = Ym^T Ym, alkane20: (8, 42240, 512) x (8, 42240, 490), TM 2, W 490
    assert keep(8, 330, 2, 490) == (False, False) and chunk(512 + 980) == 16
    # alkane40: (8, 21376, 1024) x (8, 21376, 970), TM 2, W 970 (512 + 458)
    assert keep(8, 167, 2, 970) == (False, False) and chunk(512 + 1940) == 8
    # Y = Lt sq, alkane20: (8, 512, 128) x (8, 512, 4096), TM 1, 2 tiles of 1024
    assert keep(8, 4, 1, 1024) == (True, True)
    # alkane40: (8, 1024, 256) x (8, 1024, 4096), TM 2: a kept, b in 8-tile chunks
    assert keep(8, 8, 2, 1024) == (True, False) and chunk(2048) == 8
    # the budgets themselves
    assert chunk(0) == 32 and chunk(dispatch._OZ_CHUNK_BYTES + 1) == 1


def test_pass_load_plan_at_the_scf_shapes():
    """The pass schedule's load plan (#192, `_oz_pass_chunk`, `_oz_pass_shared`)
    at the K calls, per LNC=2 program: K tiles per chunk of A_0..A_D and
    B_0..B_D for the passes D = 7, 5, 3, 1. A pass chunk takes the per-pair
    budget, 24 KiB per partition (_OZ_PASS_BYTES = _OZ_CHUNK_BYTES): on Trn2
    (#193, window 13) 24 KiB chunks double-buffer, while 120 KiB ones (the keep
    budget too; 8 K tiles at D = 7 here) did not, and the K call lost its gain."""
    pc, shared = dispatch._oz_pass_chunk, dispatch._oz_pass_shared
    # the pass-chunk budget is pinned: the device timing was measured at it
    assert dispatch._OZ_PASS_BYTES == dispatch._OZ_CHUNK_BYTES == 24 * 1024
    # K a20: TM 2, W 490: 1492 B per K tile per slice pair
    assert [pc(D, 2, 490, False, False) for D in (7, 5, 3, 1)] == [2, 2, 4, 8]
    assert 2 * 8 * (512 + 980) <= dispatch._OZ_PASS_BYTES < 4 * 8 * (512 + 980)
    # K a40: TM 2, W 970 (512 + 458)
    assert [pc(D, 2, 970, False, False) for D in (7, 5, 3, 1)] == [1, 1, 2, 4]
    # with slices kept, the streamed share stays within _OZ_CHUNK_BYTES
    assert pc(4, 1, 1024, True, False) == 2 and pc(4, 1, 1024, True, True) == 32
    # one open PSUM group per diagonal: 2 TM NS banks of 8
    assert shared(2, 1, "hwdge") and shared(2, 2, "auto") and shared(1, 2, "hwdge")
    assert shared(4, 1, "hwdge") and not shared(4, 2, "hwdge")
    assert not shared(1, 1, "tile")  # the 0.19.1 loads share nothing
    # per program at K a20: 2726 DMAs per queue (756 in 0.20.0; smaller chunks
    # of the same bytes), 40 slice reads (72). The window-13 profile counted
    # 2 x 2726 slice DMAs per engine at LNC=2.
    per_queue = sum(
        -(-330 // pc(p[0], 2, 490, False, False)) * (p[0] + 1) for p in ozaki.diag_passes(8)
    )
    assert per_queue == 2726 and 36 * -(-330 // 16) == 756
