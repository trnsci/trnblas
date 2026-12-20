"""On-device regression tests for #112 (aws-neuron-sdk#1457) at the real sizes.

A device matmul is silently wrong once an operand's (or the result's) 128 DMA
partitions span 4 GiB or more: fp32 rows of 32 MiB or more. These tests run
the public entry points at N = 8,389,632 (32 MiB + 4 KiB rows) against a host
fp32 reference. B is uploaded above a same-size decoy that holds different
data (the setup that exposes the bug reliably), or produced on the device by
`clone`. The control at N = 8,388,480 (32 MiB - 512 B) checks that the
products below the rule are still exactly the plain aten call.

Each case needs about 9-14 GB of one logical core's device memory and about
10 GB of host memory; run one test process per core. On a chip shared with
other workloads, an allocation can still fail with NRT_RESOURCE after the
runtime's drain (#153, #156). Each test then frees its tensors and runs once
more, and skips with that reason if the allocation fails again.

At LNC=1 (NEURON_LOGICAL_NC_CONFIG=1) the device fp32 product A @ A.T is biased
low on the diagonal at long K, in plain `torch.matmul` too (#154,
aws-neuron/aws-neuron-sdk#1517). `test_syrk_long_rows` is a strict xfail
there, so an upstream fix shows up as an XPASS, and `TestLongKDiagonalBias`
checks the size of the bias at K = 1,048,576.
"""

import functools
import gc

import pytest
import torch

import trnblas
from trnblas.nki import HAS_NKI
from trnblas.nki import dispatch as D
from trnblas.nki.fp64_kernels import lnc as _lnc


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

DEV = "neuron"
N_BAD = 8_389_632  # 32 MiB + 4 KiB fp32 rows
N_OK = 8_388_480  # 32 MiB - 512 B


def _host(*shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=g)


def _rel(out, ref):
    """||out - ref|| / ||ref|| in float64, or complex128 when either is complex
    (`.double()` would drop the imaginary part, #113)."""
    wide = torch.complex128 if (out.is_complex() or ref.is_complex()) else torch.float64
    out, ref = out.cpu().to(wide), ref.cpu().to(wide)
    return ((out - ref).norm() / ref.norm()).item()


def _diag_bias(C, A):
    """Mean over i of (C_ii - R_ii) / R_ii, with R = A @ A.T in host float64
    (#154). R_ii is the float64 sum of squares of row i."""
    ref = A.double().square_().sum(dim=1)
    return ((C.diagonal().cpu().double() - ref) / ref).mean().item()


# #154: at LNC=1 the device fp32 A @ A.T is biased low on the diagonal at long
# K (-1.63e-4 at K = 8.4M; LNC=2 is about 1e-8), in plain torch.matmul too.
# Strict, so an upstream fix (aws-neuron/aws-neuron-sdk#1517) shows up as an
# XPASS. Only the accuracy assert is expected to fail.
_LNC1_LONG_K_BIAS = pytest.mark.xfail(
    _lnc() == 1,
    reason=(
        "#154, aws-neuron/aws-neuron-sdk#1517: at LNC=1 the device fp32 product "
        "A @ A.T is biased low on the diagonal at long K (1.6e-4 at K = 8.4M)"
    ),
    raises=AssertionError,
    strict=True,
)


@pytest.fixture(autouse=True)
def _free():
    yield
    gc.collect()


def _headroom(test):
    """Run `test`; on an NRT_RESOURCE allocation failure (device memory
    headroom, not a wrong result) free its tensors and run it once more, then
    skip with the reason (#156). Any other failure fails the test."""

    @functools.wraps(test)
    def run(*args, **kwargs):
        for _ in range(2):
            try:
                return test(*args, **kwargs)
            except Exception as exc:  # the runtime raises RuntimeError
                if "NRT_RESOURCE" not in str(exc):
                    raise
                first = str(exc).splitlines()[0][:200]
            gc.collect()  # the failed attempt's frames held its device tensors
        pytest.skip(
            f"device memory headroom (#156): NRT_RESOURCE twice, after a retry: {first}. "
            "Run this file in its own process on a core with no other work."
        )

    return run


@pytest.fixture(params=["upload", "device"])
def source(request):
    return request.param


def _device_operand(X: torch.Tensor, source: str):
    """(decoy, X on the device): uploaded above a decoy, or a device `clone`
    above the decoy. The clone's source is uploaded first, below the decoy,
    and freed before the product, so the product sees the same two live
    operands in both cases (#156: the source upload was a third 4 GiB tensor
    still live at the call, 21 of the 24 GB of a logical core)."""
    if source == "upload":
        decoy = (-X).to(DEV)  # different data directly below
        return decoy, X.to(DEV)
    src = X.to(DEV)
    decoy = (-X).to(DEV)
    Xd = src.clone()
    del src
    return decoy, Xd


class TestSpan4GiB:
    @_headroom
    def test_gemm_long_b_rows(self, source):
        A, B = _host(96, 128), _host(128, N_BAD, seed=1)
        decoy, Bd = _device_operand(B, source)
        out = trnblas.gemm(1.0, A.to(DEV), Bd)
        assert out.device.type == "neuron"
        assert _rel(out, A @ B) < 1e-5

    @_headroom
    def test_gemm_transposed_lhs_lnc_shape(self, source):
        # M = 64, K = 128 transposed view: the `auto` LNC-kernel region (#79).
        At, B = _host(128, 64), _host(128, N_BAD, seed=1)
        decoy, Bd = _device_operand(B, source)
        out = trnblas.gemm(1.0, At.to(DEV), Bd, transA=True)
        assert _rel(out, At.T @ B) < 1e-5

    @_headroom
    def test_gemm_long_a_rows(self, source):
        A, B = _host(128, N_BAD), _host(N_BAD, 64, seed=1)
        decoy, Ad = _device_operand(A, source)
        out = trnblas.gemm(1.0, Ad, B.to(DEV))
        assert _rel(out, A @ B) < 1e-5

    @_headroom
    def test_gemm_long_result_rows(self):
        # (128, 64) @ (64, N): only the result has the bad layout. B's 64 rows
        # span 2 GiB, below the rule (K = 128 also blocked B, #156: a 4 GiB
        # B and its K blocks on top of the result's).
        A, B = _host(128, 64), _host(64, N_BAD, seed=1)
        Ad, Bd = A.to(DEV), B.to(DEV)
        assert not D._span_block(Bd) and D._neuron_mm_unsafe(Ad, Bd)
        out = trnblas.gemm(1.0, Ad, Bd)
        assert out.shape == (128, N_BAD)
        assert _rel(out, A @ B) < 1e-5

    @_headroom
    def test_batched_gemm(self, source):
        # M = 32: B's layout is the case; the result's two K-block parts and
        # their sum are 1 GB each, not 3 GB at M = 96 (#156).
        A, B = _host(1, 32, 128), _host(1, 128, N_BAD, seed=1)
        decoy, Bd = _device_operand(B, source)
        out = trnblas.batched_gemm(1.0, A.to(DEV), Bd)
        assert _rel(out, A @ B) < 1e-5

    @_LNC1_LONG_K_BIAS
    @_headroom
    def test_syrk_long_rows(self, source):
        A = _host(128, N_BAD)
        decoy, Ad = _device_operand(A, source)
        out = trnblas.syrk(1.0, Ad)
        assert _rel(out, A @ A.T) < 1e-5

    @_headroom
    def test_gemm_host_operands(self):
        # Host in, host out: the aten route uploads, blocks, and downloads.
        A, B = _host(96, 128), _host(128, N_BAD, seed=1)
        out = trnblas.gemm(1.0, A, B)
        assert out.device.type == "cpu"
        assert _rel(out, A @ B) < 1e-5

    @_headroom
    def test_below_rule_is_the_plain_call(self):
        A, B = _host(96, 128), _host(128, N_OK, seed=1)
        decoy, Bd = _device_operand(B, "upload")
        Ad = A.to(DEV)
        assert not D._neuron_mm_unsafe(Ad, Bd)
        out = trnblas.gemm(1.0, Ad, Bd)
        assert torch.equal(out.cpu(), torch.matmul(Ad, Bd).cpu())
        assert _rel(out, A @ B) < 1e-5


K_BIAS = 1_048_576  # 4 MiB fp32 rows, far below the span rule


class TestLongKDiagonalBias:
    """The diagonal bias of the plain device product A @ A.T at K = 1M (#154,
    aws-neuron/aws-neuron-sdk#1517). For this A, window 12 (SDK 2.34) measured
    -6.97e-5 at LNC=1 and -1.0e-8 at LNC=2. A is 512 MB on the device."""

    @_headroom
    def test_matmul_gram_diagonal(self):
        A = _host(128, K_BIAS)
        Ad = A.to(DEV)
        assert not D._neuron_mm_unsafe(Ad, Ad.T)
        bias = _diag_bias(torch.matmul(Ad, Ad.T), A)
        if _lnc() == 1:
            # The known bias: fails if it grows past 2x the measured value or
            # turns positive. A fix shows up as test_syrk_long_rows' XPASS.
            assert -1.4e-4 <= bias < 1e-6, f"LNC=1 diagonal bias {bias:.3e}"
        else:
            assert abs(bias) < 1e-6, f"LNC={_lnc()} diagonal bias {bias:.3e}"
