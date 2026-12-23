# Level 3 — Matrix-matrix operations

Level 3 BLAS: `O(n³)` matrix-matrix operations. This is the hot path for
scientific computing workloads and the primary target for NKI acceleration.

## `gemm(alpha, A, B, beta=0.0, C=None, transA=False, transB=False)`

General matrix-matrix multiply: `C = α·op(A)·op(B) + β·C`.

On Trn1 (XLA path) and under `set_backend("nki")`, dispatches to the NKI
GEMM kernel with stationary tile reuse. On Trn2/Trn3 (native path), `auto`
runs device-resident operands as aten on the `neuron` device (faster than the
NKI GEMM at every measured shape) and host operands on the host CPU or as
upload + aten, by measured time (v0.9.0). Falls back to `torch.matmul` on
CPU/GPU.

**LNC=1, long K.** At LNC=1, the device's fp32 products (`gemm`,
`batched_gemm`, `syrk`, and plain `torch.matmul`) with K ≳ 10^5 carry a
relative bias of about 1e-4, seen on the diagonal of A·Aᵀ (−7e-5 at
K = 1M, −1.6e-4 at K = 8.4M)
([#154](https://github.com/trnsci/trnblas/issues/154),
[aws-neuron/aws-neuron-sdk#1517](https://github.com/aws-neuron/aws-neuron-sdk/issues/1517)).
LNC=2 does not show it, and `gemm_fp64` is unaffected. See
[Precision envelope](../architecture.md#long-k-fp32-products-at-lnc1-154).

## `batched_gemm(alpha, A, B, beta=0.0, C=None, transA=False, transB=False)`

Batched GEMM over the leading dimension — used for DF-MP2 tensor contractions
over auxiliary basis indices. Routed like `gemm` on the native path.

## `gemm_fp64(A, B, *, slices=8, transA=False, transB=False, scheme="ozaki1", moduli=None, vector=None)`

fp64-class product `op(A) @ op(B)` on the bf16 Tensor Engine, by Ozaki
splitting ([#22](https://github.com/trnsci/trnblas/issues/22)). Returns
float64 on A's device. `slices` (k, 1–12) is the precision knob.

How it works:

1. **Split (device, exact).** A is split row by row and B column by column
   into k bf16 integer slices of 7 bits each, |digit| ≤ 64, scaled by one
   power of two per row / column (the digits of `trnblas.ozaki.split`). Each
   operand is uploaded as its raw fp64 bits (8 bytes per element, a plain
   copy) and split on the device (#123) by `_ozaki_emax_kernel` (row
   exponents; `_ozaki_emax_col_kernel` for columns) and `_ozaki_split_kernel`
   (`_ozaki_split_col_kernel`), in the operand's own layout. Device float64
   arithmetic is fp32, so the kernels use only bitvec ops and exact fp32
   arithmetic: three disjoint fp32 pieces of |x| · 2^(20 − e) from the bit
   fields, an exact floor chain to 21-bit fixed-point chunks, the 7-bit
   fields by shifts, and the balanced digits with their round-half-even
   carries (`trnblas.ozaki.split_from_bits` is the same arithmetic on the
   host, op for op). The digits equal the host split's (as values: a zero
   digit can be −0 on one side and +0 on the other, which no product or
   PSUM sum can see), so the result is bitwise the same either way.
   The split kernels balance their work across engines (#186). The bitvec
   steps run on VectorE, the only engine that runs them. The exact
   multiply / add steps and the casts run on ScalarE. The rounding's small
   integers are kept in bf16, where VectorE runs faster. The digits are the
   same bits as before. `TRNBLAS_OZAKI_SPLIT_ENGINES=vector` runs the 0.19.1
   all-VectorE kernels (`_ozaki_split_vec_kernel`,
   `_ozaki_split_col_vec_kernel`).
2. **Slice products (device).** The kernel (`_ozaki_gemm_kernel`) runs the
   k(k+1)/2 pairs (s, t) with s + t ≤ k − 1 as bf16 matmuls with fp32 PSUM
   accumulation. The pairs of one diagonal s + t share a scale, so their K
   tiles are laid end to end and cut into PSUM groups of at most 4096 terms:
   4096 · 64 · 64 = 2²⁴, so every group sum is an exact integer. When K < 4096,
   one group holds several pairs. The slices come into SBUF in chunks of up
   to 32 K tiles, one DMA per (pair, operand, chunk), with hardware DMA
   descriptor generation. When one output tile's slices fit in SBUF, each
   slice is loaded once and serves every pair (#182). The matmuls and their
   order do not change, so neither do the bits.
   From K = 4096 (32 K tiles) the kernel runs two diagonals per pass over K
   (#192): (k−1, k−2), (k−3, k−4), …, and (0) alone for odd k. Each group of
   diagonal d holds the same 32 // (d + 1) K tiles of all d + 1 of its
   pairs, so one streamed chunk of A_0..A_d and B_0..B_d serves every pair of
   both diagonals: 40 slice reads per output tile at k = 8 instead of 72,
   and 394 groups instead of 396 at K ≈ 42000. A pass chunk takes the same
   24 KiB per partition as a per-pair chunk (2 K tiles at d = 7 for a 256 ×
   490 tile), small enough that the compiler double-buffers it under the
   matmuls; 120 KiB chunks were not double-buffered on Trn2 and lost the
   gain. `TRNBLAS_OZAKI_DIAG_PASS` selects the schedule, read at each
   call by the kernel route and the host reference alike:
   - `2` (default): the pass schedule above;
   - `1`: the 0.20.0 schedule (each pair cut on its own into 32-tile groups),
     bit for bit, through the `_dp1` kernels.

   Below 32 K tiles both settings are the 0.20.0 schedule.
   `TRNBLAS_OZAKI_GEMM_LOADS` selects the loads:
   - `hwdge` (default): the loads above;
   - `auto`: the same loads, with the descriptor generation left to the compiler;
   - `tile`: the 0.19.1 loads, two per slice pair and K tile.
3. **Eviction (device).** Each group is scaled by 2^(7(k−1−d)) on its way out
   of PSUM and folded into an SBUF fp32 TwoSum (hi, lo) pair on VectorE,
   diagonals smallest first and each diagonal's groups in K order. In the
   pass schedule, a pass's second diagonal folds into a (hi, lo) pair of its
   own, which then folds into the first, hi then lo
   (`trnblas.ozaki.fold_passes`). A single pair for both diagonals, evicted
   as the pass completes their groups, put the smaller diagonal's many
   groups onto the larger one's partial sums: 2–3.5× the 0.20.0 error on
   long-K data without cancellation (Gram diagonals, positive data). With
   the second pair the error is at or below 0.20.0's: 2.3e-15 against
   3.8e-15 of |A||B| for the alkane20 K Gram (K = 42120), near the
   double-fp32 floor 2^-48 = 3.6e-15.
4. **Combine (device, #125).** C = RN64(hi + lo) · 2^(e_i + e_j − 12 − 7(k−1)),
   the float64 words built on the device by `_fp64_ff_bits_kernel`
   (`trnblas.fp64`, #134) from exact fp32 and bitvec ops, bitwise equal to
   the host combine `trnblas.ozaki.combine`. The (hi, lo) blocks of one band
   of output rows stay on the device and are combined in launches of at
   most 4096 columns (`TRNBLAS_OZAKI_COMBINE_COLS`; any N, #146), whose
   words are joined on the device and downloaded straight into the
   result's storage. Rows the kernel flags (a non-finite element, or a
   result outside the normal float64 range: overflow or gradual underflow)
   are recombined on the host, as are products with several K blocks;
   `TRNBLAS_OZAKI_DEVICE_COMBINE=0` keeps the host combine. A combine
   launch that fails raises under `TRNBLAS_REQUIRE_NKI` (or
   `TRNBLAS_OZAKI_DEVICE_COMBINE=require`); otherwise that band shape is
   combined on the host, with the same bits and one `NkiFallbackWarning`.
   Measured on Trn2 for one 4096 × 4096 block: 14.5 ms against 79.4 ms for
   the download and host combine.

Properties:

- **Accuracy** (max |C − C_exact| / (|A||B|), normal data, measured on Trn2):
  about 1e-12 at k = 6 (21 slice GEMMs), 1e-14 at k = 7 (28), and
  2e-16 to 4e-16 at k = 8 (36), the host fp64 BLAS level. The scaling is per
  row / column, so entries far below their row or column maximum lose
  relative precision: data spread over 10^±4 needs k = 10 for host-fp64
  accuracy (k = 8 gives about 1e-14 there).
- **Deterministic.** Every element is the same sequence of exact integer group
  sums and fp32 TwoSums whatever the tiling, so the result is bitwise the same
  at LNC=1 and LNC=2 and equals `trnblas.ozaki.reference_gemm` (the host
  reference of the kernel arithmetic) bit for bit.
- **Launches and memory (#112).** Each kernel launch computes at most a
  1024 × 1024 output block (`ozaki.LAUNCH_M`, `LAUNCH_N`): the kernel's compile
  time grows with its whole problem (240 s for one 4096³ launch at k = 8), so a
  capped block keeps one NEFF per (slices, K, block shape) for every M and N.
  At k = 8 each operand's slices take 16 bytes per element (2× fp64). Slices
  under 2 GiB are uploaded once per call and cut into blocks on the device;
  larger ones are uploaded block by block. Every launch's operands and result
  stay under 2 GiB (`ozaki.plan`). M and N blocks do not change the
  arithmetic; K is blocked only beyond ~1M at k = 8 (fp64 partial sums on the
  host).
- **Layouts.** Each operand is split in its contiguous layout (per row for
  a row-major A or Bᵀ, per column for Aᵀ or a row-major B, as the host split
  does); slices that are not K-major are transposed on the device (about
  500 GB/s). The raw fp64 bits are never transposed on the device: a device
  `permute(...).contiguous()` of int32 bit patterns did not preserve them.
- **One split for a Gram product (#184).** When op(A) = op(B)ᵀ on the same
  storage (`gemm_fp64(Y, Y, transA=True)`, `gemm_fp64(Y.mT, Y)`, or
  `gemm_fp64(Z, Z, transB=True)`), both operands split the same matrix the
  same way. B then reuses A's slices and exponents: one split instead of
  two, with the same bits. Equal values in other storage are still split
  twice. `TRNBLAS_OZAKI_SPLIT_ONCE=0` splits both operands.
- **Host split fallback.** The host split (`trnblas.ozaki.split`, same
  digits) runs under `TRNBLAS_OZAKI_DEVICE_SPLIT=0`, for an operand whose raw
  bits or digit stack reach 2 GiB (#112), and for an operand with a row of A
  (column of B) whose largest element is subnormal: its exponent comes from
  the bit length, which the device route leaves to the host.
- **Matrix-vector products are placed on the host (#174).** When op(A) has
  one row or op(B) one column (min(M, N) == 1) and both operands are host
  tensors, `gemm_fp64` computes the product in host fp64 (`vector="host"`,
  the default). A matrix-vector product reads each matrix element once, so
  on the device it costs at least the upload of the matrix (8 bytes per
  element over the host link) before any arithmetic, plus the split, the
  k(k+1)/2 slice passes over the matrix and the combine; on the host, where
  the operand already lives, it runs at memory bandwidth. Measured on Trn2
  ([#173](https://github.com/trnsci/trnblas/issues/173), the DF-SCF J build):
  (520, 120295) × (120295, 1) took 152 ms on the Ozaki route against 35 ms in
  host fp64 on two threads, and (132, 470935) × (470935, 1) 407 ms against
  40 ms. The result is the host BLAS fp64 product on torch's host threads
  (`OMP_NUM_THREADS`), with the host BLAS's accuracy and bits (which can
  depend on the thread count), not the Ozaki route's. The host error grows
  with K; the Ozaki route's exact integer sums do not, but lose relative
  precision on entries far below their row / column maximum. On those calls
  ([#174](https://github.com/trnsci/trnblas/issues/174)) max |C − C_exact| /
  (|A| |B|) was 1.2–1.8e-16 on the host against 0.07–0.31e-16 at k = 8 for
  the long-K d = Bc^T pw (K = 120295, 470935), and 0.9–1.8e-16 against
  5.8–14e-16 for J = Bc d (K = 66 to 520). `vector="ozaki"` (or
  `TRNBLAS_GEMM_FP64_VECTOR=ozaki`) keeps these products on the `scheme`
  route like any other shape, for A/B runs. Device-resident operands and
  min(M, N) > 1 are unaffected.
- **Routes.** The kernel runs on the native TorchNeuron path (Trn2/Trn3) and
  under `TRNBLAS_USE_SIMULATOR=1`. On CPU, on Trn1 (XLA), under
  `set_backend("pytorch")`, and for non-finite operands (found from the
  device exponent maxima), `gemm_fp64` is host fp64 `A @ B`. Under
  `TRNBLAS_REQUIRE_NKI=1` the off-device case raises.
- **Cost** (one logical core at LNC=2):
  - The device split costs about 0.55 ns per element, after an 8-byte
    upload per element. The host split costs about 11 ns per element at
    k = 8 on one Trn2 host core (two vCPUs).
  - The kernel runs at about 87–96 TFLOP/s of bf16 slice products.
  - The first call per operand and launch shape compiles; the NEFFs are
    cached afterwards.

  End to end at k = 8:
  - Against host fp64 on 2 vCPUs: 3.0× on (3267, 8400) @ (8400, 241), 2.6×
    on (8192, 3508) @ (3508, 241), and 10.1× at 4096³.
  - Against a 12-vCPU host: 1.5–2.2× from 2048³ up, and about 2× slower on
    the narrow DF-MP2 shapes. There, the upload and the split of A already
    take as long as the 12-vCPU host GEMM.

  See [Benchmarks](../benchmarks.md#device-split-123).

`alpha` / `beta` are not taken: scale the fp64 result. Batched operands are
not supported.

### `scheme="ozaki2"` (prototype, [#132](https://github.com/trnsci/trnblas/issues/132))

The Ozaki scheme II (Ozaki, Uchino and Imamura, arXiv:2504.08009) in place
of the slicing above; `scheme="ozaki1"` stays the default. Host half:
`trnblas/ozaki2.py`; kernels: `trnblas/nki/ozaki2_kernels.py`.

1. **Scale (host).** Row i of A by 2^mu_i and column j of B by 2^nu_j, then
   round to integers. The exponents come from the Cauchy–Schwarz bound
   ||Ā_i||·||B̄_j|| ≤ M/4, with M the product of the moduli.
2. **Residues (host).** Balanced residues modulo `moduli` (n) pairwise
   coprime odd moduli below 2^7 (127, 125, 123, ...), |r| ≤ 63, exact in bf16.
3. **Residue GEMMs (device, one launch for all moduli).** One bf16 GEMM per
   modulus with fp32 PSUM groups of 4096 terms (4096·63² < 2^24, exact),
   and a 4-instruction VectorE modular reduction at each group close, then
   a canonical residue.
4. **CRT (device).** Exact fp32 integer ops: limb sums of the CRT weights,
   the quotient by M, carries to balanced digits, packed digit pairs; the
   host sums the top few in fp64 and unscales.

`moduli` is the precision knob, about 3.3 bits per modulus (n GEMMs, against
k(k+1)/2 for Ozaki I). The default of 17 gives about 53 bits of |A||B|, the
level of `slices=8` (36 GEMMs). The result is deterministic: residues are
canonical, so every bit is a function of the scaled integers only,
independent of the tiling and the LNC split, and equals
`trnblas.ozaki2.reference_gemm`.

On Trn2 (one logical core, LNC=2, kernel time on resident operands, #132),
the device result is bitwise equal to `reference_gemm` at LNC=1 and LNC=2.
At 53 bits, the fused kernel (`crt_mode="fused"`) takes 0.57× Ozaki I's
kernel time at 4096³ and 0.53× at 8192³. On the DF-MP2 shapes
(3267, 8400, 241) and (8192, 3508, 241) it takes 0.53× and 0.57×. At
2048³ and below it is no faster (1.0× at 2048³, 2.0× at 1024³). End to
end, the prototype loses to Ozaki I, because it still scales and reduces
the operands on the host.

## `symm(alpha, A, B, beta=0.0, C=None, side="left", uplo="upper")`

Symmetric matrix-matrix multiply. No NKI kernel: torch on the operands'
device; on the native path, large host problems run as upload + aten.

## `syrk(alpha, A, beta=0.0, C=None, uplo="upper", trans=False)`

Symmetric rank-k update: `C = α·A·Aᵀ + β·C` (or `AᵀA` when `trans=True`).

On Trn1 (XLA path) and under `set_backend("nki")`, dispatches to a
dedicated NKI kernel (`trnblas.nki.nki_syrk`): loads `A` once into SBUF for both operand roles, avoiding the
`A.T.contiguous()` HBM write that `gemm(A, A.T)` would otherwise issue.
Return value is the dense symmetric matrix (both triangles populated);
a small post-kernel `0.5·(C + Cᵀ)` symmetrisation protects against fp32
reduction-order asymmetry. On the native path, `auto` routes it like
`gemm` (aten on the device, or host CPU for small host calls).

As in BLAS (`dsyrk`, `cublasSsyrk`), only the `uplo` triangle of an `n×n`
`C` is referenced; the other triangle is ignored (since 0.11.0, #74). A `C`
whose off-diagonal entries all lie in the opposite triangle still uses that
triangle and emits a `DeprecationWarning`: pass the matching `uplo`. A `C`
that broadcasts against the result (scalar, row, column) is added and the
sum symmetrised.

## `trsm(alpha, A, B, side="left", uplo="upper", trans=False, diag="nonunit")`

Triangular solve: solves `op(A)·X = α·B` (or `X·op(A) = α·B` when `side="right"`).

On Trainium + `side="left"`, dispatches to a blocked panel algorithm
(`trnblas.nki.nki_trsm`): tiny diagonal panels solve via
`torch.linalg.solve_triangular`; trailing off-diagonal updates run
through `nki_gemm` (Trn1 / `set_backend("nki")`) or aten on the device
(native `auto`). On the native path, host operands solve with LAPACK on
the host instead (v0.9.0). Covers all combinations of `uplo ∈ {"upper", "lower"}`,
`trans ∈ {True, False}`, `diag ∈ {"unit", "nonunit"}`. `side="right"`
falls back to direct `torch.linalg.solve_triangular`.

## `metric_inv_half(J)`

Cholesky inverse factor of an SPD metric: `X = L^-T` where `J = L·Lᵀ`, so
`A @ X` is the density-fitting metric contraction. On the native path with
`J` on the `neuron` device and naux ≤ 1024, the factor is computed in
float64 LAPACK on the host and uploaded once; otherwise it is
`torch.linalg.cholesky` + `trsm` (v0.8.0). `TRNBLAS_METRIC_SOLVE=auto|host|device`
overrides the choice.

## `trmm(alpha, A, B, side="left", uplo="upper", trans=False, diag="nonunit")`

Triangular matrix-matrix multiply: `B = α·op(A)·B`.

## Flag values

`uplo` takes `"upper"` / `"lower"`, `side` takes `"left"` / `"right"` and
`diag` takes `"unit"` / `"nonunit"`; the BLAS letters (`"U"`/`"L"`,
`"L"`/`"R"`, `"U"`/`"N"`) are accepted too, in either case. `trans`,
`transA` and `transB` are bools; the BLAS characters `"N"` / `"T"` are
accepted. Any other value raises `ValueError` (the same rules apply to the
Level 2 ops).
