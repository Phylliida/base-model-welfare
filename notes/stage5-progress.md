# Stage 5 (firings and sources): progress

Port of neuron-lens `scripts/17_firings.py` / `neuron_lens/{firings,sources}.py` to GLM-4-32B-Base on the jspace
stack. Plan: `neuron-lens-port-plan.md` section 9. Run guide: `stage5-run.md`. Written 2026-11-30 / 12-01 while both
GPUs ran the exact S-lens fit: everything was built in `llama.cpp/build-cpu` and tested on the CPU backend only
(`CUDA_VISIBLE_DEVICES=""`), on tiny subsets. The CUDA paths are written but **untested**.

## Files (all new; nothing existing was edited except one appended CMake target)
- `llama.cpp/tools/jspace/jlens-firings.cpp` + target appended to `llama.cpp/tools/jspace/CMakeLists.txt`
  (links `jlens-model.cpp` only; its forward block is its own, since `glm_block` is static in jlens-graph.cpp).
- `base-model-welfare/homeo/neuronlens/stage5_io.py`: the plan format and readers of the tool's output.
- `.../firings_plan.py`: writes `neuronlens/stage5/plan.bin` from the stage-2 state (or the acts tables when they exist).
- `.../firings.py`: `neurons/firings/L{LL}.parquet` + neg_lobe; `.../sources.py`: `neurons/sources/L{LL}.parquet` + summary.
- `.../test_stage5.py`: the cross-checks below.
- `neuronlens/stage5/plan.bin` (922 MB, made from neurons.s{0,1}.bin; K = 32, n_ctx = 5).

## Design (decisions and why)

Corpus facts that set the costs: 7,970 documents of 256 tokens (2.03M positions). Stage-2 state keeps K = 32 top
documents per pole (their catalog: 64). Every top firing has `top_val > 0`, so 61 x 46,080 x 32 = 90M firings
(11.3k per document, max 82k); source firings (first 5, L1-L60) 13.8M (1.7k per document, max 19k).

1. **One C++ tool on our ggml stack, own forward graph** (as plan 9.3). Same ops as the jspace forward (explicit f32
   attention, NORM-mode partial rope); post norms computed as `x * s * gamma` with the tapped `s`. The forward runs in
   graphs of 16 layers (`--fwd-group`) sharing one allocator: the device-side taps of every layer (`z`, `a`, `s_pa`,
   `s_pf`; 1.7 GiB; under `--writes q8` the int8 round-trips `z~`, `a~`) are copied into persistent tensors, the host-side ones (`h_mid`, `mlp`, raw `a`, the last output)
   are downloaded after each group. Why not libllama + eval callbacks: every capture forces a sync and a host copy,
   and the split needs the taps on the device anyway.
2. **The split as one covector per firing.** A source X's share `1/2 (g_X/g + u_X/u)` = `c . X` with
   `c = 1/2 (r_g/(r_g.x) + r_u/(r_u.x))` (the norm scale cancels). One product per source layer instead of their two
   (`rg @ downs`, `ru @ downs`): 120 PFLOP for neurons + 32 for heads, not 240 + 64. Same numbers as theirs.
3. **Exactness on quantized weights (`--writes`).** llama.cpp's quantized matmuls round their input to int8 blocks
   (Q8_K on the CPU, q8_1 in CUDA's MMQ), so the model's writes are `W a~`, not `W a`, and a split over `W a` misses:
   measured `|sum - 1|` up to 1.4e-1 at L1 (a small `r_g.x`, 1/g in `c`), ~1e-2 elsewhere (`--writes raw`).
   - **`deq` (default):** the forward runs the two write products (attn_output, ffn_down) on those weights
     dequantized in-graph (`get_rows` of every row -> F32; supported for K-quants on CUDA), as F32 products. The
     source products dequantize the same weights inside out_prod, so the split is exact on any backend with F32 math.
     Costs ~5.6 TFLOP of FP32 per document (~0.3 s on a 3090) and +0.5 GiB of compute buffer. The other projections
     (q, k, v, gate, up) keep the quantized kernels.
   - `q8`: keep the quantized kernels and feed them `a~ = dequant(quant(a))` computed in-graph (CPU: ggml's Q8_K
     quantizer in a custom op; CUDA: a copy through Q8_0 = MMQ's q8_1 values). Requantizing `a~` returns the same
     integers, so the forward is unchanged and the split over `a~` / `z~` is exact on the CPU (measured 2e-7-2e-6). On
     CUDA MMQ also stores each q8_1 block's sum in half precision for the K-quants' min term, which would leave ~1e-4
     of a write; hence `deq` is the default. In `q8` the raw `a` is still what fires-with and pole signs use (at L0 the
     round-trip zeroes small activations in blocks holding a massive one: up to 12,500 at L0).
4. **Where each piece runs.** Device: the forward; per chunk of <= 1024 source firings sorted by layer (descending, so
   firings with M > l are a prefix) and per source layer l: `out_prod(W_down_l, c * gamma_pf_l)` (the fork's out_prod
   dequantizes quantized weights in 256 MiB chunks: exact weights, no copies), times `a~_l(t) s_pf_l(t)`; the same
   with `W_O_l`, `z~_l(t)`, `s_pa_l(t)`, summed per head. Host: `r_g.x`, `r_u.x` for every firing in float64 (rows
   dequantized from the GGUF mmap with ggml's `to_float`), the embedding share, the firing sums, the top-256 merge,
   the fires-with lists (per position, active poles sorted by rate, then per firing the first 1024 of layers < M).
5. **Precision on CUDA.** ggml-cuda's cuBLAS handle runs F32 products at TF32 (10-bit mantissa). Our shares cancel
   heavily (sum |share| ~ 70 at L60 for a sum of 1), so TF32 would give `|sum - 1|` ~1e-4-1e-3. Default: F32 products
   with `NVIDIA_TF32_OVERRIDE=0` (FP32; on a 3090 the same peak rate as TF32); the tool warns when it is not set.
   `--f16-products 1` (F16 tensor cores, 2x) is the speed option; `c` is sent unit-normalized with its norm as a
   per-firing scale, so F16 is safe from underflow. Shares are downloaded as F16 by default on GPUs (only the stored
   top-256 values; the kind sums are reduced in F32 on the device).
6. **Outputs** (raw arrays in `--out DIR`, meant for `/dev/shm`; `stage5_io.py`): `rec.f32` (per firing r_g.x,
   r_u.x, mean x^2, s_pf -> Python computes parallel / orthogonal / neg_lobe as `firings.self_map` / 06_activations),
   `sums.LXX.f32` (per pole sums of before / mlp / pred, f32, 3.4 GB per layer), `src.LXX.{dense.f32, driven.bin,
   with.i32, slot.u8}` (per pole sums of the kind shares and the max error; per firing slot the top-256 neuron sources
   and the <= 1024 fires-with candidates; processed-slot marks), `done.u8`. Python applies their `merged` /
   `top_by_row` / `fires_with` / `head_list` / `pole_list` (ported, MIT notice) and the lens reads (reusing
   `reads.layer_reads`, `reads.s_tops`, `common.Lens`; `pred` needs `renorm=False`, which `reads.layer_reads` lacks,
   so firings.py has a 25-line `layer_reads_raw`).
7. **Two GPUs = one process, two workers** (`--devices 0,1`), sharing the host accumulators (striped mutexes). Two
   processes would need two copies of the 207 GB of sums.
8. **Resume.** A document's results are committed together, then marked in `done.u8`; SIGINT/SIGTERM finish the
   current documents and exit (code 2); rerunning the same command continues (`meta.txt` must match). Tested.
9. **neg_lobe** goes to `neuronlens/stage5/neg_lobe/L{LL}.parquet` (keys, `neg_lobe`, `neg_lobe_n`) and, unless
   `--no-acts`, into `neurons/acts/L{LL}.parquet` (column added/replaced in an existing acts table after checking its
   keys, else a keys + neg_lobe table), where `common.lobe_signs` already looks.

## Tests (CPU backend, 2026-12-01; all numbers measured)
Runs over documents 0, 1970 (layers 0-3, sources at L1-L3, 4 per layer), 7189 (sources at L12/L30/L60, 3 each,
chunk 4; and all 61 layers of records and sums with 1 source firing per layer), and 0/1970/7189/2401.
- **Built-in exactness** (`|emb + heads + neurons - 1|`, max per layer): `--writes deq` (default) 1.3e-6 (L1),
  1.8e-6 (L2), 8.9e-7 (L3); over all layers 1-60 on doc 7189 max 7.5e-7, median 1.9e-7. `--writes q8` 7e-7 / 2e-6 /
  2e-7, and 3-4e-7 at L12/L30/L60, <= 1.2e-6 at every layer 1-60. `--writes raw`: 1.4e-1, 7.7e-3, 9.5e-3.
- **Independent cross-check** (`test_stage5.py`; same numbers in `deq` and `q8`): every dumped firing recomputed in float64 from the taps with weights
  dequantized by gguf-py (independent of ggml's dequantizer): r_g.x 1-2e-8 relative; emb share 6e-9; head shares
  2-5e-7; neuron-share sum 3e-7 to 9e-7; recomposition |emb + heads + neurons - h_mid| / |h_mid| 1e-6 (2.4e-7 at
  L12-L60); top-256 neuron sources: ids 100% identical, values within 7e-7. Same at L12/L30/L60 (streaming all 61
  layers' weights).
- **Forward graph vs a float64 torch block** (from the tapped previous output; relative Frobenius): `deq` block 0
  h_mid 1.4e-3, a 1.4e-3, z 3e-3; block 1 h_mid 6e-3 / 3e-2 (the two documents; layer 1's attention cancels most of
  the residual: |h_mid| 2.4 vs |h_in| 12, so int8 input rounding is amplified ~5x); blocks 2-3 1-3e-3. `q8` blocks
  30/60: h_mid 1e-3 / 4e-3, z~ 3-4% (includes the round-trip).
- **Stage-2 agreement**: our raw activation at the 10,137 top firings of doc 7189 (all layers) vs `top_val` from
  homeo-neurons (libllama on the GPU): median relative difference 1.5e-2, 99th pct 0.10, max 0.40 (near-ties between
  positions and the layer-1 cancellation; two int8 forwards differ at this level).
- **Tool outputs**: rec (mean x^2, s_pf) vs taps 5e-8; firing sums of single-firing poles vs taps 1.2e-7.
- **Tables**: firings and sources schema identical to their release footers (names, types, order; with the S-lens
  path exercised on a partial S-lens checkpoint); keys in neuron_keys order; -1/NaN/'' padding and pole 0 padding as
  theirs; n_firings = plan count; parallel/orthogonal vs whole-vector float64 1e-6 to 2e-5; neg_lobe vs signs of
  r_g.x from the dumped h_mid exact; sources of single-firing poles vs the dump: emb/heads/neurons shares 3e-7,
  driven ids 100% and values 4e-8, driven_head ids 100%, with ids 100%.
- **Concurrency and resume**: 1 worker, 2 workers (`--devices cpu,cpu`) and an interrupted-then-resumed run give
  bit-identical rec, sums, dense, driven, with and slots.

## Measured speed (CPU, contended box) and projections
- CPU: forward 15-20 s per document with 32 threads (other jobs running); host phase A for 10,137 firings (dequant
  2 rows, float64 dots, firing sums into all 61 layers) 0.2 s; sources limited by the CPU out_prod (it dequantizes the
  whole weight per firing column): ~0.25 s per firing-layer. CPU is for tests only.
- Full-size table merges (synthetic, one layer at M = 60): driven 17 s, fires-with 15 s on 32 threads.
- GPU projection per document per 3090 (estimates, see stage5-run.md): forward 0.5 s (0.2 s plain prefill at the
  measured 1,450 tok/s + ~0.3 s for the FP32 write products of `deq`), source products 19 TFLOP ~0.8-1.0 s at FP32
  (~0.5 s at F16), downloads ~2.2 GB of taps + ~2.4 GB of F16 shares ~0.3 s pinned, host ~0.35 s (not overlapped in
  this version) -> ~2 s per document per GPU -> **~2.3 h on both GPUs** (1.5-3 h).
- Memory per GPU (CPU-measured buffer sizes): model 16.7 GiB (no output.weight) + persistent taps 1.70 GiB + forward
  compute 1.07 GiB (`deq`, 16-layer groups; 0.61 in `q8`) + source graph ~0.2 GiB + out_prod staging 0.25 GiB.

## Open issues / notes for the coordinator
- **Untested on CUDA**: the `deq` write products (get_rows of Q4_K/Q5_K weights + cuBLAS SGEMM; expected exact with
  NVIDIA_TF32_OVERRIDE=0, ~1e-3 at TF32), the out_prod paths with a transposed F32 / cast F16 src1, two CUDA workers in
  one process, and GPU1's memory headroom (~20 GiB in all; `--fwd-group 8 --chunk 512` lower it). The smoke test in
  stage5-run.md checks `|sum - 1|` <= ~1e-5.
- **K = 32 vs their 64**: firings / parallel / orthogonal / neg_lobe use 32 top firings per pole. Rerun stage 2 with
  `--topk 64` (~30 min of GPU) and `firings_plan.py` before the full run to match theirs; sources are unaffected (first 5).
- **act_top**: theirs is torch's (lower) median of the top 24; `edges.act_tops()` uses np.nanmedian (mean of the two
  middle values). firings_plan.py follows theirs. Suggest edges.py switch (it is not mine to edit).
- **reads.layer_reads** has no `renorm=False`; firings.py carries `layer_reads_raw` for `pred`. A `renorm` flag in
  reads.py would remove the copy.
- **Stage-2 binning** (not stage 5): homeo-neurons bins |x| with `edges[b-1] <= |x| < edges[b]` from the truncated bf16
  pattern; theirs `edges[i-1] < |x| <= edges[i]` after round-to-nearest bf16. Rates differ slightly at power-of-two edges.
- **Head sources: TODO.** Our port has no head top firings yet (stage 2 did neurons only). Design for later, in the
  same tool: value and query channels are one covector per firing (the value read is the same covector at every
  attended position, weighted by p_s r_v(s) inv(s), so `share_j = (r . w_j) sum_s alpha_s a_j(s)+-`); the key channel
  needs one covector per key position (rope rotates q per position): ~14.6k firings x ~128 positions ~ 16 PFLOP, i.e.
  +15% over the neurons. Needs a heads acts pass (top firings, attended source) first.
- `--f32-writes N` is a CPU test aid (stored F32 copies of attn_output / ffn_down of the first N layers); `--writes deq`
  supersedes it.

## Test artefacts
Scratch (`/tmp/claude-1000/-home-bepis-prog-llm-tests/dee744ce-632c-4a4c-a07e-e4db44d1fe50/scratchpad/stage5/`, session
scratch, may vanish): `t9/` (tool output, `--writes deq`, docs 0 and 1970, rec/firing layers 0-3, sources L1-L3, 4 per
layer) and `t9dump/` (taps and per-firing details) reproduce the checks:
`python3 base-model-welfare/homeo/neuronlens/test_stage5.py --out .../t9 --dump .../t9dump --docs 0,1970 --blocks 0-3`
(add `--tables <catalog>` after running firings.py / sources.py with `NL_CATALOG`, `NL_STAGE5`, `NL_SUMMARY` pointed
at scratch; never at the real catalog for a test run, since firings.py also writes neg_lobe into the acts tables).

## Next steps
1. After the S-lens fit: rebuild in build-avx2 (`cmake -S llama.cpp -B llama.cpp/build-avx2` to pick up the new
   target, then `--target jlens-firings`), run the GPU smoke test of stage5-run.md, then the full run.
2. Optionally rerun stage 2 with `--topk 64` first and regenerate the plan.
3. Tables (firings.py on a free GPU or the CPU; sources.py on the CPU), then reads/edges can be redone with the
   neg_lobe lobe signs.
