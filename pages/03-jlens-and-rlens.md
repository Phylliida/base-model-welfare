# J-space, the J-lens and the R-lens

[Back to index](../README.md) · Related: [value lens](04-value-lens-and-difficulty.md), [loom](07-loom.md), [tooling](11-tooling-and-methodology.md)

The J-lens is the oldest piece of the stack: it was built and fitted on 2026-09-27..10-07, before the homeostasis sessions (whose transcripts start on 2026-10-13), on the fork's `j-lens` branch. The sessions documented in this wiki discovered and reused it rather than refit it. What follows is reconstructed from the fork's code and commits, the fit logs at the top of the workspace (`fit*.log`, `rlens*.log`, `xpos*.log`, `smoke*.log`) and the headers of the matrix files; there is no written record of how the fits were validated beyond the code's own checks (see "Gaps").

## What it is

The Jacobian lens (reference implementation in `jacobian-lens/`, companion code for "Verbalizable Representations Form a Global Workspace in Language Models", transformer-circuits.pub 2026) reads out what a residual-stream vector at layer l is disposed to make the model say:

lens_l(h) = unembed(J_l h), with J_l = E[d h_final / d h_l],

the average input-output Jacobian over a text corpus (prompts, source positions, current and future target positions). The reference code fits it on Hugging Face models; the fork reimplements it for the GLM-4 GGUF in `llama.cpp/tools/jspace/`, with a hand-built GLM-4 graph (`jlens-graph.cpp`, `jlens-model.cpp`) and ggml's backward pass. "J-space" in the sessions means this machinery: the hand-built graph that can run forward and backward over the 4-bit weights. Every gradient method in this project (S2(c) steering optimization, the value lens, the exact value lens, branch gradients, B2 score-function identification) is built on it.

The **R-lens** is the same transport fitted with an LRP-style backward ("relevance" rules, `jlens_build_forward_lrp` in `jlens.h`): RMSNorm uses the LN-rule (its inverse norm is a detached leaf) and SwiGLU uses an identity-plus-half rule (0.5 (g sig(g)) up_detached + 0.5 silu(g) u). The forward value is unchanged; only the backward differs. The user calls the served matrix "the r-lens"; the loom and the server treat both kinds of file the same way.

The **S-lens** came up on 2026-11-11 as the input-side counterpart (K_L = mean over t of sum over s <= t of dh_L(t)/de(s); Vogel's K-lens under RelP rules, the transpose of the R-lens). On Qwen3 it is strong only at layers 0-8; for GLM it would cover roughly layers 0-15 of 61 and is not useful for the L40-43 probes. It was proposed together with a port of the `stdlogits/neuron-lens` pipeline (17 scripts, Qwen3-8B / Gemma only; it would need GLM-4 support, the ~64 GB HF weights and about a week of both GPUs). The user agreed to that port in principle ("ideally we can use our existing dataset too") but no agent was launched. The same day the S-lens (and the true-derivative **K-lens**) was implemented in `jlens-fit` and fitted on the R-lens's corpus; see "S-lens, K-lens and the R-lens backward fix" below.

## The estimator (`tools/jspace/jlens-fit.cpp`)

- Seed the backward pass at the target block's output with Gaussian probes V ~ N(0, I) ([n_embd, n_tokens]); read the VJP U_l = d(V . h_target)/d a_l at every block output; accumulate M_l += V U_l^T, so E[M_l] = E[J_l] summed over positions. Cross-position terms vanish in expectation because probes are independent across positions, so all positions of a window are probed in one backward pass.
- `--xpos`: the reference estimator. The same probe vector at every valid position, so E[M_l] sums the Jacobian over all (source t, target t') pairs, not only t' = t.
- `--skip-first 16`: excludes the first 16 positions and the last one (attention-sink handling, as in the reference).
- `--target-layer N`: seed at block N instead of the final block (the paper's default is the penultimate layer; the rollout fits use block 59, so layer 60 gets no gradient and is zero in the served lens).
- File format `.jlns`: magic "JLNS" (bytes `SNLJ` little-endian), version, n_embd, n_layer, n_probes, n_positions, then n_layer x n_embd x n_embd f32 in ggml column-major order (so J u = u @ reshape(D, D) in NumPy), and from version 2 a config trailer (skip_first, xpos, target_layer, n_tokens, next_chunk) so resumed runs cannot mix estimators. Since 2026-11-11 the trailer also records the lens kind (0 J, 1 R, 2 S, 3 K) and the shard (i, n). Resumes refuse files of another kind or shard and files without a kind (everything fitted before 2026-11-11). J_l = M_l / n_positions is left to the reader. Each file is 9.2 GB (61 x 6144² x 4 bytes). `jlns_to_gguf.py` converts to a GGUF with tensors `j_lens.blk.{l}.weight`.
- Cost on one 3090: ~0.4-0.75 s of compute per probe per 128-token window plus 1.5-2.5 s of host accumulation; 8.58 GB of host RAM for the accumulators; the R-lens graph needs a 2.1 GB "dt" buffer (a smoke run at 128 tokens hit OOM in `smoke_rlens.log`).
  - Since 2026-11-11, `--acc-batch K` stages K probes' VJPs on the GPU and does one out_prod and one download per layer per batch. That brings the R-lens to 0.87 s per probe at K = 6 (was 2.0 s).
  - `--shard i/n` splits the windows across processes, one per GPU. Probes are seeded per window, so the shards draw the same probes as one unsharded run.
  - `homeo/jlns_merge.py` adds the shard files up. Merged S shards are bit-identical to an unsharded fit; R shards match to 6e-8.

## The fits (from the file headers in `/mnt/models/jlens/`)

| File | Kind | Corpus | Window | Probes / source positions | Finished |
|---|---|---|---|---|---|
| `jlens_glm4_q4k_30.jlns` | J-lens | FineWeb ids, 30 windows | 64 | 240 / 15,360 | 09-27 |
| `jlens_glm4_q4k.jlns` (+ `.gguf`) | J-lens | FineWeb ids, 400 windows (stride 20,000) | 64 | 3,200 / 204,800 | 09-27 |
| `rlens_test30.jlns` | R-lens | FineWeb, 60 windows | 32 | 480 / 15,360 | 09-27 |
| `rlens_glm4_q4k.jlns` (+ `.gguf`) | R-lens | FineWeb, 800 windows | 32 | 6,400 / 204,800 | 09-28 |
| `jlens_xpos_30`, `jlens_xpos_ref30`, `jlens_xpos_ref30_w128` | J-lens, cross-position tests | FineWeb | 64 / 128 | 240 each | 09-28 |
| `jlens_xpos_w128.jlns` (+ `.gguf`) | J-lens, xpos | FineWeb | 128 | 40,000 / 4,440,000 | 09-30 |
| `jlens_rollout_w128.jlns` | J-lens, xpos, target block 59 | `rollout_ids.bin` (393,217 tokens of model rollouts), 2,000 windows | 128 | 40,000 / 4,440,000 | 10-02 |
| `rlens_rollout_w128.jlns` | R-lens, xpos, target block 59 | `mixed_ids.bin` (504,498 tokens), 2,000 windows | 128 | 40,000 / 4,440,000 | 10-06 |
| **`rlens_rollout_mixed.jlns`** | **R-lens, xpos, target block 59, skip 16** | **`mixed_ids.bin`, continued to 3,930 windows** | **128** | **57,160 / 6,344,760** | **10-07** |
| `lensfit/slens_rollout_mixed.jlns` (big disk, not `/mnt`) | S-lens, xpos, skip 16, all 61 blocks | `mixed_ids.bin`, all 3,941 windows | 128 | 63,056 (16 per window) | 11-11 23:02 (halves kept as `keep.*`) |
| `lensfit/rlens_rollout_mixed_v2.jlns` | R-lens with the fixed backward, xpos, target 59, skip 16 | `mixed_ids.bin`, all 3,941 windows | 128 | 63,056 (16 per window) | 11-12 14:35 (halves kept as `keep.*`; see "Lens reliability") |

The served file is `rlens_rollout_mixed.jlns` (backup in `/data2/homeo/artifacts/jlens/`). Its corpus `mixed_ids.bin` is the concatenation of `rollout_ids.bin` (the 192 FineWeb-seeded rollouts of `data/rollouts.jsonl`, ~2k tokens each, generated 2026-09-30 by `gen_rollouts.py`) and `rollout_ml_ids.bin` (54 rollouts from 18 hand-written multilingual seeds in `data/ml_seeds.txt`, `data/rollouts_ml.jsonl`, 2026-10-05). **Caveat found on 2026-10-13 and again on 10-20:** `gen_rollouts.py` never set `min_p`, so llama-server's default `min_p 0.05` truncated every one of these rollouts (mean surprisal 0.51 nats against mean entropy 0.70; only 0.15% of tokens above 5 nats). The lens was therefore fitted on slightly sharpened model text, not on pure ancestral samples. `gen_rollouts.py` was fixed on 2026-10-20 ([tooling](11-tooling-and-methodology.md)); the lens was not refitted.

The FineWeb corpus is `fineweb.txt`, the first 40 MB of FineWeb shard 000 extracted by `extract_fineweb.py` (documents joined by blank lines, no end-of-text tokens), tokenized to `fineweb_ids.bin` (8,769,210 tokens). The same ids feed most later experiments (VL1 windows, B2 prompts).

## S-lens, K-lens and the R-lens backward fix (2026-11-11)

**Implementation.** `jlens-fit --slens` / `--klens` fit K_l = E[sum over s <= t of dh_l(t)/de(s)] in forward mode.
- `jlens_build_forward_tangent` / `glm_block_tangent` is a primal + tangent graph. It pushes `--dim-batch` probe directions through all 61 blocks in one pass, tiled along the token axis.
- The accumulator is M_l += D_l V^T: rows are block-l components, columns embedding components (J = M / n_positions).
- `--slens` uses the R-lens rules: LN-rule norms, identity + half SwiGLU, true attention. It is therefore the exact transpose of the R-lens backward.
- `--klens` uses true derivatives, so it is the transpose of the J-lens backward.

Two numerical details:
- **Weight matmuls on tangents.** These go through cuBLAS on per-column-normalized f16 operands. MMQ's 8-bit activation blocks gave 2-7% linearity noise in deep blocks, and coherent `--xpos` seeds overflowed f16 without the normalization.
- **Seed scaling.** Probes are scaled by 1/64 (unit probes are ~50x the embedding scale) and the scaling is undone on accumulation.

**Validation (`--tangent-check`).** The check compares u . D(v) with v . VJP(u) against the backward graph, for 12 random pairs over the valid positions.
- K vs J: 1e-3 at block 20 (4e-4 without TF32).
- S vs R before the fix: 3e-4 at block 0, but 1.5% at block 20 and 2.5-3.5% at block 59. It rose to 17% at block 20 with TF32 off, even though the forward's own linearity stayed at 1e-3.

**The cause was in the R-lens backward.** The LRP graph replays the forward with frozen leaves (rms_inv, sig, silu, up) and different ops. Its forward values therefore differ from the true (dt) forward by rounding at first.
- MMQ's activation rounding blows few-ULP differences up to the rounding-step level: 0.5% by block 1 and ~1.3% after. The same happens between any two forwards that round differently, for example two batch shapes.
- ggml autodiff linearizes attention at the graph's own (drifted) q, k, v and P, while the forward-mode S-lens uses the true primal.
- The fix (`a6343f168`): the dt graph also exports each block's q, k, v and P. The LRP graph's attention becomes its first-order expansion around them, so the graph is affine in its live tensors, and every coefficient its backward reads is a dt (true-forward) value.
- After the fix, S vs R is 4-7e-4 at blocks 20 and 59.
- `00c5dbc80` then cut the R graph's VRAM: one `sig*up` leaf instead of two, no dt logits, and no `output.weight` loaded for fits. That makes an R fit fit next to GPU1's display.

**Independent audit.** A separate audit agreed with the diagnosis and the fix. It checked numerically in float64 that the affine attention's backward is exactly the transpose of the tangent (2e-16, with a deliberately drifted live point). It also flagged:
- the merge's `next_chunk` (fixed: the coverage boundary, or a not-resumable marker)
- resuming kind-less files (now refused)
- a check that included the sink positions (now restricted to the valid range)
- comments that called the TF32 GEMMs "f32"

**Effect on the existing R-lens.** `rlens_rollout_mixed.jlns` was fitted with the drifted backward: 1.5-3.5% per-probe VJP error in deep blocks, with TF32 on as in the fit.
- The audit's estimate: the first-order part averages out across windows, leaving a bias ≲1%.
- That is far below the file's own Monte Carlo noise, about sqrt(6144 / 57,160) ≈ 33% relative Frobenius from rank-1 probes alone.
- So the refit mainly matters for exact S-vs-R comparisons.
- The refit (`rlens_rollout_mixed_v2`) uses the same 3,941 windows and 16 probes per window as the S-lens. Swapping it into the server is a separate decision.

**The fits.** `runs/lensfit_chain.sh` runs the S-lens and then the R-lens refit, each sharded over both GPUs, merges each, and restarts the lens server.
- S: GPU0 one pass of 16 directions (6.3 s per window); GPU1 two passes of 8 (8.4 s), because GPU1 also drives the display.
- R: GPU0 `--acc-batch 6`, GPU1 4.
- Estimated ~4.6 h + ~9.1 h.
- A crashed shard resumes from its checkpoint, with half its batch after two failures.

## Lens reliability (2026-11-12)

The test is neuron-lens's lens validation (`homeo/lens_read_agreement.py`). For 256 random MLP neurons per block, does a neuron's top read token agree between two independent fits?
- **S read:** c·K(e_v − ē), c from the gate and up rows times γ_ffn.
- **R write:** W_U · norm(J w), w = γ_post ⊙ W_down column.

**Read agreement (top-1 / top-10):**

| lens and fit pair | blocks 5-20 | block 30 | block 40 | block 43 | blocks 50-55 |
|---|---|---|---|---|---|
| old (served) R-lens, windows 0-1,999 vs 2,000-3,929 (**shared probes, inflated**) | 0.01-0.05 / ≤0.08 | 0.10 / 0.16 | 0.16 / 0.24 | 0.29 / 0.37 | 0.45-0.48 / 0.54-0.56 |
| J-lens, rollout fit vs FineWeb fit (**shared probes, inflated**) | ~0 | 0.14 / 0.19 | 0.12 / 0.18 | 0.22 / 0.30 | 0.47-0.60 / 0.61-0.70 |
| R-lens v2, even vs odd windows (independent probes) | 0.11-0.22 / 0.20-0.28 | 0.20 / 0.27 | 0.19 / 0.25 | 0.28 / 0.32 | 0.31-0.35 / 0.41-0.42 |
| R-lens v2 with the identity control variate | 0.12-0.22 / 0.20-0.28 | 0.23 / 0.29 | 0.21 / 0.31 | 0.34 / 0.42 | 0.64-0.73 / 0.69-0.76 |

- **2026-11-11 S-lens**, even vs odd windows: 0.62 at block 1, 0.09 at block 2, ~0 from block 4.
- **neuron-lens's Qwen lenses:** 0.89-0.99.
- **So** the loom's lens readouts at mid layers (around block 40, where our probes are) are mostly noise. Only the last ~10 blocks are half-reliable. The J-lens is no better, so the LRP rules are not the cause. (The afternoon's v2 fit and control variate below make blocks 50-55 usable, 0.64-0.73; block 40 stays at ~0.2.)

**Signal vs noise** (the inner product of two independent halves estimates the true norm, `runs/lens_diag`, scratch `snr.py`).
- R-lens off-diagonal signal-to-noise: ~1 at block 20, 1.5-2.8 from block 40.
- The identity (diagonal) part is solid except at block 0.
- S-lens: clean only at block 0; deeper, noise is 1.5-11× the signal.
- The per-window spread r (a window's position-summed Jacobian vs the corpus mean), implied by the random-probe noise:
  - R: 2.7 at block 5, 2.2 at block 20, 0.8 at block 40, ~0 at block 50+. So R's deep blocks are probe-noise limited, and exact probing helps a lot there (24 exact windows ≈ 0.16 relative noise at block 40, against 0.4 for 63k random probes).
  - S: 3-8, window-limited.

**Per-window Jacobian norms** (`jlens-fit --window-norms`, all 3,941 windows, 2 random probes each; `homeo/window_norms_analysis.py`; `runs/lens_diag/analysis_window_norms_{S,R}.txt`).
- **S-lens: an extreme heavy tail.** From block 2 on, the top 1% of windows (~40) carry 91-98% of sum ‖K_w‖², and the maximum is 100-570× the median. Window 1081 (Spanish biographical prose) alone is 6× the runner-up.
  - Most of the mass is in odd windows (74-91%), which explains the S-lens halves' asymmetry.
  - Not repetitive text: correlation with copyability ≈ 0. The top windows are ordinary prose in several languages.
  - Block 0 is normal (top 1% = 3%).
- **R-lens: no heavy tail.** The top 1% hold 1-14%; max/median ≤ 16 at block 0 and ~1.2 at block 59. Its noise is ordinary sampling spread.
- **Not the cause:**
  - per-position residual norms (rollout-probe captures: the top 1% of positions hold 1-5% of the sum of rms² at every block);
  - GLM's massive-activation dimensions (dim 4053 carries ~46% of the median position's |h|² at block 50, but excluding the top 20 rows leaves the S split-half unchanged).
- **The S monsters are real Jacobians, not an LRP-rule artifact** (afternoon test below).
- **The remedy looks cheap:** excluding or down-weighting the top ~1-2% of windows removes over 90% of the S noise variance.

**The R-lens v2 and two noise findings (2026-11-12 afternoon).** The refit finished at 14:35 and was merged into `lensfit/rlens_rollout_mixed_v2.jlns` (63,056 probes, 6,999,216 positions; the halves kept as `keep.*`). The server still serves the old file.
- **The old "independent fit" comparisons shared their probes.** Until `a6343f168` jlens-fit seeded one probe stream per run. A resumed or separate run with the same seed therefore drew the same probe vectors again.
  - The probes' sampling noise is stored exactly in the target block (J_target = (1/N) Σ u uᵀ). The cosine between two fits' target-block noise is 0.88 for the J-lens rollout vs FineWeb fits, and 0.97 for the old R-lens's first run vs the whole file; independent fits give 0.
  - So both rows marked "inflated" in the table above overstate reliability at deep blocks, where this noise dominates. The v2 halves (per-window seeding, even vs odd windows) are independent (cosine −0.000).
  - Honest v2 read agreement: 0.19 / 0.25 at block 40 and 0.31-0.35 / 0.41-0.42 at blocks 50-55. Blocks 5-40 are as good as or better than the old fit's numbers.
- **The identity control variate.** In deep blocks almost all of the R-lens's noise is the identity (residual) path sampled with rank-1 probes: Frobenius d/√N = 34.6 per half, against an off-diagonal signal of 15-30.
  - The target block holds exactly that noise, so J − β(J_target − I) is unbiased and removes it. The best scalar β, fitted per block on the halves, equals the block's mean diagonal (0.20 at block 5, 0.46 at 40, 0.93 at 50, 1.01 at 58), so β = tr(J)/d needs no halves.
  - Split-half (‖J_even − J_odd‖ / ‖J‖), plain → with the control variate: block 20 0.95 → 0.93, block 30 0.81 → 0.78, block 40 0.71 → 0.60, block 45 0.67 → 0.47, block 50 0.62 → 0.30, block 55 0.61 → 0.21, block 58 0.60 → 0.12.
  - Read agreement (table above) roughly doubles at blocks 50-55 (0.31-0.35 → 0.64-0.73 top-1), but gains little at blocks 5-43, whose off-diagonal structure is window-limited. Even after the gain, the reads at blocks 50-55 match the logit lens about half the time (0.50-0.53).
  - Code: `homeo/jlns_splithalf.py --cv`, `homeo/lens_read_agreement.py --cv`, and `homeo/jlns_cv.py IN OUT`, which writes a corrected file (target block = I exactly, trailer not resumable).
  - **Served since 2026-11-12 ~17:30:** `lensfit/rlens_rollout_mixed_v2cv.jlns` (`serve/config.sh`). The old lens stays at `/mnt/models/jlens/rlens_rollout_mixed.jlns`; `JLENS=<that path>` serves it again.
- **Noise budget and what neuron-lens quality would take** (`homeo/lens_noise_budget.py`). Per half, noise² = (s_w² + v_p/P) / W:
  - s_w² = E‖J_w‖² − ‖J‖² is the window spread (from the R per-window norms);
  - v_p = (d+1)(E‖J_w‖² − dβ²) is one probe's variance after the control variate;
  - P is the number of probes per window and W the number of windows.
  - The model reproduces the measured split-half: block 40 0.63 vs 0.60, block 50 0.305 vs 0.302, block 58 0.126 vs 0.126; it is ~10% high at blocks 5-20.
  - The window spread relative to ‖J‖ is 1.4-1.5 at blocks 5-20, 1.0 at 30, 0.70 at 40, 0.32 at 50, 0.09 at 58. Theirs is about 0.46 per document.
  - **Even with the control variate, the noise is almost all probe sampling:** at block 40, 16 probes per window add ~800× the window variance. More text does not help; more or exact probing does.
  - Calibration: top-1 read agreement 0.42 at split-half 0.47 (block 45), 0.64 at 0.30, 0.73 at 0.21, 0.90 at 0.13 (block 58). Roughly, 0.9 agreement needs a split-half of ~0.12; neuron-lens reports ≤0.06 with 0.89-0.99.
  - Exact-probed windows needed for split-half 0.06 (our 3,941 windows are enough text):

| block | 5 | 20 | 30 | 40 | 45 | 50 | 55 |
|---|---|---|---|---|---|---|---|
| windows for 0.06 | 2,490 | 2,150 | 1,130 | 540 | 300 | 110 | 40 |
| windows for ~0.12 (≈0.9 agreement) | 620 | 540 | 280 | 135 | 75 | 28 | 10 |

  - With random probes instead, 0.06 at block 40 needs ~2,000 probes on each of our 3,941 windows: 8M probes, 128× the v2 fit, against 3.3M exact backward passes (540 × 6,144). Exact is ~2.5× cheaper.
  - **Cost at the current backward speed** (~0.5 s per direction, ~51 min per exact window per GPU, ~2 windows per hour on both GPUs):
    - ~0.9 agreement at block 50: about 14 h;
    - ~0.9 agreement at block 40: about 3 days;
    - their 0.06 at block 40: about 11 days;
    - block 20: 11-45 days.
  - The planned 24 exact windows (`runs/lensfit_mid.sh`, ~10-12 h for R) should give split-half ~0.28 at block 40, ~0.13 at 50, ~0.41 at 30 and ~0.57 at 20: about half the v2 fit's noise for the same GPU time.
  - A batched R backward (several cotangent directions per graph, as the S fit's `--dim-batch`) would make the small 128-token matmuls tensor-core efficient. It probably cuts these times 2-3×, so it is worth building before any multi-day run. **Built the same evening, 4.2× (next section).**

## The batched R adjoint (2026-11-12 evening)

**Why the autodiff backward took 0.5 s per direction.** Its transposed weight products (`out_prod`) dequantize every weight to f32 for every direction and then run TF32 GEMMs: ~0.28 s of dequant traffic plus ~0.22 s of math (7.7 TFLOP per direction against the 3090's 35.6 TFLOPS TF32).

**What was built** (llama.cpp `31e867d58`, `38f811bcd`):
- **`jlens_build_adjoint` writes out the LRP block's adjoint** (the transpose of the S-lens tangent map). It runs B cotangent directions per pass and reads only the dt leaves. `jlens-fit --lrp --basis --r-batch B` fits with it; `--window-norms` works too.
- **f16 weight products.** ggml-cuda `out_prod` gained an F16-src1 path (F16 GEMM, F32 accumulation, 71 TFLOPS dense). The adjoint scales each cotangent column to unit rms before the cast. The large MLP tensors skip their own scaling passes: their scale is carried through instead.
- **Only the live positions [16, 127) are carried** (13% fewer columns). A cotangent at an earlier position only flows to positions before it, and none reaches position 127. Positions 0-15 enter only as context, through the leaves.
- **Checks** (`--adjoint-check`):
  - With TF32 off (`NVIDIA_TF32_OVERRIDE=0`), the f32 adjoint matches the fp32 autodiff to 2e-6, so the adjoint is exact.
  - The f16 adjoint is within 2.3e-3 of exact at blocks 0-1 and 9e-5 near the target, the size of TF32's own error (both keep a 10-bit mantissa).
  - The live-position version matches autodiff at every live position to ≤6e-4.

**Speed per direction** (GPU0, target 59): autodiff 504 ms; adjoint TF32 at B=32 234 ms; f16 at B=64 148 ms, 135 ms after fusing the MLP scaling, **120 ms** with live positions only. That is 4.2× faster, ~78% of the f16 tensor peak for 6.7 TFLOP. B=128 does not fit in VRAM.
- **One exact window** (6,144 directions) now takes ~12.5 min per GPU, so ~230 windows per day on both GPUs.

**int8 tried and dropped** (`--r-int8`): transposed Q8_0 weight copies on ggml's int8 MMQ kernels.
- On blocks 1-4 it ran at 5.3 vs 8.4 ms per direction (1.6×), with 0.6-1.5% error against autodiff that grows per block (MMQ rounds activations to 8-bit blocks).
- The full model's transposed copy (~31 GB) would also need the two GPUs to split the layers and a CPU forward. So f16 stays.

**What a day buys** (noise budget above, at ~230 windows):
- split-half ≈0.04 at block 50 and 0.07 at block 45, both neuron-lens quality or better;
- ≈0.09 at block 40 (≈0.9 read agreement);
- 0.13 at block 30 and 0.18-0.2 at blocks 5-20.

Their full setup (1,000 exact 128-token documents) would take ~4.3 days. 0.06 at block 40 (~540 windows) would take ~2.3 days.

(The exact fit's first split-half came out 2-2.8× above these predictions, but that split was confounded with position in the rollouts; random-position halves land ~1.2× above them. See "The exact R fit" below.)

`runs/lensfit_mid.sh` now runs R with `--r-batch 64/48` and takes `R_WINDOWS` (windows spread evenly over `mixed_ids.bin`). The S-lens exact path (~190 ms per direction after its f16 change, primal recomputed every pass, no position trimming) is now the slower lens and could get the same treatment.
- **The S monsters under true derivatives** (`runs/lens_diag/klens_monsters.sh`, 8 probes per window, the top-10 S windows and their neighbours, windows 0-99 as controls).
  - The K-lens is as extreme on 6 of the 10: window 1081 at 39-413× the median, 3839 at 219-765×, 3773 at 195-476×, 45 at 63-404×, 581 at 57-94×, 1836 at 23-47×. Under the S rules they are 38-430×.
  - On 4 the S rules amplify a smaller real effect: windows 3343 and 529 at K 3-11× against S 26-78×, 2776 at K 17-47× against S 62-193×, and 2861 at K 2× early (S 14-52×), though 19-32× from block 40.
  - The neighbouring windows (W±1, adjacent text of the same document) are normal for both. In the controls, K at deep blocks is 0.4-0.8× S.
  - **Each monster comes from one or two tokens, and the blow-up happens in block 1.** A `--skip-first` scan (dropping the first k positions as sources and targets) finds the positions. The block-0 output is normal, and block 1's is 35-120× what the same window gives without that token:
    - window 3839, position 16: " lim" of limón;
    - window 45, position 41: ".\n" (the window repeats its own opening there);
    - window 1081, positions 20 and 44: "nac" of nacida and " m" of murió.
    Dropping that position brings the window back into the controls' range.
  - At three of the four positions, block-0 MLP neurons with activations in the thousands fire near their corpus maxima: 0:4011 at 4,084 (corpus max 4,574) and 0:2615 at −2,076 on " lim"; 0:14318, 0:11827 and 0:13433 at −1,800 to −2,700 on " m"; 6-9 sd. That suggests the massive-activation (attention-sink) machinery firing at a mid-window token, but it is not established. Block-1 neurons are extreme on two (1:4789 at 60 on " lim", 105 sd; 1:19340 at 40 on "nac", 45 sd).
  - So the window average is genuinely dominated by rare hypersensitive tokens. For a lens of typical behaviour a trimmed mean is the right estimator.

**Overnight incident.** The old fused gate/up activation views made the LRP backward read forward values through ggml's `0 * src` view backward. The pinned overnight binary hit NaN on window 455 (shard 1) and window 2736 (shard 0), where that graph's drifting forward overflowed. Both shards were resumed on the current binary, which uses weight views and a backward-only pass checked to read no forward value. The R refit's shard 0 sat idle 05:40-12:17 because the watcher followed only shard 1.

## Code and commits

On the fork's `j-lens` branch, all 2026-09-27/28:

- `87bde3a8f` tools: jspace J-lens tooling (`jlens-fit`, `jlens-capture`, `jlens-readout`, `jlens-prep`, `jlens-bwtest`)
- `67d289271` server: `/jlens` endpoint (J-lens readouts on server-loaded weights)
- `db972c8b6` server: `/jlens` `all_positions` mode (whole-text readouts in one request)
- `4611116c3` tools: jspace R-lens fitting (LRP backward rules)
- `72f5e0548`, `bdb82cec4` fixups; `74f368d88` audit fixes (estimator config trailer, atomic checkpoints, J-transpose upload)
- loom `07094c9` (2026-09-28): lens hover, J-lens tooltips over the whole pad, all 61 layers in a scrollable tooltip, one prefetch request per text.
- On branch `homeostasis`, 2026-11-11:
  - `a6343f168`: S/K-lens forward-mode fits, the R-lens backward linearized at the true forward, `--shard`, `--acc-batch`, kind and shard in the trailer, checkpoints that survive a full disk, llama-server and jlens-readout refusing S/K files.
  - `00c5dbc80`: leaner R-lens fit graphs.
  - `3b38d0b5e`: `--mid` (the MLP-input site, a second file), `--basis` (exact probing, in-graph position sums), backward-only R passes (625 → 507 ms per probe).
  - `c71f95da7`: `--window-norms`, `--max-block` (S blocks [0, N], 3× cheaper at 20), and F16 tensor-core tangent matmuls with F32 accumulation (S passes 1.5× faster; S vs R 6.0e-4 / 4.9e-4).
  - `601356c24`: `homeo-neurons` ([page 14](14-neurons-and-regulated-directions.md)).
  - base-model-welfare `148856b` and `0977736`: fit scripts, `jlns_merge.py`, the chain.

Checks built into the code: `jlens-bwtest` and `--dump-grads` / `--compare` (VJPs against a reference dump), a "dt rmsinv self-check" at the start of each R-lens fit (max relative error 1.5e-7 in `fit_rlens_rollout.log`), and `jlens-fattn-test` (flash attention). The homeostasis sessions added to the same graph code: `jlens_build_forward_steer` (a learnable vector after one block, 10-14), the per-position steering slot (10-15), the chunked forward with explicit attention and the backward sweep for the exact value lens (`jlens-value.cpp`, `jlens_build_upper_chunk`, `jlens_build_chunk_forward`, 10-17), branch gradients through all 61 blocks in chained groups (10-17), block outputs from the upper chunk (`l_out`, for homeo-score, 10-19) and per-layer linear probes accumulated inside the forward graph (`lin_w`, 10-21).

## The exact R fit (2026-11-13 to 11-15)

**The run** (`runs/rlens_exact.sh`, i.e. `ONLY=r R_WINDOWS=460 runs/lensfit_mid.sh`):
- 460 windows spread evenly over `data/mixed_ids.bin` (stride 1,024), exact basis probing (6,144 backward directions per window), target block 60 (the last block, as neuron-lens), both sites (block outputs and MLP inputs).
- GPU0 at B=64, 125 ms per direction; GPU1 at B=48, 134 ms. It ran 2026-11-13 10:03 to 11-15 17:46 (55.7 h) with no failed attempts.
- Output: `lensfit/rlens_mid_basis.jlns` and `.mid.jlns` (51,060 positions each), their `.splithalf.json`, and `rlens_mid_basis.read_agreement.txt` (the halves are deleted after merging). The lens server came back on GPU1, still serving `rlens_rollout_mixed_v2cv.jlns`.

**Split-half** (block outputs; the MLP-input site is within 0.01 everywhere), measured vs the noise budget's prediction for 230 windows per half:

| block | 0 | 5 | 20 | 30 | 35 | 40 | 45 | 50 | 55 |
|---|---|---|---|---|---|---|---|---|---|
| measured | 0.32 | 0.38 | 0.36 | 0.26 | 0.19 | **0.16** | 0.105 | **0.062** | 0.041 |
| predicted | | ~0.14 | ~0.135 | 0.093 | | 0.065 | | 0.030 | |

- **Neuron-lens's 0.06 is reached only from block 50.** The implied window spread s_w/‖J‖ (split-half × √115) is 4.1 at block 5, 3.9 at 20, 2.7 at 30, 1.7 at 40, 0.66 at 50 and 0.44 at 55: 2.1-2.8× what the budget assumed.
- **The cause (found 11-17, see the extension below):** the halves were not a random split. `mixed_ids.bin` begins with the 192 FineWeb-seeded rollouts at exactly 2,048 tokens each (`rollout_ids.bin` minus its last token, then the 111,282 multilingual tokens). At stride 1,024 every even window (shard 0) is a rollout's first 128 tokens, with no context before it, and every odd window (shard 1) starts at its token 1,024. So the split-half measured sampling noise plus the real difference between document openings and mid-document text. (The guess at the time, that target 60 instead of 59 widens the spread, accounts for at most ~1.2×.)

**Read agreement** (halves, top-1 / top-10), against the served v2cv lens:

| | block 5 | 10 | 20 | 30 | 40 | 43 | 50 | 55 |
|---|---|---|---|---|---|---|---|---|
| exact fit | 0.50 / 0.66 | 0.62 / 0.71 | 0.55 / 0.61 | 0.65 / 0.71 | **0.68 / 0.76** | 0.79 / 0.83 | **0.91 / 0.93** | 0.94 / 0.95 |
| v2 with control variate | 0.12-0.22 | | 0.12-0.22 | 0.23 | 0.21 | 0.34 | 0.64-0.73 | 0.64-0.73 |

- **It is far more reliable than the served lens at every block:** 3× at block 40, and in neuron-lens's range (0.89-0.99) at blocks 50-55.
- The v2 calibration from split-half to agreement does not carry over: 0.79 at split-half 0.12 here (block 43), against 0.90 at 0.13 for v2 at block 58. Agreement depends on the block, not only on the split-half.
- Its reads agree with the logit lens as often as v2cv's: ~0.5 at blocks 50-55, 0.02-0.03 at block 40.
- Not served yet; swapping it in is the user's decision (`JLENS=lensfit/rlens_mid_basis.jlns`). Its layer 60 is the identity, so the readout there is the logit lens.

**The extension (2026-11-16 18:21 to 11-17 11:53)** (`runs/rlens_extend.sh`, until the user's noon deadline):
- 148 new windows halfway between the old ones: a copy of `mixed_ids.bin` shifted by 512 tokens (`lensfit/mixed_ids_off512.bin`), stride 3,072, up to 164 windows. Each shard stopped after its last checkpoint before the deadline (76 and 72 windows).
- In the rollout part, shard 0's windows start at token 512 of a rollout and shard 1's at token 1,536. Neither half holds an opening.
- Outputs: `lensfit/rlens_ext{,.mid}.jlns` (the new windows only), `rlens_mid_basis_ext{,.mid}.jlns` (old + new, 608 windows, 67,488 positions), the split-half JSONs (`rlens_ext*`, `rlens_old_vs_ext*`) and both read-agreement texts.

| block | 5 | 20 | 30 | 40 | 45 | 50 | 55 |
|---|---|---|---|---|---|---|---|
| split-half, new halves (74 + 74 windows) | 0.31 | 0.28 | 0.21 | 0.144 | 0.105 | 0.062 | 0.038 |
| split-half, old halves (230 + 230, openings vs midpoints) | 0.38 | 0.36 | 0.26 | 0.161 | 0.105 | 0.062 | 0.041 |
| old fit vs new fit (460 vs 148) | 0.25 | 0.20 | 0.14 | 0.085 | 0.056 | 0.034 | 0.022 |
| read agreement top-1, new halves | 0.67 | 0.59 | 0.72 | 0.69 | | 0.90 | 0.93 |
| read agreement top-1, old halves | 0.50 | 0.55 | 0.65 | 0.68 | | 0.91 | 0.94 |
| read agreement top-1, old fit vs new fit | 0.69 | 0.67 | 0.80 | **0.85** | | **0.95** | **0.97** |

- **The new halves, with a third of the windows, are as consistent as the old halves.** Their per-window spread (split-half × √(74/2)) is 0.88 at block 40, 1.7 at block 20 and 0.38 at block 50, 1.2× the noise budget's target-59 figures (0.70, 1.4-1.5, 0.32). So the budget was about right, and the old split-half was inflated by the openings-vs-midpoints split.
- **The two fits disagree less than their halves' noise allows** (0.085 at block 40 against 0.107 if both split-halves were pure noise), which also says the split-halves carry systematic between-half differences.
- **Reliability of the combined lens:** two fits on disjoint windows agree on 85% of block-40 write labels and 95-97% at blocks 50-55. That is neuron-lens's range (0.89-0.99) from about block 43; the 608-window merge should be at least that reliable. Blocks 5-30: 0.67-0.80.
- **A bias to know about:** 192 of the 608 windows (32%) are rollout openings (no prior context), against about 5% of the corpus. The old 460-window file is 42% openings. Neuron-lens fits only on document openings (each DCLM document's first 128 tokens), so this leans toward their convention. For the loom's deep-context positions a lens of mid-document windows would represent the text better; `rlens_ext` is that lens, from fewer windows.
- **For later fits:** use a window stride that does not divide 2,048, or shift the start, so the windows fall at all depths in the rollouts and the even/odd split stays random.

## The exact S fit: one-day check (2026-12-01)

**The run.** `runs/slens_exact.sh`, started 11-30 22:24, open-ended. Settings:
- `--basis --mid --slens --dim-batch 64`, both GPUs.
- Shards over a random window order (`lensfit/slens_windows.bin`).
- 59 windows dropped where max |K_w| / median ≥ 10 at blocks 2-60 (the "monsters").
- Each window is 96 passes of 64 basis probes, about 16 min per shard. **6.6 windows per hour**: 160 windows (82 + 78; 17,760 positions) after 24.3 h.

Checkpoints are renamed into place atomically, so reading them is safe. Results on the 24-hour checkpoints:

| block | 0 | 5 | 10 | 20 | 30 | 40 | 50 | 55 | 60 |
|---|---|---|---|---|---|---|---|---|---|
| split-half, block outputs | 0.029 | 0.41 | 0.60 | 0.61 | 0.71 | 0.74 | 0.73 | 0.69 | 0.92 |
| split-half, MLP inputs (`.mid`) | 0.008 | 0.41 | 0.61 | 0.65 | 0.74 | 0.75 | 0.73 | 0.70 | 0.85 |

| block | 1 | 2 | 4 | 8 | 16 | 30 | 40 | 55 |
|---|---|---|---|---|---|---|---|---|
| S read agreement top-1 (MLP inputs), halves | 0.31 | 0.18 | 0.05 | 0.03 | 0.01 | 0.01 | 0.01 | 0.00 |
| old random-probe S halves (3,941 windows) | 0.62 | 0.09 | ~0 | ~0 | ~0 | ~0 | ~0 | ~0 |

**Reading.**
- Per Frobenius norm the exact fit is already far cleaner than the random-probe fit. At block 40, signal power is about 3.1× the noise power of one half; the random-probe fit's noise was 1.5-11× the signal.
- The token reads are still noise from block 4. At block 1 the exact fit is worse than the old one (0.31 vs 0.62), with 25× fewer windows. So at early blocks the noise is mostly window-to-window (context) variance, not probe noise. More windows help there more than exact probing does.
- **Projection** (noise power ∝ 1/windows; split-half at block 40 / 20):
  - 2× the windows (+1.0 day): 0.55 / 0.44;
  - 4× (+3 days): 0.39 / 0.31;
  - 8× (+7 days): 0.28 / 0.22.
  - Reaching 0.2 at block 40 would take about 15 more days. Even the 608-window R lens has 0.14 there.
  - How read agreement scales is unknown. At mid depth it starts from ~0.
- **Recommendation:** stop when the GPUs are wanted, finalize (`runs/slens_finalize.sh`), and treat the S columns as meaningful only at blocks 0-2.
  - A cheaper per-window estimator over many more windows may be the better path for S. Many windows with fewer probes each attack the context variance directly.
  - **Stopped 12-01 22:52 at the user's request** (GPUs needed). Shard 0 had just checkpointed; shard 1 lost about 25 min.
  - Finalized at 23:02 (`runs/slens_finalize.sh`, all steps succeeded, halves deleted): `lensfit/slens_exact{,.mid}.jlns` = **162 windows** (84 + 78, 17,982 positions), plus split-half JSONs and `slens_exact.read_agreement.txt` (block 1: 0.32; block 40: 0.01).
  - Stage 1 reads will pick these up as their S columns (`common.LENS`). The S columns are meaningful at blocks 0-2 only.

## How it is served and used

- `llama-server --jlens FILE` loads the matrices onto the GPU (with `-ot token_embd.weight=CUDA0`; [setup](01-setup.md)). `POST /jlens` returns per-token top-k decodes per layer; the same endpoint carries every later readout (value probe, token statistics, exact value lens, branch gradients, direction probes, all-layer probes). R-lens files work in the same slot; layer 60 is empty for the rollout fits.
- In the loom, "lens" shows the readout as a hover tooltip and, since the user's own commit `5979dc2` (merged 2026-10-17), as a click-to-pin side panel with glosses next to the lens tokens (CC-CEDICT for CJK, model-generated glosses for other scripts). On 2026-10-17 the top-k shown was raised from 3 to 5 (`LENS_TOPK`) in the worktree.
- As an instrument in the experiments: `ident_describe.py` decodes found directions with `jlens_glm4_q4k.jlns` at layer 40; the pushed-back and amplified directions of plan B were 1.02x as J-lens-readable as random directions; the value-lens gradient directions decode to rare multilingual tokens (uninformative, [value lens](04-value-lens-and-difficulty.md)); per-layer direction descriptions in the layer-by-layer writeup include J-lens decodes.
- Planned and not run: X2, a "lagged J-lens" (`M_k += V[:, s+k] U[:, s]^T`) that splits a response into the continuous echo and the part carried by tokens; the J-lens split of a layer into read and unread subspaces (design principle 5), which belonged to the never-run K1 kick test.

## Gaps

- No validation report of the fits themselves (for example a comparison with the reference implementation or held-out readout agreement) exists in the workspace; the code's self-checks and the commit "audit fixes" are all there is. Treat statements about lens quality as unverified.
- Which R-lens was compared against which J-lens, and why the R-lens became the default, is not recorded in these sessions.
- Every R-lens fitted before 2026-11-11 used the drifted attention linearization described above. The size of the resulting bias in the averaged lens has been estimated, not measured. Measuring it would take ~200 windows fitted with the old and the new backward under the same probes.
