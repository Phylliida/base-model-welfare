# J-space, the J-lens and the R-lens

[Back to index](../README.md) · Related: [value lens](04-value-lens-and-difficulty.md), [loom](07-loom.md), [tooling](11-tooling-and-methodology.md)

The J-lens is the oldest piece of the stack: it was built and fitted on 2026-09-27..10-07, before the homeostasis sessions (whose transcripts start on 2026-10-13), on the fork's `j-lens` branch. The sessions documented in this wiki discovered and reused it rather than refit it. What follows is reconstructed from the fork's code and commits, the fit logs at the top of the workspace (`fit*.log`, `rlens*.log`, `xpos*.log`, `smoke*.log`) and the headers of the matrix files; there is no written record of how the fits were validated beyond the code's own checks (see "Gaps").

## What it is

The Jacobian lens (reference implementation in `jacobian-lens/`, companion code for "Verbalizable Representations Form a Global Workspace in Language Models", transformer-circuits.pub 2026) reads out what a residual-stream vector at layer l is disposed to make the model say:

lens_l(h) = unembed(J_l h), with J_l = E[d h_final / d h_l],

the average input-output Jacobian over a text corpus (prompts, source positions, current and future target positions). The reference code fits it on Hugging Face models; the fork reimplements it for the GLM-4 GGUF in `llama.cpp/tools/jspace/`, with a hand-built GLM-4 graph (`jlens-graph.cpp`, `jlens-model.cpp`) and ggml's backward pass. "J-space" in the sessions means this machinery: the hand-built graph that can run forward and backward over the 4-bit weights. Every gradient method in this project (S2(c) steering optimization, the value lens, the exact value lens, branch gradients, B2 score-function identification) is built on it.

The **R-lens** is the same transport fitted with an LRP-style backward ("relevance" rules, `jlens_build_forward_lrp` in `jlens.h`): RMSNorm uses the LN-rule (its inverse norm is a detached leaf) and SwiGLU uses an identity-plus-half rule (0.5 (g sig(g)) up_detached + 0.5 silu(g) u). The forward value is unchanged; only the backward differs. The user calls the served matrix "the r-lens"; the loom and the server treat both kinds of file the same way.

The **S-lens** came up on 2026-11-11 as the input-side counterpart (K_L = mean over t of sum over s <= t of dh_L(t)/de(s); Vogel's K-lens under RelP rules, the transpose of the R-lens). On Qwen3 it is strong only at layers 0-8; for GLM it would cover roughly layers 0-15 of 61 and is not useful for the L40-43 probes. Proposed together with a port of the `stdlogits/neuron-lens` pipeline (17 scripts, Qwen3-8B / Gemma only; would need GLM-4 support, the ~64 GB HF weights and about a week of both GPUs); the user agreed to the plan in principle ("ideally we can use our existing dataset too"), but no agent was launched.

## The estimator (`tools/jspace/jlens-fit.cpp`)

- Seed the backward pass at the target block's output with Gaussian probes V ~ N(0, I) ([n_embd, n_tokens]); read the VJP U_l = d(V . h_target)/d a_l at every block output; accumulate M_l += V U_l^T, so E[M_l] = E[J_l] summed over positions. Cross-position terms vanish in expectation because probes are independent across positions, so all positions of a window are probed in one backward pass.
- `--xpos`: the reference estimator. The same probe vector at every valid position, so E[M_l] sums the Jacobian over all (source t, target t') pairs, not only t' = t.
- `--skip-first 16`: excludes the first 16 positions and the last one (attention-sink handling, as in the reference).
- `--target-layer N`: seed at block N instead of the final block (the paper's default is the penultimate layer; the rollout fits use block 59, so layer 60 gets no gradient and is zero in the served lens).
- File format `.jlns`: magic "JLNS" (bytes `SNLJ` little-endian), version, n_embd, n_layer, n_probes, n_positions, then n_layer x n_embd x n_embd f32 in ggml column-major order (so J u = u @ reshape(D, D) in NumPy), and from version 2 a config trailer (skip_first, xpos, target_layer, n_tokens, next_chunk) so resumed runs cannot mix estimators. J_l = M_l / n_positions is left to the reader. Each file is 9.2 GB (61 x 6144² x 4 bytes). `jlns_to_gguf.py` converts to a GGUF with tensors `j_lens.blk.{l}.weight`.
- Cost on one 3090: ~0.4-0.75 s of compute per probe per 128-token window plus 1.5-2.5 s of host accumulation; 8.58 GB of host RAM for the accumulators; the R-lens graph needs a 2.1 GB "dt" buffer (a smoke run at 128 tokens hit OOM in `smoke_rlens.log`).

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

The served file is `rlens_rollout_mixed.jlns` (backup in `/data2/homeo/artifacts/jlens/`). Its corpus `mixed_ids.bin` is the concatenation of `rollout_ids.bin` (the 192 FineWeb-seeded rollouts of `data/rollouts.jsonl`, ~2k tokens each, generated 2026-09-30 by `gen_rollouts.py`) and `rollout_ml_ids.bin` (54 rollouts from 18 hand-written multilingual seeds in `data/ml_seeds.txt`, `data/rollouts_ml.jsonl`, 2026-10-05). **Caveat found on 2026-10-13 and again on 10-20:** `gen_rollouts.py` never set `min_p`, so llama-server's default `min_p 0.05` truncated every one of these rollouts (mean surprisal 0.51 nats against mean entropy 0.70; only 0.15% of tokens above 5 nats). The lens was therefore fitted on slightly sharpened model text, not on pure ancestral samples. `gen_rollouts.py` was fixed on 2026-10-20 ([tooling](11-tooling-and-methodology.md)); the lens was not refitted.

The FineWeb corpus is `fineweb.txt`, the first 40 MB of FineWeb shard 000 extracted by `extract_fineweb.py` (documents joined by blank lines, no end-of-text tokens), tokenized to `fineweb_ids.bin` (8,769,210 tokens). The same ids feed most later experiments (VL1 windows, B2 prompts).

## Code and commits

On the fork's `j-lens` branch, all 2026-09-27/28:

- `87bde3a8f` tools: jspace J-lens tooling (`jlens-fit`, `jlens-capture`, `jlens-readout`, `jlens-prep`, `jlens-bwtest`)
- `67d289271` server: `/jlens` endpoint (J-lens readouts on server-loaded weights)
- `db972c8b6` server: `/jlens` `all_positions` mode (whole-text readouts in one request)
- `4611116c3` tools: jspace R-lens fitting (LRP backward rules)
- `72f5e0548`, `bdb82cec4` fixups; `74f368d88` audit fixes (estimator config trailer, atomic checkpoints, J-transpose upload)
- loom `07094c9` (2026-09-28): lens hover, J-lens tooltips over the whole pad, all 61 layers in a scrollable tooltip, one prefetch request per text.

Checks built into the code: `jlens-bwtest` and `--dump-grads` / `--compare` (VJPs against a reference dump), a "dt rmsinv self-check" at the start of each R-lens fit (max relative error 1.5e-7 in `fit_rlens_rollout.log`), and `jlens-fattn-test` (flash attention). The homeostasis sessions added to the same graph code: `jlens_build_forward_steer` (a learnable vector after one block, 10-14), the per-position steering slot (10-15), the chunked forward with explicit attention and the backward sweep for the exact value lens (`jlens-value.cpp`, `jlens_build_upper_chunk`, `jlens_build_chunk_forward`, 10-17), branch gradients through all 61 blocks in chained groups (10-17), block outputs from the upper chunk (`l_out`, for homeo-score, 10-19) and per-layer linear probes accumulated inside the forward graph (`lin_w`, 10-21).

## How it is served and used

- `llama-server --jlens FILE` loads the matrices onto the GPU (with `-ot token_embd.weight=CUDA0`; [setup](01-setup.md)). `POST /jlens` returns per-token top-k decodes per layer; the same endpoint carries every later readout (value probe, token statistics, exact value lens, branch gradients, direction probes, all-layer probes). R-lens files work in the same slot; layer 60 is empty for the rollout fits.
- In the loom, "lens" shows the readout as a hover tooltip and, since the user's own commit `5979dc2` (merged 2026-10-17), as a click-to-pin side panel with glosses next to the lens tokens (CC-CEDICT for CJK, model-generated glosses for other scripts). On 2026-10-17 the top-k shown was raised from 3 to 5 (`LENS_TOPK`) in the worktree.
- As an instrument in the experiments: `ident_describe.py` decodes found directions with `jlens_glm4_q4k.jlns` at layer 40; the pushed-back and amplified directions of plan B were 1.02x as J-lens-readable as random directions; the value-lens gradient directions decode to rare multilingual tokens (uninformative, [value lens](04-value-lens-and-difficulty.md)); per-layer direction descriptions in the layer-by-layer writeup include J-lens decodes.
- Planned and not run: X2, a "lagged J-lens" (`M_k += V[:, s+k] U[:, s]^T`) that splits a response into the continuous echo and the part carried by tokens; the J-lens split of a layer into read and unread subspaces (design principle 5), which belonged to the never-run K1 kick test.

## Gaps

- No validation report of the fits themselves (for example a comparison with the reference implementation or held-out readout agreement) exists in the workspace; the code's self-checks and the commit "audit fixes" are all there is. Treat statements about lens quality as unverified.
- Which R-lens was compared against which J-lens, and why the R-lens became the default, is not recorded in these sessions.
