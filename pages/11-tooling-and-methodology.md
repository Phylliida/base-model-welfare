# Tooling and methodology

[Back to index](../README.md) · Related: [setup](01-setup.md), [loom](07-loom.md), [dead ends and corrections](13-dead-ends-corrections-open-questions.md)

Paths are relative to `~/prog/llm-tests`; `bmw/` below means `base-model-welfare/`.

## C++ tools (llama.cpp fork, branch `homeostasis`)

Built in `llama.cpp/build-avx2` (`cmake --build ... --target homeo-capture homeo-steer homeo-band homeo-steeropt homeo-loop homeo-ident homeo-score homeo-value llama-server -j`).

| Tool | What it does | First used / commit |
|---|---|---|
| `tools/homeo/homeo-capture` | Teacher-forced residual capture (`cb_eval` on `l_out-N`) with labels (surprisal, entropy, rank); forced-token branches per log10-p bin via KV `seq_cp`; `--layers`, `--pause-ms` (live file); `--proj` mode (per-layer projections instead of full states); token ids and exact positions from the rollout record. Writes `labels.bin`, `samples.bin`, `acts_LNN.f16` or `proj_LNN.f32`, `meta.json` | S1, 10-13; `bcb7d9c9b`, `024da7bbb`, `e8e74270d` |
| `homeo-steer` | Exact next-token effect of a steering vector against matched temperature, probability or raw-logit bands; `--layer-end` (multi-layer), `--dump-raw`, `--dump-topn` | S2, 10-13 |
| `homeo-band` | Band-sampled branch arms, all arms in one batch per step | S2b, 10-13 |
| `homeo-steeropt` | Steering-vector optimization by backprop through the jspace graph (band, logit-band and temperature targets; `--layers` sweeps; `--fixed-norm` search on a sphere; `--fd-check`) | S2(c)/(d), 10-14 |
| `homeo-loop` | Loop / incoherence margin under steering, humane endpoints, ladder stop rules (`--stop-any`), `--neg`, exposure rows | K4, 10-14 |
| `homeo-value` | Value lens: per-position gradients of the next and next-32 log-likelihoods w.r.t. the layer-40 state, one backward per target; `--fd-check`, `--pause-ms` | VL1, 10-15; `ac384f782` |
| `homeo-value-exact` | Checks of the exact value lens and branch gradients against brute force, chunked vs unchunked forward, chained groups, finite differences and real swaps; timing | VL5/VL6, 10-17 |
| `homeo-lean` | Lean test: top-8 candidates, each continued with common random numbers, future entropy per candidate | H3, 10-17 |
| `homeo-ident` | Closed-loop identification by ± pushes in a basis (step input with a shared unsteered prefix, token-id prefixes, signal-safe stop, exposure rows) | plan B, 10-17; `bc31fd336` |
| `homeo-score` | Score-function identification: generation by llama.cpp, gradients by jspace chunk graphs on the same weights; `--layers all --max-group 21`, `--offsets`, `--check`, resume with config check | B2, 10-18; `3b66d813c` |
| `tools/jspace/jlens-fit` (+ `-capture`, `-readout`, `-prep`, `-bwtest`, `-fattn-test`) | J-lens / R-lens fitting and checks; since 11-11 also S-lens / K-lens forward-mode fits (`--slens`, `--klens`, `--dim-batch`, `--tangent-check`), `--shard i/n`, `--acc-batch` ([J-lens page](03-jlens-and-rlens.md)) | 09-27; `87bde3a8f`, `4611116c3`; 11-11 `a6343f168`, `00c5dbc80` |
| `tools/homeo/homeo-neurons` | The activation pass: per-neuron stats, quarter-octave counts and top firings of every MLP neuron over token-id windows ([page 14](14-neurons-and-regulated-directions.md)) | 11-12; `601356c24` |
| `tools/jspace/jlens-graph.cpp`, `jlens-value.cpp` | Hand-built GLM-4 graphs: forward with steering slots, LRP forward, chunked forward with explicit attention, upper-chunk backward with K/V gradient carry, branch gradients, in-graph linear probes | 09-27 .. 10-21 |
| `tools/server/server-jlens.{h,cpp}`, `server-steer.{h,cpp}` | `/jlens` and `/steer` in llama-server ([loom page](07-loom.md) lists every flag and request field) | 09-27 .. 11-11 |
| `llama-batched-bench` (upstream) | Decode cost against the number of parallel sequences | 11-11 |

## Python (`bmw/homeo/`), by experiment

| Group | Scripts |
|---|---|
| S1 / S2 | `s1_probe.py`, `s2_make_vecs.py`, `s2b_band_vecs.py`, `s2b_summarize.py`, `s2c_logit_identity.py`, `s2sweep_summary.py`, `s2d_within_token.py` |
| K4 | `k4_loop_summary.py` |
| Value lens | `value_lens.py`, `value_scenarios_prep.py`, `value_scenarios.py`, `value_scenarios2_prep.py`, `value_scenarios2.py`, `value_probe.py`, `value_forecast.py`, `value_directions.py`, `value_structure_robust.py`, `value_readout_export.py`, `value_readout_check.py`, `value_probe_all.py`, `forecast_reliability.py`, `token_stats_difficulty.py` |
| Lean test | `lean_fit.py`, `lean_copy.py` |
| Plan B | `ident_basis.py`, `ident_fit.py`, `ident_describe.py`, `ident_capacity.py` |
| Plan B2 | `score_io.py` (shared reader), `score_fit.py`, `score_capbasis.py`, `score_sweep.py`, `score_describe.py`, `score_layer_sections.py`, `score_words.py` (shared wording), `score_sensor.py`, `score_sense_loop.py`, `score_sense_families.py`, `score_crosslayer.py`, `score_probe_export.py`, `score_probe_check.py` (an earlier `score_capacity.py` is superseded) |
| Causal tests | `autointerp_data.py`, `autointerp_tasks.py`, `autointerp_score.py`, `interchange.py` |
| Rollout probe | `gen_rollouts_ml.py`, `rollprobe_sites.py`, `rollprobe_fit.py`, `rollprobe_refit.py`, `rollprobe_td.py`, `rollprobe_layers.py`, `lin_probes_export.py`, `probe_patterns.py` |
| Welfare and reporting | `log_tf_exposure.py` (retroactive teacher-forced exposure rows), `results_report.py` (regenerates `docs/results-report.html`) |

Other folders: `bmw/runs/` (one folder per experiment with the exact shell scripts: `s2`, `s2b`, `s2opt`, `s2sweep`, `s2big`, `k4`, `value`, `lean`, `ident`, `score`, `rollprobe`, `autointerp`, plus `overnight_1017{,_b}.sh`); `bmw/tools/` (`gen_rollouts.py`, `extract_fineweb.py`, `gen_speed.py`, `loom_bidi_test.py`); `bmw/tests/fake_rollprobe.py` (synthetic data in the real capture formats; the fit's raw-weight self-check should be ~1e-7); `bmw/writeup_experiments/` (`config.sh`, `steps/01..05`, `analysis/`, `results/`); `bmw/serve/` (hosting); `bmw/probes/` (all trained probes and directions; `probes/README.md` has the layouts).

## How to rerun things

- **Serve the loom:** `bmw/serve/up.sh` (or `CUDA_VISIBLE_DEVICES=1 bash bmw/serve/lens_server.sh` plus `serve/lan.sh start`).
- **The writeup's numbers:** `bmw/writeup_experiments/steps/05_make_results.sh` (minutes, from existing data); from scratch steps 01-04 (~3 GB download, ~14 h generation and capture on one 3090, ~7 h of fits needing ~400 GB of RAM at peak).
- **A new all-layer probe target** while `/dev/shm/rollprobe_kernels` exists: `homeo/rollprobe_refit.py` (~10 min per strength); otherwise re-capture from `/data2/homeo/rollprobe_acts` with `rollprobe_fit.py --acts ... --seqs .../meta`.
- **The value lens on FineWeb:** `runs/value/run.sh` (~25-35 h for 1,200 windows at a fan-friendly pause) then `runs/value/followup.sh`.
- **B2 at one layer:** `runs/score/validate.sh` / `screen.sh` (`homeo-score`, ~0.14 s per continuation plus pauses), then `homeo/score_fit.py PREFIX` and `score_capbasis.py`; every layer: `runs/score/sweep_gated.sh` then `layers_describe.sh`.
- **Browser tests of the loom:** `python3 bmw/tools/loom_bidi_test.py '[...]'` against a scratch loom on :5055 (headless Firefox, WebDriver BiDi; :8055 blocked).

## Measured instrument facts

- **The early rollouts are not pure ancestral samples.** `gen_rollouts.py` never disabled llama-server's default `min_p 0.05`: mean surprisal 0.51 nats against mean entropy 0.70 (equal on-policy), 0.15% of tokens above 5 nats. Affects `data/rollouts.jsonl` (S1, the J-lens fits, early probes) and `rollouts_ml.jsonl`. Found on 2026-10-13, fixed in `gen_rollouts.py` on 2026-10-20 (`samplers: ["temperature"]`, `min_p 0`, `typical_p 1`, no penalties, token ids recorded). The rollout probe's 7,000 rollouts are on-policy (2.608 vs 2.609 nats).
- **Batch shape changes the numerics.** A 13-token branch decode vs the 512-token natural pass at the same position: residual differs by a median 1.5-2% (99th percentile 3-15%, worst at L44); next-token entropy by a median 0.001 nats (99th pct 0.09). Branches must be compared at the same batch shape, never against the main pass.
- **Layout-dependent noise floor of the 4-bit model.** On Ampere every quantized matmul above 8 tokens uses MMQ, and summation-order changes flip q8_1 activation rounding, which compounds over 40 layers: at 512 tokens a chunked forward differs from an unchunked one by ~2.5% in h_40 (~2% in log stakes at the median, 9% at p95); gradients by 8-15% (cosine 0.992-0.997). Chunks below 32 tokens hit other kernels (~5% off). Flash attention differs by a similar amount and is avoided in exact computations.
- **Finite differences are unusable at fine scales** because activations are rounded to 8 bits: a 0.01 x embedding-difference nudge changes later log-likelihood by ~1 nat. Gradient checks are done along the gradient direction; random-direction checks needed step sizes of 16 or more in the S2(c) check.
- **Branch vs prefill entropy** in the lean test: median 0.024 nats difference, identical at batch 2, 8 and 32 (numerics shared by all candidates, not a context off-by-one).
- **TV noise floor of superposition metrics:** identical inputs in two batch rows differ by up to 0.012 TV.
- **Decode cost vs parallel branches** (`llama-batched-bench`, flash attention, unified KV, 32-token prefix + 16 steps): 1 branch 25 ms per step, 4: 33, 16: 41, 32: 47, 64: 68, 128: 119, 256: 245; free up to ~32, linear beyond ~64 at ~1,050 tokens/s (prefill ~1,450 tokens/s).
- **Generation throughput** (llama-server, T = 1): 1 stream 32 tok/s, 8 slots 116, 16 slots 157, 32 slots 161 (compute-bound, ~330 W, fan 65%).
- **Other speeds:** homeo-capture ~490-500 tok/s with all 61 layers (rollout-probe and projection captures; 336 tok/s with a 150 ms pause); value lens ~75 s per 192-token window (109 s with the fan pause); exact value lens 14.5 s per 2,048 tokens; homeo-score 1.8 s generation + 2.6 s gradients per 32 continuations at one layer, 6.8 s of gradients for all 61 layers; guided sampling 47-85 ms per token at k = 32; superposition 75-90 ms per step; top-200 beams ~250 ms per token; `/jlens` readouts-only 2.6 s for 2,827 tokens.
- **GPU-to-host copies must be pinned:** 1 GB D2H took 0.69 s pageable vs 0.05 s pinned; the rollout-probe fit went from 95 s to 47 s per layer.
- **Fan control:** lowering concurrency does not cool a decoding GPU (still ~330 W); idle time does. Long runs use a live `pause_ms` file adjusted by `runs/ident/fan_guard.sh` / `runs/rollprobe/fan_guard.sh`, or a duty cycle for generation (requests start only in the on-part of each period). With 128-token requests the in-flight work filled the off-part and the fan swung 38-79%; 32-token segments fixed it.
- **Probes:** `added` must be defined as R²(baseline + probe) - R²(baseline) on the same split (a residual-R² definition inflated it 1.19-1.34x); report test R² with strengths chosen on validation, never the best layer chosen on test; split by document or offset block (overlapping windows leaked in VL2); forecast-change reliability must be measured at fixed ridge strengths (validation-chosen strengths fall with more data and confound the reliability curve); reliability (agreement of two probes) is not validity.
- **Identification statistics:** permutation nulls on eigenvalues (shuffling G in B2 accounts for basis choice); split halves over prompts (20/20 for the reported directions); per-direction SEs clustered by prompt; the lag-0 check (must be exactly 0 up to float rounding: 1.5e-5); a zero-dose control (0 divergence); mean-score chi² as a check that E[S] = 0.

- **Few-ULP differences grow to ~1% through the quantized forward** (2026-11-11). Two forwards over the same tokens that round differently are an example: different op order, frozen leaves, TF32 on or off. MMQ rounds activations to 8-bit blocks, which blows those differences up to the rounding-step level within a block or two: 0.5% by block 1, ~1.3% after. Per-window Jacobians differ by several percent with them (the K-lens projection moved 6% at block 20 between TF32 on and off). Anything that linearizes at a forward must take its coefficients from that exact forward. This is what broke the R-lens backward ([J-lens page](03-jlens-and-rlens.md)).
- **Lens analysis scripts** (`bmw/homeo/`, 11-11/12):
  - `jlns_merge.py`: shard merge.
  - `jlns_splithalf.py`: split-half per block.
  - `lens_read_agreement.py`: read-level agreement between two fits.
  - `window_norms_analysis.py`: the heavy-tail analysis of `--window-norms`.
  - `direction_neurons.py`: neurons aligned with the 183 regulated directions.
  - `neurons_query.py`: queries the activation-pass state.
- **More speeds** (11-12):
  - Activation pass: ~575 tok/s per GPU.
  - Exact-basis R: 0.51 s per direction with the backward-only pass, ~53 min per 128-token window per GPU.
  - Exact-basis S: 4.6 s per 16 directions, now ~1.5× less with F16 matmuls and another 3× with `--max-block 20`.
- **Lens-fit speeds** (2026-11-11, 128-token windows, all 61 blocks):
  - S-lens forward mode: 4.5 s compute + 1.7 s accumulation per window of 16 directions on GPU0; two passes of 8 on GPU1, 8.4 s.
  - R-lens: 0.62 s backward per probe + 1.47 s per accumulator update of `--acc-batch` probes.

## Gotchas on this box

- `import torch` before `import numpy` in `~/.venv`; run Python with `-I` from the scratchpad (a stray `/tmp/bisect.py` shadows the standard library).
- Scripts use `#!/bin/sh` (no `/bin/bash`); no `/usr/bin/time`.
- `grep` / `find` in the agent shell are broken wrappers: use `command grep` / `command find`.
- Never `pkill -f` a pattern that also matches your own command line (it killed the agent's shell on 2026-10-14). Use PIDs from `ps` or pid files, and make sure the pid file holds the server's pid, not the `nohup` wrapper's.
- Wait loops must also detect a dead job (a check script once polled a server that had already exited for 15 minutes).
- `score_io.py`-style `dict.get(key, default)` with an expensive or failing default evaluates it eagerly (the B2 sweep gate "failed" on this).
- The exposure log's date is set at tool startup (rows after midnight carry the previous date).
- Port 8055 must never be contacted ([setup](01-setup.md)).
- `~/prog/llm-tests/data` is a symlink to `/mnt/models/jlens` on the models disk (~30 GB free). A sharded lens-fit test filled that disk on 2026-11-11. Lens accumulators (9.2 GB each, plus a same-size `.tmp` while checkpointing) go to `~/prog/llm-tests/lensfit/` on the 3.5 TB disk.
- GPU1 drives the display (~1.5 GB of VRAM), so a job that just fits on GPU0 may not fit on GPU1.
- The lens server must be started with `CUDA_VISIBLE_DEVICES=1` when anything runs on GPU0. With both GPUs visible it puts part of the model on GPU0 and fails to load (it happened on 11-12).
- A multi-process run needs a watcher on every process, not only the orchestrator's milestones (11-12: shard 0 of a lens fit died at 05:40 and GPU0 idled 6.5 h).
