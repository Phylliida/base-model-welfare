# The value lens and difficulty forecasts

[Back to index](../README.md) · Related: [questions](02-questions-and-proposals.md), [loom](07-loom.md), [dead ends and corrections](13-dead-ends-corrections-open-questions.md)

This thread asks whether the model represents its own future predictive success, and whether it acts on it. It started with the Value Lens proposal (2026-10-14, https://claude.ai/artifact/DvMrx6NYbLuAgj8ZrNc6FM) after Antra asked for a J-space-like valence method, and ended (for now) with an all-layer probe that forecasts difficulty on 9,333 multilingual sequences, which is section 1 of the user's writeup.

## Definitions

With l_t = log p(x_{t+1} | x_{<=t}) (so -l_t is the surprisal c_{t+1} of the next token):

| Term | Meaning |
|---|---|
| level | log-likelihood per token of the actual text (higher = easier) |
| g_now(s) | d l_s / d h_s at layer 40: how the next token's log-likelihood depends on the state |
| g_fut(s) | sum over k = 1..32 of d l_{s+k} / d h_s: how the next 32 tokens' log-likelihood depends on the state (VL5: all later tokens) |
| stakes | \|g_fut\| (in practice log \|g_fut\|): how much the coming text's predictability depends on this state. Not difficulty: corr with level -0.012 on FineWeb |
| price of a direction u | u . g, in nats per push (pushes of 0.1 x the residual norm in VL1) |
| difficulty, next K | mean surprisal of the K tokens after the next one (c_{s+2} .. c_{s+K+1}). The next token itself is skipped because its expected surprisal is just the entropy of the current prediction. The user's term; "next 1" is the next token's own loss |
| added K | what the state adds beyond a baseline of known statistics (entropy, current surprisal, mean surprisal of the last 8/32/128, position or log context): R²(baseline + probe) - R²(baseline) |
| past K | mean surprisal of the last K tokens up to s, or of all prior tokens |
| forecast change df | f(s+1) - f(s) for a forecast probe f |
| TD error | delta = log p(token read) - K df ("reward" log p, "value" -K f); positive = better than expected |

## VL1: the value lens (2026-10-14 .. 10-16)

- **Tool:** `llama.cpp/tools/homeo/homeo-value.cpp` with a per-position zero slot after block 40 (`jlens_build_forward_steer` with `per_position`). Teacher-forced 192-token FineWeb windows; for each target t one backward pass of l_t gives d l_t / d h_s for every s <= t, at layer 40 and read layers 44/50/56. Saved: now (k = 0), short (k = 1..8), fut (k = 1..32) for positions 32-158 (127 per window), f16, 18 MB and ~75 s per window.
- **Label-leak trap:** ggml's cross-entropy backward assumes every label row sums to 1, so all-zero rows leaked softmax gradients. Fix: every row carries the model's own distribution as its label (zero gradient) and only row t the one-hot token. A second "factor of 2" in the finite-difference check was a bug in the check itself (it overwrote the stored labels).
- **Validation:** finite differences along g_now give ratios 0.90-1.09 at eps 2-8 (curvature beyond); along g_fut 0.79-1.37 (8-bit activation rounding summed over 32 tokens); layer-44 gradients read above a layer-40 slot are bitwise identical to a slot at 44. Lag profile of mean \|d l_{s+k}/d h_s\| at L40: 0.158 (k=0), 0.060 (1), 0.037 (2), 0.026 (4), 0.014 (8), 0.006 (32). An independent code review (subagent, 2026-10-14) found no result-affecting bug (leak residual ~3e-4 of \|g_fut\|; alignment check corr(\|g_now(s)\|, 1 - p(x_{s+1})) = +0.69 at shift 0, ~0 at +1) and six minor fixes (fsync, guarded follow-up, "[end of text]" stripping, labels, position range 32-158 not 32-127).
- **Run:** `runs/value/run.sh`, 1,200 windows (152,400 positions), finished 2026-10-16 10:51 after ~35 h (machine crash after 17 windows; resumed byte-identically; `--pause-ms 250` for the fan). `--clean` drops positions whose horizon crosses a blank line (145,534 kept; numbers below are clean). Outputs `/mnt/models/homeo/value/`, scenario set `/mnt/models/homeo/value_scen/`.

Results (notes "VL1 results"):

1. **Existing knobs are nearly neutral for the model's own future.** A temperature-1.3 vector is worth fut +0.0040 nats at L40 (t = 12.8) and ~0 now; the optimized p ≈ 0.5 band vector costs -0.0025; random directions \|mean fut\| median 0.0002. A push along each position's own g_fut would be worth ~3.5 nats (0.135 x 26.1), so the knobs buy about 0.1% of what is available. (First stated as "1%"; corrected.) No price correlates with entropy or surprisal (\|r\| < 0.035).
2. **Structure of the gradients.** Per position g_now and g_fut are nearly orthogonal (median cosine +0.009). VL1 reported ~10 stable g_fut directions and none for g_now; **corrected in VL3**: both have a very stable ~10-dimensional subspace once outliers are handled.
3. **Contexts.** Highest stakes: step-by-step procedures, the Moby-Dick "and Captain Ahab; and the leg he had lost; and..." list, a scholarly blurb, Shakespeare. Lowest: SEO boilerplate, a repetitive XML form, casino spam. Stakes is high where the present constrains a structured future.
4. **Antra's scenarios** (layer 40, means):

| Group | n | level | stakes | temperature price (fut) |
|---|---|---|---|---|
| FineWeb, all | 1200 | -2.48 | 0.135 | +0.005 |
| FineWeb, easiest tenth | 120 | -1.37 | 0.158 | -0.001 |
| FineWeb, hardest tenth | 120 | -3.53 | 0.149 | +0.014 |
| Model-written fiction (T = 1) | 12 | -3.25 | 0.154 | +0.001 |
| Paired FineWeb at the loop positions | 16 | -2.35 | 0.150 | +0.001 |
| Phrase loop (period 12) | 16 | -0.22 | **0.035** | **-0.030** |
| Token loop ("the the the") | 16 | -1.17 | **0.091** | **-0.087** |

Loops collapse stakes (4.3x lower in phrase loops, 1.6x in token loops than the same positions without the loop) and flip the temperature price negative. Level ranks loops as the easiest text: as a value, "level" prefers loops (the dark-room problem). These level numbers (as mean surprisal 0.22 / 1.17 / 1.37 / 2.48 / 3.25) are Table 1 of the user's writeup; they are means over the probe positions of 192-token windows (loops: positions 100-158), not whole documents.

## VL2: is stakes linearly readable? (2026-10-16)

`homeo/value_probe.py`, ridge from the layer-40 state, train windows 0-899, test 900-1199 (38k positions). Rerun 2026-10-17 with an offset split after 35 overlapping window pairs were found (minimum gap 6 tokens); the numbers barely moved.

| Target | probe test R² | entropy/surprisal/position baseline | per-token mean |
|---|---|---|---|
| stakes (log \|g_fut\|) | **0.382** | 0.067 | 0.040 |
| log \|g_now\| | 0.56 | 0.40 | 0.09 |
| temperature / band prices; g_fut on its top-5 directions | ~0 | ~0 | <= 0.07 |
| level | 0.25 | 0.37 | 0.06 |
| entropy (sanity) | 0.71 | 1 | 0.18 |

Reading: the model represents **how much** is at stake (a lower bound, since the target depends on the actual future), not **which way** to move. Out of distribution the probe transfers to model-written fiction (actual -2.01, probe -2.08 mean log stakes) but sees only about a third of the loop collapse (phrase loop actual -4.38, probe -2.91; token loop -4.92 vs -3.14; FineWeb -2.25) and misses the price sign flip. Weights `probes/value_lens/probe_L40.f32`; the loom readouts `probes/value_lens/readout_L40.{f32,json}` (stakes, now, next 8, next 32 refit on all windows by `value_readout_export.py`).

## H2: does the state forecast its own future difficulty? (2026-10-17)

`homeo/value_forecast.py` on the VL1 windows, offset split. Target: mean surprisal of the next K tokens after the next one. Baseline: entropy, mean surprisal of the last 32 and last 8 tokens (S1's slow document variable), current surprisal, position.

| Target | baseline R² | probe on h alone | combined | added |
|---|---|---|---|---|
| next 8 | 0.159 | 0.177 | 0.207 | **+0.048** |
| next 32 | 0.256 | 0.248 | 0.305 | **+0.049** |

H2 holds modestly: the state carries information about the coming text's difficulty beyond the running averages (the proposal's falsifier was no added R² under document-split cross-validation). Prediction, not valence.

## VL3: what the stable value directions are (2026-10-17)

- Raw top g_fut directions are dominated by a few extreme positions (projections up to +370 sd; a Shakespeare text with "Craig1916" line markers appears in windows 11, 255, 464 and 761). The top 1% of positions carry 20% of g_fut's and 32% of g_now's second moment.
- **Correction to VL1** (`homeo/value_structure_robust.py`): with offset-block halves, outlier trimming and unit-normalized gradients the structure is much more stable, not less. Top-10 split-half overlap (chance 0.0016): g_fut raw 0.30, trimmed 0.79-0.80, normalized 0.96; g_now raw 0.002-0.008, trimmed 0.51-0.54, normalized 0.98. VL1's "g_now has no reproducible directions" was an outlier artifact.
- The normalized directions (`value_directions.py --normalize`) are not the massive-activation coordinates (cosine with the mean residual <= 0.14), each replicates (\|cos\| 0.91-1.00), each is symmetric (pushing helps at 47-49% of positions and hurts at the rest), and none is semantically legible (extreme contexts reach 5-7 sd with no common theme; J-lens decodes are rare multilingual tokens, apart from punctuation on directions 3-5). Read as architectural channels. The S2 steering vectors are not in them (\|cos\| <= 0.025).

## VL4: stakes when every text is model-written (2026-10-17)

Set 1 confounded authorship with genre. Set 2 (`homeo/value_scenarios2_prep.py`, `runs/value/scen2.sh`, analysis `value_scenarios2.py`): 36 fiction, 36 boring, 24 structured prompts, each continued twice by the model (T = 1, untruncated), first 192 tokens; 42 of 234 continuations ended early and were redrawn (a selection toward longer continuations). Final, 192 windows (`/mnt/models/homeo/value_scen2/summary.{txt,json}`):

| Group | windows | level | stakes | vs FineWeb at the same level | without windows > 5% repeated 4-grams | within-group corr(level, stakes) |
|---|---|---|---|---|---|---|
| fiction | 72 | -3.13 | 0.148 | **+0.010** (0.003) | +0.012, n 70 | -0.38 |
| boring | 72 | -1.85 | 0.103 | **-0.040** (0.005) | -0.039, n 67 | -0.72 |
| structured | 48 | -1.70 | 0.124 | **-0.026** (0.009) | -0.006 (0.010), n 29 | -0.66 |
| FineWeb | 1200 | -2.48 | 0.135 | 0 | | +0.02 |

Model-written fiction has slightly more stakes than human text of the same difficulty; model-written boring prose about 30% less. **Corrected after the first half:** "structured and boring both sit below human text" was retracted; the structured deficit sits in step-by-step formats (19 of 48 windows: derivations, assembly steps, a sourdough guide, a recipe, a knitting pattern, Fibonacci code), while verse, proofs and chess notes are at the human level. Lowest stakes: derivations (binary search, the quadratic formula) and marketing filler; highest: a sonnet (0.212), invented-world fiction (0.204), a ballad, a group-theory proof. A bookkeeping bug (`reorder_scen2.py` reordered the manifest but not `texts.jsonl`) mislabeled printed texts; the analysis decodes text from ids.

## H3: the lean test (2026-10-17)

The proposal's "upstream of behavior" test: does the model give more probability to next tokens that lead to easier futures than real text supports?

- **Tool:** `homeo-lean.cpp`. Held-out FineWeb windows (seed 7), 6 positions each; the model's top 8 candidates, each continued 4 times for 16 steps at T = 1 with common random numbers. V(x) = -mean entropy over the 16 steps.
- **Fit:** `homeo/lean_fit.py`, a conditional logit q(x) ∝ exp(a log p(x) + b V(x) + covariates) against the actual next token. b < 0 = a lean toward easy futures; b > 0 = real text goes to easy futures more often than the model expects.
- **Gate:** synthetic outcomes from softmax(log p + beta V_A), fitted with the independent half V_B: right sign at every beta, recovering 0.2-0.4 of beta (rollout noise; V reliability 0.52); b = 0.00 at beta = 0.
- **Final (1,407 windows, 8,448 positions, 6,625 with the actual token in the top 8; `/mnt/models/homeo/lean/lean_fit.*`): b = +0.154 (SE 0.053), 95% CI [+0.05, +0.26]**, reliability-corrected +0.30. Robust to frequency and token class (+0.158), the token's own mean V (+0.151), all covariates (+0.151). Realized surprisal instead of entropy +0.081 (0.046). Next step vs later steps jointly: +0.022 (0.014) and +0.126 (0.058), i.e. +0.027 vs +0.041 nats per sd (**corrected** from an earlier "the effect comes from the later steps"). Strongest at confident positions (+0.47 for H < 1). a = 0.91 (slightly over-confident within the top 8).
- **Copying** (`homeo/lean_copy.py`): copy indicators are ~0 given log p (the model is calibrated about copying); b with them +0.155; but b is larger where some candidate continues an earlier bigram (+0.34, n 1,381) than elsewhere (+0.11, n 5,244). A `[:-1]` bug in the n-gram features was fixed.
- **Verdict: no lean.** A lean is excluded at about 3 SE; what remains is a small net miscalibration the other way. The test sees only the net mismatch between a possible model lean and human text's tendency toward predictable continuations. In the report's words: "representation without a lean fits a predictor with no preferences over its own states, though it does not rule them out."

## VL5: the exact value lens over a whole text (2026-10-17 evening)

The user asked for the exact value lens in the loom with the horizon set to all later tokens. `llama.cpp/tools/jspace/jlens-value.cpp`: a chunked forward with explicit f32 attention stores every block's keys/values and h_40; a backward sweep from the last chunk to the first runs blocks 41-60 per chunk with earlier keys/values as parameter leaves and carries their gradients back; a third "now" pass freezes keys/values except a zero-valued diagonal term. fut = incl - now.

- Validation (`homeo-value-exact`, 96 FineWeb tokens vs one brute-force backward per target): chunks of 32 or 96 give median relative error 9e-4 (incl), 7e-4 (now), 2e-3 (fut), cosine > 0.9999. Chunks of 16 are ~5% off (other CUDA matmul kernels), so the minimum chunk is 32. Flash attention differs by a similar amount and is not used.
- Kernel noise floor: at 512 tokens the unchunked forward differs from the chunked one by 2.5% in h_40 (~2% in log \|fut\| at the median, 9% at p95) although the arithmetic is the same apart from matmul kernels. "Exact" means exact up to this floor.
- Cost: 2,048 tokens in 14.5 s (forward 2.6 s, backward 6.0 s, now pass 5.9 s) at chunk 64.
- First look: mean log \|fut\| hardly depends on how many tokens follow (-1.9 to -2.1 with 1,900 later, -2.1 with 130 later); all later tokens add only ~25% over the 32-token horizon. This contradicted Claude's earlier k^(-2/3) extrapolation that horizon length would dominate. Not yet checked on single long documents.

## VL6: branch impact by gradient (2026-10-17): a dead end

g = d(later log-likelihood) / d(token embedding at s+1), and per top-8 candidate c, delta_c = g . (E[c] - E[x_{s+1}]). The gradient is correct (21-block chained groups vs one 61-block group bit-identical), but the linear estimate fails: against real teacher-forced swaps, per-candidate Pearson 0.22 (0.59 on a 23-pair rerun), per-position spread 0.38, and real swaps are 10-30x larger (11-20 nats vs 0.05-0.55). A token swap is far outside the linear regime; finite differences are unusable (8-bit activation rounding). Kept in the loom as "branch impact (gradient, rough)". The honest measure would be the teacher-forced swap per candidate; the user declined it then.

## All-layer value probe (2026-10-20)

One ridge probe on all 61 block outputs concatenated (374,784 features), solved exactly in sample space (K = sum over layers of Z Z^T), on a 135 GB RAM capture of the 1,200 VL1 windows (`runs/value/probe_capture_all.sh`, deleted after the fit). An independent audit of v1 found the pipeline sound (rows byte-identical, no leakage, primal = dual to 1e-8) but: "added" was defined as residual R² (inflated 1.19-1.34x relative to H2's definition), training used every other position (cost 0.005-0.02), the best layer was picked on test, and the strength grid started at an edge. v2 (`homeo/value_probe_all.py`) fixes all of it:

| test R² | layer 40 | all 61 layers | best single layer |
|---|---|---|---|
| stakes | 0.383 | 0.425 | 0.422 (L44-45) |
| now | 0.561 | 0.658 | 0.663 (L57-58) |
| difficulty next 8 | 0.174 | 0.212 | 0.199 (L59) |
| difficulty next 32 | 0.241 | 0.302 | 0.278 (L59) |
| added next 8 | 0.049 | 0.058 | 0.054 (L44) |
| added next 32 | 0.053 | 0.063 | 0.057 (L43) |

Stakes lives in one band (L44-45), "now" near the output. The state's own contribution beyond recent difficulty is ~6% of the variance of upcoming difficulty. Weights `probes/value_lens/probe_all_weights.f32` (f32 [6][61][6144] then [6] bias, raw block outputs) and `probe_layers_weights.f32`; self-check <= 6e-5.

A first try at forecast-change reliability (`homeo/forecast_reliability.py`) was **confounded**: reliability rose to 0.5-0.7 at 200 windows and fell at 400, because validation picked weaker ridge strengths as data grew. Its extrapolations are void; redone at fixed strengths in the rollout probe.

## The rollout probe (2026-10-20 overnight .. 10-21)

The user's design: an all-layer probe over a 128-token horizon, with varied context length before the window, on the model's own rollouts plus natural text, multilingual ("ideally 30% multilingual and 50% of that, so 15% total, Chinese"), 5,000+ rollouts, 25% pretraining text.

- **Sequences** (`homeo/gen_rollouts_ml.py`): 7,000 rollouts seeded with the first 3 tokens of random documents (70% English FineWeb, 15% Chinese, 15% nine other languages from FineWeb-2 test splits: fra, deu, rus, jpn, kor, arb, spa, hin, ita) plus 2,333 natural windows (document starts run on through further random same-language documents joined by `<|endoftext|>`, as pretraining packs them). Lengths log-uniform in [160, 2048] (median ~570, mean ~735-740). Pure ancestral sampling: `samplers: ["temperature"]` at T = 1; the end token is sampled like any other and generation continues after it (28% of rollouts contain at least one; an earlier "~40%" was from the first 64 only, **corrected**).
- **Generation:** ~160 tok/s with 16-32 slots (decode is compute-bound; 8 slots give 116). Fan control by a duty cycle (requests start only in the on-part of each period), because lower concurrency does not cool a decoding GPU.
- **Capture** (`homeo/rollprobe_sites.py`, `homeo-capture` with token ids and positions, llama.cpp `e8e74270d`): pairs of consecutive positions (d, d+1) at depths stratified over [16, len - 133], one pair per 56 tokens; 213,704 rows, all 61 layers, f16 (~150 GB, now `/data2/homeo/rollprobe_acts`). Seven chunks finished 2026-10-21 09:17 (`runs/rollprobe/run.sh`, restart-safe, deadline-driven).
- **On-policy check:** rollouts mean surprisal 2.608 vs entropy 2.609 nats (60k tokens; 18% of tokens > 5 nats vs 0.15% in the min_p-clipped rollouts). Natural text is more surprising than the model expects by 0.08 (other languages) to 0.18 (Chinese) nats. Rollouts are harder than FineWeb (English 2.55 vs 2.38).
- **Fit** (`homeo/rollprobe_fit.py`): dual ridge on all 61 layers, split by sequence stratified by language and kind, 70/10/20 (train 149,114 / val 23,002 / test 41,588 rows), kernel products on the GPU (a pinned staging buffer took a layer from 95 s to 47 s), 3.9 h. Strength chosen on val: 10 (forecasts), 31.6 (added).

| test R² (within-sequence in parentheses) | layer 40 | all 61 layers | best single layer |
|---|---|---|---|
| next 1 (next token's loss) | 0.298 | 0.348 (0.316) | 0.349 (L57) |
| next 8 | 0.337 | 0.369 (0.237) | 0.350 (L48) |
| next 32 | 0.465 | **0.498** (0.289) | 0.477 (L43) |
| next 128 | 0.490 | **0.524** (0.205) | 0.499 (L43) |
| added 32 | 0.044 | **0.055** (0.064) | 0.050 (L44) |
| added 128 | 0.057 | **0.069** (0.077) | 0.061 (L43) |

- Baseline test R² 0.431 / 0.440 (next 32 / 128). The state adds 0.055 / 0.069 of total variance (12% of what the baseline leaves; partial R² 0.097 / 0.122). **Correction:** the "added 0.09 / 0.12" printed during the solves was that validation partial R², which Claude first reported to the user as the added R² ("6% -> 12%"); in total-variance units the contribution is about the same as on the FineWeb windows (0.063 at 32), slightly larger at 128.
- By group (next 128, all layers): rollouts 0.50-0.57, natural English 0.31, natural Chinese 0.45, natural other 0.53; by depth 0.45 (16-64), 0.49 (64-256), 0.53 (256-1024), 0.58 (1024+).
- Single-layer profile: single layers beat the baseline from ~L13, a second rise at L33-36, peak L43 (47.7% / 49.9%), L60 43.0 / 44.8; all layers add ~2-2.5 points over the best layer.

### Baseline ladder (the writeup's Tables 2-3)

Test R², probe stacked with the same features (weights on val):

| Baseline features (cumulative) | next 32: baseline / + probe / added | next 128 |
|---|---|---|
| mean surprisal of all prior tokens | 0.253 / 0.501 / +0.248 | 0.283 / 0.530 / +0.247 |
| + current entropy | 0.315 / 0.503 / +0.187 | 0.330 / 0.531 / +0.200 |
| + current surprisal | 0.328 / 0.503 / +0.175 | 0.339 / 0.531 / +0.191 |
| + mean surprisal of last 8/32/128 | 0.429 / 0.510 / +0.081 | 0.437 / 0.538 / +0.101 |
| + log context length | 0.431 / 0.510 / +0.079 | 0.441 / 0.538 / +0.097 |
| probe alone | 0.498 | 0.524 |

Stacked "added" (+0.079 / +0.097) is larger than the strict residual definition (+0.055 / +0.069) because probe and baseline share the work; the advice for the writeup was to quote the stacked numbers with the strict ones in a footnote.

### Forecast change and TD error

Reliability of df from disjoint quarters and halves of the training sequences at fixed strengths (20,814 test pairs; extrapolated with rho(n) = n/(n+c), i.e. Spearman-Brown):

| lambda | forecast R² (half data) | rel df quarter / half | full-data estimate | rel TD (half) |
|---|---|---|---|---|
| 1 | 0.41 | 0.06 / 0.11 | 0.21 | 0.11 |
| 10 (val-best) | 0.50 | 0.21 / 0.33 | 0.51 | 0.34 |
| 100 | 0.47 | 0.70 / 0.82 | **0.90** | 0.83 |

A stronger ridge keeps the probe on high-variance state directions where the token-to-token change is consistent: at lambda 100 the forecast loses ~0.03 R² and df becomes ~90% reliable. Refit at lambda 100 (`rollprobe_l100_*`): test next 32 / 128 0.456 / 0.480, added 0.048 / 0.062, stacked 0.497 / 0.526.

TD analysis (`homeo/rollprobe_td.py`, `rollprobe_td.{json,txt}`):

| probe | sd df | rel df | r(df, surprisal - entropy of the token read) | r(df, y(s+1) - f(s)), noise-corrected | K df share of TD variance |
|---|---|---|---|---|---|
| lambda 100, next 32 | 0.175 | 0.91 | +0.25 | +0.15 | 0.71 |
| lambda 100, next 128 | 0.137 | 0.90 | +0.21 | +0.105 | 0.94 |
| val-best, next 32 | 0.240 | 0.55 | +0.14 | +0.13 | 0.84 |
| val-best, next 128 | 0.190 | 0.51 | +0.10 | +0.095 | 0.97 |

A token more surprising than expected raises the forecast; df moves toward the realized difficulty. Largest rises: document ends, switches of language or script, `<br/>` in chatty Chinese web text, the first byte of a split Devanagari character. Largest falls: entering repetitive structure (table-of-contents lines, `{` of a function body, JSON keys, runs of numbers, for loops). Split multi-byte characters swing df both ways (a tokenization artifact; filter them for TD work). Recommendation given to the user (2026-10-21): use the forecast change of next 32 at lambda 100; at 128 the TD error is 94% scaled forecast change, at 32 surprisal is ~30% of it, so TD next 32 is the more TD-like signal. Reliability is not validity: correlations are 0.1-0.25, so trust runs of tokens, not single tokens.

How much data would make the val-best probe's df reliable (2026-10-22): c ≈ 650 at lambda 100, but 5.4k / 6.2k at lambda 10 (0.9 reliability would need ~49-55k training sequences, about 8x the data: 3+ GPU-days, ~1 TB of activations and a ~5 TB kernel, so a different fit method). An extrapolation from two sizes; deferred by the user.

### Past difficulty and decoded statistics

From the saved kernels (`homeo/rollprobe_refit.py`, ~10 min per strength): test R² past 8 0.786, past 32 0.780, past 128 0.768, entire past 0.699 (by depth 0.67 / 0.77 / 0.66 / 0.52 for 16-64 / 64-256 / 256-1024 / 1024+). The difficulty of text before the last 128 tokens is predicted at R² 0.32 (depth 256-1024) / 0.25 (1024+) by the true last-8/32/128 means and 0.54 / 0.46 with the probe's entire-past readout added, so the state remembers how hard the earlier text was beyond recent difficulty. (The writeup's draft called the drop at 1000+ a possible dataset failure; the older-text result argues against that.)

All-layer probes of the baseline features themselves (test R²): log context length 0.969 (but negative within the 1024+ band: the position code saturates), next-token entropy 0.885, current surprisal 0.850, log rank 0.808, entropy before the current token 0.792, excess surprisal 0.614. Every baseline feature is strongly decodable, which is why the probe alone nearly matches probe + baseline. Per-layer peaks (`homeo/rollprobe_layers.py`): past 32 / 128 at L41, entire past plateaus at L12-14 and L37-41, log context 90% by L2 (peak L11), entropy L57, and surprisal, log rank and excess surprisal all at **L43**, the same layer as the future-difficulty forecast.

Probe similarity (`writeup_experiments/analysis/probe_cosine.py`, standardized weights, since raw cosine would measure layer scale): next 128 vs past 128 weight cosine 0.32 but prediction correlation 0.86; next-token loss vs entropy 0.50 / 0.96. Steering patterns (`homeo/probe_patterns.py`, the activation pattern Cov(h_L, w_L . h_L), Haufe et al. 2014): at L43 the patterns of next-128 and past-128 difficulty have cosine 0.95, one "this text is hard" axis. The literature review pointed out that this follows largely from the high correlation of the two probes' predictions and suggested rechecking without the top principal components (not done).

### Reproduction and files

`base-model-welfare/writeup_experiments/` reproduces the writeup end to end (config, five numbered steps, one analysis script per result; step 05 regenerates every number from the existing data in minutes). Trained probes live in `base-model-welfare/probes/rollout/` (`rollprobe_weights.f32`, `rollprobe_l100_weights.f32`, `rollprobe_past_weights.f32`, `rollprobe_baseline_weights.f32`, per-layer weights, standardization stats, `probe_patterns.{f32,json}`, `lin_probes.json`) and `probes/value_lens/`; layouts in `probes/README.md`. Per-row predictions are in `/mnt/models/homeo/rollprobe` with copies in `/data2/homeo/artifacts/`. The 22 all-layer probes are served by `llama-server --lin-probes` and shown in the loom ([loom](07-loom.md)).

## What it means for the welfare question (as stated in the notes and reports)

- The model represents its stakes and, modestly, its coming difficulty (the "represented" rung), and reliably tracks how hard the text has been.
- It does not lean its token choices toward easier futures (H3), so there is no evidence that it acts on anticipated difficulty: "information, not hunger".
- "High loss = suffering" makes loops the best states (dark room); the literature review advised dropping or reframing it ([literature](09-literature-reviews.md)). The forecast change and TD error are offered as candidate signals, with only reliability (not validity) established.
- Not done: a "progress" currency (Joffily & Coricelli), the common-currency arm, an RL'd comparison (H4), and causal checks of the forecast by steering beyond single demo generations ([loom](07-loom.md)).
