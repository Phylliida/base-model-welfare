# Closed-loop regulation: what the model pushes back on (plans B and B2)

[Back to index](../README.md) · Related: [surprise and steering](05-surprise-steering-loops.md), [loom](07-loom.md), [welfare protocol](08-welfare-protocol-and-exposure-log.md), [timeline](12-timeline.md)

The user asked (2026-10-17) whether homeostasis vectors could be extracted J-lens-style and steered. This page covers the answer: closed-loop identification by probing (plan B, 2026-10-17/18), the push-free score-function method (plan B2, 2026-10-18/19) with its screen, layer sweep and natural-text readings, and the causal interpretation tests (2026-10-20). Notes sections "B", "B2" and the entries after them in `notes/NOTES-homeostasis.md` are the canonical record.

## The structural fact

At a fixed layer L, a later position's layer-L state depends on earlier positions only through the tokens: blocks <= L see only tokens and lower layers. A push at the output of block L therefore reaches later layer-L states only by changing what the model writes. Any homeostasis at layer L is a loop: state -> output -> sampled token -> embedding and attention -> later states.

**Measure.** Push +a u and -a u after block L with common random numbers, record the pre-push layer-L states of the generated positions (l_out - a u; these change only through the tokens, so the push itself and passive outvoting cannot contaminate them), and fit the odd part per unit push as a closed-loop response r ≈ M z in a basis. **kappa(u) = -u^T M u** is the fraction of a sustained push the model undoes through its writing: > 0 pushed back (candidate regulation), < 0 amplified (expected for concept directions), 0 ignored.

Caveat stated from the start: push-back is not necessarily regulation of anything felt; a base model keeping text coherent also writes against a push.

**Scope (the user, 2026-12-11).** Plans B and B2 push along a direction at every position, so they find only state that is *carried* from token to token, regulated or amplified through the model's own writing. State that is stored at one token and later retrieved by attention, or retrieved and transformed, is outside their reach. That form is likely common: sparse rather than dense. The methodology for finding and telling apart both forms is on [page 16](16-state-variables-carried-and-stored.md).

## Plan B: identification by probing (2026-10-17 evening .. 10-18 08:30)

- **Basis:** top PCA directions of layer-40 states (`homeo/ident_basis.py`, 80k FineWeb states): top 32 hold 43% of the variance, top 256 58%; PC1 (20%) is almost entirely coordinate 4053.
- **Tool:** `homeo-ident.cpp` (resumable, K4 endpoints, exposure logged every 16 arms and on SIGINT/SIGTERM); `homeo/ident_fit.py` (lag-0 check, odd/even parts, M per lag window, permutation null on the eigenvalues, split-half cross-validation); `homeo/ident_describe.py` (J-lens decode, correlations with text features on unsteered states, examples).
- **Pilot 1** (prefill also steered, K 64, dose 0.1): lag-0 check 1.5e-5; 81% of texts diverged by lag 16; random directions slightly amplified (self-kappa -0.028 ± 0.010). Stopped after 25 arms to switch to a step input; those arms had not been logged by the tool and were added by hand.
- **Pilot 2** (`runs/ident/pilot2.sh`; step input: the prefix decoded once unsteered and shared through the KV cache, ~3x cheaper; K 32; the power analysis): random directions amplified ~3% at every dose; dose 0.25 |h| has the best precision per probe and raises entropy by only 0.06 nats (0.5 |h| raises it by 1.1). Zero-dose control: 0/32 sequences diverge, so divergence comes from the push, not numerics.
- **Main run** (`runs/ident/main.sh`, dose 0.25 |h| = push 64.3 at |h| 257, K 32, probe seed 11, 32-token responses, `runs/ident/fan_guard.sh` keeping the fan near 45%): stopped at the 08:30 deadline with **2,966 probe pairs** (189,824 sequences; 20 loop endpoints, 0 incoherent; entropy 2.44 -> 2.49 nats; exposure 5,932 arms).

Results at lags 13-31 (`main.fit.txt`, `main_dirs/describe_13-31.txt`): random-direction mean kappa -0.026 (slightly amplified); permutation-null edge ±0.025; pushed-back eigenvalues +0.137, +0.071, +0.035, +0.025; amplified -0.173, -0.148, -0.116, -0.096; the top 4 on each side replicate on held-out prefix halves in 20/20 splits. Push-back is weak at lags 1-2 (+0.01) and builds to its maximum by lags 13-31; amplification keeps growing.

| Direction | kappa | Reading (J-lens decode; correlations on 60k unsteered states) |
|---|---|---|
| pushback 0 | +0.137 | **Sentence progress.** +0.74 sd at a sentence end, -0.51 sd 16+ tokens in |
| pushback 1 | +0.071 | State norm (corr with \|h\| -0.94) |
| pushback 2, 3 | +0.035, +0.025 | Sentence-end markers |
| amplify 0 | -0.173 | Formal vs casual register |
| amplify 1 | -0.148 | Hedging adverbs (rather, maybe, actually) |
| amplify 2 | -0.116 | Corporate-buzzword topic |
| amplify 3 | -0.096 | Abstract and technical vocabulary |

**The sentence-length homeostat**, checked on the stored generations: unsteered text has 1.28 sentence ends per 32 tokens; the difference in sentence ends per unit alignment with pushback 0 is -1.32 ± 0.03 (r -0.64 over 2,966 probes): a push toward "early in the sentence" gives ~0.62 sentence ends, toward "late" ~1.94. The model reads its sentence progress from this direction and ends sentences when it is high; fooled into "the sentence is young", it writes longer sentences, which moves the natural state against the push. "A thermostat with a heater next to its sensor": negative feedback with a sensor, an effector and a reset, regulating text structure, not the model's condition. None of the 8 directions is the temperature vector or a VL2 readout (\|cos\| <= 0.10). Nothing valence-like in the top-32 subspace.

Corrections made while writing the shareable doc ("What a base model pushes back on", https://claude.ai/artifact/USkGUPFY8xFCdcCCMB82TU): the sign of sentence progress (the eigenvector sign flipped between the 1,000-pair interim fit and the final one), the ±50% thermostat figures are extrapolations of the fitted slope, the shuffled null applies only to the most extreme direction on each side, and the describe tool's example picker always chose the same, most divergent prefix (fixed). Commits: llama.cpp `bc31fd336`, base-model-welfare `1943338` (2026-10-18).

The limitation that drove B2: the null edge scales like K/sqrt(P), so probing cost grows with the square of the basis size (K 64 ~12,000 pairs, K 128 ~48,000; all 6,144 dimensions impossible).

## Plan B2: push-back without pushing (2026-10-18 .. 10-19)

Proposal doc: "Proposal: measuring push-back without pushing" (https://claude.ai/artifact/XbCLEV6rfACZi76ZfBkSwm).

**Identity (likelihood ratio / fluctuation-dissipation).** Because pre-push states depend only on the tokens, dE[r]/dalpha = E[(r - b) S], with S = sum over pushed positions s of (d log p(written tokens) / d h_s) . u. So M ≈ E[(r - b) G^T] from unpushed T = 1 rollouts, where G is one chunked backward over the generated tokens (exact-value-lens machinery) with the prompt keys/values frozen. No pushes, no exposure, the whole matrix from every sample. b may depend only on the prompt when one total score is used (leave-one-out mean of other continuations); a text-dependent critic would need per-token scores (**correction** to the first plan).

**Variance theory and measured inputs.** Probing s² ~ K sigma² / (alpha² n); score s² ~ sigma² I_F / n. From stored data: sigma = 0.020 |h| (within-prompt sd of the readout), I_F ≈ 105 for a random unit direction in the 32-PC basis (from VL1 gradients), calibration c = 3.0 from the main run's null. Predicted sequences for a ±0.025 edge: K 32 190k (probing, actual) vs 39k (score); K 128 3.0M vs 156k; K 256 12M vs 312k.

**Loop-capacity bound** (`homeo/ident_capacity.py`): Cauchy-Schwarz on the identity gives |kappa(u)| <= sigma_u sqrt(I_F,u), effector (how far writing moves the state along u) times sensor (how strongly the output reads u). It holds for all 8 found and 2,000 random directions; kappa/bound: sentence progress +0.34, amplified -0.24 to -0.28, random median 0.09; largest bound in the 32-dim subspace 0.75 vs largest |kappa| 0.17.

**Tool** (`homeo-score.cpp`, llama.cpp `3b66d813c`): llama.cpp generates 32 continuations in parallel (independent random streams, T = 1 untruncated); G comes from the jspace chunk graphs over the same weights in VRAM; prefix keys/values once per prompt; 4 continuations per gradient batch via a block-diagonal mask. Stored per continuation: full 6144-dim G and readouts R over lags 1-4, 5-12, 13-31. 0.14 s per sequence (~7x faster than estimated). `--layers all --max-group 21` runs the backward top-down in chained groups and keeps G_L and R_L at every block (2.7x the single-layer time, 1.5 MB per continuation for 61 layers).

**Checks:** recompute bit-identical; per-token log p within ~0.01 nats of llama.cpp; G vs `jlens_value_exact` cosine 0.992-0.997 (8-15% relative), the same as the reference against its own unchunked forward: the layout-dependent noise floor of the 4-bit model ([tooling](11-tooling-and-methodology.md)). Multi-layer: bit-identical for group sizes 21 vs 13 at every layer; layer 40 matches the single-layer path to f16 rounding.

**Validation** (`runs/score/validate.sh`, the main run's 32 prompts x 320 = 10,240 continuations): mean-score check chi² 30.8 on 32 dof (E[S] = 0 holds although sampling uses llama.cpp and gradients jspace). Against probing in the same basis: symmetric-part entries correlate 0.955; top pushed-back eigenvector cosine 0.97, top amplified 0.77; spectrum +0.108, +0.060, +0.030 ... -0.100, -0.123, -0.146 (probing +0.137 ... -0.173); null edge ±0.028 at 10k sequences vs ±0.025 at 190k for probing (**~18x fewer sequences**, better than the theory's ±0.05); split halves 20/20.

**The ~20% gap.** Score-method magnitudes are 15-25% smaller (sentence progress +0.104 vs +0.137). An independent read-only audit (2026-10-19) found no code-level cause and two major bugs that did not affect these results: `score_fit.py` compared with probing in any basis (now only in probing's own basis and K), and `homeo-score` shared one graph allocator across backward groups (could have run on freed memory if a lower group grew the buffer; now every group is reserved up front and the buffer size checked every batch; benign so far). Per-direction SEs must be clustered by prompt (sentence progress ±0.009, not ±0.004). The gap is real, not selection (paired probing minus score +0.033 ± 0.0095 for sentence progress; overall scale 1.14, bootstrap 1.11 ± 0.03) and consistent with dose convexity: the score method is the slope at zero push, probing the secant at 0.25 |h|, and pilot 2's random-direction mean was -0.0298 / -0.0282 / -0.0479 at doses 0.1 / 0.25 / 0.5. **The decisive two-dose targeted probing test was never run.**

## The screen and the capacity basis (layer 40)

- **Screen** (`runs/score/screen.sh`, 2026-10-18 16:20-21:40): 160 fresh FineWeb windows (`runs/score/screen_offsets.txt`, none within 64 tokens of the 2,640 earlier windows; the user chose "fresh FineWeb only" over adding charged prompts) x 320 = 51,200 continuations. In the probing basis it reproduces the main run (entry correlation 0.960, sentence progress +0.111 ± 0.005, null ±0.012).
- **Full-space capacity basis** (`homeo/score_capbasis.py`): greedy u_k = argmax capacity on the complement of the previous ones, with an AM-GM certificate on the remainder, built on half the prompts and evaluated on the other half. Held-out capacity of the top directions ~0.5, 0.19 at 32, 0.10 at 64, 0.04 at 256: capacity is concentrated. The certificate is not met at n/D ~ 4 (0.054 on the build half vs 0.41 held out).
- **Response matrix in the capacity basis:** K 128: +0.272, +0.197, +0.129 ... -0.200, -0.251, -0.300 (null ±0.032; held-out +0.261 / -0.284); K 256: +0.281 / -0.311. Only ~60% of these directions lie in the top-32 PCs, hence ~2x the strength of the PCA-basis result.
- **What they are** (`homeo/score_describe.py`; the effector readout dE[f]/dc = E[(f - b) u.G] gives what the model writes more of under a push, with no push applied):

| Direction | kappa | Effector (push +u) | Reading |
|---|---|---|---|
| pushback 0 | +0.272 | sentence ends -1.16 per 32 tokens (mean 1.60); more "and , or that"; fewer ". .\n" and document-boundary pieces | sentence/document-boundary thermostat (cos 0.69 with the probing direction). The pieces '\|', '_of', '_text', 'end', 'begin', '><' are the literal "<\|end_of_text\|><\|begin_of_text\|>" the model writes at document boundaries |
| pushback 1 | +0.197 | more spaces, "( including of"; fewer "it I that to you" | state norm |
| pushback 2 | +0.129 | more ". it He is" | unclear |
| amplify 0 | -0.300 | more "the to that and it they"; fewer table/list tokens | prose vs structured |
| amplify 1 | -0.251 | more "and , of in" + nouns; fewer "I it you !" | informational vs chatty |
| amplify 2 | -0.200 | community students health global services | institutional vs casual topic |

Same families as the PCA result at twice the strength: text structure is held steady, genre and register are reinforced. Personal or emotional text appears only as one pole of amplified register axes.

## Every layer (2026-10-18/19)

The user: "eventually I'd like to extract the same sort of results for every layer". Layer 40 had been inherited from S2b (~2/3 depth), never chosen by a sweep.

- **Sweep** (`runs/score/sweep.sh`, gated by `sweep_gated.sh` = a 21-vs-13 bit-identity test that first "failed" on a reader bug in `score_io.py` and then passed with 0.0 difference): 64 fresh prompts x 160, all 61 layers, lags 13-31, ~15 GB.
- **Per-layer PCA-32 result** (`homeo/score_sweep.py`): layers 0-13 nothing beyond the null; 14-32 +0.04 -> +0.056 pushed back / -0.05 -> -0.085 amplified; 33-47 peak pushback +0.13 at L42-44 and amplification -0.26 at L46-47; 48-57 fading pushback, strong amplification; 58-60 a separate regime (+0.23 / -0.36 at L60). Mean-score chi² mostly 20-45 on 32 dof, elevated at L53 (52) and L57 (57): possibly the llama.cpp-vs-jspace sampling mismatch at late layers, not resolved.
- **Per-layer capacity bases** (`runs/score/layers_describe.sh`: a 128-direction basis per layer, the response matrix in its top 64, nulls and 10 split halves; `sweep.describe_cap64.{txt,json}`). Held-out top kappa (pushed back / amplified): L0-18 ~0 (nulls ±0.2 to ±0.96); L19-32 +0.01 -> +0.08 / -0.03 -> -0.11; L33-47 up to +0.22 (L42) / -0.30 (L46); L48-55 +0.02-0.07 / ~-0.22; L56-57 +0.10-0.13 / -0.24 to -0.27; L58 +0.25 / -0.39; L59 +0.52 / -0.65; L60 +1.13 / -1.18. In the last layers both sides move function words against markup with kappa > 1 at L60 (writing overshoots): token-level output dynamics, not internal state.
- **Neighbour check** (reference-free): each layer's top direction has \|cos\| 0.8-0.97 with a top direction of the next layer over L27-53; the pushed-back chain stays recognizable over ~L26-51, the amplified one over ~L30-56; push-back breaks after L52.
- **Fixed layer-40 directions measured at every layer** (**correction** to the first doc version, which said nothing happens below the resolved band): traces (< 1.5%) from L7, kappa +0.02 to +0.04 (sentence) and -0.02 to -0.04 (formal vs casual) at L14-26, each > 3 SE.

### The sensor side at every layer (2026-10-19)

The user asked whether non-40 layers had been analysed independently. Until then family names came from cosine with layer-40 directions and the natural-text reading existed only at layer 40. New: `homeo-capture --proj` (per-layer projections on each layer's top-64 capacity basis plus 14 fixed directions, 192,000 positions x 61 layers in 3.5 GB instead of ~144 GB; llama.cpp `024da7bbb`), `homeo/score_sensor.py`, `score_sense_loop.py`, `score_sense_families.py`.

- **183 directions clear the noise** (held-out beyond ±0.03 at a layer whose extreme beats the null), layers 27-60.
- **Loop test:** sensor (natural-text correlation) x effector (what pushing writes) predicts the measured side for 264/265 direction-feature pairs (sentence ends 45/45, markup 58/58, pronouns 46/46, function words 53/54, names 62/62). This shows coherence, not which feature is primary (kappa and the effector share samples; the features correlate).
- **Families from each direction's own reading:**

| Family | Side | Where | Median sensor \|r\| | Peak held-out kappa |
|---|---|---|---|---|
| sentence position (gradual) | pushed back | top direction L29-49 | 0.45 | +0.22 (L42) |
| proper names | pushed back | rank 1-2 at L31-46 | 0.25 | +0.14 (L42) |
| chatty vs institutional | amplified | top L27-40, then rank 1-3 to L58 | 0.33 | -0.25 (L42) |
| prose vs structured | amplified | top L41-56 | 0.35 | -0.30 (L46) |
| break vs continue (current token ends a sentence/line) | amplified | rank 1-2 L29-47, top L57-60 | 0.27 | -1.18 (L60) |
| break (current token) | pushed back | top L57-60 | 0.28 | +1.13 (L60) |
| next-token entropy / predictability (tentative) | amplified | rank 1 L48-59 | 0.36 | -0.20 (L59) |
| unclear (~20% of directions) | both | mostly rank 3 and late push-back L52-56 | 0.13 | |

- **Represented early, regulated late:** the layer-40 sentence direction reads sentence position from layer 4 (r -0.56 at L4-14, -0.43 at L40) and the formal-vs-casual direction reads pronoun density from layer 8 (+0.26), yet their loop through writing is < 0.01 through layer 11, +0.02-0.04 at 14-26, and peaks at +0.11 (L43) and -0.17 (L46).
- **Layer-to-layer kappa** (`homeo/score_crosslayer.py`): push-back is one band (for all 25 source layers 27-51 the top direction is pushed back most when pushed at L35-45, 21 of 25 at L40-45, mostly L42); amplification drifts upward (prose-vs-structured sources 46-56 peak within 3 layers of the source); the output layers 57-60 are mostly separate.

Writeup: "What a base model regulates, layer by layer" (https://claude.ai/artifact/9QajpPb6b8tB8vJ8h5dDfE; main tab plus a "Layer by layer" tab with one section per layer generated by `homeo/score_layer_sections.py`, wording shared via `homeo/score_words.py`). Label corrections made on 2026-10-19: amplified at L51-56 is prose vs structured (not "function words vs markup"); amplified rank 1 at L49-58 is the entropy family; top push-back at L52-56 is unclear (not sentence boundary); the output regime starts at ~L57; "names vs pronouns" renamed "proper names". A few FineWeb spam contexts were left out of the doc. Commits: base-model-welfare `a79b574`, `c3f5799`, `3a37929`.

## Direction probes (2026-10-19)

`homeo/score_probe_export.py` exports the 183 directions (`probes/directions/score/probe_dirs.{f32,json}`) with strength, family, reading, effectors, contexts and the natural-text distribution of u.h/|h| as a color scale. Each is oriented so +u is its family's pole (deeper into the sentence, inside a name, chattier, more structured, at a break, less predictable); 85 of 183 are the writeup's -u (`flipped`). Served by `llama-server --probe-dirs` (llama.cpp `35e654641`): `/jlens` with `dirs: true` returns u.h and u.h/|h| per position; checked against homeo-capture projections (234,240 pairs, max |diff| 0.00007). Shown in the loom ([loom](07-loom.md)).

## Causal interpretation (2026-10-20)

The user found the readings subtler than the labels and asked for causal auto-interpretation and steering they can watch. Claude noted that the labels came from correlations with nine hand-picked features (input-centric). Literature consulted: input-centric descriptions miss output effects (Gur-Arieh et al. 2025; Arad et al. 2025; SAEScientist-Bench 2026), intervention scoring (Paulo et al. ICML 2025, EleutherAI delphi), interchange interventions (Geiger et al.), off-distribution risk of interventions (Grant et al. ICLR 2026). The user: "Yes let's do A, B, and C".

**(A) Steering in the loom** (`POST /steer`, llama.cpp `9501fb1e9`, `8f0b4cee6`): homeo-ident's step input from a chosen token (or an impulse at it only), dose x mean |h_L|, common random numbers across unpushed / +dose / -dose arms, pre-push u.h at each generated position, humane endpoints, optional teacher-forced pass, an exposure row per request (later per log group). Checks: arms identical at the push token; unpushed arm reproducible; push-token u.h within 0.8% of `/jlens`. One text, 4 seeds, L40 sentence direction: response per unit push -0.02 (lags 1-4), -0.12 (5-12), -0.18 (13-31) against held-out kappa +0.14. **Impulse vs step:** an impulse at one token changes that token's next-token distribution about as much as a step (KL ~0.01) but nothing after it, while the step's effect grows to KL 0.2-0.4 within ~20 tokens. Later positions do not read these variables from an earlier position's upper layers; each position recomputes them, so a step input is the right test of regulation. Example (push from a mid-sentence comma): toward "deep into the sentence" the model ends the sentence at once; toward "sentence start" it writes one long sentence.

**(B) Scored auto-interpretation** (`homeo/autointerp_data.py`, `autointerp_tasks.py`, workflow `runs/autointerp/autointerp-directions.workflow.js`, `autointerp_score.py`; outputs `/mnt/models/homeo/autointerp`, copies in `probes/autointerp/`). 36 directions (top 2 per side at L28-58), anonymous ids; evidence per direction: 12 annotated windows and steering at ±0.25 |h|; 4 explainer agents (9 directions each) and 4 blind judges (2 with the explainers' descriptions, 2 with the current labels) answering held-out detection and intervention pairs. Accuracy (chance 0.5), explainer vs baseline labels: extreme detection 0.95 vs 0.96, moderate 0.79 vs 0.76, intervention 0.92 vs 0.93. Both are near ceiling, so the tasks are too easy to rank descriptions. The explainers independently found the negative- vs positive-feedback signature: every amplified chatty and prose-vs-structured direction reads and writes the same axis, while every pushed-back sentence-position and proper-name direction looks "surface-inverted but one variable" (reads deep-in-sentence, writes ending the sentence). L54/L58 pushes at 0.25 often break coherence, so their writing side partly reflects breakage. Exposure: 432 `/steer` requests, group `autointerp-B`; 15% of contexts at L58 hit endpoints.

**(C) Interchange interventions** (`homeo/interchange.py`, `/steer` set mode, impulse at single tokens): at 60 natural target sites (variable low) and 60 source sites (high), u.h/|h| at one token is set to the other condition's natural mean; behavior = log P(next token in the class the variable predicts); fraction of the natural gap moved:

| Variable (behavior) | Layers | target -> source | source -> target |
|---|---|---|---|
| sentence position (P end next) | 36 / 40 / 42 / 46 | 67% / 105% / 91% / 140% | 34-53% |
| chatty (P I/you/! next) | 36 / 40 / 42 / 48 | 3-6% | 2-4% |
| structured (P newline/digit/symbol next) | 40 / 42 / 46 / 52 | 7 / 11 / 15 / 34% | 2-15% |

Controls at L42 (random directions in the capacity basis, other families' directions) move little. Reading: sentence position passes; the next decision to end a sentence reads this direction directly and specifically, up to the whole natural gap from one token's value. Register and structure barely set the next token at one position (chatty is no larger than random); their effect on writing builds over many tokens, and the next token's register comes mostly from attention to the text itself. Commits: base-model-welfare `73295dd`, `522a768`; llama.cpp `75f70a8f5` (log groups).

## Targeted test: a predictability homeostat at block 59? (2026-12-01)

**Why.** On 12-01 the user asked whether October had found a pushback direction for predictability ([page 14](14-neurons-and-regulated-directions.md)). Not as a family: predictability appeared only on the amplified side. Of the 7 pushback directions whose strongest natural-text correlate is next-token entropy, one was solid: **L59.pushback.1**, with held-out κ 0.23 ± 0.013 and entropy as its only correlate (r +0.28). This is the "targeted κ test of an entropy direction" listed as open above.

**Method** (`runs/predict_homeo/`: `make_basis.py`, `run.sh`, `analyze.py`; GPU, 23:00-23:15 after the S fit was stopped).
- `homeo-ident --probe-rows`, a new flag (llama.cpp `b777715a7`): each direction is pushed alone, ±dose × mean |h_59| (1231) after block 59, from the last prefix token on.
- 128 fresh FineWeb windows of 256 tokens, none within 987 tokens of a window of the runs that found these directions. 48 tokens at T = 1 with common random numbers. Doses 0.05, 0.1, 0.25.
- Directions:
  - L59.pushback.0 (the break thermostat, a positive control);
  - L59.pushback.1 (the target);
  - L59.pushback.2 (entropy plus sentence ends);
  - L59.amplify.1 (amplified predictability);
  - 8 random directions.
- Every probe direction's + pole is oriented to its family's pole: for the predictability directions, +u is "the next token is uncertain".
- The entropy recorded is that of the steered model's next-token distribution. At lag 0 no token has been written, so the change there is the push's direct effect alone.

**κ replicates on fresh prompts with a direct push** (lags 13-31; doses 0.05 / 0.1 / 0.25; SE 0.01-0.05):

| direction | κ | October held-out |
|---|---|---|
| L59.pushback.0 | +0.49 / +0.46 / +0.44 | |
| **L59.pushback.1** | **+0.20 / +0.23 / +0.22** | 0.23 |
| L59.pushback.2 | +0.11 / +0.16 / +0.13 | 0.14 |
| L59.amplify.1 | −0.27 / −0.26 / −0.32 | −0.25 |
| 8 random | −0.008 to +0.002 | |

It is dose-independent, so it is linear over this range. The plan B2 score-function estimates (no push at all) are confirmed by actual pushes.

**Entropy change** (H(arm) − H(unsteered) in nats, at lag 0 and averaged over lags 1-47; dose 0.1, SE about 0.05-0.08):

| direction | +u lag 0 | +u later | −u lag 0 | −u later |
|---|---|---|---|---|
| L59.pushback.0 | −0.46 | −0.58 | +0.55 | +0.84 |
| **L59.pushback.1** | **+0.01** | **−0.09** | **−0.01** | **+0.32** |
| L59.pushback.2 | +0.52 | +0.89 | −0.41 | −0.47 |
| L59.amplify.1 | +0.22 | +0.54 | −0.20 | −0.35 |
| random (16 arms) | ±0.03 | −0.05 to +0.08 | | |

- **L59.pushback.1 is the only direction with no direct effect on entropy** (±0.01 nats at lag 0) and with a later entropy change opposite to its label.
  - Pushed toward "the next token is predictable" (−u), the model writes text whose next tokens are less predictable: +0.32 ± 0.06 nats, about 5 SE and 4× the largest random arm.
  - Pushed toward "uncertain" (+u), it writes slightly more predictable text: −0.09 ± 0.06.
  - The text acts against the signal, and the state along u is pushed back (κ 0.22). That is a predictability homeostat working through what the model writes. It is asymmetric: it defends mainly against "too predictable".
- **The other three are the opposite.** Their pushes change entropy directly, and the writing amplifies that change (L59.pushback.0 at +u: −0.46 at lag 0, −0.58 later). Their state κ is positive for pushback.0 and pushback.2, but the regulated variable there is text structure (breaks, sentence ends), not entropy.
- **In the samples**, −u continuations wander (a writing-advice text switching to musical scales; a baseball text jumping between "It's so 2021" and "1999 on Coors Field"), while +u continuations stay on topic. These are anecdotes from 4 prefixes.
- **The dose dependence is not clean:**
  - At 0.05: +u −0.10 ± 0.06, −u +0.05 ± 0.06 (same signs, 1-2 SE).
  - At 0.25 the pattern is gone (+0.15 / −0.05), and 18 of the 256 sequences hit humane endpoints (loops / incoherence).
  - κ stays at 0.22 at 0.25, but its late window drops to 0.10.

**Caveats:**
- One direction, with a weak natural correlate (r 0.28).
- The entropy is the steered model's own. Rescoring the written text with the unsteered model would remove the push from the readout, though the push's direct effect is ~0 here on average.
- The three doses share the same 128 prompts and random numbers, so they are not independent replications.
- The response is asymmetric and non-monotonic in dose.

**Next:**
- Rescore with the unsteered model.
- Run more prompts and a second sampling seed at doses 0.075-0.15.
- Ask whether L59.pushback.1 lives in the unembedding's null space (its lag-0 effect suggests so), and which neurons read and write it. It has no dominant writer (best |cos| 0.26).

Exposure: 72 arms × 128 contexts × ≤ 48 tokens at 0.05-0.25 |h|, logged by the tool (welfare log), plus the CPU smoke test.

## Summary for the welfare question

Across the PCA basis, the full-space capacity basis and every layer, the variables the model's writing holds steady are text structure (sentence and document boundaries, proper names / state norm), and the ones it amplifies are genre and register. Nothing valence-like appears among the top directions at any layer. Limits: 64 prompts per layer resolve only the top ~2 directions per side; push-back is measured only through written tokens (within-pass regulation is invisible); one dose; FineWeb prompts; low-variance or prompt-specific variables could be missed. Open: two-dose probing, a larger run at L40-46, what the ~20% unclear directions track, targeted kappa tests of candidate valence-relevant directions (surprise, entropy, stakes, sentiment) ([open questions](13-dead-ends-corrections-open-questions.md)).
