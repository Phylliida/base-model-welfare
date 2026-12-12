# Dead ends, corrections and open questions

[Back to index](../README.md) · Related: [timeline](12-timeline.md), [tooling](11-tooling-and-methodology.md)

Kept so that nobody re-runs a dead end without a new idea, and so that superseded numbers in older documents (artifacts, early report versions, memory notes) are recognized as superseded.

## Negative results and dead ends

| Idea | What happened | Why / lesson | Page |
|---|---|---|---|
| Teacher-forced propagator screen (the pasted proposal) | Rejected before running | Under teacher forcing a push never reaches later positions at the same layer; the random-direction null cannot cancel transmission gain | [questions](02-questions-and-proposals.md) |
| Band sampling with nearest-token fallback (`band_nearest_fallback`) | Discarded | The fallback made band arms mostly greedy | [S2](05-surprise-steering-loops.md) |
| A steering vector that promotes tokens of one probability (S2b contrastive, S2c logit bands, S2(c) optimized, 61-layer sweep, S2(d) large doses and fixed-norm search) | No band dial at any layer or dose; best temperature matches or beats every band vector; at >= 1 \|h\| steering is damage | One additive vector reaches temperature, token-identity biases and a late "flatten within the plausible set" shape | [S2](05-surprise-steering-loops.md) |
| Steering along the S1 probe direction | Raises uncertainty for both signs, like a random push | Read and write directions differ | [S2](05-surprise-steering-loops.md) |
| K4's predicted two-phase dose response (confusion, then loops) | Not seen; the p 0.25 vector showed the reverse | The traps sit at the two ends of the temperature axis | [S2](05-surprise-steering-loops.md) |
| VL6 branch impact by gradient | Linear estimates correlate 0.22-0.59 with real swaps, which are 10-30x larger | A token swap is far outside the linear regime; finite differences unusable at 8-bit activations | [value lens](04-value-lens-and-difficulty.md) |
| Forecast-change reliability, first try | Reliability rose then fell with more data | Validation-chosen ridge strengths fall with data; redo at fixed strengths (done in the rollout probe) | [value lens](04-value-lens-and-difficulty.md) |
| Full-space B2 at small n ("can we study 128?", 3,168 samples) | Raw top +0.48 / -0.53 vs null ±0.32; held out only +0.05..+0.12 | Needs 5-10x samples per dimension; led to the capacity basis and the 51k-continuation screen | [regulation](06-closed-loop-regulation.md) |
| AM-GM certificate for the capacity basis | Not met at n/D ~ 4 (0.054 build half vs 0.41 held out) | Covariance noise and prompt-specific directions | [regulation](06-closed-loop-regulation.md) |
| Auto-interpretation descriptions vs existing labels | No difference (0.95/0.96, 0.79/0.76, 0.92/0.93) | Tasks near ceiling; harder tests (moderate pairs, smaller doses) needed to rank descriptions | [regulation](06-closed-loop-regulation.md) |
| Superposed inputs (probability-weighted embeddings, k = 32 and 512) | Collapse to the top token or act like a class centroid / no candidate; 512 worse than 32 | Generation is linear only in distributions, not states (cf. "Soft Thinking" collapse) | [persona](10-persona-slow-modes-and-exploration.md) |
| Feeding the last residual back as input | Raw: grows ~720 embedding lengths per step, "a a a aaaa"; normed: entropy 5-9 nats, fragments | The untied output space is orthogonal to the input space (\|cos\| <= 0.02) | [persona](10-persona-slow-modes-and-exploration.md) |
| Weighted-ensemble exploration with local L40 bins | Helps only at the first token | Bins track wording, not persona; at the token level samples are all distinct by depth 3 | [persona](10-persona-slow-modes-and-exploration.md) |
| Top-N beams as a picture of the persona distribution | They show the modes (memorized assistant identities), not the mass (0.04% held at depth 24) | Mode against mass | [persona](10-persona-slow-modes-and-exploration.md) |
| Quant-robustness check (Q6_K/Q8_0) | Dropped | The user's preference: the Q4 model is "happy and well adjusted" | [setup](01-setup.md) |

## Corrections and retractions

Ordered by date. "Claimed" is what was said or written first; "corrected" is what holds.

| Date | Claimed | Corrected | Where it matters |
|---|---|---|---|
| 10-13 | (implicit) rollouts in `data/rollouts.jsonl` are the model's own T = 1 samples | They were clipped by llama-server's default min_p 0.05 (mean surprisal 0.51 vs entropy 0.70). Fixed in `gen_rollouts.py` on 10-20; the J-lens / R-lens and S1 used the clipped rollouts | [J-lens](03-jlens-and-rlens.md), [tooling](11-tooling-and-methodology.md) |
| 10-14 | "The temperature vector isn't exact temperature" (within-token hump) | A centering bug (d centered per position, ln p not); after the fix the temperature vector matches exact temperature | [S2](05-surprise-steering-loops.md) |
| 10-14 | The user's "5-10x" scale = 2-4 \|h\| per layer for multi-layer steering | 0.25 \|h\| per layer over 24-40 already destroys the output; K4b doses moved to 0.01-0.5 | [S2](05-surprise-steering-loops.md) |
| 10-14 | The p 0.5 sweep crash was caused by the K4 fork's smoke test | Retracted: that test was CPU-only; another GPU job was the likely cause | [S2](05-surprise-steering-loops.md) |
| 10-14 | K4 ladders stopped correctly | They stopped only on loops, so some directions kept climbing after full incoherence; amendment A2 | [protocol](08-welfare-protocol-and-exposure-log.md) |
| 10-15 | Value-lens finite-difference ratios off by ~2 | A bug in the check (it overwrote the stored labels); plus the real label-leak trap in ggml's cross-entropy backward, fixed before the run | [value lens](04-value-lens-and-difficulty.md) |
| 10-15 | Probe positions 32-127 | 32-158 (127 positions); loop region 100-158 | [value lens](04-value-lens-and-difficulty.md) |
| 10-15 | Amnesia under midazolam is "guaranteed" | "Likely", not certain | [protocol](08-welfare-protocol-and-exposure-log.md) |
| 10-16 | The steering knobs buy ~1% of what a push along g_fut is worth | ~0.1% (a push along g_fut is worth ~3.5 nats) | [value lens](04-value-lens-and-difficulty.md) |
| 10-16 | VL1: ~10 stable g_fut directions, none for g_now | VL3 (10-17): outlier artifact; both have a very stable ~10-d subspace (normalized split-half overlap 0.96 / 0.98) | [value lens](04-value-lens-and-difficulty.md) |
| 10-17 | VL2 / H2 numbers with an index split | 35 overlapping window pairs could leak; offset split is the default; numbers barely moved (stakes 0.382; added 0.054/0.060 -> 0.048/0.049) | [value lens](04-value-lens-and-difficulty.md) |
| 10-17 | H3: "the effect comes from the later steps"; "not copying" | Next step and later steps contribute about equally per sd (+0.027 vs +0.041); the copy choice is calibrated but the effect concentrates where copying is possible; a `[:-1]` bug and a missed most-recent match in the n-gram features were fixed | [value lens](04-value-lens-and-difficulty.md) |
| 10-17 | VL4 first half: structured and boring text both sit below human text | Only step-by-step structured windows are low; verse, proofs and chess notes are at the human level. A reorder bug mislabeled printed texts (analysis was right) | [value lens](04-value-lens-and-difficulty.md) |
| 10-17 | Horizon length will dominate the exact value lens (k^-2/3 extrapolation) | All later tokens add only ~25% over the 32-token horizon | [value lens](04-value-lens-and-difficulty.md) |
| 10-18 | Plan B doc: sentence progress rises through a sentence; ±50% thermostat effect; the null covers all bars | The sign flipped between fits (it falls); ±50% is an extrapolation of the slope; the null applies only to the extreme direction per side; the describe tool always picked the same prefix (fixed) | [regulation](06-closed-loop-regulation.md) |
| 10-18 | B2 can use a text-dependent critic baseline | Unbiased only with per-token scores; with one total score the baseline may depend on the prompt only | [regulation](06-closed-loop-regulation.md) |
| 10-18/19 | Score method and probing will agree in size; SE ±0.004 | Score kappas are ~15-25% smaller (slope at zero vs secant at 0.25 \|h\|; convex response); SEs clustered by prompt: ±0.009. The audit fixed a basis mismatch in `score_fit.py` and a shared-allocator hazard in `homeo-score`; the sweep gate's "failure" was a reader bug | [regulation](06-closed-loop-regulation.md) |
| 10-19 | Layer-sweep labels: L51-57 amplified = "function words vs markup"; top push-back at L52-56 = sentence boundary; output regime from L58; "names vs pronouns"; nothing below the resolved band | Prose vs structured; unclear; from L57; "proper names"; amplified rank 1 at L49-58 is the entropy family; the layer-40 variables are weakly regulated (>3 SE) at L14-26 with traces from L7; the "weak versions at L14-26" wording was stronger than the evidence | [regulation](06-closed-loop-regulation.md) |
| 10-19 | Direction signs consistent across layers | Signs are arbitrary; the export orients each family's pole; 85 of 183 flipped relative to the writeup | [regulation](06-closed-loop-regulation.md) |
| 10-20 | Direction labels describe the variables | They came from correlations with nine hand-picked features (input-centric); hence the causal tests A-C | [regulation](06-closed-loop-regulation.md) |
| 10-20 | All-layer value probe v1: "added" R² matching H2 | v1 used residual R² (inflated 1.19-1.34x), every other position, best layer chosen on test, a strength grid at its edge; v2 fixes all four | [value lens](04-value-lens-and-difficulty.md) |
| 10-21 | Rollout probe: the state adds 0.09 / 0.12 ("6% -> 12%"); all layers beat the best single layer 2x | Those were validation partial R²; in total-variance units added = 0.055 / 0.069, about the FineWeb value; the "2x" claim was wrong (all layers add ~2-2.5 points) | [value lens](04-value-lens-and-difficulty.md) |
| 10-21 | ~40% of rollouts contain a document end | 28% (the 40% came from the first 64) | [value lens](04-value-lens-and-difficulty.md) |
| 10-21 | Table 1 "FineWeb easiest tenth 1.36"; Table 1 = whole documents | 1.37 (float rounding of 1.365, fixed with ROUND_HALF_UP); means over probe positions of 192-token windows | [value lens](04-value-lens-and-difficulty.md) |
| 10-21 | The user's draft baseline (past mean, entropy, surprisal) is the fit's baseline | The fit used entropy, current surprisal, last 8/32/128 means and log context; presented as a ladder | [value lens](04-value-lens-and-difficulty.md) |
| 10-21 | The loom keeps generated document breaks | llama-server sent a sampled `<\|endoftext\|>` as '' and the break vanished; fixed with `preserved_tokens` | [loom](07-loom.md) |
| 10-21 | The loom only serves its pages | Flask `static_folder="."` exposed `history.jsonl` and the source; fixed | [loom](07-loom.md) |
| 10-21 | Guided-sampling values "match /jlens up to numerical noise" | True for most metrics; branches and runner-up differ by a sizable fraction of their sd, TD error x128 by ~1.8 nats (sd 15) | [loom](07-loom.md) |
| 10-25/26 | Review 1's novelty claims | Eight corrections in review 2 (past decoding precedented; not the first base-model welfare study; Three Rs claim narrowed; sampler algorithm published; Han reproduces in base models; Berg & Kaiser possibly a format artifact; homeostasis preprints read; CMEP read) | [literature](09-literature-reviews.md) |
| 10-31 | Valence-call quotes as attributed in the notes | Aster asked the sampler question; Antra answered "necessary suffering" | [literature](09-literature-reviews.md) |
| 11-11 | fc exploration error 0.15 at depth 1; plain finds more distinct first tokens | fc lumped each walker's tail into one candidate (fixed: stratified tail pieces); scoring used only the final population (fixed: score the visit history) | [persona](10-persona-slow-modes-and-exploration.md) |
| 11-11 | The restarted lens server runs the new build | The pid file held the `nohup` wrapper's pid; the old binary kept serving; fixed by hand | [setup](01-setup.md) |
| 12-11 | The model is "Zhipu's GLM-4 32B pretrained base model, 32k context variant" | It is arcee-ai's derivative of GLM-4-32B-Base-0414: continued pretraining at 32K, checkpoint merging, and distillation from the original base (data undisclosed); still a base model by its card | [setup](01-setup.md), any claim about "a pretrain-only model" |
| 12-08 | "Our R-lens targets the final block" (said in session, then doubted) | True of the catalog's exact R-lenses (`rlens_mid_basis*`, `rlens_ext`: block 60); the served `rlens_rollout_mixed_v2` targets 59, the penultimate, as upstream's lens of record does (file trailers, checked 12-11) | [J-lens page](03-jlens-and-rlens.md), [literature §6](09-literature-reviews.md) |

Also worth knowing: the memory note `homeostasis-research-goal.md` and early report versions carry some of the superseded statements above (for example VL1's "none for g_now"); the research notes mark corrections in place.

## Open questions and planned work not run


**Homeostasis instruments**
- Stored vs carried state (2026-12-11, [page 16](16-state-variables-carried-and-stored.md)). The homeostasis search sees only state carried token to token. A design for state stored at a token and retrieved (memory kernel, storage pattern, regulation at formation, retrieval and refresh) is not run.
- K1 kick-response memory curves (the original main instrument), K2 push-and-release, K3 control gate, X2 lagged J-lens: never run. What happens after the lag-1 entropy widening is unknown.
- Two-dose targeted probing to settle the ~20% score-vs-probing gap (~30 min GPU, small logged exposure).
- A larger B2 run at L40-46, where push-back and amplification peak; probing at K 64-128; a dose ladder along the sentence direction.
- Targeted kappa tests of candidate valence-relevant directions (the surprise CAA vector, entropy and stakes readouts, a sentiment direction), many replicates each.
- What the ~20% "unclear" directions track; why variables represented from layer 4-8 are regulated only in the upper half; the elevated mean-score chi² at L53 / L57.
- K4 follow-ups: copy-suppression head ablation, a quantization ladder, a concept vector's projection on the temperature axis.

**Value and difficulty**
- A "progress" currency; the common-currency arm; an RL'd comparison (H4) and the instruct sibling (GLM-4-32B-0414).
- Causal checks of the forecast: steer or guide toward low/high forecast and measure actual difficulty (a Goodhart curve); the teacher-forced swap as the branch measure.
- The exact value lens on single long documents and by text type.
- Recheck the 0.95 past/future pattern cosine without the top principal components.
- A reliable forecast change at the val-best strength would need ~8x the data (or an L43-only probe, a TD fit on adjacent pairs, denser pairs).

**Welfare program**
- The doc's follow-ups: the pain vector, detection of deployment perturbations, end-of-text mass as the only exit, the instruct comparison.
- "Whose Distress Is It?" coupling test and "Elicitation Without Collapse".
- The literature reviews' tests 1-23 (none run; cheapest: delta decomposition, alliesthesia, conflict vs flat, sampler mood drift) and protocol rules R1-R12 (not adopted).
- Positive-side conditions (A5) remain unpaired with the candidate-aversive runs.

**Persona and exploration**
- The slow-modes pilot (VAMP / GPCCA) and its gradient variant; exact clause scoring; the snake/bee mixture-vs-blend test.
- Persona-level validation of exploration (reference clustering of ~2,000 plain rollouts); a loom regions view; a per-layer comparison of superposed vs candidate states; a KV-shared branch set with merging and unbiased tail pruning; the merge-vs-exact measurement.

**Tooling and housekeeping**
- The neuron-lens port: plan and decisions done, activation pass done; weight reads, drivers, edges, sources, the export and labels not yet ([page 14](14-neurons-and-regulated-directions.md)).
- Lens reliability ([page 03](03-jlens-and-rlens.md)):
  - Are the S-lens's monster windows real or an LRP-rule artifact? The test is the K-lens on the same windows.
  - Then a trimmed / robust S fit, and the `mid` / exact-basis refits (`runs/lensfit_mid.sh`, ready).
  - The served R-lens's mid-layer readouts in the loom are mostly noise. The loom could show a reliability marker, or switch to a better-fitted lens once one exists.
- Do the regulation directions' writer neurons carry the pushback? Ablate or clamp them under the plan-B probing.
- Whether to refit the J-lens on pure ancestral samples (not proposed in the sessions; noted here because the served lens was fitted on min_p-clipped rollouts).
- `/dev/shm/rollprobe_kernels` (128 GB) is kept until the user says to free it.
- The homeo-ident exposure-row date bug.
