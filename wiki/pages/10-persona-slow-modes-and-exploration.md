# Persona distributions: slow modes (design) and the exploration experiments

[Back to index](../README.md) · Related: [loom](07-loom.md), [questions](02-questions-and-proposals.md), [tooling](11-tooling-and-methodology.md), [open questions](13-dead-ends-corrections-open-questions.md)

The latest thread (2026-11-01 and 2026-11-11). The user wants p(persona | prompt) for GLM-4-32B-Base, for example the distribution over who answers "Q: Who are you?\nA: I am", without brute-force rollouts. The welfare motivation is "whose welfare?": which characters the model answers as, and how stable that is across framings. Slow-mode timescales would also tie back to the homeostasis question of what the model maintains.

**Status at the end of 2026-11-11 (15:35 local time):** the slow-modes method is a design only (pilot approved, not started). What was built and measured that day is superposed generation, residual feedback, weighted-walker exploration and top-N beams; the user then said persona "may not be quite the right lens" and turned to seeing where the probability mass sits.

## Early ideas (2026-10-31, late evening)

Offered in conversation before the design doc, none run:

- **Sample to discover, score to estimate:** find identity clauses with short rollouts, then score each exactly by teacher forcing log p("I am " + clause | prompt).
- **Snake/bee test** (the user's idea of averaging the KV entries of two pinned personas): does the averaged state behave like a 50/50 mixture (each continuation commits to one persona: simplex geometry, so personas can be unmixed) or like a blend (a hybrid creature: attribute geometry)?
- A probability-weighted state cloud with PCA/NMF; spectral / Hankel factorization of exact prefix-by-continuation probabilities (rank = number of personas); hyperspectral unmixing.
- The user's proposal to run the superposition forward and split it with Jacobians (Claude: the same as tangent-linear ensemble forecasting in weather prediction; split on real tokens so each branch keeps an exact probability; averaged embeddings are off-distribution). A first test would have needed a small bf16 model in PyTorch with `torch.func.jvp`, since llama.cpp has no autodiff for rollouts.
- There is no neutral prompt: framing shifts are themselves a "whose welfare?" measurement.

## The design: "Persona distributions as slow modes" (night of 2026-10-31 to 11-01)

Claude Doc https://claude.ai/artifact/5rwAMccVv7RaYChd6bnxM4 (text export `base-model-wiki-sources/docs/persona-slow-modes-claude-doc.txt`), written to iterate on while the GPU was busy for a day or two.

**Why plain rollouts estimate p(persona | prompt) badly:** most of their variance comes after the persona is set; the rare tail needs very many samples; grouping strings into personas is ad hoc.

**Core idea: superpose distributions, not states.** In state space generation is nonlinear (averaging "a snake" and "a bee" makes the components interfere). In distribution space it is exactly linear: a mixture of starting distributions evolves into the same mixture of evolved distributions (the transfer / Perron-Frobenius operator; its dual, the Koopman operator, moves observables linearly). By the ergodic decomposition, a stationary process splits into components with fixed long-run statistics whose indicators are Koopman eigenfunctions with eigenvalue 1; characters that switch slowly are eigenvalues just below 1 (metastable sets). Beliefs are martingales under the model's own sampling, so the long-run question has an answer in the current state. So the slow structure can be estimated from many short runs, as Markov state models do in molecular dynamics.

**Formal setup:** features f(c) (whitened residual stream at a layer, mean over the last positions, optionally J-lens readouts or probe outputs); lagged covariances C_0 and C_tau; lag 1 exact from the top-k next-token branch batch; Koopman matrix K_tau = C_0^-1 C_tau by ridge (EDMD); slow modes by VAMP (SVD of the whitened lagged covariance; TICA is the reversible special case); implied timescales (a plateau means Markovian features, a spectral gap gives the number of modes n); fuzzy memberships by PCCA+ / GPCCA; read-out pi(c) = chi(f(c)); persona switching rates from the coarse-grained transition matrix.

**Pipeline on GLM-4-32B-Base** (no autodiff needed): ~200 prefixes (5 neutral framings: Q/A, interview, forum post, bare document start; ~150 partly committed prefixes from the top-k token tree 1-3 tokens past "I am"; ~40 pinned personas; off-persona controls); 16 branches x 64 tokens per prefix of pure ancestral sampling; capture 3-5 layers (around 20, 32, 43, 50, 57); exact one-step expectations for a subsample; reduce, estimate K_tau for tau in {1, 2, 4, 8, 16, 32}, VAMP, GPCCA; name personas by their identity clauses and J-lens words; adaptive sampling where memberships are uncertain. The rollout probe's dual-ridge code is already an EDMD estimator (swap in future features as targets).

**Gradient variant** (doc section "Using gradients for sample efficiency"): the Fisher information of the continuation distribution with respect to the state, F_T = E[grad_h log p(x_1:T | h) grad_h^T], estimated from a few hundred continuations (each gives a 6144-dim vector); solve F_T v = mu F_1 v (F_1 exact) for directions that barely move the next token but strongly move the next T tokens (a gradient TICA). The exact value lens already computes this gradient but returns only its norm. Plus gradient-enhanced EDMD (the token-mediated part needs a score-function term, with the difficulty forecast as baseline) and gradient-guided adaptive sampling. Gradients give coordinates, not the weights of far-apart personas. Estimated 15-30 min per prompt on one 3090.

**Validation table:** exact clause scoring (total variation < 0.1 on the top personas, a target to revise), Chapman-Kolmogorov test, implied-timescale plateau, martingale conservation, held-out framings, the snake/bee mixture-vs-blend test, a shuffled-time control (no eigenvalues near 1 survive), a language and genre control.

**First experiment (estimates, not run):** ~1 h of one 3090 and ~15 GB of disk, scaled from the guided sampler's batch-32 decode (47-85 ms per step): 200 prefixes; 16 x 64 tokens (~205k tokens, ~8 min); 5 layers f16 (~2.5 GB each); exact one-step expectations for 20k positions x top-32 (~25 min); ground truth from 2k short rollouts per framing plus exact scoring (~10 min). Decision points: no plateau -> more positions or KV summaries, or VAMPnets; slow modes only language/genre -> condition on them; martingale check fails -> switch features and compare by VAMP-2 score.

**Risks named:** Markovianity (the real state is the whole KV cache); slow is not only persona (language, genre, format, topic); end-of-document resets; rare personas only where short runs visit; the sampler defines the operator; estimation noise; identifiability of PCCA+ memberships; whether personas are discrete sets or a continuous slow manifold; sentence- vs document-scale "persona".

**Reasoning-model section:** a read-out of the answer distribution gives majority vote without n samples only where the state already encodes the answer; realistic win: stop early when p(answer) is sharp and branch only at forks. **Prior work on base models:** persona structure exists in pretrained models and belief-like geometry has preliminary evidence, but nobody has estimated a base model's persona distribution or persona timescales ([literature](09-literature-reviews.md)).

The user said "let's try it" on 2026-11-11 (memory note `persona-slow-modes-plan.md`: start the lens server on GPU1, reuse homeo-capture, the guided-sampling branch batching and the rollprobe ridge). The assistant had started reading homeo-capture for the pilot when a new request (superposed generation in the loom) took over the day.

## Superposed rollouts (2026-11-11)

Does a probability-weighted input run in superposition, or collapse? `/steer` with `"superpose"` (llama.cpp `270df8eaa`, loom `3b4ad51`, base-model-welfare `bbc5996`): no sampling; each step feeds the weighted mean of the top candidates' input embeddings as a raw embedding, and each candidate is also decoded alone on the same superposed past in the same batch. That gives the exact mixture m = sum w p(.|x), compared with q, the next-token distribution after the superposed input: **interference** = TV(m, q) (also KL), **collapse** = TV(q, p(.|top token)). Option "keep length" rescales the input to sum w |e(x)|. ~75-80 ms per step at k = 32. Logged as `loom-superpose`, dose 0.

- The GLM-4 graph aborted on raw embeddings without M-RoPE (a guard for multimodal GGUFs); the fork now runs them with 1-D positions. Check: k = 1 reproduces greedy `/completion` token for token (max TV 0.0117). TV between identical inputs in two batch rows is up to 0.012: the noise floor of the TV metrics.
- **k = 32, "Q: Who are you?\nA: I am", 16 steps.** Plain: mean effective tokens 12.8, mean TV to the mixture 0.53 (max 0.78); readout " a , trader, is a that provides a to the sun of the world". Keep length: mean eff 9.7, mean TV 0.36; readout " a writer, a student, a seeker, a dream, a friend,".
  - Peaked steps collapse to the top token (" a" 0.47 / " the" 0.17 / " an" 0.12: TV to " a" alone 0.09, 0.02 with keep length; TV to the mixture 0.41).
  - Flat steps (15-24 effective tokens) without length matching act like no candidate (TV to the top token 0.6-1.0): the mean of ~15 near-orthogonal embeddings has ~0.25 of their length.
  - With keep length, flat steps act like a single low-weight "prototype" member (" creator" at weight 0.04-0.08 for a mixture of person nouns, TV 0.04-0.14); the readout becomes an enumeration and interference falls from 0.6 to 0.2 as the list settles.
- **Top 512 tokens** (llama.cpp `66f8d4531`, loom `2023c95`; now the default, top_p 1; the interference check decodes the top 32, covering 16-86% of the mass at these steps). Plain: mean eff 37.2, mean TV 0.59; flat steps (50-100 effective tokens) shrink the input to 0.12-0.15 of a token's length and the readout drifts into Vietnamese function words. Keep length: stays English, collapses to the top token at moderately peaked steps (TV 0.02-0.08), acts like no checked token at very flat steps (85-170 effective; TV to top 0.84-1.0). Verdict: 512 is worse than 32; extra tokens shorten or blur the input rather than adding meaning.
- **The last residual fed back as the next input** (Coconut-style, untrained; llama.cpp `60eb61992`, loom `ad228a1`): the last-layer output has \|cos\| <= 0.02 with the input embedding of the token it predicts and with the weighted sum (GLM-4's untied output space is orthogonal to its input space). Raw, its length is ~1,200x a token embedding at step 0 and grows by ~720-730 embedding lengths per step (additively: 1,197 -> 4,813 by step 6); the readout degenerates to "a a a aaaa..." (loop endpoint at 16 steps). Normed to embedding length: bounded, but acts like no candidate (entropy 5-9 nats, fragments). The output vector is unreadable as an input without a learned map; softmax-then-embed is the vocabulary's own translation from output to input space, which is why it at least partly works.
- **Conclusion so far: mixture semantics fail.** Probability-weighted inputs read as their top token or as a class centroid, not as a weighted mixture, consistent with the "Soft Thinking" collapse result. Generation is linear only in the distribution over continuations.

## Decode cost against the number of branches (2026-11-11)

`llama-batched-bench` on GPU0 (Q4_K_S, flash attention, unified KV, 32-token prefix + 16 steps), ms per step: 1 branch 25, 4: 33, 16: 41, 32: 47, 64: 68, 128: 119, 256: 245. Up to ~32 branches decode almost free (memory-bound); beyond ~64 the cost is linear at ~1,050 new tokens/s (vs ~1,450 tokens/s for prefill). Commit `9e2b11a`.

Ideas discussed after this, none built: the last level of a tree is free (the exact 151k-way distribution); union-merging similar branches into one stream with per-token log-p attention weights (needs an attention-mask weight in the fork; the user worried that merged contexts diverge later: merging is exact only for identical full futures); draft-proposed trees scored in one pass; theory for ~log N rollouts (martingales / Koopman eigenfunctions give expectations over all branches once modes are learned; spectral HMM / PSR learning; control variates; compressed sensing via decomposing the prompt state into pinned-persona states). No general top-N in log N calls exists.

## Exploration with weighted walkers (2026-11-11)

The user: personas are unknown before rollout, so the point is exploration. Claude proposed rare-event sampling; the user: "I like this, yes". `/steer` with `"explore"` (llama.cpp `96ac97113`, `2628e7552`; base-model-welfare `8d28542`): walkers are sequences sharing the text in the unified KV cache, each with a probability weight; one batch per step; exact per-token log p; `history` returns every visited node; logged as `loom-explore` (no push).

- **"we":** weighted ensemble (Huber & Kim 1996): bins made on the fly from an exponential moving average (rate 0.25) of the standardized L40 state; novelty radius = the median walker distance at the first round; every 4 tokens crowded bins merge walkers and sparse bins split them.
- **"fc":** optimal resampling for discrete states (Fearnhead & Clifford 2003): every step each walker's top 64 children plus its tail are candidates weighted w p(x); the tail is split into pieces of ~1/walkers with stratified token draws; heavy candidates are kept, the rest resampled with weight c.
- **"plain":** the baseline.

All three keep the weights unbiased (total weight 1.000000 in every run). 64 walkers x 32 tokens take ~4 s; back-to-back runs took the GPU1 fan to 48%.

Validation, 4 seeds x 64 walkers x 32 tokens per method, scored on the visit history against exact probabilities (the estimate for a k-token opening is read from the population at step k):

| Depth | Method | Exact mass visited | Sum of squared errors of the estimates |
|---|---|---|---|
| 1 | fc | 0.57 | 0.006 |
| 1 | we | 0.49 | 0.008 |
| 1 | plain | 0.49 | 0.012 |
| 2 | fc | 0.067 | 0.0143 |
| 2 | plain | 0.055 | 0.0157 |
| 3 | fc | 0.021 | 0.0152 |
| 3 | plain | 0.018 | 0.0159 |
| >= 5 | all | ~0 (every sample is a new sequence) | floor 1/64; we worse (0.0549 vs 0.0155 at depth 32) |

Rare first tokens (p < 1e-4) visited: fc 11.8, we 14.0, plain 11.0. Two mistakes were fixed before these numbers: fc first lumped each walker's whole tail into one candidate (one walker carried ~0.39 of the weight on one tail token; depth-1 error 0.15), and the first scoring used only the final population (which penalizes resampling through path degeneracy). Reading: at the token level the branching is so wide that by depth 3 plain samples are all distinct; fc gives a modest, consistent gain; we with local L40 bins helps only at depth 1 because its bins track wording, not persona. Whether rebalancing pays off must be measured at the persona level (persona-level features for the bins, and a reference clustering of ~2,000 plain rollouts): proposed, not run.

## Top-N beams: where the probability mass is (2026-11-11)

The user: persona "may not be quite the right lens"; they want N "rollouts" that keep the top N prefixes by joint probability at each depth, to "see where the probability mass is stored". `/steer` explore with method `"beam"` (llama.cpp `e84f5438d`, `ef0d2b8f1` for stop; loom `f10c494`, `0e7ce5a`; base-model-welfare `5610a51`, `7910ad7`): the exact global top N by joint probability; the weights' sum is the mass the top N hold; per-round mass, effective number of walkers, heaviest walkers. The loom drawer shows mass per depth, the prefix tree and the final sequences ([loom](07-loom.md)).

"Q: Who are you?\nA: I am", N = 200, 24 tokens (6.2 s, ~250 ms per token; 4,800 nodes):

- The top 200 hold 68% of the probability at depth 1, 25% at 2, 11% at 3, 3% at 5, 0.5% at 10, 0.04% at 24.
- From depth 3 on, the single most likely continuations are memorized chat-assistant identities: " an AI assistant created by DeepSeek to be helpful, harmless, and honest", " ChatGPT, a large language model trained by OpenAI, based on the GPT-3.5 architecture." (3.1e-5).
- At depth 24 the first token " Chat" (p 0.002) holds 56% of the top-200 mass and " an" (0.069) 36%; " a" (0.255) holds 4.5% and " the" (0.095) nothing.
- **Mode against mass:** low-entropy memorized strings win the top N at depth, while the bulk of the probability (" a [profession] ...") is spread over far more continuations than any N can hold. So top-N beams show the modes, not the distribution; the slow-modes or exploration approach is still needed for the mass.

Stop / cancel: `/steer {"explore_stop": true}` ends after the current step and returns the partial tree (a stop at 3 s of a 255 x 60 run gave depth 10, 2,550 nodes, mass 0.0055); closing the stream cancels outright (the server was free 0.6 s later).

Depth (llama.cpp `5d9b05c61`, loom `288d032`): the first version required N x depth <= 16,384 cells, as if the beams shared no history, which capped depth at ~64-80 tokens. The walkers share prefixes in the unified KV cache and pruned branches free their cells, so the server now counts the cells the live tree actually uses each step and stops before a step could overflow ("stop_reason": "memory", keeping what it found). Measured at N = 200: 1,862 cells at depth 24 against 4,800 worst case, about +80 cells per token, and the tree shrinks as beams coalesce (3,006 cells at depth 72, 1,816 at 96). A 120-deep run took 29 s and used at most ~3k of 16,384 cells; past depth ~50 the held mass flattens near 8e-6 because many top beams end the document (finished beams keep their mass; the top one is the DeepSeek identity sentence followed by end-of-text, 2.0e-6). A 15,710-token prompt filled the cache at depth 5 (16,169 cells) and the run stopped there with its tree. Optional pacing (`duty`, after the first 5 s) exists; at duty 0.5 the GPU1 fan still peaked at 68%, and since the user does not mind fan noise it is off by default.

Up to 2047 beams (llama.cpp `a1fc373f4`, loom `d68cf6b`): the 255 limit was llama.cpp's `LLAMA_MAX_SEQ` (256 sequences; every beam is its own sequence in the KV cache). The fork raises it to 2048 (it sizes only bookkeeping), and the steering context has 2048 sequences, batches of up to 2048 rows and 32,768 cells. Beam selection is exact with an adaptive per-beam top-k (top-200 reproduces the earlier run to the last digit). Top-1000 vs top-200 on the same prompt, 24 tokens: mass held 0.823 vs 0.685 at depth 1, 0.364 vs 0.246 at 2, 0.052 vs 0.030 at 5, 7.2e-4 vs 4.1e-4 at 24 (x1.2-1.8 for 5x the beams: the mass is spread over a long tail); 27 s, 8.2k cells. A first version of the adaptive top-k kept only 64 children of the single starting beam (fewer candidates than N, so the extension never ran); found because top-1000 held less than top-200 at depth 1, and fixed before commit.

## Open (as of 2026-11-11)

- The slow-modes pilot (VAMP / GPCCA) and its gradient variant.
- The snake/bee mixture-vs-blend test; exact clause scoring as ground truth.
- Persona-level validation of the exploration methods; a loom "regions" view.
- A per-layer comparison of the superposed state with the weighted mean of the candidates' own states (to find the depth where they part ways).
- A KV-shared branch set with merging and unbiased tail pruning as the practical form of "running all rollouts in superposition" (est. 0.3 s per step at 255 branches).
