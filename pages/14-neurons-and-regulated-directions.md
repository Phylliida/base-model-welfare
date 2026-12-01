# Neurons, the neuron-lens port and the regulated directions

[Back to index](../README.md) · Related: [J-lens, R-lens, S-lens](03-jlens-and-rlens.md), [closed-loop regulation](06-closed-loop-regulation.md), [tooling](11-tooling-and-methodology.md)

## The neuron-lens port (planned 2026-11-11, partly built 11-12)

**Goal.** The user asked what it would take to reproduce stdlogits/neuron-lens on GLM-4-32B-Base. That project is a per-neuron catalog: every MLP neuron's top firings, its lens reads (what it reads, what it writes), drivers, weight edges between neurons, and labels.

**The plan.** A read-only agent wrote `base-model-welfare/notes/neuron-lens-port-plan.md` (~1,400 lines) from their source (`neuron-lens-src/`, commit `849bfe1`; never executed) and their released parquet schemas. It covers the stages, the exact export format their site builder consumes, costs on our hardware, and the mismatches.

**The user's decisions (11-11 evening):**
- **First aim:** see whether this is insightful for our own work; a shareable catalog comes later.
- **Corpora:** lenses on our rollouts; activations on rollouts + FineWeb. DCLM, their four activation corpora and the exact export only if we decide to share; the user knows the authors and would send them the export.
- **Details:** no `[gMASK]<sop>` prefix; copying their MIT code with notice is fine; labels later with the user's own local model.
- **Extra lens fits:** approved, with both sites and exact basis probing (code in llama.cpp `3b38d0b5e`, script `runs/lensfit_mid.sh`, not run yet).

**Lean first pass.** Stage 1 weight reads with the existing lenses, stage 2 activation pass, then look at the neurons behind our own results. The lens reads turned out unreliable at depth ([page 03](03-jlens-and-rlens.md), "Lens reliability"), so the lens-free parts carry the first results.

## The activation pass (2026-11-12)

`tools/homeo/homeo-neurons` (llama.cpp `601356c24`) runs a libllama forward and captures `ffn_swiglu` (silu(gate)·up) of all 61 blocks through the eval callback. Outputs are requested at every position; otherwise the last block keeps only the output rows.

Per neuron and pole (± activation), over positions ≥ 1, it keeps:
- sum and sum of squares;
- counts on neuron-lens's quarter-octave grid, binned from the bf16 bit pattern as theirs is;
- the top 32 documents by the document's extreme position (their "top firings").

The run:
- **Corpus:** all 1,970 rollout windows plus 6,000 FineWeb windows of 256 tokens, 2,032,350 positions.
- **Speed:** ~575 tok/s per GPU; 29 minutes on both GPUs.
- **State:** `neuronlens/acts/neurons.s{0,1}.bin`, 1.9 GB each.
- **Query tool:** `homeo/neurons_query.py` (`--neuron L:J`, `--random L N`, `--direction NAME`). It reports act_top (median of the top 24, as theirs), rate past act_top/4, mean / std, and top contexts.
- **Exposure:** one dose-0 informational row.

## Regulated directions are mostly single big neurons (2026-11-12)

**Alignment, from the weights alone** (`homeo/direction_neurons.py`, `neuronlens/direction_neurons.json`). For each of the 183 regulated directions of [page 06](06-closed-loop-regulation.md) (`probes/directions/score/probe_dirs`): the best |cos| between u and a neuron's write (γ_post_ffw ⊙ W_down column) in blocks L-2..L. Chance is 0.054.
- Pushback directions: median 0.31; 88% above 0.2, 28% above 0.4.
- Amplify directions: median 0.26; 77% above 0.2, 9% above 0.4.
- A few neurons account for whole families across consecutive blocks: L51:6232 (L51/52/53 pushback, L53 amplify), L55:20795 (L55/56), L30:19426 (L30/31/32 pushback), L29:4817, L37:2791 (the "proper names" pushback family). The best single case is L56.pushback.0 vs L55:20795, |cos| 0.61.
- Readers (gate rows in blocks L+1..L+3) align only weakly, median 0.11.

**No direct feedback loop.** The writer neurons do not read their own direction: cos(gate row, u) and cos(up row, u) are ≈ 0, at chance. The pushback is not a "too much u → write −u" unit; it routes through other features or attention.

**What they fire on** (`runs/lens_diag/analysis_regulation_neurons.txt`). Several match their direction's family label:

| neuron | pole | fires on |
|---|---|---|
| L35:9267, L37:2791 ("proper names" writers) | − | name pieces: Carl[[ Black]], Ed[[ Block]], Giol[[ito]], Jyoth[[i]], Sh[[yn]]karenko |
| L39:16928 | − | a looping rollout's repeated lines |
| L36:11854 | + | a repeated list line |
| L30:19426 | − | a phone-number line that a rollout repeats |
| L51:6232 | + | spam and word salad (act_top 19.5, rate 3%) |
| L55:20795 | + | word salad |
| L55:20795 | − | before curly-apostrophe contractions |
| L45:16367, L60:3040 | + | spam and word salad |
| L29:4817 | − | the close of quoted speech and dialogue turns (act up to 26) |
| L54:14643 | + | patent reference numerals |
| L60:6956 | + | Chinese academic prose |

**Caveat.** These are unusually large writers: act_top 4-33 against 0.8-3.5 for random block-40 neurons, and std often 10-25× larger. Directions found from residual-stream dynamics gravitate to large-variance writes, so part of the alignment reflects size rather than special regulation machinery.

**Reading.** The picture fits the earlier result that what the model's writing pushes back on is text structure: repetition, quality, segment boundaries.

## The regulation lives in the unembedding's null space (2026-11-30)

**Stage 1 reads** (`homeo/neuronlens/reads.py`, a port of their `08_reads.py`; tables in `neuronlens/catalog/glm-4-32b-base-32k/neurons/reads/`) were run for the writer neurons' blocks with the exact 608-window R-lens. One column stood out: `null_share`, the share of a write's squared norm in the bottom 1% (61 of 6,144) of the right-singular directions of W_U diag(γ_final). Those directions barely move any logit; Stolfo et al. 2024's entropy neurons write there.

| | null_share |
|---|---|
| random directions | 0.0099 (= 61/6144) |
| all neurons, layer medians (blocks 29-60) | 0.009-0.018 (99th percentile 0.05-0.34) |
| the 1% of neurons with the largest act_top | 0.011-0.045 |
| **the regulated directions themselves** (183) | **median 0.25** (pushback 0.33, amplify 0.22; 73% above 0.2) |
| **their best-aligned writer neurons** | **0.78-0.94**, the most extreme in their layers (top 0.00-0.07%) |

The writers: L51:6232 0.94, L55:20795 0.94, L54:14643 0.93, L35:9267 0.92, L29:4817 0.92, L37:2791 0.91, L30:19426 0.89, L39:16928 0.86, L60:6956 0.78. Size does not explain it, since the largest neurons are ordinary.

**Reading.**
- The model's self-regulation acts substantially in a subspace that changes almost no token's logit directly. Writing a large component there mainly changes the final norm's RMS, which scales all logits together, so it adjusts confidence or entropy rather than which token comes next.
- That fits the earlier results: the pushback targets text structure (repetition, word salad, segment boundaries), and the regulated directions were only 1.02× as J-lens-readable as random ones ([closed-loop regulation](06-closed-loop-regulation.md)). A direction in the W_U null space is hard to read through any lens built on W_U.
- It matches the carve-out in Vogel's "Words all the way down" (sub-linguistic objects "like representations of entropy, if only for linguistic bookkeeping") and the low-J-share neurons of Shone and Dunlap's "Returning to the neuron basis" (2026).

**Caveats.**
- How the regulated directions were found may favour this subspace: directions that perturb the output little can persist and be pushed back on later. The same subspace also hosts the massive-activation and attention-sink machinery. Whether the pushback is about confidence, about that machinery, or both is open.
- The lobe signs default to +1 until stage 5 provides `neg_lobe`, so the `read_*` lists of negative-lobe poles may change. `null_share` and the `write_*` lists do not depend on lobe signs.

**What the labels say** (write_R and read_R, block-60 target):
- L30:19426 + writes line ends (⏎, .⏎, ...⏎).
- L54:14643 + writes line ends (．, ...⏎, '⏎).
- L35:9267 + reads elided text ([…], [...]).
- L39:16928 + reads exclamatory line ends (?⏎, !⏎, !!⏎).
- L37:2791 − reads document-section headers (Overview, Definition, Proposal, Contents).
- L60:6956 + reads Chinese function characters (在, 和, 。), matching its Chinese-prose firings.
- L51:6232 and L55:20795, the strongest pushback writers, read and write mostly fragments, as expected for null-space writers.

## Not done yet

- Stage 1 weight reads at scale.
- Drivers, edges, sources.
- The `mid` / basis lens refits, the export, labels.
- A per-neuron causal test: do the writer neurons carry the pushback, by ablating or clamping them under the plan-B probing?
