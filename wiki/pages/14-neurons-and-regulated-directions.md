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

## Why token lenses miss the regulation (2026-12-01)

**The test** (`runs/lens_blindspot/`).
- Neurons: the 9 writers above, plus one control per writer layer: the neuron with the closest write size among those with null_share below the layer median (all 0.006-0.017).
- Each write as it reaches the residual (median post_ffw scale × γ_post ⊙ W_down[:, n]) is added after its block at every position of 8 rollout windows, at 1× and 4× the pole's act_top, both poles, plus its exact first-order effect.
- The change in the next-token log-probs is split, p-weighted over the whole vocabulary, into a temperature component (z − E_p z), the R-lens read of the write as a token shift, and the rest.

**A measurement trap first.** llama.cpp rounds matmul inputs to 8 bits. Any added vector, however small, flips some roundings, which gives a KL floor of about 2.4e-3 (CPU build: a write at 0.01× act_top after block 29 gives KL 2.38e-3, at 1× 2.75e-3).
- Natural-size single-neuron effects lie below that floor. The first run (`steer_writers.py`) was stopped after 3 neurons.
- `homeo/neuronlens/torch_glm.py` is a float32 PyTorch forward of the dequantized GGUF weights (CPU, ~130 GB, `jvp_head` for exact first-order effects). It matches llama.cpp to KL 2.7e-3 (98.2% top-1 agreement), the size of llama.cpp's own jitter. Its results scale as dose² (KL 8.7e-5 at 1×, 1.3e-3 at 4×), and the first-order effects equal the exact ones (ratio 0.92-1.11).
- **Any small-perturbation measurement through llama.cpp's quantized kernels needs this forward.**

**Results** (`runs/lens_blindspot/torch_results.json`):

| block | 29 | 30 | 35 | 37 | 39 | 51 | 54 | 55 | 60 |
|---|---|---|---|---|---|---|---|---|---|
| output effect per unit write², control ÷ writer | 26× | 9.5× | 20× | 11× | 12× | 27× | 14× | 38× | 11× |
| write norm reaching the output (R-lens ‖J_L w‖/‖w‖), writer | 0.14 | 0.41 | 0.15 | 0.16 | 0.26 | 0.23 | 0.17 | 0.18 | 1 |
| same, control | 0.62 | 0.78 | 0.60 | 0.61 | 0.69 | 1.08 | 1.06 | 1.06 | 1 |

- Random directions: 0.64-0.69 at blocks 29-39, 1.07-1.10 at 51-55.
- **The writers are output-silent.** Later layers attenuate their writes 3-6× on average (the R-lens Jacobian), consistent with their 10-38× smaller causal KL (KL ∝ amplitude²: √(10-38) = 3-6). Ordinary writes pass through. Absorbing a regulated direction is the pushback, seen at first order.
- **Temperature appears only at the last block.** At block 60, where a write goes straight into the final norm, the writer's effect is temperature-shaped (R² 0.61-0.69) and the control's is a token shift (lens R² 0.99, temperature 0.07-0.10). In blocks 29-55 the writers' small residual effects look like the controls': temperature R² ~0.2, lens ~0.15, both ~0.4.
- **Token lenses explain little of any mid-block neuron's effect.** The R-lens read accounts for ~15% of the p-weighted log-prob change at blocks 29-51 (0.3 at 54-55), for writers and controls alike.

**What the R-lens says about them** (stage 1 reads, `neurons/reads/L{LL}.parquet`, `write_R_str`: top tokens of the transported write, + pole; added 12-01 after the user asked how R-space interprets these neurons):

| block | writer | its R-lens tokens | control | its R-lens tokens |
|---|---|---|---|---|
| 29 | 4817 | dismay, les, assure, decisive, useless, —he, depths | 19677 | analysed, POLITICO, 上都, GOODMAN, SSION, 民主 |
| 30 | 19426 | ⏎, .⏎, ...⏎, ., …⏎, ",", ⏎⏎ | 6230 | ly, <, ...⏎, ment, identify, ally |
| 35 | 9267 | sequential, ammo, icone, baugh, lush, olicited | 8901 | wl, olley, 던, iffe, osen, arta |
| 37 | 2791 | ucci, ‏, himself, ersch, themselves, 博物馆, 自身 | 4927 | iae, ensis, icus, iceps, icum, aurus |
| 39 | 16928 | plastics, 尤其是, static, ops, tel, LOT | 5369 | […]⏎⏎, […], [...]⏎⏎, Furthermore, Additionally |
| 51 | 6232 | ness, IGN, itti, erd, NESS, ale, res | 2708 | electric, Electric, EV, electr, battery |
| 54 | 14643 | ．, atre, MPS, ilde, ...⏎, ugi, chan | 21595 | AZ, Son, Joshua, az, sag |
| 55 | 20795 | ara, ushing, lou, ERM, anon, adol, orns | 10574 | JO, co, за, jo, coinc, collaborations |
| 60 | 6956 | detain, exempt, evidenced, 不禁, proportion, memorandum | 10973 | -b, バ, imar, bishop, Comes, .Com |

- Most writers get fragment lists that look like noise; the controls mostly get a coherent theme (electric vehicles, Latin suffixes, elision and "Furthermore"). The exceptions are the L30 writer, whose newline and period tokens fit its sentence-position role, and L37's reflexive pronouns (himself, themselves, 自身).
- **In principle R-space is the right object.** A null-space write can affect behaviour only through later layers reading it, or through the final norm's gain. A Jacobian through all later blocks includes the first, at first order. The exact per-context Jacobian (the `jvp` in these experiments) includes both.
- **What the R-lens gets right:** its transmission ‖J_L w‖/‖w‖ of 0.14-0.41 says these writes are mostly annihilated downstream. That is the correct behavioural summary: they barely move the next token. The token readout normalizes the transported vector, so it shows the leftover 15-40% with the same confidence as a write that passes intact. That leftover is mostly noise, hence the fragments.
- **What it cannot see by construction:** the R-lens backward detaches RMSNorm's inverse norm (the LN rule). For a write δ into W_U's null space reaching the final norm, the logit change is W_U diag(γ) δ / rms − z (h·δ) / (D rms²). The first term is the near-null leftover the R-lens reads (detain, exempt …). The second scales all logits, a temperature change, and it is the dominant effect at block 60 (temperature R² 0.61-0.69). The LN rule drops exactly that term.
- **And statistically:** one matrix per block, averaged over contexts, turns a context-dependent gain into a fixed token direction. It explains only ~15% of any mid-block neuron's per-context first-order effect, controls included.
- Effects through sampled tokens (the closed loop of [page 06](06-closed-loop-regulation.md)) are outside any one-step lens.

**The critique, sharpened.**
- At mid depth these directions are not read wrongly by token lenses because they act as a temperature knob; they barely act on the next token at all.
- The R-lens Jacobian holds the decisive fact, that the network suppresses them. The standard readout renormalizes the transported vector before reading tokens, which discards it. The resulting labels describe a 15-25% residue that is half null space.
- **Fix:** report each direction's transmission ‖J_L u‖/‖u‖ next to its token labels (and a gain readout for the last blocks). A transmission of 0.15 says "suppressed downstream; the labels are leakage".
- In the user's framing: a context-conditioned prediction of the whole logit vector would capture every one-step channel. Context-averaged token readouts cannot, and none of these captures closed-loop effects through sampled tokens.

## Where the absorption happens: a relay of regulation-family neurons (2026-12-01)

**Method** (`runs/lens_blindspot/depth_profile.py` → `depth_profile.json`; float32 forward, 4 windows, all positions from 1).
- The unit write û of each writer and control is injected after its block. torch.func.jvp follows the first-order change of every later block's attention write, MLP write and MLP activations.
- Per block: the attention and MLP changes projected on û; what is left along û; the whole perturbation's size; each MLP neuron's share of the projection (under the LN rule).
- Flagged cancellers are among the 3 best-aligned writers (|cos| ≥ 0.2) of one of the 183 regulated directions: 183 neurons of 1.4M.

| | left along û at block 60 | half-life | whole perturbation at block 60 | family share of the top-12 cancellers |
|---|---|---|---|---|
| writers (8; block 60 has no later blocks) | 0.02-0.18 (median ~0.05) | **1-4 blocks** (median 2) | **0.2-2.0×** | **0.33-0.85** (median ~0.6) |
| controls, blocks 29-39 | 0.12-0.15 (similar) | 4-7 blocks | 2.8-5.3× | ~0 (one 0.37) |
| controls, blocks 51-55 | 0.93-1.03 (no decay) | — | 1.4-1.6× | ~0 |

- **Losing its own direction is generic at mid depth; what differs is speed and what happens to the energy** (corrected 12-01 after the user pointed out that the controls also decay).
  - At blocks 29-39 both writes end low along their own direction by block 60: writers 0.02-0.18, controls 0.12-0.15 (at block 30 the writer keeps slightly more).
  - Writers lose it in 1-4 blocks, controls in 4-7.
  - The real difference is the whole perturbation. The controls' writes rotate away from their direction but are carried forward and grow (2.8-5.3x by block 60 at mid depth), which matches their 10-38x larger effect on the output. The writers' perturbations stay near their injected size (0.7-2.0x): damped rather than transformed. Against 100 random size-matched neurons per block the writers lie outside the whole distribution on both (see below).
  - At blocks 51-55 the contrast is stark: controls pass through intact (0.93-1.03 left; perturbation 1.4-1.6x), writers are erased (0.05-0.13 left; perturbation shrinks to 0.2-0.3x).
  - So "left along the write" alone understates the effect at mid depth. The whole-perturbation size (second figure below) and the output effect carry it.
- **The erasers are regulation-family neurons**, often in a relay where each writer's write is erased by the next family writer:
  - L51:6232 by L52:16269 (−0.17), L54:388, L52:6072, L53:21870, L54:14643;
  - L54:14643 by L55:20795 (−0.15) and L56:16827;
  - L55:20795 by L56:16827 (−0.11, the L56.pushback.0 writer);
  - L29:4817 by L31:12551, L30:6041, L32:2759, and L32:1537 / L32:1896 (members of 6-7 families each).
- **Which regulated directions the relays belong to** (direction families from `probe_dirs.json`; a neuron counts if it is a top-3 writer at |cos| ≥ 0.2):

| relay | writers | erasers | families |
|---|---|---|---|
| sentence-length homeostat | L29:4817 (L29/L31.pushback.0), L30:19426 (L30/31/32.pushback.0) | L32:1537, L32:1896 (L32/33.pushback.0); L40:6469, L42:9679 (L40-44.pushback.0, the family of the L40 boundary thermostat) | **sentence position** (pushback.0, L29-44); the same neurons write break vs continue (amplify, L29-32) |
| proper names | L35:9267 (L35.pushback.0, L37.pushback.1), L37:2791 (L37/38/39.pushback.1), L39:16928 (L40/41.pushback.1) | L38:12457 (L40.pushback.1), L41:22151, L41:22994 (L41.pushback.1), L32:2759; and sentence-position neurons (L42:9679, L40:6469) | **proper names** (pushback.1, L31-43) |
| late predictability | L51:6232 (L51.pushback.0, L52.pushback.0, L53.pushback.1), L54:14643, L55:20795 | L52:16269 (L52.pushback.0, L54.pushback.0), L53:21870, then L55:20795 erases L54:14643 and L56:16827 erases L55:20795 | **predictability** (L52.pushback.0, amplify.1 at L49-57) and the unidentified late pushbacks L52-56 |

  Single neurons write directions of several adjacent blocks and of both sides (pushback and amplify), and the relays cross families: proper-names writes are partly erased by sentence-position neurons.

  **"Late predictability" is a loose name** (checked 12-01 when the user asked whether October found a predictability pushback).
  - October's family table ([page 06](06-closed-loop-regulation.md)) has predictability only on the amplified side. Its late pushbacks are "break (current token)" at L57-60 and unclear directions at L52-56.
  - In the per-direction export, 7 of the 81 pushback directions have next-token entropy as their strongest correlate, all weak (|r| 0.25-0.32).
  - The one this relay writes, L52.pushback.0, has held-out κ 0.032 ± 0.053: noise level.
  - The solid ones sit in the last two blocks: L59.pushback.1 (held-out κ 0.23 ± 0.013; entropy is its only correlate), L59.pushback.2 (0.14) and L60.pushback.2 (0.32). The last two also move sentence ends strongly when pushed (−0.39 and −0.79 per 32 tokens), so they may belong to the break thermostat.
  - L59.pushback.1 has no dominant writer neuron (best |cos| 0.26). It is not part of the relays studied here.
  - So this relay is mainly the late unidentified pushbacks plus amplified predictability directions.
  - **The targeted test of L59.pushback.1 was run the same night** ([page 06](06-closed-loop-regulation.md), "Targeted test"). κ replicates (0.20-0.23). The push has no direct effect on entropy, but pushed toward "predictable" the model writes less predictable text (+0.32 ± 0.06 nats at dose 0.1). It is a predictability homeostat working through writing, asymmetric and dose-sensitive.

**Circuit diagram:** [figures/14-regulation-circuits.html](../figures/14-regulation-circuits.html). Open it in a browser.
- Made by `runs/lens_blindspot/draw_circuits.py` from `depth_profile.json`. It shows the three relays laid out by block, with each relay's edges also as a table.
- An arrow runs from a writer to what erases its write. The number is the fraction of the write cancelled along its own direction: a neuron's LN-rule share, or for the norm and attention boxes the post-MLP-norm part or the attention total.
- Box styles: filled for regulation-family neurons, dashed for others, purple for mechanisms.
- **Full version with lens tokens:** [figures/14-regulation-circuits-full.html](../figures/14-regulation-circuits-full.html) (added 12-01 at the user's request).
  - All 12 cancellers of every writer (83 neurons across the three relays) plus the mechanism boxes, each neuron with its top-10 R-lens tokens. Hovering a card highlights its edges.
  - Each card shows the pole the neuron writes in the circuit: + for writers; for cancellers, the pole opposing the writer's direction, −sign(w_c · û).
  - Made by `runs/lens_blindspot/draw_circuits_tokens.py`. The token lists are cached in `circuit_tokens.json`, computed with stage 1's own `layer_reads` (equal to the stage 1 tables for all 32 neuron-poles that have one).
  - Most cancellers' lists are as noisy as the writers'. The clearest exceptions are ellipsis, bracket and newline lists ("…↵", "[…]"): the sentence-position cancellers L30:6041, L31:12551, L32:1537 and L40:6469, plus two non-family cancellers of the proper-names writer L35:9267 (L36:15564, L36:7660).
  - Some proper-names cancellers lean to names (L38:15541: Yuan, Mandarin, China).
  - " GOODMAN" and " Swinger" recur in the lists of 11 unrelated neuron-poles at blocks 30-57. They look like a token bias of the lens rather than anything about the neurons.

**Depth profiles** (`runs/lens_blindspot/plot_depth.py`): what is left of each write along its own direction after each later block, writer (solid) against its size-matched control (dashed).

![Depth profiles along the write: writers (solid) lose their own direction in 1-4 blocks, controls (dashed) in 4-7 at blocks 29-39 (both end low); at blocks 51-55 controls keep it intact](../figures/14-depth-profiles.svg)

![Whole perturbation size: the controls' writes are carried forward and grow 1.4-5.3x, the writers' stay near or below their injected size (0.2-2.0x)](../figures/14-perturbation-size.svg)
- **Who does it:** MLPs at mid depth. At blocks 51-55 attention takes about half (−0.44 to −0.58 of the write). For the writers at blocks 29 and 30, most of the MLP cancellation runs through the post_ffw_norm's own rescaling (the LN-rule sum gives only −0.30 / −0.005 of −0.96 / −0.85). Elsewhere the activations carry it (LN-rule ≈ exact).
- **Reading:** the closed-loop pushback measured on the token level ([page 06](06-closed-loop-regulation.md)) has an internal counterpart, seen directly. A write along a regulated direction is cancelled at first order by a nearby chain of neurons from the same families, plus attention late. The family structure found from weights on 11-12 (one neuron defining a family across consecutive blocks) is that relay.
- **Caveats:** first order (exact at these doses, per the steering test), averaged over 4 windows and all positions. "Along û" measures only the injected direction (the whole-perturbation column tracks the rest). The LN-rule neuron shares leave out the norm's own term where it matters (blocks 29-30). This is one writer per family; whether the relay is the same in states where the directions are naturally active (at the writers' top firings) is untested.

### Against 100 random size-matched neurons (2026-12-01)

The comparisons above use one control per writer. The user asked whether the writers are real outliers or just the low end of a broad spread, so each writer was placed among 100 random neurons of its own block.

**Method** (`runs/lens_blindspot/random_controls.py` → `random_controls.json`; figure by `plot_random.py`).
- Pool: the block's neurons whose write size (act_top × ‖γ_post ⊙ W_down[:, n]‖) is within 0.5-2× the writer's, minus the 183 regulation-family neurons. Widened to 1/3-3× at L37 and 1/4-4× at L35 to get 100. Pools ran 123-4157 neurons; 100 were drawn (numpy seed 20261201).
- Same first-order float32 forward as the depth profile (2 windows × 128 tokens, all positions from 1), batched with vmap. The run took 3.6 h on CPU.
- Four metrics:
  - half-life along û;
  - what is left along û after block 60;
  - the whole perturbation's size after block 60;
  - output effect per unit write² (½ Var_p of the logit change, the first-order KL, at every 4th position).

**Writer's value and percentile among the 100.** Percentile = share of the random neurons below the writer; for half-life, share that halve faster. Random median in brackets.

| block | half-life (blocks) | left along û at 60 | perturbation at 60 | output effect | closest random ÷ writer (perturbation / output) |
|---|---|---|---|---|---|
| 29 | 3, 0% [7] | 0.05, 9% [0.12] | 0.95, **0%** [4.97] | 1.0e-6, **0%** [3.8e-5] | 2.8× / 9.5× |
| 30 | 4, 0% [6] | 0.22, 98% [0.13] | 1.82, **0%** [4.95] | 4.8e-6, **0%** [3.8e-5] | 2.3× / 3.0× |
| 35 | 1, 0% [5] | 0.06, 5% [0.14] | 0.69, **0%** [3.63] | 5.1e-7, **0%** [1.8e-5] | 2.4× / 7.7× |
| 37 | 2, 2% [5] | 0.09, 17% [0.15] | 0.84, **0%** [3.45] | 1.0e-6, **0%** [1.7e-5] | 2.5× / 6.9× |
| 39 | 2, 0% [4.5] | 0.11, 15% [0.15] | 1.26, **0%** [2.95] | 2.2e-6, **0%** [1.2e-5] | 1.9× / 3.1× |
| 51 | 3, 0% [never] | 0.06, **0%** [0.93] | 0.29, **0%** [1.59] | 3.5e-8, **0%** [7.7e-7] | 4.9× / 16× |
| 54 | 2, 0% [never] | 0.16, **0%** [1.02] | 0.30, **0%** [1.44] | 1.9e-8, **0%** [4.9e-7] | 4.4× / 15× |
| 55 | 1, 0% [never] | 0.08, **0%** [1.01] | 0.20, **0%** [1.37] | 8.4e-9, **0%** [4.3e-7] | 4.7× / 19× |
| 60 | — | — | — | 1.1e-7, 2% [3.6e-7] | — / 0.5× |

- **At blocks 29-55 every writer lies outside the whole random distribution** on perturbation size and output effect. The closest of its 100 random neighbours has a 1.9-4.9× larger perturbation and a 3-19× larger output effect. No random neuron halves faster (a few tie; at L37 two are faster). These are outliers, not the low end of a spread.
- **The earlier single controls were typical.** On perturbation size and output effect they sit at the 6th-94th percentile of the random set (mostly the middle), so the earlier 10-38× ratios were not inflated by the choice of control. Against the random medians the output ratio is 5.5-51×.
- **"Left along û" does not separate them at mid depth**, as found in the corrected depth-profile reading. Writers sit at the 5th-17th percentile (98th at L30), because almost every write loses its own direction by block 60. At L29-39, though, what is left of a writer is still concentrated on û (left along û ÷ perturbation size 0.05-0.12 vs a random median of 0.02-0.05). It is damped where it was written, not rotated into other directions and grown. At blocks 51-55, ordinary writes pass intact (random median 0.93-1.02) and the writers keep 0.06-0.16.
- **Block 60 is the exception.** With no blocks after it there is nothing to absorb the write, so only the output effect differs. The writer is at the 2nd percentile (3.4× below the median, two random neurons lower), which is what its null-space alignment alone gives.
- **The most writer-like random neurons are partly hidden family members.** Two of the lowest-output random draws are regulated-direction writers ranked just below the top-3 cutoff used to define the family:
  - L37:3528 (half-life 1, rank 14 for L37/38/39.amplify.0, |cos| 0.18-0.26);
  - L55:7623 (rank 12-18 for L55/57.pushback.0-1 and L55.amplify.1-2, |cos| up to 0.46).
  - Others, like L35:1065 (half-life 1, perturbation 1.65), are in no family list and are candidates for regulation neurons not yet named.

![Each writer (star) against 100 random size-matched neurons of its block (grey) and the earlier single control (diamond): at blocks 29-55 the writers halve faster and have smaller perturbations and output effects than all 100](../figures/14-random-controls.svg)

**The same as depth profiles** (added 12-02 at the user's request; `plot_random_depth.py`). Each writer is drawn in colour against its 100 random neurons, which are faint grey lines that blur into a band. The rerun that saved the per-block profiles reproduced every summary number exactly.
- Along its own direction: at blocks 29-39 the writers leave the band within 2-4 blocks and run below it, then end near its bottom by block 60 (the L30 writer climbs back above it from block 45). At blocks 51-55 the band stays near 1, and the writers fall to 0.1-0.3.
- Whole perturbation: the band grows steadily to 3-5× by block 60 at mid depth (1.4-1.6× late). The writers' perturbations shrink to 0.2-0.5 within 2-3 blocks and stay far below the band, creeping back only to 0.7-1.8 by the last blocks.

![Depth profiles along the write: each writer (colour) against 100 random size-matched neurons of its block (grey band); writers leave the band within a few blocks](../figures/14-depth-profiles-random.svg)

![Whole perturbation size: the random neurons' writes grow 3-5x by block 60 at mid depth (grey band); the writers' shrink to 0.2-0.5 within a few blocks and stay below the band](../figures/14-perturbation-size-random.svg)

- **Caveats:**
  - 2 windows × 128 tokens per neuron (the writer–random gaps are many times the spread, so this does not change the ranking).
  - The pool excludes only the top-3 family writers, so a few random draws are family members under a looser definition; including them works against the writers.
  - The metrics use unit writes, so they compare directions. Write size (at the + pole's act_top) only decides which neurons are compared.

## Not done yet

- Stage 1 weight reads at scale.
- Drivers, edges, sources.
- The `mid` / basis lens refits, the export, labels.
- A per-neuron causal test: do the writer neurons carry the pushback, by ablating or clamping them under the plan-B probing?
- What any context-independent lens can see (blind fraction and blind directions) and whether the writers are detectors or dials (listening curves): designed around the Fisher instrument, not run ([page 15](15-lens-blind-spot-tests.md)).
