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
| writers (8; block 60 has no later blocks) | **0.02-0.18** (median ~0.05) | **1-4 blocks** (median 2) | 0.2-2.0× | **0.33-0.85** (median ~0.6) |
| controls, blocks 29-39 | 0.12-0.15 | 4-7 blocks | 2.8-5.3× | ~0 (one 0.37) |
| controls, blocks 51-55 | 0.93-1.03 (no decay) | — | 1.4-1.6× | ~0 |

- **Regulated-direction writes are erased within 1-4 blocks.** Ordinary writes fade slowly and diffusely at mid depth, and pass through intact late. The writers' perturbations do not spread either: the late writers' shrink to 0.2-0.3×, while the controls' grow.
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

**Circuit diagram.**
- An arrow runs from a writer to what erases its write. The label is the fraction of the injected write cancelled along its own direction: the neuron's LN-rule share, or for the mechanism boxes the attention total or the post-MLP-norm part (exact minus LN-rule MLP).
- Filled boxes are regulation-family neurons (top-3 writers of a regulated direction); dashed boxes are other neurons.
- "x% left" is what survives along the write at block 60.

```mermaid
flowchart LR
  classDef writer fill:#cfe3f2,stroke:#1d5c85,stroke-width:2px,color:#0c2233
  classDef fam fill:#e8dcc8,stroke:#8a5a1c,color:#2b1a05
  classDef other fill:#ffffff,stroke:#8c8c8c,stroke-dasharray:4 3,color:#333333
  classDef mech fill:#e6e1ee,stroke:#5b3f86,color:#1f1530

  subgraph SP["Sentence-length homeostat: sentence position (pushback.0, blocks 29-44)"]
    W29["L29:4817 writer<br/>2% left · half-life 3 blocks"]:::writer
    W30["L30:19426 writer<br/>18% left · half-life 4"]:::writer
    N30["post-MLP norms<br/>blocks 30-34"]:::mech
    E31a["L31:12551<br/>break vs continue · proper names"]:::fam
    E30a["L30:6041<br/>break vs continue"]:::fam
    E32a["L32:1537<br/>6 families"]:::fam
    E32b["L32:1896<br/>7 families"]:::fam
    E40a["L40:6469<br/>L40-42 pushback.0"]:::fam
    E42a["L42:9679<br/>L42-44 pushback.0"]:::fam
  end

  subgraph PN["Proper names (pushback.1, blocks 31-43)"]
    W35["L35:9267 writer<br/>6% left · half-life 1"]:::writer
    W37["L37:2791 writer<br/>4% left · half-life 2"]:::writer
    W39["L39:16928 writer<br/>4% left · half-life 2"]:::writer
    E32c["L32:2759<br/>proper names"]:::fam
    E36a["L36:3924<br/>sentence position"]:::fam
    E36b["L36:21344"]:::other
    E38a["L38:12457<br/>proper names"]:::fam
    E38b["L38:15541"]:::other
    E39a["L39:16818<br/>chatty vs institutional"]:::fam
    E41a["L41:22151<br/>proper names · sentence position"]:::fam
    E41b["L41:22994<br/>proper names"]:::fam
  end

  subgraph LP["Late predictability (L52 pushback.0, amplify.1, unidentified L52-56 pushbacks)"]
    W51["L51:6232 writer<br/>spam / word salad · 4.5% left · half-life 2"]:::writer
    W54["L54:14643 writer<br/>13% left · half-life 2"]:::writer
    W55["L55:20795 writer<br/>7.5% left · half-life 1"]:::writer
    ATT["attention<br/>blocks 52-58"]:::mech
    E52a["L52:16269<br/>predictability · 7 directions"]:::fam
    E54a["L54:388<br/>L54 pushback.2"]:::fam
    E52b["L52:6072<br/>prose vs structured"]:::fam
    E53a["L53:21870<br/>predictability"]:::fam
    E56a["L56:16827<br/>L56 pushback.0"]:::fam
    E56b["L56:20603"]:::other
    E56c["L56:12162"]:::other
    W60["L60:6956 writer<br/>last block"]:::writer
    FN["final norm<br/>acts as a temperature knob (R² 0.65)"]:::mech
  end

  W29 -->|"0.66"| N30
  W29 -->|"0.07"| E31a
  W29 -->|"0.04"| E30a
  W29 -->|"0.03"| E32c
  W29 -->|"0.03"| E32a
  W29 -->|"0.02"| E32b
  W30 -->|"0.85"| N30
  W30 -->|"0.03"| E31a
  W30 -.->|"0.02"| E52a
  W30 -.->|"0.02"| E54a

  W35 -->|"0.04"| E36b
  W35 -->|"0.03"| E36a
  W35 -->|"0.03"| W37
  W37 -->|"0.07"| E39a
  W37 -->|"0.05"| E38b
  W37 -->|"0.03"| E42a
  W37 -->|"0.02"| E38a
  W39 -->|"0.05"| E41a
  W39 -->|"0.04"| E41b
  W39 -->|"0.03"| E40a
  W39 -->|"0.02"| E42a

  W51 -->|"0.44"| ATT
  W51 -->|"0.17"| E52a
  W51 -->|"0.08"| E54a
  W51 -->|"0.03"| E52b
  W51 -->|"0.02"| E53a
  W51 -->|"0.02"| W54
  W54 -->|"0.58"| ATT
  W54 -->|"0.15"| W55
  W54 -->|"0.06"| E56a
  W54 -->|"0.04"| E56b
  W55 -->|"0.54"| ATT
  W55 -->|"0.11"| E56a
  W55 -->|"0.09"| E56b
  W55 -->|"0.06"| E56c
  W60 --> FN
```

**Depth profiles** (`runs/lens_blindspot/plot_depth.py`): what is left of each write along its own direction after each later block, writer (solid) against its size-matched control (dashed).

![Depth profiles: regulated-direction writes (solid) are erased within 1-4 blocks; size-matched ordinary writes (dashed) fade slowly at blocks 29-39 and persist intact at blocks 51-55](../figures/14-depth-profiles.svg)
- **Who does it:** MLPs at mid depth. At blocks 51-55 attention takes about half (−0.44 to −0.58 of the write). For the writers at blocks 29 and 30, most of the MLP cancellation runs through the post_ffw_norm's own rescaling (the LN-rule sum gives only −0.30 / −0.005 of −0.96 / −0.85). Elsewhere the activations carry it (LN-rule ≈ exact).
- **Reading:** the closed-loop pushback measured on the token level ([page 06](06-closed-loop-regulation.md)) has an internal counterpart, seen directly. A write along a regulated direction is cancelled at first order by a nearby chain of neurons from the same families, plus attention late. The family structure found from weights on 11-12 (one neuron defining a family across consecutive blocks) is that relay.
- **Caveats:** first order (exact at these doses, per the steering test), averaged over 4 windows and all positions. "Along û" measures only the injected direction (the whole-perturbation column tracks the rest). The LN-rule neuron shares leave out the norm's own term where it matters (blocks 29-30). This is one writer per family; whether the relay is the same in states where the directions are naturally active (at the writers' top firings) is untested.

## Not done yet

- Stage 1 weight reads at scale.
- Drivers, edges, sources.
- The `mid` / basis lens refits, the export, labels.
- A per-neuron causal test: do the writer neurons carry the pushback, by ablating or clamping them under the plan-B probing?
