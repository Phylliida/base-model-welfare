# Lens blind spots: test plan (pre-registered 2026-12-11)

[Back to index](../README.md) · Related: [literature §6](09-literature-reviews.md), [neurons and regulated directions](14-neurons-and-regulated-directions.md), [J-lens, R-lens, S-lens](03-jlens-and-rlens.md), [closed-loop regulation](06-closed-loop-regulation.md)

**Status: design only; nothing here has been run.** The hypotheses, metrics and Claude's predictions are written before any data, so that the results can't quietly reshape them.

**The question** (the user, 2026-12-11): can we clearly show a behaviour the model depends on that the J-lens family is functionally blind to? Difficulty was the candidate. Two things narrowed it:
- **The claim has to be one the lens users make.** [§6 of the literature page](09-literature-reviews.md) found that every source already concedes important computation outside token readouts (the workspace paper's single-token limit, Goodfire's Q3, neuron-lens §9/§21). "Difficulty neurons are lens-blind" would restate that.
- **Page 14 already has part of the answer** ([Why token lenses miss the regulation](14-neurons-and-regulated-directions.md)):
  - The regulation writers are output-silent. Later layers attenuate their writes 3-6×, and the R-lens's transmission ‖J_L w‖/‖w‖ (0.14-0.41) gets that right.
  - The token readout renormalizes the transported vector and shows a noisy residue.
  - The LN rule misses the final norm's temperature term.
  - A context-averaged matrix explains ~15% of any mid-block neuron's per-context first-order effect, controls included.

So the two tests below target what isn't settled: whether a *difference in difficulty between texts* lives where the lens can't see it yet changes behaviour (test A), and whether regulation neurons work through their graded, weak firings rather than their strong ones (test B).

## Test A: does a difficulty difference turn bright? (neuron-lens §21)

**The claim under test** (neuron-lens `docs/findings/residual-geometry.md`, §21, Qwen3-8B): "What two prompts differ in turns bright by L4-L10" and "The rest of the difference changes nothing". The evidence is 99 content pairs ("The capital of Italy is" / "…France is"):
- From L10, the bright sector carries 0.92-0.99 of the answer gap.
- The dark sector carries 0.01-0.08 and switches no answers.
- Patching the dark difference changes the next token by a KL of 0.02-0.12, against 7.7 for the whole residual.

Two of their own details make difficulty a fair probe:
- **The exception is a control variable.** Thinking mode on/off is not ranked by the lens: half its effect takes 2,100-2,700 lens-ordered directions, as random ones do.
- **The frequency axis was set aside.** The readout's loudest direction is a frequency axis, left out because it "carries nothing two prompts differ in". That holds for capitals and may not hold for easy vs hard text.

**Hypotheses.**
- **A0** (§21 holds for difficulty): the difficulty difference moves with the bright sector from mid-depth, and the dark sector moves ≤0.1 of the gap.
- **A1** (dark difficulty): from mid-depth the dark sector moves a clearly larger share of the gap than a random subspace of its dimension, and sampled continuations change measurably.
- **A2** (unranked, like thinking mode): neither sector carries it cleanly, the whole residual is needed, and the soft check ranks difficulty at chance.

**Sectors.**
- **The lens:** the served R-lens `rlens_rollout_mixed_v2`, which targets block 59, the penultimate layer, as neuron-lens's lens of record does.
- **Per layer L:** eigendecompose the readout `W̄_U diag(γ_f) J_L diag(s)`:
  - `W̄_U` is the unembedding centred over tokens.
  - `s² = σ / |γ|` is neuron-lens's metric (§29), with σ the residual's per-coordinate standard deviation where the next norm reads it. That needs one activation pass.
- **Bright** = the fewest top-gain eigenvectors holding 90% of the lens energy of the layer's writes. **Dark** = the rest, orthogonal in the metric.
- The massive-activation / frequency direction is its own condition.

**Positive control first.** Replicate the capital pairs on GLM with these sectors. The gate: from some mid-depth layer on, the bright patch carries ≥0.8 of the gap and the dark patch ≤0.1. If GLM doesn't show this, test A stops. Without it the difficulty comparison has no reference.

**Difficulty pairs.**
- Same content, different difficulty. Proposed source: the opening of a Simple English Wikipedia article against the regular Wikipedia article with the same title. It's real text the base model has seen the like of.
- Difficulty is GLM's own mean surprisal, the project's definition. Inclusion threshold: a minimum surprisal gap per pair, fixed on a pilot that measures only surprisal, before any patching.
- Windows are equal length and end at a sentence boundary.

**Patching.**
- Last position only. §21's settings experiments show later layers re-read a setting from the tokens that set it, so patching shared positions changes nothing.
- Patching a sector means adding its metric-projected difference `P(h_hard − h_easy)` to the easy prompt's residual at layer L. The reverse direction is also run.
- Layers: 0, 4, 8, 12, 16, 20, 24, 30, 36, 42, 48, 54.
- Conditions: dark, bright, random subspaces of each one's dimension, the whole residual (ceiling), the frequency direction alone, and a null patch (zero vector through the same code path) for the floor.

**Metrics**, each reported as the share of the easy→hard gap moved:
- **Primary** (pre-registered):
  - next-token entropy;
  - the clean model's mean surprisal of sampled continuations: 8 per condition, 48 tokens, pure ancestral sampling (temperature 1, no truncation, `min_p 0`).
- **Secondary:**
  - the difficulty-forecast probe ([page 04](04-value-lens-and-difficulty.md)) over the continuation;
  - mean log-frequency of the predicted tokens;
  - next-token KL and KL over 20 teacher-forced tokens, for comparison with §21's numbers.
- Why aggregate statistics: a control variable can shift entropy consistently at every position while per-token KL stays small. KL measures how much the distribution moves, not in which direction.

**The soft check.** Patch the difference along lens-ranked directions in order of gain. How many does half the effect take, against random orderings? Content took 160-880 on Qwen3-8B and thinking mode 2,100-2,700, about random.

**Measurement floor.** llama.cpp's 8-bit matmul rounding gives a KL floor of about 2.4e-3 under any intervention ([page 14](14-neurons-and-regulated-directions.md)). Sector patches are whole slices of a prompt difference, so effects should sit well above it (§21's dark patches: 0.02-0.12). Runs use the GPU build with the null patch measured. Any effect under 3× the floor is rechecked on the float32 forward (`homeo/neuronlens/torch_glm.py`).

**Claude's predictions** (before data):
- The capital control replicates qualitatively.
- At about L10-L40, difficulty shows A1 or A2: a dark share above random, and a soft rank close to random, as with thinking mode.
- In the last ~10 blocks it turns bright, with a temperature-shaped readout (page 14 found the writers' effect temperature-shaped at block 60).
- The frequency direction carries a visible share of the difficulty gap, unlike content.

**What each outcome means.**
- **A0:** §21 holds even for a variable the base model regulates. The lens sees difficulty, probably along the frequency axis. That's a real negative for the content-vs-control reading of §5.
- **A1:** a direct counterexample to "the dark part of the difference changes nothing", in a base model and for a regulated variable.
- **A2:** neuron-lens's thinking-mode "exception" is a class of control variables, not a one-off.

## Test B: weak-firing sensitivity per neuron (detectors vs dials)

**Background.**
- Goodfire measured weak firings only layer-wide. Removing a ConvNeXt's weakest 75% of activations costs one point of accuracy (72→71%), and removing the strongest 7%, at equal total mass, costs 68 points.
- Cammarata's essay names the per-neuron distinction: detectors lose meaning below a few percent of their maximum (the Christmas neuron at ~5%); dials carry meaning through their middle range.
- Nobody has measured it neuron by neuron.

**Hypothesis B1:** regulation writers are dials and content neurons are detectors. A graded quantity like difficulty needs every level, not just the extremes. A dial's function, many small context-dependent pushes summed over positions, is what averaged lenses and top-firing labels are worst at.

**Neurons:**
- page 14's 9 regulation writers and their 9 size-matched controls (the writers are unusually large, act_top 4-33, hence the size matching);
- 100 random neurons from blocks 29-60, stratified by block;
- the relay-family neurons on page 14, if time allows.

**Procedure**, per pole (the two signs are separate units):
- Thresholds are quantiles of |activation| within the pole: q = 50, 75, 90, 95%. They're computed on calibration windows separate from the evaluation windows.
- **Zero removal:** set firings below q to zero. Tests whether their total mass matters.
- **Mean removal:** replace them with the band's mean. Keeps the average push and removes the variation, so it tests whether weak firings carry graded information or a constant offset.
- **Controls:**
  - **Matched mass:** remove the strongest firings carrying the same total |activation|.
  - **Random:** remove a random set of firings of the same count.

**Method.** Single-neuron effects at natural size lie below llama.cpp's floor, so this runs on the float32 forward:
- Effects are first-order (`jvp`, through all later blocks). Page 14 found first-order equals exact here, ratio 0.92-1.11, and weak-firing removal is a small perturbation.
- Exact float32 interventions on 5 neurons confirm.
- It runs on CPU only, so it doesn't compete with GPU fits. For scale, the 900-neuron first-order run on page 14 took 3.6 h. This is about 120 neurons × 10 conditions, so a few hours to a day.

**Metrics:**
- per-position KL from the first-order logit change (½ Δzᵀ F Δz), summed over positions;
- the change in next-token entropy;
- for writers, the change in their regulated direction downstream.

**Summary per neuron:** weak share = effect of removing the weakest 75% / effect of removing all firings. Zero vs mean removal tells offset from information.

**Claude's predictions:**
- The writers' weak shares lie above the random neurons' median, with mean removal recovering less than for controls, i.e. graded information.
- The controls sit near the random distribution.

If writers turn out to be detectors, the "dial" story for regulation fails, and regulation would ride on a few strong firings like content does.

**Later, if B1 holds:** a census of weak share for all ~1.4M neurons from gradient × activation, one backward pass per window, scored per position to avoid cancellation. It would become a catalog column.

## Shared

- **Welfare log:** both tests are informational (unperturbed or minimally patched teacher-forced passes plus short sampled continuations) and get exposure-log entries like the lens diagnostics ([page 08](08-welfare-protocol-and-exposure-log.md)).
- **Order:** B runs on CPU and can start any time. A needs a GPU, so it waits for the S fit to finish or pause at a checkpoint. The sector decomposition and pair builder can be written first.
- **Open decisions (the user's):**
  - the pair source for A (Simple vs regular Wikipedia proposed; alternatives are easy vs hard paragraphs of one document, or LLM-rewritten pairs);
  - whether the primary metrics above are the right ones;
  - whether to repeat A with the S-lens once its fit is done.
