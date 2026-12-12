# Lens blind spots: the Fisher instrument (pre-registered 2026-12-11)

[Back to index](../README.md) · Related: [literature §6-§7](09-literature-reviews.md), [neurons and regulated directions](14-neurons-and-regulated-directions.md), [J-lens, R-lens, S-lens](03-jlens-and-rlens.md), [closed-loop regulation](06-closed-loop-regulation.md)

**Status: design only; nothing here has been run.** Hypotheses, estimators and Claude's predictions are written before any data.

**The question** (the user, 2026-12-11): can we clearly show a behaviour the model depends on that the J-lens family is functionally blind to? What is already known:
- **The lenses' own authors concede blind spots.** [Literature §6](09-literature-reviews.md) found every source conceding important computation outside token readouts, so "difficulty neurons are lens-blind" alone would add little.
- **Page 14 already found the regulation writers output-silent** ([page 14](14-neurons-and-regulated-directions.md)). Later layers attenuate their writes 3-6×, which the R-lens's transmission number gets right. A context-averaged matrix explains ~15% of a mid-block neuron's per-context first-order effect.

**What the first draft did, and why it was replaced.** It patched dark and bright sectors between easy/hard prompt pairs (neuron-lens §21) and zeroed each neuron's weak firings by quantile. Critique showed most of its choices were free parameters a critic could attack: which pairs, where to patch, which metric, where to cut bright from dark, what counts as weak. Each fix added another patch.

The user asked for something more principled. The answer is one instrument defined by the model itself, from which every quantity below follows.

## Framing: a repertoire with a shared score

From the user's view of what interpretability is for ([page 02](02-questions-and-proposals.md)):
- **Lenses as hypotheses.** Each lens or featurizer is a hypothesis about a form the computation takes, and different functionality probably needs different lenses.
- **A shared score.** The instrument below is the common score for the repertoire: each lens reports its Fisher coverage on a stated context distribution, at a stated size.
- **Counterexamples.** High-sensitivity structure that no lens covers is the counterexample list that motivates the next one.
- **Two outputs serve this directly:**
  - the coverage-vs-size curve for the lens family (below);
  - a non-Gaussianity check of the blind directions, testing the prediction that the toolkit as a whole misses graded control variables.

## The instrument

**Rollouts.** Pure ancestral samples of GLM: temperature 1, no truncation, `min_p 0`, no repetition penalty. Every token after the prompt is a sample from the model.

**Scores.** One backward pass of the rollout's log-likelihood gives, at every layer L and position t:

g_{L,t} = ∂ log p(y_{t+1..T}) / ∂h_{L,t}

Because the labels are the model's own samples, g is a score: E[g] = 0, and

G_L = E[g gᵀ] = Σ_{t′≥t} E[J̃_{t,t′}ᵀ F_{t′} J̃_{t,t′}]

is the Fisher information of the future text with respect to the residual. Here J̃_{t,t′} = ∂logits_{t′}/∂h_{L,t} and F_{t′} = diag(p) − ppᵀ. The cross terms vanish because each step's score has zero conditional mean. For any direction v, ½ vᵀG_L v is the second-order KL of the future text when the residual is pushed along v *at one position*. A push sustained over many positions is the joint form ½E[(Σ_t vᵀg_t)²], which includes cross-position terms ([page 16](16-state-variables-carried-and-stored.md), M2).

**Why this choice:**
- Fisher is the canonical metric (Chentsov), so no metric has to be chosen.
- Horizon is the only parameter, and the chain rule decomposes it exactly.
- It is the Fisher of the whole future distribution, so effects through sampled tokens (the closed loop of [page 06](06-closed-loop-regulation.md)) are included. No one-step lens can see those.

**Precedent.** At horizon 1 this is Mudarisov et al.'s averaged pullback Fisher (2609.37717, [§7](09-literature-reviews.md)). The multi-token horizon and the lens comparison below are new as far as the review found.

**Estimator rules,** from the review:
- **True gradients, not LRP rules.** The rules break the score property.
- **No sampler settings.** A sampled-label Fisher is unbiased, while the empirical Fisher on data labels can be arbitrarily wrong (Kunstner et al. 2019).
- **Square per rollout before averaging.**
- **Robust statistics.** Expect heavy tails from per-sample Jacobians and degenerate base-model rollouts. Report a median or trimmed estimator beside the mean, broken down by context type (prose, code, loops, word salad).
- **Lower-variance option:** compute F_{t′} analytically with a top-k vocabulary sketch instead of the single sampled token's score.

**Natural variation.** Σ_L is the residual's second moment over the same rollouts: centred for mean-ablation questions, uncentred for zero-ablation questions.

## Test A: what can any fixed lens see?

**The best fixed lens.** The J, K and R lenses map a layer-L residual to the final residual through one context-independent matrix. So they predict the layer-L score as g_{L,t} ≈ B s_t, where s_t = Σ_{t′≥t} φ_{t′} is the sum of *final-residual* scores φ_{t′} = ∂ log p(y_{t′+1})/∂h_{final,t′}. The S-lens (embedding to layer L) has no such form. The OLS fit on held-out windows, B* = E[g sᵀ] E[s sᵀ]⁻¹, is analytically a **Fisher-weighted J-lens**:

B* = [Σ_{t′} E(K_{t,t′}ᵀ F̂_{t′})] [Σ_{t′} E(F̂_{t′})]⁻¹, with ridge regularization in W_U's near-null directions.

Here K_{t,t′} = ∂h_{final,t′}/∂h_{L,t} is the per-context residual-to-residual Jacobian (what J-lenses average), and F̂_{t′} = E[φ_{t′}φ_{t′}ᵀ | prefix] is the Fisher pulled back to the final residual (through the final norm and W_U). This is not the logit-space F_{t′} above.

The normal equations split G_L exactly:

G_L = B* E[s sᵀ] B*ᵀ (lens part) + R_L (blind part)

R_L = Σ_{t′} E[(K_{t,t′}ᵀ − B*) F̂_{t′} (K_{t,t′}ᵀ − B*)ᵀ] (from g_{L,t} = Σ_{t′} K_{t,t′}ᵀ φ_{t′}) is the Fisher-weighted scatter of the per-context transposed Jacobians K_{t,t′}ᵀ around their *Fisher-weighted* mean B*, not around the J-lens's plain average E[K]ᵀ. No context-independent linear map can explain it. It turns Ostrow et al.'s context-coherence factor into a measured quantity.

**Three levels of blindness**, each measured separately:
1. **This lens's fault:** our J/K, R and S lenses against B*. The R and S lenses' LN rule and fit noise land here.
2. **Any averaged lens's fault:** B* against the true g, i.e. R_L. This is irreducible for the whole family.
3. **Nonlinearity:** second order against finite pushes. Checked on a sample of directions; see validation below.

**Outputs:**
- **Blind fraction per layer**, factored and unfactored: tr(Σ_L R_L) / tr(Σ_L G_L) and E[(δhᵀ r)²] / E[(δhᵀ g)²] with δh the natural fluctuation. Their gap measures how much activation and sensitivity covary across contexts (Papyan's CFAC warning). Also computed within context clusters.
- **Per-direction R²** = 1 − vᵀR_L v / vᵀG_L v for every named direction: the 183 regulated directions, the difficulty and value probes, each writer's write, the massive-activation / frequency direction, and random controls.
- **Top blind directions**, from the generalized eigenproblem Σ_L^{1/2} R_L Σ_L^{1/2}. Then characterize them: correlation with next-token entropy, the difficulty probe, the regulated directions, W_U's null space (`null_share`), token frequency. If the model's most important lens-invisible degrees of freedom turn out to track control variables, the demonstration has *emerged* rather than been assumed.
- **Lens-underestimate spectrum:** generalized eigenvalues of (G_L, lens-predicted sensitivity). The worst cases test neuron-lens §21's "the dark part of the difference changes nothing" across all directions at once.
- **Coverage vs size:** cluster contexts (k-means on residual statistics, k = 1, 2, 4, …, 64). Fit one Fisher-weighted lens per cluster and plot held-out coverage 1 − tr(Σ R)/tr(Σ G) against k. A steep rise means a few lenses capture the computation; a flat curve means it is genuinely context-specific and needs a different kind of description.
- **Non-Gaussianity of the blind directions:** excess kurtosis and negentropy of the residual projected on each top blind direction and each regulated direction, against random directions and SAE-like heavy-tailed controls. Prediction: blind and regulated directions are closer to Gaussian, i.e. dials, which tools that select for heavy tails would miss.
- **Horizon curves:** every quantity at horizons 1, 2-8, 9-32 and 33+ (target masks; a handful of backward passes per window). Bin positions by tokens remaining for the cumulative curve, and vary window length so horizon isn't tied to context length.

**Validation.** On the top ~20 blind directions and ~20 lens-visible controls, push by finite amounts (0.25-2× natural std) through the float32 forward (`homeo/neuronlens/torch_glm.py`). Compare true KL with ½ vᵀGv. A "blind" direction that fails this may only be locally flat (Janiak et al. 2024); it is reported, not counted. Single-neuron and small-direction effects need the float32 forward, because llama.cpp's 8-bit matmul rounding floor is ~2.4e-3 KL ([page 14](14-neurons-and-regulated-directions.md)).

**Hypotheses:**
- **A0** (§21 holds): the blind fraction is small at mid-depth, and the top blind directions carry no control signal.
- **A1** (dark control): a substantial blind fraction at mid-depth, with the top blind directions tracking entropy, difficulty or the regulated directions.
- **A2** (closed-loop regulation): regulated directions look insignificant at horizon 1 but gain Fisher with horizon faster than controls. A regulated variable's error matters through its correction.

## Test B: detectors vs dials (neuron listening curves)

**Per firing.** From the same backward pass, take the gradient with respect to each neuron's activation a = SiLU(gate)·up, the product (raw gate values mislead per CHESS and ReLU² Wins), on each pole separately.
- **Listening curve:** mean (∂ log p/∂a)² in log-spaced bins of |a| / act_top, with Q3 (gate < 0, up < 0) as its own bin. It factors out how much a neuron fires, leaving how much downstream listens.
  - Detector: listening rises with activation.
  - Dial: listening is flat or falling.
- **Saliency per rollout** (Theis et al.'s Fisher pruning, squared after summing): ½ (Σ_t a_t ∂log p/∂a_t)² over the firings in a bin. The per-position diagonal version is reported beside it. The two differ in whether cross-position terms count, and ablating a neuron everywhere needs the summed form.
- **Lens visibility per neuron:** each neuron's sensitivity split into the B*-predicted part and the remainder, as in test A.

**Census.** All ~1.4M neurons accumulate a few numbers per bin (count, Σa², Σ(∂)², per-rollout sums). One backward per rollout covers every neuron at once.

**Validation:**
- Exact float32 ablation by bin (zero, and α-sweeps) for ~20 neurons.
- **Joint ablation** of each layer's weak bins, to catch collective low-rank signals that per-neuron diagonal scores miss (R-Sparse).
- Baselines: TEAL (per-layer) and CHESS (per-neuron |gate|·E|up|) thresholds. The question is whether listening curves predict which neurons tolerate thresholding at lower KL than CHESS's normalization.

**Hypotheses:**
- **B1:** regulation writers are dials (flat listening, high weak-bin saliency) and size-matched controls are detectors.
- **B0:** writers are detectors too. Regulation would then ride on a few strong firings, like content. That doesn't rule out regulation, since bang-bang control is a regulator too, but the dial story fails.

## Confounds and how they're handled

- **Quantization.** The i1 imatrix weights quantization error by per-column E[x²], i.e. per-neuron activation energy for `ffn_down` ([§7](09-literature-reviews.md)). Low-energy, high-Fisher structure is least protected, so a quantization artifact would look most like a dark-sector effect. The check is Q8_0 (~35 GB, fits across both cards; no imatrix variant exists) and a static Q4: Spearman agreement of neuron rankings and principal angles between top blind subspaces against a bootstrap null. **A dark-sector claim stands only if it survives on Q8_0.** Whether to run it is the user's call, since a Q8 robustness check was dropped on 2026-10-14, and disk is tight.
- **Provenance.** The model is arcee-ai's 32K derivative of GLM-4-32B-Base-0414, with undisclosed continued-pretraining and distillation data ([setup](01-setup.md)).
- **Simulator framing.** Fisher counts any change in the future text distribution, including which synonym is picked. "Significant" here means "changes what the model would write". In a base model that is a property of whatever document or persona is being simulated, so results are about aggregate dynamics, not a self.

## Claude's predictions (before data)

- The blind fraction peaks mid-depth (roughly blocks 15-45) and grows with horizon.
- The lens part holds G_L's outlier eigenvalues and the blind part sits in the bulk (Papyan).
- At least some top blind directions correlate with entropy or difficulty more than random directions do.
- The massive-activation / frequency direction: high energy, low listening ("read-blindness", 2609.35630).
- Regulated directions: low Fisher at horizon 1, rising faster than controls with horizon (A2).
- Writers have flat listening curves, controls rising ones (B1). Q3 bins carry a noticeable share of saliency in mid layers.
- The A-results survive Q8_0 qualitatively, with smaller effects.

## Cost and order

- **Accumulators:** per layer, G_L, the cross moment E[g sᵀ] and Σ_L at 6144² each, plus one final-layer E[s sᵀ]. That is ~0.45 GB per layer in f32. A subset of ~12 layers fits the current disk; all 61 would need ~28 GB.
- **Compute:** one backward per rollout window (a few per window with horizon masks). Far cheaper than lens fits, which need 6,144 directions per window. A few thousand windows is a few GPU-hours.
- **Code:** a new mode in `jlens-fit`. The model's own score is the cotangent, true-derivative rules apply, and the outer products of the resulting layer gradients are accumulated. Plus a pass for neuron-activation gradients.
- **Data:** pure-ancestral rollouts. Rollouts before 2026-10-20 were min_p-clipped ([corrections](13-dead-ends-corrections-open-questions.md)) and can't be used; `gen_rollouts_ml.py`'s are temperature-only and usable. The CPU pilot ([page 16](16-state-variables-carried-and-stored.md)) generates its own with the same sampler settings.
- **Order:**
  1. Write the mode and check it against autodiff on the tiny CPU model.
  2. Generate rollouts (after the S fit, or during a pause).
  3. Run test A on ~12 layers, then the test B census.
  4. Run the float32 validations.
  5. Q8_0 if approved.
- **Welfare log:** informational (unperturbed teacher-forced backward passes on the model's own samples), plus the finite-push validations ([page 08](08-welfare-protocol-and-exposure-log.md)).

## Open decisions (the user's)

1. Whether to run the Q8_0 / static-Q4 quantization check, and where the ~35 GB would live.
2. Which layers to take first (proposal: 4, 10, 16, 22, 28, 34, 40, 44, 50, 55, 59, 60).
3. Rollout prompts: natural-text openings (Wikipedia, code, fiction) or empty-prompt rollouts.
4. Whether the prompt-pair patching (old test A) is worth keeping as an illustration once the instrument has run.
