# State in a transformer: the KV log, carried and stored state, causal write modes (design, 2026-12-11)

[Back to index](../README.md) · Related: [closed-loop regulation](06-closed-loop-regulation.md), [persona slow modes](10-persona-slow-modes-and-exploration.md), [the Fisher instrument](15-lens-blind-spot-tests.md), [literature §7](09-literature-reviews.md)

**Status: design; a CPU pilot of Experiment 1 is in progress (2026-12-11, [below](#pilot-2026-12-11)). No results yet.** Citations were verified by an agent on 2026-12-11 ([literature §7](09-literature-reviews.md)). The maths and the pilot pipeline were reviewed by a Fable agent the same day.

## Why: a caveat on the homeostasis work

The user, in a note to collaborators (2026-12-11):

- **The caveat.** The homeostasis search only identifies homeostatic or amplified state that is *persisted across each token*. Much state is likely stored on a specific token and then referenced, or referenced and transformed later: sparse across tokens, not dense. The aim is a methodology that finds both forms of state and tells them apart.
- **The subtlety, which is unavoidable.** State that just sits in a token and is referenced is not really "regulated" unless later tokens act on its retrieval. It is a static thing that is there.
- **The counterpoint.** State is often *grown*, built on representations over time, so adaptation can happen during the formation process.

The caveat follows from [page 06's structural fact](06-closed-loop-regulation.md). At a fixed layer L, a later position's layer-L state depends on earlier positions only through the tokens. Plans B and B2 apply a sustained push along a direction at every position and measure what the model's own writing undoes. That sees state *carried* from token to token, not information written once and retrieved later by attention.

The user then pushed further: "state" is an RNN notion, and something more native should respect that the KV cache is fixed and each token only adds to it.

## The native picture: an append-only log

- **Nothing written is ever changed.** Each new token reads the cache, then appends its own entries: one key and one value per layer. For GLM-4-32B that is 2 KV heads × 128 dimensions, i.e. 256 key and 256 value numbers per layer, ~31k numbers per token over 61 layers. The token's residual stream is ~375k numbers over all layers and is otherwise discarded. Those ~31k numbers are everything any future token can learn about this one, and they are written once.
- **"State" is a view, not a thing.** No current state is stored anywhere. Each query computes it on demand as an attention-weighted read of the log. 48 query heads share 2 KV heads, so many views read one log. The analogy is event sourcing: the log is the truth, and current state is a projection computed at read time.
- **Carried vs stored is one mechanism.** Both are appends. Carried information is re-appended at nearly every token. Stored information is appended once and found later by its key. They differ in write frequency and addressing, not location.
- **No erasure.** A past entry can't be changed, only:
  - countered by appending an opposing entry that later reads weigh against it;
  - diluted by more entries sharing softmax attention;
  - avoided by steering future queries away from it.
  
  Regulation is therefore bookkeeping with reversing entries, not a thermostat. Page 06's pushback, read this way: the model appends entries (through its own tokens) whose effect on later views cancels the push.
- **Three objects to study:**
  - **entries:** what is written, and whether it is used;
  - **the write policy:** what each new token appends given the log; this is where regulation lives;
  - **views:** how a read's result changes as the log grows; regulated variables are views that stay put.

**Where the state framing still holds: for views.** The residual at a position is the result of reads, so slow modes ([page 10](10-persona-slow-modes-and-exploration.md)), page 06's directions and the Fisher instrument describe view dynamics. What changes is the substrate underneath.

**Definition used here.** Information is state at time t if the distribution of the future after t depends on it, wherever it is stored. This is computational mechanics' causal state: the minimal statistic of the past that fixes the future, defined by the process rather than the analyst. A base model's predictive distribution is its own estimate of it. Belief-state geometry (Shai et al. 2024) is a precedent that transformers represent such states linearly.

**Where stored state can be regulated.** Following the user's subtlety, a stored value can only be acted on in four places:
1. **Formation:** while it is built over several positions, later writes may compensate or amplify. This is the user's "grown" state.
2. **Retrieval:** readers may reweight or re-derive it, e.g. Hydra-style self-repair.
3. **Refresh:** the model restates it in tokens, storing a new copy.
4. **Redundancy:** several copies, read together.

Stored state touched by none of these is static memory: real, but not regulated.

## Experiment 1: causal write modes (balanced truncation)

**The question** (the user): precisely which directions at a layer, say block 3, are written to in a way that causally affects behaviour?

**Objective.** Keep the block's write only inside a k-dimensional subspace, replacing the rest by its mean. Which subspace keeps the model's future-text distribution closest to unchanged? Notation:
- Δ̃ = the centred write (what the block adds to the residual, minus its mean);
- G_t = the Fisher of the future text with respect to the residual at that context;
- Π = a rank-k projection, oblique allowed.

To second order, applying the bottleneck at every position, the KL of the future text is the **joint form**

KL ≈ ½ E[ ( Σ_t g_tᵀ (I−Π) Δ̃_t )² ]   (per rollout, summed over positions)

The closed form below makes **two further approximations**:
1. drop the cross-position terms, leaving the per-position diagonal ½ Σ_t E[Δ̃_tᵀ (I−Π)ᵀ G_t (I−Π) Δ̃_t] with G_t = E[g_t g_tᵀ | prefix];
2. take G_t ≈ G (listening does not depend on context).

The exact version and the validation below measure what each approximation costs.

**Closed form when listening doesn't depend on context** (G_t ≈ G, with W = E[Δ̃Δ̃ᵀ]):
- The cost is ½ ‖G^½ (I−Π) W^½‖²_F.
- By Eckart–Young the exact optimum is the truncated SVD of **G^½ W^½ = U Σ Vᵀ**, with cost ½ Σ_{i>k} σ_i² per position. This needs W and G nonsingular, or restriction to their ranges.
- Each mode i is a pair:
  - **write direction** φ_i = W^½ v_i / √σ_i: the residual vector the write goes along, to be lens-read, aligned with neurons, or steered with;
  - **read covector** ψ_i = G^½ u_i / √σ_i: the functional the future is sensitive to.
  - They satisfy ψ_iᵀ φ_j = δ_ij, and the optimal bottleneck is Π_k = Σ_{i≤k} φ_i ψ_iᵀ.
- **Balanced:** in this basis, coordinate i's written variance (ψ_iᵀ W ψ_i) and Fisher (φ_iᵀ G φ_i) are both exactly σ_i, and dropping it costs ½σ_i² per position. "How much is written" and "how much the future listens" split per coordinate with no cross terms.
- **The method is not new: it is CoBRAS** (covariance balancing reduction using adjoint snapshots; Otto, Padovan & Rowley, *SIAM J. Sci. Comput.* 45(5), 2023, arXiv 2207.14387). Their Theorem 3 minimizes Tr[W_g (I−P) W_x (I−P)ᵀ] over rank-r oblique projections, with the Eckart–Young optimum on the SVD of YᵀX, where X and Y are state and gradient snapshots.
  - CoBRAS generalizes balanced truncation (Moore 1981, *IEEE TAC*) and balanced POD (Rowley 2005), which simultaneously diagonalize a "driven" and an "observed" Gramian.
  - Balanced truncation for linear time-invariant systems only has an error bound (Glover 1984). This static second-order problem is solved exactly by the SVD.
  - **Terminology:** σ_i are *balanced singular values*. "Hankel singular values" is kept for Gramians built over a genuine time horizon.
- **What is new here, as far as the review found:**
  - applying it to transformer *block writes*, not states;
  - G as the Fisher of the model's own sampled multi-token futures;
  - reading the oblique write/read mode pairs for interpretation, especially of a base model's regulation;
  - the link to KV storage.
  
  The closest 2026 work, all preprints:
  - **Quemy, "Function Lives Where Variance Doesn't" (2609.18989):** k-dimensional residual-stream bottlenecks under the next-token second-order KL. Its eig(G^½ΣG^½) predictor **underestimates the rank needed by 3-4×**, attributed to rare tokens, and nonlinear charts beat linear ones.
  - **Thrash, Chen & Kolouri (2609.35579):** the same product objective, but orthogonal projections only and independence assumed.
  - **Dhor & Chen (2608.10172):** the residual stream as a controlled system over depth, with attention writes as inputs and balanced truncation, but observability from a fixed linear readout, not a Fisher.
  - **Earlier:** the Local Interaction Basis (Bushnaq et al. 2024) simultaneously diagonalizes activation and output-Jacobian Gram matrices, unbalanced and without KL weighting; its language-model results were "mostly negative".
- **Basis-free:** under h → Ah, W → AWAᵀ and G → A⁻ᵀGA⁻¹, so WG is similar and the σ_i are unchanged. No metric has to be chosen, which removes the units problem neuron-lens §29 corrects by hand.

**Precedent in this project.** Page 06's loop-capacity bound, |κ(u)| ≤ σ_u √I_F,u ("effector times sensor", 2026-10-18, `homeo/ident_capacity.py`), and its greedy capacity basis (`homeo/score_capbasis.py`) are the closed-loop version of the same driven-times-observed structure.
- **What "driven" means differs.** There it was the state's natural variance, moved through sampled tokens, and directions were ranked by a greedy argmax of the product with a certificate. Here it is the block's write covariance within the forward pass, with the exact SVD optimum, a causal objective and a direct validation.
- **Direct comparison.** Do the top balanced write modes at layer 40 coincide with page 06's capacity basis (principal angles)? Agreement would mean the within-pass writes and the closed-loop regulation select the same directions.

**Exact version (no factorization): a Fisher-weighted linear autoencoder.** Minimize, over Π = D E (D: d×k, E: k×d), the per-rollout loss

( Σ_t g_tᵀ (Δ̃_t − D E Δ̃_t) )²

on (write, score) pairs, with sampled scores. This is the joint form itself, with no approximation beyond second order. Initialize from the balanced solution. The improvement over it measures *coupling*: whether the model writes along a direction precisely when that direction is being listened to. A similar unfactored objective with a coupling score appears in FASC (2601.07197, preprint; [§7](09-literature-reviews.md) notes internal inconsistencies).

**Direct causal check.** Run the float32 forward (`homeo/neuronlens/torch_glm.py`) teacher-forced on held-out rollouts, with the layer's write replaced by its rank-k bottleneck at every captured position, at k = 8, 32, 128, 512. The bottleneck is applied at positions 16..142, and the next-token KL(clean ‖ bottlenecked) is summed over the predictions at 16..142 (targets 17..143), matching the stored scores. Under ancestral sampling that sum is the sequence-level KL. All numbers below are per k and use the same held-out rollouts; the modes come from the other half:
1. **measured** KL;
2. the **joint form** ½ Σ_rollouts (Σ_t g_tᵀ(I−Π)Δ̃_t)² from the captured writes and scores;
2b. the **diagonal form** ½ Σ_rollouts Σ_t (g_tᵀ(I−Π)Δ̃_t)²;
3. the **factored form** (number of positions) × ½ tr(G(I−Π)W(I−Π)ᵀ), with W and G from the held-out rollouts.

(1) − (2) is the cost of the second-order approximation. (2) − (2b) is the cross-position cost. (2b) − (3) is the cost of assuming context-independent listening. The curve KL(k) is the measured answer, independent of the theory. It is also the user's size-vs-faithfulness trade-off ([page 02](02-questions-and-proposals.md)) for one layer's causal output, with a predicted error at every size.

**Variants:**
- **Per component.** Attention's write uses G at the mid-block residual, because the MLP reads after it. The MLP's write uses G at the block output.
- **By horizon.** Next-token G, against G from targets after a gap (≥ 8, ≥ 32). Long-gap modes are what is written *for later*, i.e. stored state; next-token modes are immediate use. This needs target-masked backward passes. A single backward pass gives row s a score over targets s+1..T−1, so a G pooled over rows mixes horizons (early rows long, late rows nearly next-token).
- **Read side vs write side.** The angle between φ_i and the direction ψ_i defines. A large angle means what is written and what is listened to differ, e.g. written in one direction but read through W_U's near-null space.

**Readouts for the top modes:**
- R/S-lens tokens of φ_i, with transmission ([page 14](14-neurons-and-regulated-directions.md));
- the best-aligned neurons and heads (which components write φ_i);
- page 06's κ along φ_i;
- correlations of ψ_iᵀΔ̃ with entropy, sentence position, difficulty and token frequency;
- how much of φ_i enters the next layer's keys vs values (stored for later tokens vs used at the same position).

**Layer 3 first.** In neuron-lens's §21 (Qwen3-8B), removing one layer's dark sector at L1-L15 moves output 300-5,700× more than the lens predicts. Early J-lens reads are noisy, and the massive activation forms early. Centring and skipping the first 16 positions keep the offset from dominating.

**Estimation, from the review:**
- **Oblique, not orthogonal.** The optimum needs the oblique projection Π = ΦΨᵀ (CoBRAS Theorem 3); orthogonal versions only reach surrogate bounds. Where write modes Φ and read modes Ψ diverge is itself a result.
- **Snapshot form.** The SVD of YᵀX (score snapshots against write snapshots) avoids forming square roots of near-singular d×d matrices. Ridge shrinkage is used only if an explicit W^{-½} is needed. With few, dependent rows W is near-singular, so the read covectors ψ (which need W^{-½} in the explicit form) are the fragile side.
- **Effective sample size.** Rows within a rollout share targets, so the effective n for G is nearer the number of rollouts than the number of rows. With d = 6144 only the top modes will be stable, which split halves check.
- **Sampler vs model.** The rollouts come from llama.cpp, whose 8-bit rounding of matmul inputs differs from the float32 forward by KL ~2.7e-3 per token. So E[g] = 0 and E[Δ̃gᵀ] = 0 hold only approximately; both are tested against rollout-permutation nulls before anything else.
- **Sinks and massive activations.** They can collapse the write covariance to effective rank ~1, so positions below 16 are excluded (as in the lens fits) and the offset direction is reported separately.
- **Stability.** Split halves with principal angles between top-k modes, and bootstrap over windows.
- **Always measure the real KL** (the KL(k) check above), including tail tokens. Quemy found the second-order predictor underestimates the rank needed by 3-4×.
- **Modes are specific to the context distribution.** Empirical Gramians of a nonlinear system depend on where it is excited. Compute modes per condition (natural text, persona prompts) and compare, rather than treating them as global.

## Experiment 2: reader-conditioned writes and contention

Raw write energy says little; what counts is writing that later readers use (the user). The score g already conditions on every reader: later layers at the same position, and later positions through the KV cache.
- **"Used" is second order.** Under ancestral sampling from the model itself, E[Δ_t g_tᵀ] = 0 exactly, because a write depends only on the prefix and the score has zero mean given the prefix (approximately, with llama.cpp as the sampler; see estimation above). A write's use is its second-order KL cost of removal, ½E[(gᵀΔ̃)²]: Fisher pruning applied to writes. Per unit direction v, removing the write's orthogonal component along v: s(v) = ½E[(vᵀΔ̃)²(vᵀg)²] per position. For a balanced mode pair, removing the oblique component: ½E[(ψ_iᵀΔ̃)²(gᵀφ_i)²]. The joint versions square the sum over positions.
- **Efficiency.** s(v) / vᵀWv is use per unit written. High energy with low use means writes nobody reads, e.g. the read-blind massive activation (2609.35630) or page 14's output-silent writers at short horizon.
- **Contention.** Split each write into components c (heads, MLP, or neurons): E[(gᵀΔ̃)²] = Σ_c E[(gᵀΔ̃_c)²] + cross terms.
  - Negative cross terms are writers that cancel in what the future reads.
  - The contention ratio Σ_c E[(gᵀΔ̃_c)²] / E[(gᵀΔ̃)²] is computed overall and in the balanced basis.
  - Removing one writer of a cancelling pair un-cancels the other, so each looks heavily used alone while the net is quiet.
- **KV entries.** Fisher with respect to each cache entry, split by key and value:
  - value Fisher: is its content used?
  - key Fisher: does its being found matter? Spiky retrieval is a key-side property.
  - With gap masks this gives a memory kernel per entry. At 512 numbers per layer per position it is cheaper than the residual version.

## Further measurements (from the same scores)

One backward pass per pure-ancestral rollout gives g at every layer and position ([page 15](15-lens-blind-spot-tests.md)). Gap masks restrict the targets to t′ ≥ s + τ. Directions are projected, never stored per position in full.

| | What it measures | How | Perturbation |
|---|---|---|---|
| M1 memory kernel | how long the future depends on what is stored at s | E[(vᵀ g_{L,s})²] by gap τ, per residual direction or KV entry | none |
| M2 storage pattern | dense (carried) vs sparse (stored) vs gathered | participation ratio of per-position Fisher over past positions. Joint-span Fisher E[(Σ_s vᵀ g_s)²] against Σ_s E[(vᵀ g_s)²]: > 1 gathered use, ≈ 1 independent, < 1 opposing | none |
| M3 available vs used | latent memory vs used memory | probe decodability at the storage and retrieval positions, against M1 | none |
| M4 formation | regulation while a stored value is built | cross-position Jacobian from h_{L,s} to the same variable's later writes in its formation span: negative gain = compensating, positive = building | infinitesimal (forward-mode tangents) |
| M5 retrieval | do readers compensate for a corrupted entry? | for a perturbation at s: change at retrieval positions' attention outputs against change in the future distribution, plus the change in attention to s | infinitesimal |
| M6 refresh / reversing entries | does the model restate, or append counteracting entries? | after a small push at s: later entries' components along the push's effect, and re-mention probability in free generation, with common random numbers | small pre-registered pushes |

Finite-size checks use the float32 forward, because llama.cpp's 8-bit matmul rounding floor is ~2.4e-3 KL ([page 14](14-neurons-and-regulated-directions.md)).

**Classification.** Each direction or mode gets a storage form (carried, stored, gathered) and a dynamic (transient, static, formed, regulated at formation, regulated at retrieval, refreshed, amplified). Page 06's pushback directions are carried × regulated; its amplified directions are carried × amplified.

## Related literature (verified 2026-12-11)

- **KV-cache compression** asks which entries the future needs: this page's question from the systems side.
  - H2O (NeurIPS 2023): heavy hitters.
  - StreamingLLM (ICLR 2024): attention sinks plus a recent window.
  - Scissorhands (NeurIPS 2023): persistence of importance.
  - SnapKV (NeurIPS 2024).
  - DuoAttention (ICLR 2025) and retrieval heads (Wu et al., ICLR 2025 oral): under 5% of heads need the full cache; streaming heads read sinks plus recent tokens. This looks like the native version of stored vs carried.
  
  All score importance with forward-pass attention quantities; none uses a gradient or a future Fisher.
- **Attention as memory:**
  - Linear attention as fast-weight programmers (Schlag, Irie & Schmidhuber, ICML 2021). The equivalence is exact only for *linear* attention; a softmax KV cache is a growing non-parametric memory.
  - Attention as a modern Hopfield retrieval step (Ramsauer et al., ICLR 2021).
- **Slowness and prediction:**
  - Creutzig & Sprekeler (*Neural Computation* 2008): linear slow feature analysis is one-step predictive coding in information-bottleneck form.
  - The full past-future bottleneck, a CCA-like generalized eigenproblem, is Creutzig, Globerson & Tishby (*PRE* 2009).
- **Spontaneous fluctuation vs forced response:** Martin, Hudspeth & Jülicher (*PNAS* 2001). Hair bundles violate the fluctuation-dissipation theorem, a signature of an active process.
- **Weighted low rank in compression:** FWSVD (Hsu et al., ICLR 2022: row-summed empirical Fisher of a task loss) and SVD-LLM (ICLR 2025: activation whitening). These are the G^½ and W^½ halves of Experiment 1 in weight space; GFWSVD uses both sides.

## Welfare

- **Model-level vs character-level state.** Most state in a base model belongs to the simulated document or character: genre, persona, topic, plot. Variables that are state *across* genres and personas (difficulty, confidence tracking) are better candidates for the model's own.
- **Binding.** The user's exception, tight binding to a character in distress, would show as that persona's modes taking a large share of the long-gap σ² (Experiment 1, by horizon) or of M1 at long gaps.
- **Sentiment is not used** as a welfare indicator for a base model; the user notes it may well "enjoy" dark text. These methods find whatever state the model keeps.
- **Perturbation budget.** Following animal-welfare practice, pre-register and use the minimal perturbation needed for signal ([protocol](08-welfare-protocol-and-exposure-log.md)). Experiments 1-2 and M1-M5 need no pushes, or only infinitesimal computational ones. The KL(k) validation runs bottlenecked forwards, and M6 uses small pushes; both are logged.

## Claude's predictions (before data)

- **Spectrum.** σ_i falls fast. At layer 3 a few dozen modes carry most of the KL, and the top modes mix token identity with position and format. Mid-depth spectra are flatter.
- **Coupling.** The exact autoencoder beats the balanced solution most at mid-depth.
- **Massive activation.** Highest energy, near-zero centred use (efficiency ~0).
- **Pushback directions.** High reader-conditioned contention: large opposing components, small net. That would be regulation's signature in the writes.
- **Long-gap modes** are dominated by stored state: few source positions per direction (names, settings, framing tokens) and mostly value-side Fisher on a small set of retrieval heads.
- **Regulated variables are carried.** Where stored state is regulated at all, it shows at formation (M4).
- **Retrieval compensation (M5) is partial**, as in Hydra and self-repair results.

## Pilot (2026-12-11)

Experiment 1 at blocks 3 and 40 on the CPU, while the GPUs run the S-lens fit. No new C++, no GPU.
- **Rollouts** (`runs/write_modes/gen.py`): 200 pure ancestral rollouts, 16 natural seed tokens from the lens fits' token stream plus 128 sampled tokens.
  - Temperature-only sampler chain, T = 1, no truncation or penalties (checked against llama.cpp's sampler source by the reviewer). End-of-text is sampled and sampling continues after it: 22 of the 200 contain one (18 once, 4 twice); all are 128 tokens.
  - Generated on a CPU llama-server on a private port.
- **Capture** (`runs/write_modes/capture.py`): float32 forward and backward of the sampled tokens' log-likelihood. At each block it stores, for positions 16..142:
  - the attention and MLP writes (f16, post-norm so bounded);
  - the scores at the mid-block residual and the block output, where those writes enter (f32);
  - the block output (f32).
  
  ~30 s per rollout at 32 threads (forward 17-18 s, backward 11-12 s), ~5 GB in total.
- **Checks before launch** (`runs/write_modes/check_grad.log`, on a 6-block truncated model):
  - the score matched central finite differences at 4 random positions to ≤ 0.12%;
  - the score at the last position is exactly 0;
  - capture.py's stored score matched an independent computation to a relative error of 1.8e-5;
  - two Fable reviews (pipeline and maths, then analysis and pages) found no blocking bugs. Their fixes are applied: f32 scores and states; separate bias and coupling nulls for E[Δ̃gᵀ]; split-half references; these page corrections.
- **Capture** launched 2026-12-11 19:35 (`cap_v1/`, log `capture_v1.log`).
- **Not yet run end to end:** `analyze.py`. Its numerical core matched the exact identities to ~1e-14 on synthetic data.
- **Analysis, next:**
  1. E[g] and E[Δ̃gᵀ] against permutation nulls;
  2. balanced modes per component, with split halves;
  3. readouts;
  4. the layer-40 comparison with page 06's capacity basis;
  5. KL(k) on held-out rollouts (logged before running).
- **Welfare log:** informational entry 2026-12-11 (`write-modes-pilot`).

## Cost and order (full version)

1. **Write capture:** the block's write per component at ~10 layers, giving W per component. ~0.15 GB each in f32. One forward pass over a few hundred windows.
2. **The Fisher instrument's backward mode** ([page 15](15-lens-blind-spot-tests.md)): G per layer and component location, plus gap-masked variants.
3. **Balanced modes:** a 6144² SVD per layer (about a minute), split-half stability, readouts.
4. **KL(k) validation** on the float32 forward (CPU): ~4 values of k × a few hundred continuations per layer.
5. **The autoencoder version and Experiment 2** (contention and KV entries) on the same scores.
6. **M4-M6** on chosen spans.

Steps 1, 3 and 4 need no new backward code beyond the instrument's. GPU steps wait for the S fit to finish or pause.

## Open decisions (the user's)

1. Which layers after block 3 (proposal: 3, 10, 20, 30, 40, 44, 50, 55, 59).
2. Which contexts to use for formation spans and stored variables (character introductions, definitions, numbers to be reused, early instructions).
3. Whether page 06's plan-B setup gets a stored-state arm: a push at one position instead of a sustained push.
