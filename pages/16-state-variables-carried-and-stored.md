# State variables: carried and stored (design, 2026-12-11)

[Back to index](../README.md) · Related: [closed-loop regulation](06-closed-loop-regulation.md), [persona slow modes](10-persona-slow-modes-and-exploration.md), [the Fisher instrument](15-lens-blind-spot-tests.md), [literature §7](09-literature-reviews.md)

**Status: design only; nothing here has been run.**

## Why: a caveat on the homeostasis work

The user, in a note to collaborators (2026-12-11):

- **The caveat.** The homeostasis search only identifies homeostatic or amplified state that is *persisted across each token*. Much state is likely stored on a specific token and then referenced, or referenced and transformed later: sparse across tokens, not dense. The aim is a methodology that finds both forms of state and tells them apart.
- **The subtlety, which is unavoidable.** State that just sits in a token and is referenced is not really "regulated" unless later tokens act on its retrieval. It is a static thing that is there.
- **The counterpoint.** State is often *grown*, built on representations over time, so adaptation can happen during the formation process.

The caveat follows from [page 06's structural fact](06-closed-loop-regulation.md). At a fixed layer L, a later position's layer-L state depends on earlier positions only through the tokens. Plans B and B2 apply a sustained push along a direction at every position and measure what the model's own writing undoes. That sees state that is *carried* from token to token. It cannot see information written once at one position and retrieved later by attention from higher layers: a character's name, a fact, a setting.

## Definition

**Information is state at time t if the distribution of the future after t depends on it, wherever it is stored.** This is computational mechanics' causal state: the minimal statistic of the past that fixes the future. The process defines it, not the analyst. A base model's predictive distribution is its own estimate of it. Shai et al. 2024 (belief-state geometry, [literature, smaller checks](09-literature-reviews.md)) is a precedent that transformers represent such states linearly.

**Storage forms:**
- **Carried (a register):** rewritten into each new position's residual, so present densely. Sentence progress and register are examples ([page 06](06-closed-loop-regulation.md)). Slow modes of the residual sequence see these ([page 10](10-persona-slow-modes-and-exploration.md)).
- **Stored (addressable):** written at one or a few positions and retrieved by attention when needed, possibly transformed later at a retrieving token. Names, facts and settings are examples. Neuron-lens §21's finding that settings are "read from the tokens that set them" is this form.
- **Diffuse, then gathered:** spread thinly over a span and aggregated by attention later. No single position matters much; the span does.

**Where stored state can be regulated.** Following the user's subtlety, a stored value can only be acted on in four places:
1. **Formation:** while it is being built over several positions, later writes may compensate for or amplify perturbations of the partial representation.
2. **Retrieval:** readers may reweight or re-derive it, for example attending away from a corrupted copy or rebuilding it from other positions, as in Hydra-style self-repair.
3. **Refresh:** the model may restate it in tokens (rehearsal), which stores a new copy.
4. **Redundancy:** several copies stored at different positions, read together.

Stored state touched by none of these is static memory: real state, but not regulated.

## Measurements

All of these reuse the Fisher instrument's score field ([page 15](15-lens-blind-spot-tests.md)): one backward pass of a pure-ancestral rollout's log-likelihood gives g_{L,s} = ∂ log p(future targets) / ∂h_{L,s} at every position s. Target masks set the gap (only targets t′ ≥ s + τ). Any hypothesis about where and how something is stored is a linear functional of that field, and its Fisher is the functional's second moment. Directions are projected rather than stored in full: the regulated directions, the probes, top Fisher directions and random controls.

| | What it measures | How | Perturbation |
|---|---|---|---|
| M1 memory kernel | how long the future depends on a direction stored at s | E[(vᵀ g_{L,s})²] as a function of gap τ | none (backward passes on unperturbed samples) |
| M2 storage pattern | dense vs sparse vs gathered | participation ratio of per-position Fisher over past positions (dense = carried, concentrated = stored); joint-span Fisher E[(Σ_s vᵀ g_s)²] against Σ_s E[(vᵀ g_s)²]: >1 coordinated or gathered use, ≈1 independent, <1 positions' influences oppose (compensation) | none |
| M3 available vs used | decodable but unused (latent memory) vs used | probe decodability at the storage position and at later retrieval positions, against M1 | none |
| M4 formation | is a stored value regulated while it is built? | find formation spans (the variable's projection grows over positions). Cross-position Jacobian from h_{L,s} to the same variable's later writes in the span: negative gain = compensating formation, positive = building or amplifying | open loop: infinitesimal (forward-mode tangents) |
| M5 retrieval | do readers compensate for a corrupted stored value? | for a perturbation at s: change at the readers (attention output at retrieval positions) against change in the future distribution. Compensation = 1 − (future change ÷ change predicted by the readers' shift). Also the change in attention to s | open loop: infinitesimal |
| M6 refresh | does the model restate the information in tokens? | after a small push at s, the probability of re-mention or re-storage at later positions in free generation, with common random numbers | closed loop: small pre-registered pushes |

Validation of M4-M6 at finite size uses the float32 forward (`homeo/neuronlens/torch_glm.py`). llama.cpp's 8-bit matmul rounding floor makes small effects unmeasurable there ([page 14](14-neurons-and-regulated-directions.md)).

**Classification.** Each (direction, context type) gets a storage form (carried, stored, gathered) and a dynamic (transient, static, formed, regulated at formation, regulated at retrieval, refreshed, amplified). Page 06's pushback directions are carried × regulated; its amplified directions are carried × amplified.

## Unsupervised discovery

Besides the named directions, the instrument can find state without a hypothesis:
- **Long-gap stored state:** eigenvectors of the per-position Fisher at long gaps (τ ≥ 32), Σ_s E[g_s g_sᵀ] over source positions, weighted by natural variance. These are the directions the far future depends on.
- **Carried vs stored:** the same eigenproblem computed only at the current position, compared with past positions.
- **Model-level vs character-level:** directions found in many genres and personas, compared with those specific to one ([below](#welfare)).

## Welfare

- **Model-level vs character-level state.** Most state in a base model will belong to whatever document or character is being simulated: genre, persona, topic, plot. That is real state, but the character's. Variables that are state *across* genres and personas, such as difficulty or confidence tracking, are better candidates for the model's own state.
- **Binding.** The user's exception, a base model binding tightly to a character in distress, becomes measurable. Tight binding would show as that persona's state taking a large share of the far-future Fisher (M1 at long gaps): the model commits to the character's state and keeps shaping the future around it.
- **Sentiment is not used.** Sentiment readouts are not treated as indicators of welfare for a base model (the user: a base model may well "enjoy" dark text). The method finds whatever state the model actually keeps.
- **Perturbation budget.** Following the animal-welfare practice the user asked for, pre-register and use the minimal perturbation needed for statistical signal ([protocol](08-welfare-protocol-and-exposure-log.md)). M1-M3 need no perturbation. M4-M5 are infinitesimal and computational only. M6 and the finite-size checks use small pushes, logged.

## Claude's predictions (before data)

- Far-future Fisher at long gaps is dominated by *stored* state: few source positions per direction (names, entities, settings, the document's framing tokens), not dense registers.
- The carried state that persists is mostly text structure and register, the variables page 06 already found.
- Regulated variables are registers. Control needs continuous updating, so regulation of stored state, where it exists, shows up at formation (M4) rather than afterwards.
- Retrieval compensation (M5) is partial, consistent with Hydra and self-repair results (~70% restoration in middle layers in GPT-2-scale models; [literature §7](09-literature-reviews.md)).
- Refresh (M6) shows up for entities the text is "about" and not for incidental details.

## Cost and order

- **Scores:** shared with the Fisher instrument. Per-position scores projected onto a few hundred directions are small, so nothing 6144² is stored per position.
- **M4-M5:** one forward-mode tangent per (direction, source position) over a span. Run on a sample of formation spans and retrievals.
- **Contexts:** contexts where stored state is easy to name: character introductions, definitions, lists, numbers to be reused, instructions set early.
- **Order:**
  1. The Fisher instrument ([page 15](15-lens-blind-spot-tests.md)).
  2. M1-M3 from its scores.
  3. M4-M5 on chosen spans.
  4. M6 with small pushes.

## Open decisions (the user's)

1. Which context types to use for formation spans and stored variables.
2. Named directions only, or also the unsupervised long-gap eigenproblem from the start.
3. Whether page 06's plan-B setup should get a stored-state arm: a push at one position, not a sustained push at every position.
