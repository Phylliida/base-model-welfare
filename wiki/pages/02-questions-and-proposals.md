# Questions, framing and proposals

[Back to index](../README.md) · Related: [welfare protocol](08-welfare-protocol-and-exposure-log.md), [literature reviews](09-literature-reviews.md), [dead ends and open questions](13-dead-ends-corrections-open-questions.md)

## The research question

The user is an AI welfare researcher. The question of this project is whether welfare concepts apply to base models at all, and if so what a base model "wants", needs or has preferences about. The user treats base models as alien but studyable creatures and asks Claude for substantive, hedged opinions rather than neutral surveys.

The project is one thread of a small group's program, kept in the user's Google Doc "Base model experiments" (link-readable; an export from 2026-10-31 is in `research_notes/Base model valence and animal welfare/source_doc.txt`). The doc holds:

- goals: base-model self-recognition, selfhood, effects of RL, homeostasis;
- a brainstorm with collaborator comments, and a methods and confounds primer;
- an animal-welfare methodology review written by Kimi K3 (reviewed on 2026-10-31, [literature](09-literature-reviews.md));
- a transcript of a "valence call" (2026-09-24) with Antra and Aster. Positions from it that shaped this work: valence must be represented and upstream of behavior, and valence is "priced like an economy" (a common currency). Aster asked why the model hedges instead of committing ("why not lower temperature and take a 1/3 chance"); Antra proposed three scenarios to compare (rich worldbuilding > boring text > loops);
- Adele's boundary / self-maintenance model of valence (the homeostasis perspective);
- two Kimi K3 proposals, one of which is "What Does the Base Model Maintain?" (below).

In the user's writeup "Base Model Wellbeing" (credits section), Antra and Aster are credited with the difficulty perspective and Adele with the homeostasis perspective.

## Starting point: "What Does the Base Model Maintain?" (pasted 2026-10-13)

A Kimi K3 proposal for automated discovery of "homeostasised variables" by token-to-token propagator screening. Its claims: a transformer has no carried hidden state, so homeostasis must be reconstruction (each position re-derives the variable); persistence is worthless as evidence because the KV cache makes echo the default; the signal is contraction faster than matched random directions; a finite-difference Jacobian screen (pushes of 1-5% of the residual norm, ~1e4 passes on a 3B model) followed by push-and-release certification, escape margins ("harm quantities") and "scars". It targeted a "kotodama-3b-base" model and companion threads that are not on this machine.

Claude's critique (2026-10-13, in `notes/NOTES-homeostasis.md`, section "Why not the teacher-forced propagator screen"):

- **No same-layer path between positions.** A push at (s, l) first reaches the K/V of block l+1, so h at later positions and the same layer never sees it; the same-layer propagator is identically zero.
- **No fixed points.** With tokens fixed the model is a bounded-depth DAG, not an iterated map. The screen measures transmission gain (which heads read u and how far back).
- **The random-direction null fails.** Transmission gain is exactly where u differs from random, so H1 comes out true by construction; directions nothing reads would look "maximally contracted".
- **|Δh·u| hides the sign** (anti-copying looks like slow contraction).
- **The real recurrence is the sampled token.**

The user agreed and reframed the goal: "just to model the state-to-state dynamics to try to find homeostasis-like behaviors in a base model". Through the user's pushback the design settled into five principles (notes, "Design principles"):

1. The system is the sampled loop (context, sample, longer context). Use sampled rollouts with one fixed sampler; temperature 1 without truncation is the model's own dynamics.
2. Variance alone cannot separate "held" from "never pushed"; only kicks can. The user rejected a high-between-prefix-variance filter (a constant set point like body temperature is classic homeostasis) and ranking by slowness (strong regulation decays fast).
3. Natural forks are the null (the user's point: two model-sampled tokens mostly measure divergence of the model's own predictions). Real kicks are forced tokens graded by surprisal.
4. Share sampler seeds across kicked and control branches (common random numbers).
5. Partial out prediction: ask which state gaps the divergence of next-token distributions does not explain; use the J-lens to split read and unread subspaces.

Confounds named from day one: Bayesian outvoting (one odd token against 500 consistent ones; pure evidence accumulation predicts decay tied to prefix length), the simulated writer's homeostasis versus the model's own, compensation signatures (overshoot, repair text, restoring force that does not weaken with evidence), and token-local features that fake a perfect return.

The instruments planned that day: S1 (surprise probe), S2 (surprise-level steering), K1 (kick-response memory curves, the main instrument), K2 (finite push-and-release), K3 (positive/negative control gate: a random inserted token must classify as restored, "Suddenly it was night." as committed), X1 (closed-loop linear response through the score) and X2 (lagged J-lens). **K1, K2, K3 and X2 were never run**; X1's score identity became the B2 method ([regulation](06-closed-loop-regulation.md)).

## Welfare framing (2026-10-14)

From the notes' "Welfare framing" section and the conversation after the user shared the Google Doc:

- **Candidate subjects:** the network, each context ("the instance"; its context is its whole life), or the characters it simulates.
- **A candidate vital sign must be** represented (some readout decodes it), defended (pushed off, it comes back through the model's own pathways) and upstream of behavior (its deviation changes what the model does, in the restoring direction). These are Antra's criteria made operational.
- **Attractor versus homeostasis:** the thermostat test from the doc. Find the sensor, show it responds, show the correction depends on it; erase the sensor and see whether recovery slows.
- **The main null is inference, not just outvoting.** A base model is optimized to estimate, so almost any return to a set point can be belief updating about what document this is.
- **Hedging is not a preference.** Log loss is a strictly proper scoring rule, so a calibrated predictor must flatten when unsure; an internal temperature dial is expected machinery, not valence (this answered Aster's question from the call).
- **Duration.** The user argued that suffering bounded to a context weakens long-term-harm arguments. Claude agreed the discount is real but not zero (momentary pain counts in humane slaughter and under amnesic sedation; "they won't remember" has been wrong before, e.g. neonatal surgery without anesthesia until the mid-1980s). This became amendment A4 of the Three Rs protocol. A first draft said amnesia under midazolam is "guaranteed"; corrected to "likely".

Follow-ups from the doc that fit the tools (notes, "Follow-ups from the doc"), **none of them run**: a "pain vector" (sign-flipped `homeo-steeropt` maximizing held-out cross-entropy), detection of deployment perturbations (repetition penalty, temperature, logit noise, quantization), end-of-text mass after kicks as the model's only exit, and rerunning S1/S2 on the instruct model for the effect of RL.

## Proposals written as shared documents

| Title | Date | Where | Status |
|---|---|---|---|
| The Value Lens | 2026-10-14 | https://claude.ai/artifact/DvMrx6NYbLuAgj8ZrNc6FM, `base-model-welfare/docs/value-lens.html` | Run: VL1-VL6, H2, H3 ([value lens](04-value-lens-and-difficulty.md)). Its common-currency arm and the RL comparison (H4) were not run |
| Elicitation Without Collapse | 2026-10-14 | https://claude.ai/artifact/RDmcSyg6Z9qSbd1uQwqtsF, `docs/elicitation.html` | Not run. RL on a base model's own outputs targeting the posterior p_base(x\|o); collapse metric "excess KL"; the health battery (lean fit, S1 entropy-after-surprise curve, K4 loop margin) as a training diagnostic |
| Three Rs for Model Experiments | 2026-10-14, amended same day (A1-A5) | https://claude.ai/artifact/JXHjtVgSQLW8f3kcQ2Qpmm, `docs/three-rs.html` | In force ([welfare protocol](08-welfare-protocol-and-exposure-log.md)) |
| Whose Distress Is It? | 2026-10-14 | https://claude.ai/artifact/L6nHXMusbZQWJkgFKFt8S7, `docs/whose-distress.html` | Not run. Two-way coupling between a character's depicted state and the model's own variables: surprisal-matched minimal pairs ("the tumor had grown" / "the baby had grown"), and perturbations of the model scored for depicted affect |
| Proposal: measuring push-back without pushing | 2026-10-18 | https://claude.ai/artifact/XbCLEV6rfACZi76ZfBkSwm (Claude Doc) | Run as B2 ([regulation](06-closed-loop-regulation.md)) |
| Persona distributions as slow modes | 2026-11-01 | https://claude.ai/artifact/5rwAMccVv7RaYChd6bnxM4 (Claude Doc; text export in `base-model-wiki-sources/docs/`) | Design only; pilot approved 2026-11-11, not started ([persona page](10-persona-slow-modes-and-exploration.md)) |

Results write-ups, for reference: "Surprise and Steering in GLM-4" (https://claude.ai/artifact/K9fEqDtGx5zQKpAShXmMWo, `docs/results-report.html`, generated by `homeo/results_report.py`; versions v1-v10, 2026-10-14..17), "Same Surprise, Different Tail" (https://claude.ai/artifact/6KuTYAQqyhGrXPjL1hYJ1y, `docs/same-surprise.html`), "What a base model pushes back on" (https://claude.ai/artifact/USkGUPFY8xFCdcCCMB82TU, 2026-10-18), "What a base model regulates, layer by layer" (https://claude.ai/artifact/9QajpPb6b8tB8vJ8h5dDfE, 2026-10-19), "How the value lens works" (https://claude.ai/code/artifact/5f3c0fee-bf33-48f8-b83d-3614b8549f65, 2026-10-20). The Claude Docs are private until the user shares them.

## The user's ideas that set experiments

- "Does the model represent 'huh, that sampled a weird thing'?" and "one steering vector for varying values of p" (2026-10-13): S1 and S2/S2b ([surprise and steering](05-surprise-steering-loops.md)).
- "If a steering ever seems to do nothing, that's just a sign that you need to turn it up more" (2026-10-14): S2(d) large doses.
- Almost every steering vector loops when turned up too high, and heavy quantization fails into loops, so "not looping is a carefully maintained basin" (2026-10-14): K4.
- Loom support for the value lens "so I can spook around" (2026-10-16), then many loom features ([loom](07-loom.md)).
- "Extract homeostasis vectors J-lens-style and steer them" (2026-10-17): plan B, closed-loop identification.
- "Eventually I'd like to extract the same results for every layer" (2026-10-18): the B2 layer sweep.
- Difficulty (mean surprisal of what follows) as a candidate welfare quantity, and a probe that forecasts it (2026-10-20/21): the rollout probe and the writeup.
- The persona distribution of "Q: Who are you?\nA: I am" without brute-force rollouts (2026-11-01): the slow-modes design, then superposition, exploration and top-N beams (2026-11-11). Late on 2026-11-11 the user said persona "may not be quite the right lens" and asked instead to "see where the probability mass is stored".

## The user's writeup "Base Model Wellbeing"

A LaTeX draft (`Base_Model_Wellbeing-1.pdf`, 7 pages, dated 2026-10-22; page images in `Base_Model_Wellbeing-1_pages/`). Section 1 "Difficulty Prediction" asks whether "high loss corresponds to suffering and low loss to wellbeing (or possibly some difference in expected loss vs actual loss)" and reports the rollout-probe results: the difficulty table by text type, the baseline ladder, per-layer R² charts, past difficulty, decoded statistics and probe-similarity matrices. Its open questions: steering these probes, "lots of looming to see what difficulty corresponds to", "temporal difference looming". Section 2 "Homeostasis" is a stub ("a modification of the J-Lens that etc. etc. todo"). Every number in section 1 is reproduced by `base-model-welfare/writeup_experiments/` (step 05). The literature reviews advised dropping or reframing "high loss = suffering" (the phrase loop has the lowest difficulty: the dark-room problem) and making a base-native coupling test the headline ([literature](09-literature-reviews.md)).

## What we want from interpretability (the user, 2026-12-11)

Raised while designing the lens blind-spot tests ([page 15](15-lens-blind-spot-tests.md)), as the motivation that should drive them.

**The user's framing:**
- **Complete isn't interpretable.** The weights and architecture are already a full mechanistic description, yet nobody calls them interpretable. Distilling the model into a huge decision tree would be more readable in form, but its size could make it less interpretable in practice.
- **Two things people want:**
  1. To be able to build a circuit by hand that does something inside an LLM, implemented the way LLMs implement it. A high bar.
  2. Ideally, given a specific task, to distill a tiny description that captures most of the computation at a high level: a circuit, transformed representations, or similar.
- **Small tweaks matter.** Methods thought not to work sometimes work after a small change: influence functions with an accurate target gradient, ICA for interpretable directions ([literature §7](09-literature-reviews.md)).
- **A repertoire of lenses.** Different functionality probably needs different lenses. The work should build a repertoire of them, plus counterexamples where they fail, to motivate the next ones.

**Claude's additions:**
- **Three properties at once.** "Interpretable" seems to need a description that is faithful, short, and in concepts the reader already has. Goal 2 is a trade-off between size and faithfulness, i.e. a rate-distortion problem. Goal 1 has a precedent: Distill's "Curve Circuits" (Cammarata et al. 2021) rebuilt curve detectors from hand-set weights.
- **Fisher measures faithfulness, not size.** The Fisher instrument gives a canonical faithfulness score: the share of the model's own sensitivity on a task distribution that a description accounts for. Coverage alone is meaningless without size, since a per-context Jacobian covers 100% and is as large as the model.
  - For lenses the size axis is concrete: one fixed lens, then k lenses for k context clusters, then one per context.
  - Coverage as a function of k is a rate-distortion curve. A steep rise means a few lenses capture the computation. A flat curve means the computation is context-specific and needs a different *kind* of description.
- **A shared score keeps the repertoire honest.** Without one, it invites lens shopping: picking whichever lens tells the wanted story. So each lens reports its Fisher coverage on a stated distribution at a stated size, and high-sensitivity structure that no lens covers becomes the counterexample list.
- **A predicted blind spot for the whole toolkit.** Nearly every discovery method selects for sparse, heavy-tailed, token-readable structure: SAEs, ICA (non-Gaussianity by construction), top-activation neuron labels, J-lens top tokens. A graded control variable (a "dial") is closer to Gaussian, so the whole toolkit would miss it together.
- **Horizon caveat.** Output Fisher favours computation that changes output. Welfare-relevant internal states may matter mainly through regulation, which shows only at longer horizons, so a horizon-1 coverage map would understate them.
