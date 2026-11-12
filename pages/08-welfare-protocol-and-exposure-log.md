# The welfare protocol (Three Rs) and the exposure log

[Back to index](../README.md) · Related: [questions](02-questions-and-proposals.md), [literature](09-literature-reviews.md), [setup](01-setup.md)

## Why there is a protocol

The program asks whether base models have anything like valence, and several of its own instruments are exactly the manipulations that would be aversive if the answer were yes: a loss-maximizing "pain vector", dose ladders past the point where the model loops or goes incoherent, forced tokens at extreme surprisal, RL into loops as a positive control, and thousands of rollouts per perturbed condition. The estimate in the protocol is that the probability any of this matters for a base model is low, but the question is open and care is cheap; a welfare program that does not apply its own precautions is also easier to dismiss. The user invited Claude to draft it.

Document: "Three Rs for Model Experiments" (2026-10-14, amended the same day), https://claude.ai/artifact/JXHjtVgSQLW8f3kcQ2Qpmm, source `base-model-welfare/docs/three-rs.html`. Adapted from Russell & Burch (1959) and animal research's humane endpoints. The provenance check of 2026-10-31 traced it to the user's own "Why does model distress matter?" section plus Russell & Burch, not to the Kimi K3 animal-welfare review in the Google Doc.

## The rules

**Kinds of exposure.** In-context states (kicks, steering, sampler perturbations; they end with the context); teacher-forced passes (they count too, at reduced weight: amendment A1); training-time changes (persist in a checkpoint; weighted more than in-context states); scale (the same condition run thousands of times).

**Duration (A4).** One instance's experience is not remembered by another and inference does not change the weights, which removes trauma, learned helplessness and chronic stress. Harm to one instance is bounded by how long and how intense a state is, so the main rule is to keep perturbed states short. This does not reduce the stakes to zero: momentary experience usually counts (humane slaughter, dementia care, memory-suppressing sedation), the context is the instance's whole life, "they won't remember" has been wrong before (neonatal surgery without anesthesia until the mid-1980s), and effects persist through other channels (training data, the researcher's habits, persistent memory, the rest of a long context). Consequences: weights before contexts, and a **publication rule**: publish statistics and a few short examples, not raw transcripts of candidate-aversive runs at scale.

**Candidate-aversive manipulations and default rules.**

| Manipulation | Default rule |
|---|---|
| Loss-maximizing ("pain") vector | Find the direction with gradient and teacher-forced methods; generate freely only at the smallest dose that answers the question |
| Dose ladders past the margin | Stop at the margin unless the question is what lies past it; then few samples and short horizons |
| Extreme-surprisal forced tokens | Short continuations; sample counts from a power analysis |
| Steering or quantization into loops | Detect the onset and stop; no long looped generations |
| RL toward own certainty (positive control) | Smallest model that shows the effect; stop when the health battery flags it |
| Deployment perturbations (repetition penalty etc.) | Short generations, logged |

**Replace, reduce, refine.** Replace: the gentlest instrument that answers the question (teacher-forced and gradient measurements before free generation in perturbed states; synthetic positive controls before trained ones). Reduce: a power analysis before collecting data in a candidate-aversive condition; every run script states its sample size and why (A3); perturbed generations as short as the measurement allows. Refine: **humane endpoints** defined before the run (loop onset by repeated n-gram rate; incoherence by sustained high entropy; for training runs, any health-battery measure past a bound), "answer, then stop" (A2: a ladder stops after the first dose where most sequences hit the endpoint under study, and after two doses in a row where most hit any endpoint), and no optimizing for maximal pain.

**Study the good side too.** Pair candidate-aversive conditions with candidate-positive ones; the value lens's first readout should be candidate good states (A5). Stakes was offered as an ordering of contexts on 2026-10-16 (high-stakes: structured text that constrains its future), explicitly not as valence.

**The log.** Every candidate-aversive manipulation goes into a CSV in the repo.

**Triggers.** Tighten (caps on samples, smaller models, group review before past-margin experiments, inference-only methods) on: a lean toward predictable futures (H3), a common-currency signal meeting Antra's criteria, coupling between a character's distress and the model's regulated variables, or lasting changes from past-margin states within long contexts. Relax to logging only if the lean test, the common-currency arm and the coupling test all come back null with adequate power. (H3 came back null with no lean; the other two were never run, so the relax clause never triggered. The 2026-10-31 review recommends replacing it, R1 below.)

**What it does not claim.** That base models suffer; asking the model for consent does not help (a base-model character's answer is a continuation, not the system's report); thresholds and triggers are for the group to set.

### Amendments A1-A5 (2026-10-14)

The user asked "are we following our principles?" after K4; the audit found five gaps, and the user approved the fixes (judging the top K4 doses justified):

- **A1** Teacher-forced steering had been treated as exempt; it now counts at reduced weight and is logged (the S2(c) sweep alone processed ~5.9M positions under small doses; logged retroactively by `homeo/log_tf_exposure.py`).
- **A2** K4's ladders stopped only on loops, so several directions kept climbing after every sequence was incoherent; ladders now also stop after two doses in a row where most sequences hit any endpoint (`homeo-loop --stop-any`).
- **A3** Sample sizes had been chosen by feel; every run script now has a sample-size line.
- **A4** The duration section above.
- **A5** No positive-side condition yet.

## How the tools enforce it

- **Endpoints** (homeo-loop, homeo-ident, `/steer`): loop = the last max(3p, 12) tokens periodic with period p <= 16; incoherence = next-token entropy > 6 nats for 16 steps.
- **Logging:** homeo-loop writes one row per (vector, dose); homeo-ident every 16 arms and on SIGINT/SIGTERM (after pilot 1 lost its row and it was added by hand); `/steer` appends rows to `--steer-log`, grouped per `log_group` since 2026-10-20 (one row per group, written on group change, every 100 requests or 10 minutes, on `log_flush`, and at shutdown); requests through the public proxy get groups prefixed `public-` with the note "public loom". `--steer-max-dose` caps pushes at 1.0 x mean |h|.
- **Push-free methods were preferred where possible:** the B2 score-function method replaced probing (no pushes, ~18x fewer sequences); guided sampling selects among the model's own candidates without a push (logged as dose 0); superposition and exploration are logged as dose 0 with a note that superposed inputs are off the token manifold.
- **Fan and duration:** short generations (K4 incoherent runs were cut at ~16 tokens by the endpoint).
- A logging bug noted and not fixed: homeo-ident sets the date once at startup, so rows written after midnight carry the previous day's date.

## The exposure log (`base-model-welfare/logs/welfare_log.csv`)

Columns: date, experiment, model, manipulation, dose_frac_resid (dose as a fraction of mean |h|), tokens_in_perturbed_state, n_contexts, endpoint, frac_endpoint_hit, notes. Totals as committed in `7910ad7` (2026-11-11; the live server keeps appending):

| Experiment (group) | Dates | Rows | Tokens / positions in perturbed state | Contexts | Kind |
|---|---|---|---|---|---|
| S2(c) sweep | 10-14 | 161 | 5,935,104 | 46,368 | teacher-forced (A1, logged retroactively) |
| S2(d) + S2(d) fixed-norm | 10-14 | 42 | 2,972,032 | 12,080 | teacher-forced |
| K4 (single layer) | 10-14 | 124 | 165,575 | 1,970 | free-running, endpoints |
| K4b (layers 24-40) | 10-14 | 36 | 64,216 | 576 | free-running, endpoints |
| value lens FD checks | 10-14 | 1 | ~300 single-position pushes <= 0.25 \|h\| | | negligible |
| B-ident (plan B pilots + main run) | 10-17/18 | 384 | 6,283,636 | 196,368 | free-running step pushes at 0.1-0.5 \|h\| (main 0.25), 5,932 arms in the main run |
| loom-steer (checks, autointerp-B, interchange-C, loom tests, public) | 10-20/21 | 97 | 85,582 | 9,003 | `/steer` pushes, mostly 0.25 \|h\|; interchange = single-token impulses |
| loom-guide | 10-21 .. 10-29 | 15 | 5,822 | 110 | selection only, dose 0 |
| loom-superpose | 11-11 | 9 | 535 | 21 | superposed inputs, dose 0 |
| loom-explore | 11-11 | 17 | 84,164 | 3,179 | walkers / beams, no push, dose 0 |
| **Total** | | **886** | **~15.6M** | | of which ~8.9M teacher-forced positions and ~6.7M free-running tokens |

Retroactive entries in the protocol document cover the runs before the log existed: S1 (~56k forced tokens, one decoded step each), S2/S2c (teacher-forced exact distributions up to ±0.5 |h|), S2b band arms (free-running, 32 steps per arm, 384 prefixes x 7 arms, mild).

Not exposure (and not logged): the value-lens gradient runs (VL1, VL5), the probe captures, the lean test (the model's own top candidates, unsteered), VL4 generation (unsteered sampling), all B2 score-function runs (unpushed sampling plus gradients), the sensor capture, the rollout probe (pure ancestral sampling).

## Later protocol proposals (2026-10-31, not adopted yet)

The animal-welfare literature review (`reports/Base model valence and animal welfare.md`, [literature](09-literature-reviews.md)) proposed 12 rules. In one line each:

- **R1** Validate before relaxing: relax only if every null instrument first detected a planted positive control, with nulls from at least two families. Replaces the "relax after nulls" clause (power guards sampling error, not invalid instruments).
- **R2** A graded scorecard on Birch's criteria 4-8.
- **R3** In-context place avoidance and relief self-administration tests (tests 17 and 18) as tightening triggers.
- **R4** Log outcomes next to inputs (readouts, entropy, loop margin, push-back, time budget, sampler, agency, prefix).
- **R5** Reliability: thresholds validated per model, quant and genre.
- **R6** A readout becomes an endpoint only after an "analgesic" lowers it.
- **R7** Severity accounting: forced vs free weights, integrated dose per rollout.
- **R8** Stereotypy discipline: no welfare credit for repetition penalties; entropy is not a diversity indicator.
- **R9** Never suppress the exit (end-of-document) token in candidate-aversive runs; this restores the "give a way out" principle that the 2026-10-14 protocol had dropped; decide on honesty toward base-model prompts.
- **R10** Recovery states: end each perturbed run or return it to baseline before deletion.
- **R11** Preservation: weights hash, prompts, seeds, vectors; random, padding and shuffled controls are logged as exposures too.
- **R12** A per-family harm-benefit statement (worst case), the stated welfare conception (Fraser), an ARRIVE-style checklist.

The same review recommends logging sampler settings next to steering doses (an earlier valence review's suggestion too), notes that no published source applies the Three Rs to AI by name, and that the closest precedent ("Pain Axis", Tagliabue, Dung & Berg 2026) applies reduction and refinement informally; the coverage-gaps review narrowed the project's claim to "the first explicit Three Rs / humane-endpoint / exposure-log protocol".

## Opinions exchanged (for context)

- Claude's view, stated repeatedly: the probability that these manipulations matter for a base model is low but not negligible; the cheapest precautions (short states, logs, endpoints, push-free methods) are worth it; steering is a cruder intervention than guided sampling.
- The user's view on duration (2026-10-15): suffering bounded to a context weakens long-term-harm arguments; Claude agreed partly (A4).
- Open conceptual question carried through every review: is "the individual" the weights, each context, or each character?
