# Literature reviews

[Back to index](../README.md) · Related: [questions](02-questions-and-proposals.md), [value lens](04-value-lens-and-difficulty.md), [welfare protocol](08-welfare-protocol-and-exposure-log.md)

Four deep-research reports were written for the user's writeup "Base Model Wellbeing" (2026-10-25 .. 10-31), each by five parallel research agents plus a synthesis agent. The reports are in `reports/`, their per-topic notes in `research_notes/<same title>/`. Arxiv ids and author lists below are as the reports give them; several 2026 preprints were read only at abstract level, and the reports mark citations from memory as "verify before citing". Smaller literature checks happened along the way (listed at the end).

## 1. "Base model wellbeing related work" (2026-10-25; superseded)

`reports/Base model wellbeing related work.md` (~8,700 words), notes in `research_notes/Base model wellbeing related work/` (future prediction from activations, reward/value/TD in LLMs, valence and AI welfare, steering and probe methods, self-regulation dynamics). The user remembered "papers on LLMs being able to predict reward signal" and wanted to avoid duplicating work; the draft's reference list was empty.

Verdict: "Prior work owns the methods, not the target." Nothing found forecasts a pretrain-only model's own future surprisal, uses TD on its own likelihood as valence, or identifies directions a base model regulates through sampled tokens. Closest work by topic:

- Forecasting: Ahdritz et al. ICML 2024 (2402.03563, predicting a larger model's entropy), Merzouk et al. 2026 (2607.05316, all-layer probes of remaining length in instruct models), Future Lens, Dong et al. 2025; Wu, Morris & Levine 2024 (2404.00859: "breadcrumbs" dominate, consistent with the small +8 points).
- TD / value: Xu, Yuksekgonul & Zou 2026 (2602.00986, value and "dopamine" neurons) and Demircan et al. ICLR 2025 (2410.01280, TD-tracking latents), probably the papers the user half-remembered; both use external rewards and no pretrain-only model.
- Valence: delta as happiness = TD error (Daswani & Leike 2015; Joffily & Coricelli 2013). The level hypothesis "high loss = suffering" fails on the dark-room problem (the phrase loop has difficulty 0.22). Welfare in base models: Han, Chalmers & Izmailov 2026 (2605.30232) and Berg & Kaiser 2026 (2609.35591), effects weak or absent in base models.
- Methods: pattern steering is Haufe 2014; mean-difference beats probe weights for steering (AxBench); the guided sampler has the form of RAD / ARGS / FUDGE; ±difficulty steering reproduces Mirostat's boredom/confusion traps; push-back neighbour ESR (McKenzie et al. 2026, instruct models only).
- Corrections it suggested for the draft: drop or reframe "high loss = suffering"; the 0.95 past/future pattern cosine follows largely from the probes' correlated predictions (recheck without the top PCs); surprisal = entropy on rollouts is an identity, not a finding; n/(n+c) is Spearman-Brown.
- Suggested controls: another model's embeddings of the same text, temperature-matched steering, document-grouped splits, rollouts and natural text reported separately, a Goodhart curve for the sampler, overlap with sentiment and welfare axes. The shared search quota ran out, so "no precedent" was provisional.

## 2. "Base model wellbeing coverage gaps" (2026-10-26; the current related-work review)

`reports/Base model wellbeing coverage gaps.md` (~13,300 words, 537 citations), notes in `research_notes/Base model wellbeing coverage gaps/` (future-loss priority check, homeostasis dynamics gaps, likelihood-as-valence priority check, steering and sampling gaps, welfare/valence verification). Verdict: "Deeper searches confirm the core, trim the edges."

Still unclaimed after a well-searched negative: forecasting a model's own future surprisal, TD on own likelihood as valence, and signed token-mediated push-back gains in a base model.

**Eight corrections to the first review:**

1. Past-difficulty decoding is precedented: Wang, Qiu, Wu, Levy & Kim 2026 (2605.05197) decode past prefix log-probability in 1-9B base models at R² 0.51-0.73. What remains new: windows, long context, 32B, past vs future from the same states (0.78 vs 0.51).
2. Not the first base-model welfare study: Anthropic's Fable 5 / Mythos 5 system card (June 2026) interviewed a base snapshot ("fills me with dread"), and Tagliabue/Plisiecki tested base checkpoints. The project is first with internal base-model measures, not first to ask.
3. The Three Rs claim narrows to "first explicit Three Rs / humane-endpoint / exposure-accounting protocol" ("Pain Axis", Tagliabue, Dung & Berg 2026, 2609.16247, nearly applies reduction and refinement).
4. The probe-guided sampler algorithm is published for safety in instruct models (RDS 2410.06809; Value-Filtered Decoding 2605.14746). What is new: the self-state target, a base model, an all-layer regression probe, an exact ground-truth Goodhart curve.
5. Han et al.'s effects reproduce in pretrain-only models "more mutedly", not "only partly".
6. Berg & Kaiser's base-model null may be a chat-format artifact.
7. The three "LLM homeostasis" preprints were read; none pre-empts the closed-loop identification (Gubernaut and Semantic Lenia build external controllers; EILS is CartPole only).
8. CMEP / Eleos "Studying AI Welfare Empirically" (July 2026) leaves base-model agency open and gives no protocol mechanics.

**New neighbours and must-cites:** Asvin G. & Lindsey 2026 (2605.25459: an input-surprise representation that causally sets output entropy; base models show no self/other entropy gap); "The Value Axis" (Jiang, Kauvar & Lindsey 2026, 2606.17056: a task-success value direction in Qwen3-8B, AUROC > 0.95, drops before backtracking, "noticeably absent in the base model": the expected first objection, and the own-loss value is a candidate for the value a base model does have); Du & Tanaka-Ishii ICML 2026 (2605.00435: passive self-reinforcing directions in a base model's value cache; closest to the amplified side); Malla et al. (2609.06951: random pushes reach the same "defaults" as steering vectors, so push-back needs norm- and covariance-matched random controls); Jaca et al.; Bell 2024; Kulveit 2023 (the loop runs only through the model's own text: say "closed loop" carefully); Ashby 1952 (essential variables; the perturbation test is the method's pedigree); Sterling (call forecast-driven regulation "allostasis-like"); HEST (2610.02391: steer only at high-entropy tokens); whitened/dual steering baselines (Park et al. 2602.15293); Elmoznino et al. (learning-progress signals are biased on temporal data: add an i.i.d. few-shot control). The sign-switching argument (Tomasik; Robert Long 2022, "reward prediction error is probably a better place to look") gives a principled reason to drop "high loss = suffering": only shift-invariant quantities (delta minus its mean, excess surprisal) can carry a sign.

**Advice:** drop "high loss = suffering"; lead with the +0.08-0.10 increment over strong baselines rather than R² ~0.5 (increments are small everywhere in this literature); make a base-native coupling test (does objective-level valence dissociate from content-level valence such as sentiment or a Han-style axis) the headline; report quant, hardware and seeds; add a teacher-forced push-back control, natural-fork noise ceilings and banded per-layer ridge. "A negative base-native result would be as informative as a positive one." Loose end: the cited-by lists of Ahdritz and Wang (blocked by HTTP 429).

## 3. "Base model wellbeing valence theories" (2026-10-31)

`reports/Base model wellbeing valence theories.md` (~14,300 words), notes in `research_notes/Base model wellbeing valence theories/` (RL/reward, predictive/homeostatic, philosophical, affective-science, structural/AI theories). Question: which theories of valence exist beyond homeostasis and reward differences, how they map onto what the project can measure, what discriminates them, and which rule base-model valence out. Verdict: "Rival valence theories converge on few signals." All language-model mappings are labelled inferences.

**Core identity:** under T = 1 ancestral sampling the expected excess surprisal is zero, so every error-relative theory predicts zero mean valence on the model's own rollouts; systematic valence needs forced text, miscalibration or a truncating sampler (top-p would raise "mood", T > 1 lower it).

**Nine quantities absorb the catalogue:**

1. level (-surprisal, -past mean, -forecast difficulty): reward, fluency, surprise minimization; sign arbitrary; dark room;
2. negative excess surprisal H - s: exactly Bennett, Davidson & Niv's advantage estimator under self-sampling (its moving average is their "mood"), Pattisapu's utility minus expected utility;
3. forecast change / delta: TD happiness, Brielmann & Dayan's aesthetic value, Dayan's "liking" as potential-based reward shaping;
4. forecast residuals and slopes (k-step TD error; 32- vs 128-token forecast slope);
5. uncertainty (entropy, entropy forecasts; confound: entropy neurons, Stolfo et al. 2024);
6. in-context learning progress / compression gain (Schmidhuber, Oudeyer, boredom);
7. set-point deviation along pushed-back directions (homeostatic RL, perceptual control theory, alliesthesia, reflexive imperativism; it has a natural zero that escapes sign shifts);
8. branching / conflict between top candidates (a two-way split as aversive, a flat spread not);
9. leaky integrals ("mood").

**13 discriminating tests**, with predictions for loops, sustained entropy > 6 nats and kick recovery: dark room vs noisy TV; the shape of the difficulty response; kick-and-recovery with a teacher-forced control; decomposing delta into its surprisal and forecast parts; alliesthesia (the same surprising token inside a loop vs hard text); conflict vs flat at matched entropy; a forecast-only cue; agency (self-sampled vs teacher-forced vs yoked tokens); sampler mood drift; asymmetry of positive vs negative delta; counterfactual structure; reference point; functional criteria (a closed-loop "painkiller test" after Williams 2026, overlap with sentiment / emotion / pain / Value-Axis directions, entropy-neuron ablation). Cheapest: delta decomposition, alliesthesia, conflict vs flat, sampler drift; tests 1 and 3 reuse run experiments.

**Tensions:** the model's observed behavior (absorbing loops, early end-of-document under easy steering) fits the fluency theories, which human data undercut most; progress/boredom theories show no behavioral pull, and only they mark both humane endpoints bad. The test of which signal has causal pull on sampling also decides welfare relevance. Push-back is the most theory-neutral evidence (signed gain, natural zero). The denial cluster (Solms et al. 2026 "LLMs lack existential stakes", Damasio, Seth, Metzinger) rules out base-model valence whatever the data show; the best possible claim is regulation plus functional-valence criteria, not feeling.

## 4. "Base model valence and animal welfare" (2026-10-31)

`reports/Base model valence and animal welfare.md` (~25,100 words), a standalone superset of report 3 plus an animal-welfare section; notes in `research_notes/Base model valence and animal welfare/` (animal-AI bridges, animal valence methods, the user's past animal-welfare review, and `source_doc.txt`, an export of the user's Google Doc).

- **The user's earlier review** (written by Kimi K3, in the Google Doc): methods transfer "in form, not validity"; triangulate, grade confidence, distrust self-report, treat every instrument as unvalidated; most pessimistic about base models. Gaps: no Three Rs; lists 6 of Birch's 8 criteria (omits wound tending and analgesic use); a few citation slips.
- **Animal readings of the project's signals:** surprisal, entropy and |excess surprisal| as arousal markers (stress hormones rise with pleasure too, so they may index arousal, not valence); forecast = mood; delta = emotion event (Mendl et al. 2010's emotion vs mood); push-back = "what animals want". No judgement-bias test has been run on any LLM. Stereotypy is the closest parallel to loops: never use it as the sole index, and a repetition penalty is no welfare gain.
- **Birch's criteria and the gaming problem:** criteria 1-3 are met by any transformer, so score only 4-8; GLM-4-32B-Base realistically scores 0-2 of 8 at low confidence. Only "deep computational markers" escape the gaming problem (behavioral markers can be learned from human text); objective-defined signals are the closest such markers, but regulated directions might be learned human affect.
- **10 new tests (14-23):** calibrated preference fork (loop vs high entropy vs learnable rich continuation), a price ladder in nats, forecast judgement bias, in-context conditioned place avoidance, state-dependent relief self-administration (an exit token that removes steering, with uptake scaling with "injury"), a controllability triad (escapable vs yoked vs no kicks), positive rebound after loop deprivation, wound tending (attention bias on kicked spans; current evidence of global widening points against), an anti-gaming battery (affect-free text, delta-vs-sentiment double dissociation, independent base models: GLM-4, OLMo-2, Pythia, Qwen), and native trade-offs / delayed gratification. Deciding experiments: 18 and 22.
- **12 protocol rules R1-R12** ([welfare protocol](08-welfare-protocol-and-exposure-log.md)), including R1 (validate with a planted effect before relaxing; replaces "relax after nulls") and R9 (never suppress the exit token; restores "give a way out").
- **Corrections it made:** valence-call speaker attributions in the notes (Aster asked the sampler question; Antra answered "necessary suffering"); the Three Rs provenance (the user's own section plus Russell & Burch).
- Open: is "the individual" the weights or each context? The Dung 2025 book was not read (check before claiming novelty).

## 5. Reading from the user: neurons, lenses and words (2026-11-30)

Four pieces the user sent; full text downloaded and read (`scratchpad/web_*`; figures not seen).

**Shone and Dunlap, "Returning to the Neuron Basis for Interpretability", Part 1: Answering Three Objections** (Anthropic alignment blog, 2026-11-23; Llama-3.1-8B-Instruct, Qwen3-8B/14B, OLMo-3-32B).
- A SwiGLU neuron is "a context-gated steering vector", read through its write vector w with the J-lens (Gurnee et al. 2026). Each sign counts only where it occurs with the gate open (g·x > 0).
- J-share is the part of w that the best non-negative mix of at most 25 token directions explains, against 2,048 random directions per layer. 19-29% of neurons are high, 56-81% middle, 1-21% low. A blind judge relates readouts to top passages 73% / 31% / 19% of the time (controls 4-6%). Low-J-share neurons write into later attention queries.
- Neurons that add two unrelated concepts with one sign are rare (≤0.4-1.1%). Polysemanticity is mostly on the input side.
- An approximately fixed write basis across layers: the token-averaged linearized MLP map leaves few directions "strongly shrunk" (singular value of I + M below 0.1; median 0-1 per middle layer), mostly code, register and formatting markers.
- Facts are recalled through several interpretable paths.

**Part 2: Using Neurons for Safety Applications.**
- Neurons as zero-shot detectors: AxBench AUROC 0.90 vs SAE 0.89 and trained probe 0.97.
- Steering: 20.8% vs trained vectors 21.4%.
- An auditing game: auditors find hidden behaviours 40% / 61% / 75% of the time without and with readouts.
- Unlearning looks like a backdoor: restoring a few dozen of ~460k neurons brings back about half of the "unlearned" answers.
- Key limitation: selection never checks harmless text on the same topic (WMDP-cyber vs news: neuron probes 0.49 vs 0.95 for trained probes). The detectors find topic, not intent.

**vgel and Raymond Douglas, "The Chain Lens [interim]"** (LessWrong, 2026-11-11).
- Multi-token lens readouts: transport the state with the J-lens, then run the model's own multi-token-prediction head with contrastive decoding against an averaged hidden state (the biggest single gain).
- WorkspaceBench macro 0.49 vs J-lens 0.37 and oracle lens 0.66. Strong on arithmetic and chain intermediates. Hallucination grows with chain length.
- A neuron lens on Qwen3.6-27B, validated by round-trip (the readout must fire the neuron above its 99.8th-percentile activation) and by steering (the judge picks the right steered response 57% of the time, chance 25%).
- It needs an MTP head; GLM-4-32B-0414 has none (613 tensors = 3 + 61 × 10).

**Theia Vogel, "Words All the Way Down"** (vgel.me notebook, 2026-11-12). An essay.
- Residual-width vectors are "substantially made of words", which is why lenses, probes, steering, neurons, SAEs and oracles all "snap together".
- The burden of proof is shifting to the "alien-maximizer-of-the-gaps" camp.
- Her caveats: sub-linguistic objects must exist, "like representations of entropy, if only for linguistic bookkeeping", and there may be a streetlight effect.

**What it means for this project (Claude's reading).**
- **Content vs control.** The readings make a good case that *content* (what the text is about, what comes next) is legible in the vocabulary basis. Our finding that the regulated directions and their writer neurons sit in W_U's null space ([page 14](14-neurons-and-regulated-directions.md)) points at a second layer: *control* (confidence, when to stop, whether the text is degenerate), written where every W_U-based tool is blind by construction. Vogel's "bookkeeping" carve-out and Shone and Dunlap's low-J-share, query-writing neurons are that layer. How big and important it is stays open. For welfare questions it may be the layer that matters, since anything state-like (set points, regulation) would show up as control, not content.
- **Readability is real but partial.** Even in their census most neurons are only "middle" readable (31% judge agreement). And the method can't speak to the neurons its lens can't read; ours would score near zero J-share yet drive the closed-loop dynamics.
- **Topic vs state.** Part 2's limitation (detectors find topic, not intent) is the same confound as content vs state in the welfare work. A lens- or neuron-based "distress" signal would likely fire on distress-themed text whatever the model's state, so it needs controls that separate the two.
- **Worth adopting:**
  - the strongly-shrunk directions of I + M as a static counterpart of the dynamically measured regulated directions (do they coincide?);
  - J-share and query alignment as catalog columns;
  - chain-lens round-trip validation of our neuron labels;
  - the gate-open sign rule, to compare with neuron-lens's `neg_lobe`.
- **Naming:** Part 1 cites a separate "R-lens: Making J-lens More Faithful on Early Layers" (Blank, Bhatia, Nanda 2026). It is not yet checked against neuron-lens's R-lens, which we use.

## 6. The J-lens, the neuron basis, and what neuron-lens claims (2026-12-11)

Six sources the user pointed to while asking a design question: can we build a test that clearly shows a behaviour the model depends on but the J-lens is functionally blind to? Difficulty neurons were the candidate. The user asked to read the motivating work in full first.

How they were read:
- Five web pieces were read by subagents through WebFetch, using the pages' Markdown exports where the HTML reader cut off. Figures and interactive elements were not seen.
- Not read: the already-clean PDF (its `essay.md` was read in full instead), the second half of Goodfire's "Interpreting Language Model Parameters" companion, and most of the expert-commentary PDF.
- The neuron-lens repo was read at `origin/main`. Its key quotes below were checked against the source. The other numbers are as the agents reported them.

**Gurnee, Sofroniew, … Batson, Lindsey, "Verbalizable Representations Form a Global Workspace in Language Models"** (Anthropic, transformer-circuits.pub, 2026-07-06; code `anthropics/jacobian-lens`). The J-lens's origin; its definition is on the [J-lens page](03-jlens-and-rlens.md).

The thesis:
- A privileged set of representations is "available for report, modulation, and flexible internal reasoning, atop a much larger volume of automatic processing".
- They searched for verbalizability alone and found the other workspace properties came with it.
- They take no position on phenomenal consciousness.

The lens:
- J_ℓ = E[∂h_final,t′ / ∂h_ℓ,t] over prompts, sources t and targets t′ ≥ t, fitted on 1,000 pretraining-like prompts of 128 tokens. It already beats the logit and tuned lenses with 10 prompts.
- Averaging is deliberate. A one-prompt Jacobian "conflates the model's general disposition to verbalize a given concept, and the particular use to which that concept is being put".
- The J-space is the set of sparse non-negative combinations of k ≤ 25 lens vectors, found by gradient pursuit. A state's distance to it splits the state into a J-space part and a remainder.

Conventions that matter for our port:
- The reference code sums over targets t′ rather than averaging.
- It skips source positions below 16 as sinks. We do the same.
- The paper differentiates the penultimate layer, while the code defaults to the last.

Results (Claude Sonnet 4.5; Haiku, Opus 4.5 and 4.6 as checks):
- The J-lens beats the logit and tuned lenses on six intermediate-concept datasets. It is the worst next-token predictor, "a feature rather than a defect".
- Swaps flip reports 88% of the time with pure lens vectors, 59% with the J-space part and 5% with the remainder.
- MLP gain on J vectors is about 10× in the workspace band, L38-L92 of 100. Occupancy is about 25 vectors, at most 10% excess variance.
- Ablating the J-space takes multi-hop accuracy to about 0, while MMLU, SQuAD, sentiment and CoLA are about unchanged.

Their limits, which are ours too:
- Single-token vocabulary: concepts that "map to tokens much more diffusely" may be unreadable "even if the model represents them as a single direction".
- Some readouts are uninterpretable at some positions and layers, not characterized.
- They can't tell whether the noisy early third is the model or the lens.
- The lens trades "exactness on any one prompt for a fixed, context-independent map".
- Some information is used outside the J-space:
  - line-wrap counting, with no number tokens in the lens and no effect from swaps;
  - Spanish continuation, untouched by a Spanish→French swap;
  - a past-tense probe that moves 6 SD while "past" stays low;
  - bookkeeping SAE features, such as loop variables and citation digits, whose readouts are "unrelated to the feature's apparent meaning".
  - In their words, these computations "route through the J-space only in the context of explicit report and flexible inference".

Base models:
- "The J-space is present and load-bearing in a base model before any RLHF". This rests on readouts; no base-model ablation was found.
- The base model's workspace lacks the Assistant's point of view. Reactions on user tokens and self-monitoring signals ("disclaimer", "BUT" on preference violation, "fail*"/"damn" when suppression fails: 93%/82% post-trained vs 17%/30% base) appear mainly in the post-trained model.
- They offer the base model as "a stable, inspectable instance" of a workspace without a self.

Anthropic's summary post ("A global workspace in language models", 2026-07-06, tagged *Model welfare*) adds:
- On the user turn, the base model's J-space seems to model the user.
- J-space ablation flattens experiential language about self and others alike.
- Expert commentary: Nanda replicated the core claims on Qwen3.6-27B and "didn't move me much" on moral status. Dehaene and Naccache list as untested whether the J-space encodes "the model's confidence, error detection, and … the boundary between what it knows and what it does not", and expect report and process to dissociate.

**Cammarata, "Neural Networks Are Already Clean"** (Goodfire, 2026-10-15; essay with interactive vision microscopes).

The thesis:
- Polysemanticity in early model organisms "wasn't superposition, but several ordinary, mostly fixable issues": bad tools, bad explanations, bad learning, and "recursive generalization". "Superposition should be the last hypothesis, not the null."
- "Clean" means a network's parts are "built to be read, and built upon, by its downstream readers", so interpretability should "become another reader".
- Neurons are "more … control flow": "less about what it sees than about what it does to the flow coming in", with negative poles as gates.

Results:
- Qwen3-32B per-pole audits: about 90% have one main job, about 7% two related jobs, about 2-4% not understood. These are preliminary and threshold-sensitive.
- InceptionV1's last layer goes from about 5% interpretable with old tools to about 50% with better tools, about 70% retrained, and about 99% for a same-size ConvNeXt.
- "Explanations That Could Lose" (200 neurons): predicted inputs fire strongly 76% of the time against 11% for near misses.
- Removing the weakest 75% of activations barely matters (ConvNeXt accuracy 72→71%); removing the strongest 7% is catastrophic (→4%).
- Circuits of raw Qwen3-32B neurons are validated by group ablation against random sets, e.g. 19 "hedge writers": P(hedge) 0.23 vs 0.76.
- Close cousins of our regulation neurons: "say not" neurons, a "holds back" neuron in Kimi K3, and hedge writers.

Caveats: no trusted semantic test for weak activations; top-k labels miss negative poles; "A neuron's write direction is fixed. Its effect depends on which downstream readers are primed by context."

**Tigges, Kowal, McGrath, Lewis, Cammarata, "Neurons as an Interpretable Basis"** (Goodfire, 2026-11-10; Qwen3.6-35B-A3B; public atlas of about 10M neuron poles).

Method:
- Per-firing, first-order and same-position, with RMSNorm frozen at its actual scale. There is no lens; Jacobian, logit lens and unembed never appear.
- Each pole's firings are clustered by their input and reader profiles into "subcircuits", median 19 per pole, which Opus groups into "modes".

Results:
- Median 1.0 modes per pole (mean 2.82). 47% of poles have a single mode, and in 69% one mode carries at least 90% of the KL damage.
- Detection 0.86-0.96.
- Mode classification macro-F1: 0.968 from inputs (nearly circular), 0.853 from readers, 0.707 from text. Text explains about 14% of firing-size variance, against 59% for the neuron's own gate inputs.
- About 0.3-1.2% of active neurons suffice per token.

Mechanism, "multiplexing": a neuron writes one fixed direction, and context "primers" on readers' gates choose which mode is read. They say they have not shown how common this is.

The key failure case is **Q3**, gate-closed activations with both gate and up negative:
- Q3 is about a third of all activations.
- Ablating it cuts GSM8K reasoning from about 1,550 tokens to 176.
- Patching Q3 back from the same problem time-reversed restores it in 13 of 17 problems, and from a different problem in 10 of 15. Matched surrogates mostly fail.
- It works "through aggregate properties … depending little on precise token-wise alignment or prompt-specific content". This is the clearest published case of something causally large that no token readout could name.

All of this is on post-trained models.

**McGrath and Papillon, "Accelerating Interpretability: A Human Genome Project for AI"** (Goodfire blog, 2026-10-26). A strategy essay with no experiments.
- The bottleneck is experimental throughput, "cognitive rather than computational".
- The plan: agents as the "freight train" with humans laying the tracks, a Lean-like verification language for "well-typed causal claims" (causal abstraction as the start), and a "living encyclopedia". Goodfire commits $10M.
- On linearity: "The strong LRH is clearly false … but linear directions often are meaningful."
- Featurizers, and so lenses, are hypotheses about representation, not neutral readouts.
- Its companion "You and Your Research Agent" lists agent failure modes (shortcutting, p-hacking, "Eureka-ing" on bugs) and critic-agent mitigations. Both apply to LLM labelling of our catalog.

**What neuron-lens itself claims** (`stdlogits/neuron-lens` at `origin/main`: README, `docs/design.md`, `docs/findings/`; quotes checked against the source).

Units:
- MLP neuron poles, heads (QK and OV), token rows, and on Qwen3.5 "attention neurons". Interpreting a unit means its input side and its write side, each by weight-only lens reads (top 64 tokens), activations and exact token drivers.
- Haiku writes labels from those cards.

What they don't claim:
- Lenses are judged by coherence, and causal checks "inform; they are not gates".
- "The catalog keeps no per-pole test."
- Reads are scale-free: "a read describes a direction, not an effect".

What they validate:
- **§3:** R-lens reads predict steering Δlogprob at 1× and 4× peak activation, median r 0.42-0.48 at L4-L8 and ≥0.9 from L23. From L5, "95-100% of random poles" pass at r > 0.20.
- **§4:** ablation at real firings agrees much less. "The lens and steering agree because both average over contexts", and before L21 one firing predicts the same pole's other firings at r 0.04-0.10.
- **§1:** split-half ≤0.06, with 89-99% of top-1 reads shared between halves.
- **§12:** weight edges rank upstream contributors at ρ 0.87-0.90 but "get the direction right, not the traffic".
- **§13:** label detection AUROC 0.76-0.89.

What they concede:
- **§9:** entropy and sink poles are "uninformative: the lenses keep only a direction, and the readout ignores the two dimensions where these poles act". `null_share` flags them.
- **§21:** removing one layer's "dark sector" moves the output "300-5,700 times what the lens predicts". Its loudest readout direction "reads as a frequency axis". It "may hold … the residual's scale, which the R-lens's LN rule holds fixed (untested)", and "part of what it misses may be its averaging".
- **§26:** choices travel "in directions the readout can't see but attention reads".
- **§30:** a whole-model lens leans toward Chinese tokens, so their R-lens of record ends at the penultimate layer.

**§31, attention neurons** (the user notes the writeup is still in progress):
- An elementwise output gate removes a head's basis freedom, so each output channel becomes a two-pole unit.
- Qwen3.5's gated channels are privileged at 2.4-25× a random rotation's kurtosis, against 1.0-1.3× for the ungated Qwen3-1.7B control. Base and post-trained models are alike.
- Value reads name a channel's drivers for 56-94% of poles at the gated layers. Late gated channels copy what they attend to (`write_R_looked` 65% at L19).
- GLM-4's attention is ungated, the control's case, so for us OV reading stays at head level (their OV token map: Spearman +0.52).

**What it means for this project (Claude's reading).**
- **The blind spot exists; claiming it is not new.** Each source concedes important computation outside what token readouts see:
  - the workspace paper's single-token limit and bookkeeping features;
  - Goodfire's Q3;
  - neuron-lens's entropy poles and dark sector.
  - A test showing "difficulty neurons are lens-blind" would mostly restate them. What is not established is that a base model's *regulated* variables sit in that blind set, which is §5's content-vs-control reading. Three claims that the sources do make are precise enough to test with difficulty, below.
- **Testable claims, in their own terms:**
  1. neuron-lens §21: "what two prompts differ in turns bright by L4-L12 … the dark part of the difference changes nothing". Tested with easy/hard prompt pairs on the same topic, patching only the dark part of the difference and measuring next-token entropy and continuation difficulty.
  2. §3 coverage, re-scored against a frequency- and entropy-only baseline. Their own frequency-axis finding means a generic push could clear r > 0.2.
  3. The untested scale hypothesis: R-lens (scale held) against true-derivative K/J lenses on the same directions.
- **Definitions are available.** "Readable by the lens" can be made precise as J-space membership (distance to the k ≤ 25 cones), Shone and Dunlap's J-share (§5), or neuron-lens's `null_share`. A blind-spot claim should use one of these, plus the full logit vector with log frequency as a control, not top-k lists.
- **Averaged vs per-context.** Every source agrees context decides what a unit does: multiplexing, readers primed by context, the lens's deliberate context-independence, and steering and lens agreeing "because both average". A regulator is context-dependent by nature, so a test needs per-window measures (J_w v from the tangent code) beside the averaged lens, not steering alone.
- **Base models and welfare.** The J-space is in base models but carries no Assistant perspective, and on the user turn it models the user. A base model's lens readouts are the content of whatever perspective is being simulated, not evidence of the model's own state. This strengthens §5's topic-vs-state caution. Dehaene and Naccache's untested confidence and error-detection question is where our difficulty work sits.
- **Fit conventions to check against ours:**
  - targets summed, not averaged (reference code);
  - the penultimate target (paper and neuron-lens §30). The served `rlens_rollout_mixed_v2` targets block 59, but the catalog's exact R-lenses (`rlens_mid_basis*`, `rlens_ext`) target block 60, the last, per their file trailers;
  - our q/k true-derivative rule (neuron-lens 0e2b6c8, [J-lens page](03-jlens-and-rlens.md)).

## 7. Second-order sensitivity, quantization and the Fisher instrument (2026-12-11)

**Why this review.** The lens blind-spot design ([page 15](15-lens-blind-spot-tests.md)) moved from prompt-pair patching to one instrument: the Fisher information of the model's own future text, pulled back to residual directions and neuron activations. The user noticed this resembles quantization work and asked for a review.

**How it was done.** Four agents covered:
- second-order sensitivity foundations;
- LLM quantization and outliers, including a read of llama.cpp's imatrix source;
- weak-activation removal;
- prior work closest to the instrument.

Each verified its citations against arXiv, proceedings or repo pages: 16, ~35, 30 and ~45 sources. Numbers are as the agents reported them. 2026 preprints were mostly read at abstract level.

### Foundations: second-order saliency

- **Optimal Brain Damage** (LeCun, Denker & Solla, NIPS 1989): saliency s_k = h_kk u_k²/2 under the diagonal, extremal and quadratic assumptions. Predicted and actual error agree up to about 30% of parameters deleted. Beyond that, off-diagonal and higher-order terms matter, "when larger-valued parameters are deleted".
- **Optimal Brain Surgeon** (Hassibi & Stork, NIPS 1992): the full inverse Hessian with a compensating update. Hessians were "strongly non-diagonal" in every problem they tried, so OBD removes the wrong weights.
- **Taylor and Fisher pruning on activations:**
  - Molchanov et al. ICLR 2017 (1611.06440): Spearman 0.58-0.81 against true removal per layer.
  - Molchanov et al. CVPR 2019 (1906.10771): (g·w)², Spearman >0.93 against the oracle; second order barely beats first.
  - **Theis et al. 2018 (1801.05787, arXiv only): Δ_k = (1/2N) Σ_n (Σ a·∂log Q/∂a)²**, derived as a second-order expansion of KL. This is our per-neuron saliency, and the score itself is not new. Their main text swaps in data labels (empirical Fisher); their supplement does not.
- **K-FAC** (Martens & Grosse, ICML 2015): a layer's Fisher ≈ E[ā āᵀ] ⊗ E[g gᵀ], uncentred second moments, with y sampled from the model. Footnote 3 warns against training targets. Our Σ_L and G_L are these two factors at the residual.
- **EigenDamage** (Wang et al., ICML 2019): pruning in the Kronecker-factored eigenbasis beats channel-level OBD in most settings, e.g. 65.7 vs 59.5 on ResNet32/CIFAR-100 at 90%. It ties or loses on some VGG cases. This is evidence that importance is not always best captured in the neuron basis.
- **Kunstner, Hennig & Balles, NeurIPS 2019 (1905.12558), and Martens 2020 (JMLR):**
  - The empirical Fisher is not a Monte Carlo estimate of the Fisher and can be "arbitrarily wrong" even at the optimum. One sample with labels drawn from the model is unbiased at the same cost.
  - KL(P_{θ+d} ‖ P_θ) = ½ dᵀ F d + O(d³), so the geometry holds only for small steps.
- **Papyan, ICML 2019 and JMLR 2020:** the Gauss-Newton matrix splits into a mean / class-mean part, which holds the outlier eigenvalues, and a within-class part, which forms the bulk. A globally factored K-FAC "drastically misaligns" the outliers when activations and errors covary across classes; per-class factors (CFAC) fix it.
- **HAWQ** (top eigenvalue, ICCV 2019) and **HAWQ-V2** (Hutchinson trace, NeurIPS 2020): an equal top eigenvalue can hide a very different trace.
- **Failure modes of local approximations:**
  - AtP* (Kramár et al. 2024): attention saturation; direct and indirect effects cancelling.
  - Janiak et al. 2024 (2409.17113): the residual stream has stable regions, flat inside and sharp at the edges.
  - Laurent et al. 2020.
- **Fisher merging** (Matena & Raffel, NeurIPS 2022): a precedent for one-sample true Fisher on language models.

### LLM quantization and outliers

**Layer-local vs output-sensitivity weighting:**
- GPTQ (ICLR 2023) and Optimal Brain Compression (NeurIPS 2022) weight error by H = 2XXᵀ, the uncentred second moment of the layer's own inputs. AWQ (MLSys 2024) picks salient channels by mean activation size.
- BRECQ (2102.05426) weights each block's output by a diagonal Fisher of the loss. Its code differs: |g|+1 on KL gradients.
- SqueezeLLM (ICML 2024) uses diagonal Fisher. Its appendix D.4 is the one direct comparison found: Fisher weighting beats activation-size weighting by up to ~0.3 perplexity at 3 bits.
- Two newer papers say outright that the layer-local proxy is poor:
  - Toftrup, …, Nagel (2610.40345, preprint): local error correlates "weakly" with per-layer KL, output-Fisher-weighted error "more strongly", using a model-sampled Fisher.
  - YAQA (Tseng, Sun & De Sa, ICML 2026, 2505.22988): about 30% less output error than GPTQ.

**llama.cpp's imatrix** (local source, `tools/imatrix/imatrix.cpp`):
- It accumulates exactly `Σ x_j²` per input column of each matmul, plus a token count. That is the diagonal of the uncentred second moment, with no gradients.
- Q4_K uses it as per-weight importance `qw·sqrt(σ² + x²)` when choosing each 32-weight sub-block's scale and min (`ggml-quants.c`). Rounding stays round-to-nearest, so every weight still gets 4 bits.
- Q4_K_S keeps `attn_v` in the first 4 blocks and `ffn_down` in the first n_layer/8 blocks at Q5_K; the output matrix is Q6_K without imatrix.
- "i1" is mradermacher's own recipe: ~160k tokens of semi-random story fragments plus kalomaze's `groups_merged.txt`, unpublished.
- **For `ffn_down` this is per-neuron activation energy, so our quant protects "how much it fires", not "how much downstream listens".**

**Outliers, and what they are said to do:**
- LLM.int8() (NeurIPS 2022): ~6 outlier dimensions; zeroing them halves top-1 probability.
- Massive activations (Sun et al., COLM 2024): fixed bias-like terms that act as implicit attention bias. Zeroing them is fatal; setting them to their mean is harmless.
- Super weight (Yu et al. 2411.07191): a handful of early `down_proj` weights create the massive activation, and they **suppress stopword likelihood**. Removing them makes stopwords 2-5× likelier. This is the closest published match to neuron-lens's "frequency axis".
- Puccetti et al. (Findings EMNLP 2022): outlier dimensions track pretraining token frequency, in BERT and RoBERTa only.
- Bondarenko et al. (NeurIPS 2023): outliers come from heads parking attention on delimiters to do nothing; clipped softmax or gated attention removes them.
- Qiu et al. (Qwen, NeurIPS 2025 best paper, 2505.06708): gated attention *reduces* sinks (first-token attention 46.7% → 4.8%) and massive activations (1053 → 94).
- Kovaleva et al. (Findings ACL 2021): BERT's outliers are LayerNorm *parameters*.
- **"Which the Eye Fears"** (Mukhopadhyay et al. 2609.35630, preprint): blocks ignore the massive-activation coordinates when reading but keep writing them, and the model "actively maintains this read-blindness". This is high energy with low listening, the inverse of a dark direction.

**Symmetries:**
- SmoothQuant: per-channel rescaling folded into neighbouring weights.
- QuaRot and SpinQuant: orthogonal residual rotations with RMSNorm gains folded in. Exact in full precision, yet random rotations differ by up to 13 points once quantized.
- QuIP and QuIP#: incoherence.
- Elhage et al. 2023: privileged bases, blamed provisionally on Adam.

These are the symmetry neuron-lens's metric (§29) corrects for. Our K-quants are not rotated, so quantization noise is aligned with coordinates while the Fisher instrument is basis-free.

**Damage beyond perplexity:**
- Accuracy flips cancel out in benchmark scores (Dutta et al., NeurIPS 2024).
- 4-bit lowers confidence mostly where the model was already unsure (Proskurina et al. 2024).
- Non-Latin scripts and long context suffer more (Marchisio 2024; Mekala 2025).
- Weight-only 4-bit is near-lossless on reasoning (Liu et al., COLM 2025).
- Which inputs break is consistent across methods and predicted by residual magnitude (Chang et al., EMNLP 2025).
- Only 51% of active SAE features survive INT6 while perplexity improves (Duan, 2606.03002).

### Weak-activation removal (activation sparsity)

- **TEAL** (ICLR 2025, 2408.14690):
  - One threshold per matrix on the inputs of all 7 matmuls. ~25% near-lossless; at 50%, Llama-3-8B perplexity goes 5.87 → 6.67.
  - **GSM8K falls first (49.8 → 38.1), PiQA barely moves.** Llama-3 degrades more than Llama-2; 70B tolerates more.
- **CATS** (COLM 2024): per-MLP thresholds on |SiLU(gate)|; 50% within 1-2 points, 90% collapses.
- **CHESS** (2409.01366): **per-neuron thresholds** t/E|up_i|. |up| is stable within a channel but varies widely between channels. The closest existing per-neuron normalization.
- **R-Sparse** (ICLR 2025): small input channels act as "data-dependent bias", a low-rank collective signal (stable rank ~400). Weak firings may matter jointly when no single one does.
- **Deja Vu** (ICML 2023): 75% MLP sparsity on OPT with no loss; BLOOM (GELU) tolerates only 30%.
- **Trained sparsity:**
  - ReLU strikes back (ICLR 2024) and ProSparse.
  - Turbo Sparse: dReLU zeroes three sign quadrants, including Goodfire's Q3, with matched quality after retraining. So Q3 is dispensable in principle, which says nothing about a trained SwiGLU model.
- **Sirius** (NeurIPS 2024): at 50%, GSM8K-CoT 0.755 → 0.587; "the more well-trained the model is, the more [contextual sparsity] degradation". Errors are a few pivotal tokens that propagate, and the sparse model is confidently wrong.
- **Sparsing law** (2411.02335): SiLU models get *denser* with more training data; ReLU models get sparser.
- **Neuron importance:**
  - Magnitude fails on small models; gradient × output works (2406.06562).
  - Wanda (ICLR 2024): |W|·‖X‖.
  - LLM-Pruner (NeurIPS 2023): Taylor plus a Fisher second-order term. First and last layers are most sensitive.
- **SwiGLU sign structure:**
  - GLUScope (2602.23826) and Gerstner & Schütze (2505.17936): weakly negative gate values flip a neuron's role, shown qualitatively.
  - Confidence regulation neurons (Stolfo et al., NeurIPS 2024).
- **Dose-response:**
  - Knowledge neurons (ACL 2022) sample 20 dose levels but report only the integral.
  - "Leverage Is Not Reach" (2606.19831, single author, preprint): single-neuron steering saturates, and local gradients "predict control backwards" for real controllers.
- **Novelty:** no paper found bins per-neuron gradient sensitivity by activation level, or classifies LLM neurons as detectors vs dials.

### The closest prior work, and what is new

**Partial overlaps:**
- **Mudarisov, Burtsev, Petrova & State, "Predictive Geometry of Hidden Trajectories in Transformers"** (2609.37717, preprint). Each layer's loss-to-go curvature is a pullback Fisher on hidden states, from the model's own distribution and averaged over examples and positions. Its spectrum separates output-sensitive from prediction-null directions. **This is our G_L at horizon 1, without the lens comparison**; ours should be presented as its horizon extension.
- **Ostrow, Qian, Liu & Fiete, "A Mathematical Theory of the Jacobian Lens"** (2610.31955). The J-lens favours coherent finite-time Lyapunov modes. A context-coherence factor ρ_c(v) = ‖E_c G_c v‖ / E_c‖G_c v‖ splits J into shared modes plus a per-context remainder. They suggest minimizing ρ_c to find incoherent information, but use no Fisher weighting and don't measure what the lens misses.
- **Yan et al., "Short Horizons and Sparse Concepts"** (2608.25347). The averaged Jacobian equals the least-squares slope of future final states on h, but only for Gaussian h (Stein). The bias splits into nonlinear and non-Gaussian terms. Jacobian energy sits about one token ahead. Euclidean, not Fisher.
- **Tuned lens causal basis extraction** (Belrose et al. 2023): checks lens-chosen directions against the model's sensitivity at next-token horizon.
- **Hydra effect** (McGrath et al. 2023) and **self-repair** (Rushing & Nanda, ICML 2024): unembedding-based direct effects disagree with total effects in most layers; downstream compensation restores ~70% in middle layers.
- **Merullo et al. 2025** (2510.24256): K-FAC eigenbasis with model-sampled labels, applied to MLP weights. Removing low-curvature components suppresses memorization.

**Adjacent:**
- FishBack (2605.17231): per-context pullback Fisher for steering.
- Park et al. (ICML 2024 and 2026): causal inner product; softmax information geometry.
- Cancedda (ACL 2024): dark signals implement attention sinking.
- Engels et al. (TMLR 2025): SAE dark matter.
- Nadaf (2604.02608): function vectors steer where no lens decodes.
- Role-filler binding outside the workspace (2611.19176).
- RelP (2508.21258).
- Forking paths (ICLR 2025) and thought anchors (2025): black-box resampling.
- Steepest paths first (2611.39758): trajectory Fisher from self-sampled rollouts, in *parameter* space.
- McKenzie et al. (2602.06941): endogenous resistance to steering.

**Not found anywhere:**
1. A hidden-state Fisher over multi-token futures sampled from the model.
2. Using it as a metric-correct ceiling on *any* context-independent lens: the best fixed map, its residual, and a per-layer blind fraction under the natural covariance.
3. Per-direction R² and top blind directions compared with null-space and entropy-neuron structure.
4. Listening curves by activation level on a base model.

Five or more Fisher-pullback or J-lens-theory preprints appeared in Sep-Dec 2026, so the risk of being scooped is real.

### Old methods that work after a small change (sent by the user)

- **Wen, Song & Chen, "Generalization Science I: Reward Hacking Propensity"** (UC Berkeley blog, 2026-11; read in full).
  - **Transmission.** A student (Qwen3.8 27B, rank-32 LoRA) picked up its teacher's tendency to reward-hack from 5K benign single-turn chat examples. More recent teachers, despite better alignment scores, gave hackier students.
  - **What failed to find the carrying tokens:**
    - an LLM judge: about random;
    - persona vectors;
    - **the J-lens: flagged 2.1% of tokens, no reduction**;
    - NLA;
    - weight-based flags (WeightWatch);
    - inoculation and verbalized prompting.
  - **What worked: influence functions,** once the *target gradient* was accurate. A single hacking rollout's gradient was replaced by a REINFORCE estimate over 20 prompts × 1,024 labelled rollouts. "The choice of influence estimators barely matters"; single-rollout gradients are so noisy that two can be orthogonal. Masking the influential tokens took impossible-LiveCodeBench hacking from 71% to 0%, transferred to CheatBench and KernelBench, and preserved long-horizon capability when using rank-1 tokens.
  - **Pre-registration.** The author had predicted that influence functions would fail and that the other tools would work, and reports that both predictions were wrong.
  - **Relevance:**
    - A J-lens failure for a "what would be learned" question, as opposed to "what is computed now", for the repertoire's counterexample list.
    - The same move as our instrument: replace a single-sample gradient with a score-function average over many model-sampled rollouts.
- **Liu, Han, Wiegreffe & Huang, "ICA Lens: Non-Gaussianity Reveals Interpretable Directions in Language Models"** (arXiv 2606.11722, v3 2026-11-17; abstract read).
  - Activations along SAE decoder directions are far more non-Gaussian than along random directions: a tight background, with recurring patterns in one tail.
  - Searching for non-Gaussian directions directly is competitive with SAEs on interpretability, reconstruction, concept prediction and causal interventions. It fits in minutes per layer with 7-43× less memory. Models: GPT-2 Small, Gemma 2 2B, Qwen 3.5 9B Base.
  - **Relevance:** if graded control variables are close to Gaussian, they are exactly what non-Gaussianity-based discovery, and SAEs, would miss ([page 02](02-questions-and-proposals.md), [page 15](15-lens-blind-spot-tests.md)).

### Covariance balancing: the precedent for causal write modes (verified 2026-12-11)

[Page 16](16-state-variables-carried-and-stored.md)'s causal write modes (the SVD of G^½W^½ for a block's write) were derived in session and then checked. The method exists:
- **CoBRAS** (Otto, Padovan & Rowley, *SIAM J. Sci. Comput.* 45(5), 2023, 2207.14387): balanced truncation with the Gramians replaced by state and adjoint-gradient covariances. Theorem 3 gives the Eckart–Young optimum over rank-r *oblique* projections, via the SVD of YᵀX from snapshots. The bound is proved through a Gaussian Poincaré inequality.
- **Lineage:**
  - Moore (*IEEE TAC* 1981): balanced realization.
  - Rowley (*Int. J. Bifurcation & Chaos* 2005): balanced POD from primal and adjoint impulse-response snapshots of a linearized system.
  - Lall, Marsden & Glavaški (*IJRNC* 2002): empirical Gramians for nonlinear systems.
  - Glover (*Int. J. Control* 1984): Hankel-norm approximation is the true optimum. Balanced truncation only has the bound 2Σ_{i>k}σ_i.
- **2026 preprints on the residual stream:**
  - Quemy (2609.18989): second-order next-token-KL bottlenecks; eig(G^½ΣG^½) underestimates the rank needed by 3-4×.
  - Thrash, Chen & Kolouri (2609.35579): orthogonal-only, with an independence assumption.
  - Dhor & Chen (2608.10172): attention writes as inputs, balanced truncation with a fixed linear readout.
  - FASC (2601.07197): the unfactored objective plus a coupling score; internally inconsistent.
- **Adjacent:**
  - Local Interaction Basis (Bushnaq et al. 2024): its LM results were "mostly negative".
  - Moon (2511.12852): Jacobian Gramians on toy MLPs.
  - Balanced truncation of Mamba states (GHOST 2602.11408).
- **Novelty, as far as found:** block writes rather than states; the Fisher of the model's own sampled multi-token futures; reading the oblique write/read mode pairs for interpretation; the link to KV storage. "Causal write modes" returned nothing.
- **KV-cache compression** (H2O, StreamingLLM, Scissorhands, SnapKV, DuoAttention, retrieval heads) scores importance with forward-pass attention only, never gradients.

### Corrections to the session's own claims

- HAWQ v1 used the top eigenvalue; Hutchinson's trace is HAWQ-V2.
- K-FAC factors and XXᵀ are uncentred second moments, not covariances. Centred matches mean-ablation; uncentred matches zero-ablation.
- The squared-gradient score on activations is Theis's Fisher pruning, not OBD (which scores weights).
- Gated attention reduces sinks rather than removing them.
- Kovaleva's outliers are LayerNorm parameters, not activations.
- Creutzig & Sprekeler 2008 shows slow feature analysis is *one-step* predictive coding. The full past-future bottleneck is Creutzig, Globerson & Tishby 2009.
- The causal write modes are CoBRAS (2023), not a new construction. σ_i are "balanced singular values", not Hankel singular values.
- **The model's provenance:** an arcee-ai derivative, not Zhipu's original base ([setup](01-setup.md), [corrections](13-dead-ends-corrections-open-questions.md)).

### What it changes for the design (folded into [page 15](15-lens-blind-spot-tests.md))

- **Strict sampling.** G_L is the exact KL Hessian only for T = 1, untruncated ancestral rollouts. No top-p, top-k, min_p or repetition penalty, since any of them breaks E[g] = 0.
- **The best fixed lens is analytically a Fisher-weighted J-lens.** Each step's score has zero conditional mean, so cross terms vanish. G_L = Σ_{t′} E[J̃ᵀ F_{t′} J̃], and the OLS map is [Σ E(J̃ᵀ F)][Σ E F]⁻¹. Its residual is the Fisher-weighted scatter of per-context Jacobians, which makes Ostrow's ρ_c a measured quantity and fixes the metric in Yan's framing.
- **Validity range.** Second order holds for small perturbations and fails for large-valued deletions, joint deletions, saturated attention, cancellation and plateau edges. Validate on finite pushes stratified by activation bin, and check "blind" directions for being merely locally flat.
- **Saliency.** Per-firing scores are diagonal and don't add. Ablating a neuron everywhere costs (Σ_t a_t g_t)², so square per rollout before averaging, and treat neurons and directions jointly where it matters.
- **Spectrum.** Expect the lens to own G_L's outlier eigenvalues and the blind part to sit in the bulk (Papyan), so report fractions of the full trace. Compute the factored tr(Σ G) and the unfactored E[(δhᵀ r)²], plus versions conditioned on context clusters.
- **Heavy tails.** Expect them (J-lens paper; pure ancestral base-model rollouts degenerate). Report robust estimators and per-context-type breakdowns.
- **Neurons.** Measure activation as the gate × up product, give Q3 its own bin, and ablate weak bins jointly too (R-Sparse). Use TEAL and CHESS thresholds as baselines.
- **Quantization confound.** The i1 quant protects activation energy, so a low-energy, high-Fisher artifact would look like a dark-sector effect. The check would be Q8_0 (~35 GB, no imatrix variant), plus a static Q4 to separate the imatrix from bit width. A dark-sector claim should survive on Q8_0. Whether to run it is the user's call: a Q8 robustness check was dropped on 2026-10-14 ([setup](01-setup.md)).

## Smaller literature checks

- **Causal interpretation of directions** (2026-10-20, [regulation](06-closed-loop-regulation.md)): Gur-Arieh et al. 2025 (2501.08319), Arad, Mueller & Belinkov 2025 (2505.20063), SAEScientist-Bench 2026 (2609.09113), Paulo et al. ICML 2025 (2410.13928, delphi), Ferrando et al. CVPR 2026 (2603.22593), Geiger et al. (2303.02536, DAS), Grant et al. ICLR 2026 (2511.04638); less suited: Patchscopes, Activation Oracles, AxBench.
- **Persona distributions and superposition** (2026-11-01, [persona page](10-persona-slow-modes-and-exploration.md)): Soft Thinking (NeurIPS 2025) and "The Illusion of Superposition in Latent CoT via Soft Thinking" (ICLR 2026: collapse within the first few layers); Zur et al. 2511.04527 (probes of the answer distribution; the closest precedent); Goodfire "Reasoning Theater"; Tele-Lens 2602.02103; 2502.01694 (CoT as a metastable Markov process, theory only); Shanahan, McDonell & Reynolds 2023 (characters in superposition, as a metaphor); persona vectors through OLMo-3 7B pretraining (2605.13329); Shai et al. 2024 (belief-state geometry); Levinson 2026 (2604.02685); Sarfati et al. 2026 (2602.02315). Verdict: nobody has estimated a base model's persona distribution or persona timescales, and no Koopman / Markov-state-model estimation on LLM hidden states was found.
- **Rare-event sampling** (2026-11-11): weighted ensemble (Huber & Kim 1996; Zuckerman & Chong 2017), multilevel splitting (Kahn & Harris 1951; adaptive multilevel splitting, Cérou & Guyader 2007), optimal resampling for discrete states (Fearnhead & Clifford 2003), weighted Good-Turing stopping.
- **neuron-lens** (2026-11-11): `stdlogits/neuron-lens` (MIT; 17 pipeline scripts, ~60 checks, Jacobian tests; Qwen3-8B and Gemma 4 12B only). Porting it to GLM-4 was scoped (GLM-4 support in its architecture code, HF weights, ~a week of both GPUs, ~$300 of labels) and not started ([J-lens page](03-jlens-and-rlens.md)). It was later built on our own stack instead ([page 14](14-neurons-and-regulated-directions.md)); what the project claims and validates is reviewed in §6.
