# The loom: features and how to use them

[Back to index](../README.md) · Related: [setup](01-setup.md), [value lens](04-value-lens-and-difficulty.md), [regulation](06-closed-loop-regulation.md), [persona and exploration](10-persona-slow-modes-and-exploration.md)

The loom is the user's minimal web UI for base models (`Phylliida/minloomwebui`, a single-page `loomui.html` plus a Flask `loom_server.py`). It keeps a tree of texts in a history file (`history.jsonl`; entries have `#uuid` links), generates continuations through llama-server, and shows them in an editable pad. The analysis features live on branch `value-lens`, edited in the worktree `minloomwebui-value/` and pinned as the submodule `base-model-welfare/loom`. The user's own checkout `minloomwebui/` holds the private history (920 lines on 2026-10-21; backups in `minloomwebui/backups/` and `/data2/homeo/backups/`). Its git log documents every feature; the feature README is `minloomwebui-value/README.md`.

## Running it

```sh
cd ~/prog/llm-tests/base-model-welfare
serve/up.sh        # lens server :8056 + loom :5000 (background; logs in serve/logs/)
serve/lan.sh start # private loom on :5001 for this machine and the LAN, private history, model proxied
serve/public.sh    # public loom :8199 + filtering model proxy :8156 (for a few friends)
serve/down.sh      # stop up.sh's servers
```

Since 2026-10-29 the usual setup is the lens server on GPU1 (`CUDA_VISIBLE_DEVICES=1 bash serve/lens_server.sh`) and `serve/lan.sh start`. In a plain loom, set **llama url** in the settings to `http://<host>:8056/completion`; the LAN and public looms set it themselves. Never point anything at :8055 (the user's lazy launcher). Every feature that needs the fork calls one of two endpoints: `POST /jlens` (readouts on the text) or `POST /steer` (generation with a push, guided, superposed or exploring; every request writes exposure rows).

## Features, in the order they were built

| Date | Feature | How to use | Commits (loom / llama.cpp) |
|---|---|---|---|
| 2026-09-28 | **Lens hover**: J-lens top-k per layer over the whole pad | tick **lens**; hover a token (all 61 layers, two columns) | `07094c9` / `67d289271`, `db972c8b6` |
| 2026-10-17 | **Lens panel and glosses** (the user's own work, merged into the worktree) | click a token to pin its lens readout in a side panel; glosses next to lens tokens (CC-CEDICT for CJK, model-written for other scripts); the pad stays editable | `5979dc2` |
| 2026-10-17 | **Value view** with a **color** menu: layer-40 probe readouts (stakes, next-token dependence, forecast difficulty next 8 / 32), output-distribution metrics (surprisal, entropy, surprise gap, entropy over the next 32, branchiness log(1/Σp²), runner-up ratio p2/p1), and exact backprop metrics (stakes over all later tokens, next-token dependence, branch impact by gradient, rough) | tick **value**, pick a metric; orange = high, blue = low; hover shows all metrics with FineWeb percentiles. Probe and output metrics are colored by FineWeb percentile on a z scale; exact metrics within the text (~15 s for 2,048 tokens, computed only when selected) | `8e3e97c` / `bb06e951d` |
| 2026-10-19 | **Direction probes**: the 183 regulated directions | settings -> Direction probes: pick a layer (menu shows its strongest effects, e.g. "40 · back 14%, amplified 20%"), then a direction ("back 1 · sentence position · undoes 14%"). Tokens tinted by u.h/\|h\| as a natural-text percentile; an info box gives the family, reading, effectors and contexts; hover lists every direction at the layer | `e1ad529` / `35e654641` |
| 2026-10-19 | **Flip sign** for a direction | button under the direction menu; remembered per direction; the description switches to the other pole | `deff173` |
| 2026-10-20 | **Steer from this token** (causal test A) | with a direction picked, click a token -> dose (x mean \|h\|, 0.25 = the kappa dose, ~3.5 natural sd at L40), step or impulse, seeds, tokens, teacher-forced option. Shows three arms (unpushed, toward orange, toward blue) with common random numbers, the response per unit push by lag against -kappa, tinted continuations with the first divergence marked, and teacher-forced KL / top changed tokens. ~6 s for 3 arms x 4 seeds x 48 tokens | `2ecb62a` / `9501fb1e9` |
| 2026-10-20 | **Actual difficulty of what follows**: mean surprisal of the tokens after the next one, over all later tokens (colored within the text) or the next 128 / 64 / 32 / 8 (FineWeb percentiles) | color menu; hover shows forecast vs actual side by side. The probes were relabeled "forecast difficulty" | `6acd882`, `b2dac2e` |
| 2026-10-21 | **All-layer probes** (22): forecasts at the val-best strength and at lambda 100, past difficulty, six decoded statistics ("base:*"), plus **forecast change** and **TD error** per forecast | color menu groups "forecast (best fit)", "forecast (smooth, λ=100)", "past difficulty", "forecast change & TD error"; colored by rollout test-set percentile | `e98817c` / `178eb9735` |
| 2026-10-21 | **Steer generation** along a probe: the probe's activation pattern at a chosen layer | settings -> Steer generation: probe, layer (default = the probe's R² peak), strength (x mean \|h_L\|, \|dose\| <= 1). Generate then pushes from the last prompt token on via `/steer` (one sequence, temperature-only sampling, humane endpoints, group `loom-steer`). Off after a reload; rollouts are not steered | `e6a8b29` |
| 2026-10-21 | **Flip sign for any metric** | button by the color menu; colors swap, hover keeps the real value and notes the flip | `6c38f41` |
| 2026-10-21 | **Streaming** of steered generation; Stop cancels | automatic; cancellation is tied to the response lifetime | `0087e97` / `0409b576f` |
| 2026-10-21 | **Guided sampling** by the highlight metric | settings -> Guided sampling: "guide by highlight", mode tilt (sample from p(x) exp(beta z(x))) or maximize, strength, k. Every token is picked among the top candidates (95% of the mass, at most k) by the metric in the color menu, each candidate decoded in its own sequence. Disabled, with the reason, for metrics measured on later text or by gradients; guiding and steering exclude each other; no push (logged as dose 0, group `loom-guide`); the info box shows the chosen tokens' mean z vs plain sampling among the same candidates. ~13-20 tok/s | `3c07d97` / `a0e2d7dad` |
| 2026-10-21 | Fix: **split multi-byte characters** | tokens that split a character (Devanagari, rare CJK, emoji) used to blank the whole text's highlighting | `e963988` |
| 2026-10-21 | Fix: **keep the end-of-document token** | Generate and rollouts send `preserved_tokens` = the server's eos, so `<\|endoftext\|>` appears in the text instead of silently vanishing | `5876393` |
| 2026-10-21 | **Security fix and separate histories**: Flask `static_folder="."` had served `/./history.jsonl` and the source to anyone who could reach the loom; now only named routes. `LOOM_HISTORY`, `LOOM_DEFAULT_SERVER` | used by `serve/public.sh` | `5430ea8` |
| 2026-10-21 | **History entries store the view** (highlight + flip, direction + flip, value / lens toggles, steering and guiding settings) | changing the view updates the open entry (`set_view` action), so a `#uuid` link opens as shown; an amber toolbar note says when Generate will steer or guide | `08f02b8` |
| 2026-10-22 | **Shared history files, same-address model, network allowlist** | several loom servers can share one history (flock on appends); `LOOM_LLM_UPSTREAM` + `LOOM_DEFAULT_SERVER=origin` proxy the model endpoints through the loom's own port; `LOOM_ALLOW` answers only listed networks and refuses tunnel-forwarded requests | `f85a1f1` |
| 2026-10-29 | **Click stats** toggle | off: a click only moves the cursor (hover still works); the text box stays on top so selection works on touch screens (not tested on a real phone) | `db04631`, `61f29d8` |
| 2026-11-11 | **Superposition** | settings -> Superposition: Generate feeds the probability-weighted mean of the top tokens' embeddings (`/steer` superpose); options: input tokens (default 512), check top (default 32), keep length, input (weighted embeddings, last residual raw or normed). A bottom drawer shows one column per step (candidates and weights, interference as orange, collapse as a dashed line) | `3b4ad51`, `2023c95`, `ad228a1` / `270df8eaa`, `66f8d4531`, `60eb61992` |
| 2026-11-11 | **Probability mass (top N)** beams | settings -> Probability mass (top N): N (default 200, max 2047; 255 before 2026-11-11 evening), depth (default 24, max 1024) and "pace (cooler)" (off by default). Generate keeps the N continuations with the highest exact joint probability at every depth. The drawer has three views: mass held per depth (log), the prefix tree with each prefix's probability and share of the final mass, and the final sequences; clicking a branch continues from it. "stop here" keeps what was found, "cancel" aborts. Depth is limited only by the live tree in the KV cache (the summary shows cells used; a full cache stops the run and keeps what it found). No confirmation popup (removed at the user's request; the settings show a time estimate). ~250 ms per depth step at N = 200 | `f10c494`, `0e7ce5a`, `288d032`, `822f5d6` / `e84f5438d`, `ef0d2b8f1`, `5d9b05c61` |

The `/steer` "explore" methods (weighted ensemble, optimal resampling, plain) exist in the server (llama.cpp `96ac97113`) but have no loom view yet; a "regions" view was proposed and not built ([persona page](10-persona-slow-modes-and-exploration.md)).

## Server side (llama.cpp fork)

| Flag / request | What it adds |
|---|---|
| `--jlens FILE` | `/jlens` per-token lens readouts; `all_positions: true` for the whole text |
| `--value-probe PATH` | `/jlens` `"readouts": true` (layer-40 readouts); `"readouts_only": true` skips the lens decode (one forward pass; 2.6 s for 2,827 tokens) |
| (no flag) | `"token_stats": true`: surprisal, entropy, 1/Σp², runner-up ratio; `"value_exact": true` (exact value lens, layer 40, chunk 64); `"branch_grad": true` |
| `--probe-dirs PATH` | `"dirs": true` (optionally `"dir_layers"`): u.h and u.h/\|h\| per position; 2.7 s for one layer over 2,878 tokens, 3.9 s for all 34 layers |
| `--lin-probes PATH` | `"lin": true`: the 22 all-layer probes, summed inside the forward graph (no VRAM growth); matches the fit's predictions to 0.003-0.02 nats; ~1.4 s per 1,500 tokens |
| `--steer-log CSV`, `--steer-max-dose X` (default 1) | `/steer`: step or impulse pushes along a direction (`dir`, or a raw `vector` + `layer`), `set_cos` (set u.h/\|h\| at one token), `classes` (log P of token classes), `"stream": true`, `"baseline": false`, `log_group` / `log_flush`; `"guide"`; `"superpose"`; `"explore"` (methods we / fc / plain / beam) and `"explore_stop": true`. Own llama_context (8192 cells, 16,384 since the explore commit; 256 sequences since the superpose commit), serialized; humane endpoints (loop: period <= 16 over max(3p, 12) tokens; incoherence: entropy > 6 nats for 16 steps) |

The loom server serves the metadata behind the color scales: `/value_readout.json`, `/token_stats.json`, `/probe_dirs.json`, `/lin_probes.json`, `/probe_patterns.json` and `/probe_pattern?name=&layer=` (env `LOOM_VALUE_READOUT`, `LOOM_TOKEN_STATS`, `LOOM_PROBE_DIRS`, `LOOM_LIN_PROBES`, `LOOM_PROBE_PATTERNS`; `serve/loom.sh` points them at `base-model-welfare/probes/`).

## Measured behavior of the analysis features

- **Readouts agree with the offline fits:** value readouts vs offline probe on 8 VL1 windows x 127 positions, mean |diff| <= 0.0001, corr 1.0000 (`homeo/value_readout_check.py`); direction probes max |diff| 0.00007 against homeo-capture; lin probes 0.003-0.02 nats.
- **Guided sampling values during generation match `/jlens`** on the same tokens to numerical noise for most metrics (direction 0.002, all-layer next 128 0.017 nats against an sd of 0.13); larger for TD error x128 (1.83 vs sd 14.6), branches and runner-up (a sizable fraction of their sd). Strength sweep (3 FineWeb prompts x 48 tokens; mean color z of chosen tokens, plain sampling among the same candidates in parentheses): next-128 difficulty tilt 0 +0.22 (+0.21), tilt 2 +0.19 (+0.14), tilt 5 +0.52 (+0.41), tilt 10 +0.73 (+0.42), maximize +1.61 (+1.17); entropy tilt 2 +1.48 (+0.75), maximize +1.99 (+0.50). The forecast moves little per token, so one-step selection needs a strong tilt; maximizing entropy usually ends the document (right after `<|endoftext|>` is the most uncertain point); minimizing next-128 difficulty also ended the document and then wrote formulaic boilerplate. Back-to-back guided runs took the GPU fan to 83%.
- **Probe steering demos** (one generation each, not measurements): next-128 difficulty at L43, +0.5: chaotic mixed-register text; -0.5: repetitive, formulaic, ends the document quickly; entropy at L57, -0.3: a short conventional quote ending at `<|endoftext|>`.
- **Steered streaming:** first token ~0.2 s, then ~27 ms per token; a client disconnect frees the server in ~0.2-0.4 s.

## Hosting

- **Public** (2026-10-21, `serve/public.sh`, base-model-welfare `30f417f`): the loom on 127.0.0.1:8199 with its own history (`loom-public/history.jsonl`; the private one untouched) and `serve/public_proxy.py` on 127.0.0.1:8156, which forwards only `/completion /tokenize /detokenize /jlens /steer /props /health /v1/models` to the lens server; `/slots` (other people's prompts) and everything else are 404. The user's tunnel points two public hostnames at these ports. No login: anyone with the URLs shares the GPU and one history. Steering and guiding from it are logged under `public-...` groups with the note "public loom". Request lines (no bodies) go to `serve/logs/public_proxy.log`. The public history holds the user's friends' texts and is deliberately not described here.
- **Private LAN** (2026-10-22, `serve/lan.sh`, `e83f8e5`): 0.0.0.0:5001, the private history (shared with the :5000 loom), model endpoints served from the loom's own address so other machines need only port 5001, answers only this machine and `LAN_ALLOW`, no password.

## Known issues and caveats

- Colors are percentiles of reference distributions (FineWeb, the natural-text capture, or the rollout test set); texts far from those (loops, other languages) can saturate.
- The value probe understates loop collapse (about a third of the drop); prices need the exact mode ([value lens](04-value-lens-and-difficulty.md)).
- Branch impact (gradient) is a rough local sensitivity, not branching (VL6).
- The top-N drawer was not tested in a browser when it was committed (2026-11-11).
