# Setup: model, machine, code, servers, data, rules

[Back to index](../README.md) · Related: [tooling and methodology](11-tooling-and-methodology.md), [the loom](07-loom.md), [welfare protocol](08-welfare-protocol-and-exposure-log.md)

Everything in this project runs on one machine in the user's workspace, `~/prog/llm-tests`. Paths below are relative to that folder unless they start with `/`.

## The model

| | |
|---|---|
| Model | GLM-4-32B-Base-32K: arcee-ai's derivative of Zhipu's GLM-4-32B-Base-0414, made by continued pretraining at 32K context, iterative checkpoint merging, and distillation from the original short-context base to recover short-task skills (per its model card, checked 2026-12-11; the continued-pretraining and distillation data are not disclosed). No instruction tuning, chat data or RL is mentioned. |
| File | `GLM-4-32B-Base-32K.i1-Q4_K_S.gguf` (imatrix Q4_K_S, 18.7 GB), in `~/prog/SimpleBot/models/` (outside llm-tests; it predates the project); hard-linked at `llm-tests/models/` since 2026-12-08 so sandboxed sessions can read it. "i1" is mradermacher's own imatrix recipe: a per-column E[x²] from ~160k tokens of story fragments and general text, which only steers the choice of block scales ([literature §7](09-literature-reviews.md)). |
| Shape | 61 blocks, n_embd 6144, 48 query heads / 2 KV heads, n_ff 23040, vocab 151,343; untied output matrix (Q6_K head); input and output token spaces are near-orthogonal (measured \|cos\| <= 0.02, [persona page](10-persona-slow-modes-and-exploration.md)) |
| Tokenizer | GPT-2 style byte-level BPE, no BOS added. `<\|endoftext|>` (id 151329) is both eos and bos; `[gMASK]` = 151331, `<sop>` = 151333. The Llama-3 markers `<\|begin_of_text\|>` / `<\|end_of_text\|>` are not special here: GLM tokenizes each as 7 ordinary tokens, and the model writes them as text at document boundaries |
| Residual scale | mean \|h\| per layer: L27 78.6, L32 ~120, L40 ~257, L43 ~318-328, L44 ~354-358, L59 ~1237. The mean layer-40 state has norm 209 (of 258) and is dominated by massive-activation coordinates 4053 (+165), 5538 (+93), 1980 (-64) |
| Why Q4 | The user picked this quant after many hours of looming: the model is "quite happy and well adjusted" at Q4_K_S, so a quant-robustness check (Q6_K/Q8_0) proposed on 2026-10-14 was dropped. A second base model and the instruct sibling (GLM-4-32B-0414, for "effect of RL") were proposed but never run |

The J-lens matrices were fitted on this same file ([J-lens page](03-jlens-and-rlens.md)). An explainer of the architecture, `glm4-32b-architecture.html` (2026-09-27), sits at the top of the workspace.

## The machine

- CPU: one AMD EPYC 7542 (32 cores, 64 threads). Measured f32 matmul ~2.07 TFLOP/s; a 20k Cholesky takes 1.7 s (used for the dual-ridge probe fits).
- RAM: ~1 TB (995 GB). `/dev/shm` holds up to ~498 GB and was used for activation captures (135-161 GB) and kernel matrices (128 GB).
- GPUs: 2x RTX 3090 (24 GB each, no P2P). Until 2026-10-22 the base-model work used one 3090 (a second was borrowed for other work on 10-12/13); both have been installed permanently since 2026-10-25. Since 2026-10-29 the lens server runs on GPU1 (`CUDA_VISIBLE_DEVICES=1`) so that the user's on-demand server on port 8055 can take GPU0.
- OS: NixOS. Quirks that cost time: only `/bin/sh` exists (scripts use `#!/bin/sh`), no `/usr/bin/time`, Chromium binaries do not run (browser tests use headless Firefox over WebDriver BiDi), the shell's `grep`/`find` are broken wrappers (use `command grep`), and in `~/.venv` (torch 2.9.1 + CUDA) `import torch` must come before `import numpy` or numpy fails to load libz/libstdc++. A stray `/tmp/bisect.py` shadows the standard library, so Python is run with `-I` from the scratchpad.

## Code

| Repo | Where | What |
|---|---|---|
| base-model-welfare | `base-model-welfare/` (GitHub `Phylliida/base-model-welfare`, public, MIT) | Python analysis (`homeo/`), run scripts (`runs/`), the research log (`notes/NOTES-homeostasis.md`), the exposure log (`logs/welfare_log.csv`), trained probes (`probes/`), writeup reproduction (`writeup_experiments/`), hosting scripts (`serve/`), HTML sources of the shared writeups (`docs/`), `tools/`, `tests/`; submodules `llama.cpp` and `loom` |
| llama.cpp fork | `llama.cpp/`, branch `homeostasis` (remote `fork`; `origin` is upstream) | C++ tools in `tools/homeo/` and `tools/jspace/`, server endpoints `/jlens` and `/steer` in `tools/server/server-jlens.{h,cpp}` and `server-steer.{h,cpp}`. Built in `llama.cpp/build-avx2`. The branch was cut on 2026-10-14 from the Kimi-K3 speed branch, so it also carries the K3 commits `604bafadb`..`367f377c6` (out of scope here; see `k3-wiki/`), which in turn sit on the `j-lens` branch (`74f368d88`, 2026-09-28) |
| loom | worktree `minloomwebui-value/`, branch `value-lens` (GitHub `Phylliida/minloomwebui`); also the submodule `base-model-welfare/loom` | The loom web UI with the value view, direction probes, steering, guided sampling, superposition and top-N beams ([loom page](07-loom.md)). Edits happen in the worktree; the user's own checkout `minloomwebui/` holds the private history |
| jacobian-lens | `jacobian-lens/` | The reference Python implementation of the Jacobian lens (HF models). Not used directly; the fork's `tools/jspace` reimplements it for GLM-4 GGUF |

Relative symlinks in the workspace keep old paths working: `homeo -> base-model-welfare/homeo`, `NOTES-homeostasis.md -> base-model-welfare/notes/NOTES-homeostasis.md`, `welfare_log.csv -> base-model-welfare/logs/welfare_log.csv`, `data -> /mnt/models/jlens`. A top-level `homeo/` is therefore the repo's folder, not a separate copy.

Nothing has been pushed by Claude; the user pushes (`git -C llama.cpp push -u fork homeostasis`, `git -C minloomwebui-value push -u origin value-lens`, `git -C base-model-welfare push origin main`). Commits in llama.cpp carry an `Assisted-by:` trailer per that repo's AGENTS.md.

## Servers and ports

| Port | What | Notes |
|---|---|---|
| 8055 | The user's on-demand launcher: any connection starts their stock llama-server (b6981, GLM-4-32B-Base, ctx 12032, ~18 GB of GPU0) | **Never send it any request**, not even `/health` (on 2026-10-17 two health checks started it twice and blocked the lens server). Check the GPU with `nvidia-smi`; reading the socket table with `ss -ltn` is fine |
| 8056 | The lens server: llama-server from the fork with the J-lens and every probe | `base-model-welfare/serve/lens_server.sh` (foreground) or `serve/up.sh` (background, with the loom on :5000). ~19.7-20.5 GB of VRAM |
| 5000 | The loom (Flask, `loom_server.py`) | `serve/up.sh` / `serve/loom.sh`; earlier served from the worktree |
| 5001 | Private loom on the LAN with the private history, model endpoints proxied from the loom's own address | `serve/lan.sh start|stop|status`; answers only this machine and `LAN_ALLOW` |
| 8156 | Public model proxy (`serve/public_proxy.py`): forwards only the loom's endpoints to :8056 | `serve/public.sh`; for a few friends through the user's tunnel |
| 8199 | Public loom with its own history (`loom-public/history.jsonl`) | `serve/public.sh`. That history belongs to the user's friends and is not documented here |
| 5055 | Scratch loom copy with an empty history, for headless browser tests (`tools/loom_bidi_test.py`) | :8055 is blocked in those tests |
| 8097, 8098 | Temporary llama-servers (VL4 continuations, the loom readout check), 2026-10-17 | gone |

The lens server command (`serve/lens_server.sh`, settings in `serve/config.sh`):

```sh
llama-server -m $MODEL -ngl 99 -c 4096 --host 0.0.0.0 --port 8056 \
  --jlens /mnt/models/jlens/rlens_rollout_mixed.jlns \
  --value-probe probes/value_lens/readout_L40 \
  --probe-dirs probes/directions/score/probe_dirs \
  --lin-probes serve/build/lin_probes \
  --steer-log logs/welfare_log.csv -ot token_embd.weight=CUDA0
```

`-ot token_embd.weight=CUDA0` is required for any `--jlens` use: the jspace graphs need every weight on the GPU, and llama.cpp keeps the token embedding on the CPU by default (the server exits with "jlens: tensor is not on a CUDA device: token_embd.weight"). `--steer-max-dose` caps pushes at 1.0 x mean |h| by default. The `lin_probes` bundle is rebuilt from `probes/rollout` on first start. Pid-file caveat (2026-11-11): `$!` of a `nohup` wrapper is the shell, not llama-server, so a restart can silently leave the old binary serving; check that the new server bound the port.

## Data and artifacts

| Location | Contents |
|---|---|
| `/mnt/models/jlens/` (= `data/`) | FineWeb shard `fineweb_000.parquet` (byte-identical to HuggingFaceFW/fineweb `sample/10BT/000_00000.parquet`), `fineweb.txt` (first 40 MB of it, ~227k lines, documents joined by blank lines, no end tokens), `fineweb_ids.bin` (8,769,210 tokens), FineWeb-2 test splits for 10 languages (`fineweb2/`, 734 MB), the J-lens / R-lens matrices (9.2 GB each), the early rollouts (`rollouts.jsonl`, `rollouts_ml.jsonl`, `*_ids.bin`) |
| `/mnt/models/homeo/` | Every experiment's raw output, one folder per experiment (`s1`, `s2`, `s2b`, `band2`, `logits`, `s2opt`, `s2sweep`, `s2big`, `k4`, `value`, `value_scen`, `value_scen2`, `value_probe`, `lean`, `ident`, `score`, `autointerp`, `rollouts2`, `rollprobe`), plus `lens_server.log`. The disk was 95-98% full for most of the project |
| `/data2/homeo/` | Backups on the user's data drive: `rollprobe_acts/` (150 GB: all 61 layers at the 213,704 rollout-probe sites, with a README), `artifacts/` (9.1 GB: the served J-lens matrix, per-row predictions, capacity bases, `lin_probes.f32`), `backups/` (loom history copies) |
| `/dev/shm/` | Temporary RAM captures (`vlprobe_all` 135 GB, `rollprobe` 150 GB: both deleted after the fits) and `rollprobe_kernels` (128 GB of saved kernel matrices for new probe targets; kept until the user says to free them) |
| `base-model-welfare/probes/` | Every trained probe and direction (263 MB, in git): see [value lens](04-value-lens-and-difficulty.md) and [regulation](06-closed-loop-regulation.md) |

## Rules the work follows

These are the user's standing instructions, collected from the sessions.

- **Exposure logging (Three Rs protocol, from 2026-10-14).** Every run that puts the model in a candidate-aversive state (steering, past-margin doses, forced extreme tokens, superposed inputs) is logged in `logs/welfare_log.csv`, uses humane endpoints, and states its sample size. Teacher-forced steering counts too (amendment A1). See [welfare protocol](08-welfare-protocol-and-exposure-log.md).
- **GPU fan (until 2026-11-11): at or below ~45%.** The GPU is loud, so long runs were paced (`--pause-ms` read live from a file, `runs/ident/fan_guard.sh`, duty cycles for generation). Lowering concurrency does not cool a decoding GPU; idle time does. On 2026-11-11 the user said fan noise is fine: runs are no longer paced, and the pacing options (e.g. the loom top-N view's "pace (cooler)", `/steer` explore `duty`) stay available, off by default.
- **Never query port 8055.**
- **Keep files inside `~/prog/llm-tests`** (plus `/mnt` and `/data2`); everything else under `~/prog` is sandboxed away. The repo was moved from `~/prog/base-model-welfare` into llm-tests on 2026-10-14 for this reason.
- **Commit finished work without asking** (since 2026-10-19), but ask before pushing.
- **Sampling is pure ancestral** (temperature 1, no truncation, `min_p 0` set explicitly) unless a run says otherwise; record the sampler with every result.
- **Prompts come from naturally occurring text** (fresh FineWeb windows), not hand- or model-written prompts, which "bias toward our voices". Charged contexts, if ever, should be selected from natural text.
- **Terminology:** the user calls mean future surprisal "difficulty".
- **LaTeX is handed over as files**, not pasted (terminal copy mangles long lines).
- **Verify background jobs** (process list and logs) before reporting their status; never `pkill -f` a pattern that also matches your own shell.
