# Hosting the loom with the lens server. Edit for your machine; serve/*.sh source this file.
SV=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export REPO=${REPO:-$(cd "$SV/.." && pwd)}
export MODEL=${MODEL:-/home/bepis/prog/SimpleBot/models/GLM-4-32B-Base-32K.i1-Q4_K_S.gguf}   # GLM-4-32B-Base-32K Q4_K_S
export LLAMA_BIN=${LLAMA_BIN:-$REPO/../llama.cpp/build-avx2/bin}  # llama-server from the fork (submodule llama.cpp, branch homeostasis)
# R-lens matrices (9.2 GB). Since 2026-11-12 the v2 refit (fixed backward, 63k independent probes) with the identity
# control variate (homeo/jlns_cv.py). The old lens stays at /mnt/models/jlens/rlens_rollout_mixed.jlns (backup in
# /data2/homeo/artifacts/jlens); JLENS=that path serves it again.
export JLENS=${JLENS:-/home/bepis/prog/llm-tests/lensfit/rlens_rollout_mixed_v2cv.jlns}
export LENS_HOST=${LENS_HOST:-0.0.0.0}
export LENS_PORT=${LENS_PORT:-8056}
export LENS_CTX=${LENS_CTX:-4096}
export LOOM_DIR=${LOOM_DIR:-$REPO/loom}                          # submodule: Phylliida/minloomwebui, branch value-lens
export LOOM_HOST=${LOOM_HOST:-0.0.0.0}
export LOOM_PORT=${LOOM_PORT:-5000}
export STEER_LOG=${STEER_LOG:-$REPO/logs/welfare_log.csv}        # exposure log for steering from the loom (Three Rs protocol)
# probe files, all in the repo (probes/); the all-layer bundle is built into serve/build on first start
export VALUE_PROBE=${VALUE_PROBE:-$REPO/probes/value_lens/readout_L40}
export PROBE_DIRS=${PROBE_DIRS:-$REPO/probes/directions/score/probe_dirs}
export LIN_PROBES=${LIN_PROBES:-$SV/build/lin_probes}
export TOKEN_STATS=${TOKEN_STATS:-$REPO/probes/value_lens/token_stats_fineweb.json}
export PROBE_PATTERNS=${PROBE_PATTERNS:-$REPO/probes/rollout/probe_patterns}   # steering directions for the loom
# public hosting for a few friends (serve/public.sh): local ports to point a tunnel at, the public url of the model port,
# and the public loom's own history (the private one is not touched)
export PUBLIC_LLM_PORT=${PUBLIC_LLM_PORT:-8156}
export PUBLIC_LOOM_PORT=${PUBLIC_LOOM_PORT:-8199}
export PUBLIC_LLM_URL=${PUBLIC_LLM_URL:-https://llm.phylliidaassets.org}
export PUBLIC_HISTORY=${PUBLIC_HISTORY:-$(cd "$REPO/.." && pwd)/loom-public/history.jsonl}
# the private loom on the LAN (serve/lan.sh): the private history, the model served from the loom's own address (one port
# for other machines), and it answers only this machine and $LAN_ALLOW
export LAN_LOOM_PORT=${LAN_LOOM_PORT:-5001}
export LAN_ALLOW=${LAN_ALLOW:-10.0.0.0/24}
export LAN_HISTORY=${LAN_HISTORY:-$(cd "$REPO/.." && pwd)/minloomwebui/history.jsonl}
