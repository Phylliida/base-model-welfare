# Hosting the loom with the lens server

The loom (`loom/`, submodule: `Phylliida/minloomwebui`, branch `value-lens`) is a minimal web UI for base models with
the value view: per-token colors from the J-lens, the value-lens probes, the 183 regulated directions (with steering)
and the 22 all-layer probes (difficulty forecasts, forecast change and TD error, past difficulty, decoded text
statistics). It needs a llama-server from the fork (`llama.cpp/`, branch `homeostasis`) started with the probe files.

```sh
git submodule update --init loom llama.cpp
cmake -S llama.cpp -B llama.cpp/build -DGGML_CUDA=ON && cmake --build llama.cpp/build --target llama-server -j
$EDITOR serve/config.sh        # MODEL, LLAMA_BIN, JLENS (the J-lens matrices, 9.2 GB, not in git), ports
serve/up.sh                    # lens server (:8056) + loom (:5000) in the background; logs in serve/logs/
serve/down.sh                  # stop both
```

Then open `http://<host>:5000/`, set **llama url** in the loom's settings to `http://<host>:8056/completion`, and tick
**value** (per-token colors, pick the metric in the **color** menu) or **lens** (J-lens hover). `serve/lens_server.sh`
and `serve/loom.sh` run either part in the foreground.

- The lens server also generates text (it is a normal llama-server), so it can be the loom's only backend.
- Steering from the loom appends exposure rows to `logs/welfare_log.csv`: direction probes -> "Steer from this token", and
  settings -> "Steer generation" (pick a probe, a layer and a strength; Generate then pushes along the probe's activation
  pattern at every token it writes, via `/steer`; vectors from `probes/rollout/probe_patterns`).
- Settings -> "Guided sampling" (also logged): Generate picks every token among the model's top candidates by the metric
  in the color menu (tilt: p(token) x exp(strength x z); maximize: the reddest candidate). No push; slower, since every
  candidate is decoded. Disabled for metrics measured on later text or by gradients.
- The loom keeps its history in `loom/history.jsonl` (ignored by git). To share a history with another loom checkout,
  symlink it.
- The all-layer probe bundle (`serve/build/lin_probes.{f32,json}`) is built from `probes/rollout` on first start
  (`homeo/lin_probes_export.py`).
- Requirements: one 24 GB GPU (the model at Q4_K_S plus the J-lens buffers, ~20.5 GB), Python with Flask for the loom,
  PyTorch + NumPy to build the probe bundle.

## Public hosting (a few friends)

```sh
serve/up.sh          # the lens server must be running (:8056)
serve/public.sh      # start | stop | status
```

- **Loom** on `127.0.0.1:$PUBLIC_LOOM_PORT` (8199) with its own history (`$PUBLIC_HISTORY`, default
  `../loom-public/history.jsonl`); the private loom's history is not touched. A new visitor's llama url is
  `$PUBLIC_LLM_URL/completion` (default `https://llm.phylliidaassets.org`).
- **Model** on `127.0.0.1:$PUBLIC_LLM_PORT` (8156): `serve/public_proxy.py` forwards only what the loom uses
  (`/completion /tokenize /detokenize /jlens /steer /props /health /v1/models`) to the lens server; `/slots` (other
  people's prompts) and everything else are 404. Steering and guided sampling from it are logged as exposure under
  `public-...` groups with the note "public loom". Request lines (no bodies) in `serve/logs/public_proxy.log`.
- Point the tunnel (e.g. cloudflared ingress) at the two ports. There is no login: anyone with the urls can use the GPU,
  and everyone on the public loom shares one history.

## Private loom on the LAN

```sh
serve/lan.sh         # start | stop | status
```

- The loom on `0.0.0.0:$LAN_LOOM_PORT` (5001) with the private history (`$LAN_HISTORY`); other loom servers can use the
  same file at the same time (appends are locked, entry numbers stay unique).
- The lens server's endpoints are served from the loom's own address, so another machine on the network only needs
  port 5001 (the lens server's 8056 need not be open), and entries made elsewhere (llama url `127.0.0.1:8056`) still work.
- It answers only this machine and `$LAN_ALLOW` (default `10.0.0.0/24`), and refuses requests forwarded by a proxy or
  tunnel; no password. The port must be open in the firewall for other machines (5001 is).
