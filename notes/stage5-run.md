# Stage 5 (firings and sources): run guide

What it makes: `neurons/firings/L00-L60.parquet`, `neurons/sources/L01-L60.parquet` (their schema), each pole's
`neg_lobe` (`neuronlens/stage5/neg_lobe/` and the `neurons/acts/` tables, where `common.lobe_signs` reads it), and
`neuronlens/summary/sources_glm-4-32b-base-32k.{json,log}`. Design and test results: `stage5-progress.md`.
All commands from `~/prog/llm-tests`. Times are estimates (the GPU path is untested; see the smoke test).

## 0. Before

- The GPUs must be free (the tool loads the whole model on each: 16.7 GiB + ~3 GiB of work buffers).
- Optional, to match their 64 top firings per pole (firings, parallel / orthogonal and neg_lobe use K; sources do
  not): rerun stage 2 with `homeo-neurons ... --topk 64` (~30 min on both GPUs), then the plan below.
- The plan (exists, made from `neuronlens/acts/neurons.s{0,1}.bin`, K = 32): remake it whenever stage 2 changes:

```sh
python3 base-model-welfare/homeo/neuronlens/firings_plan.py            # -> neuronlens/stage5/plan.bin (30 s)
```

- The S-lens (`lensfit/slens_exact{,.mid}.jlns`) is only needed by `firings.py` (the `before_S` / `mlp_S` columns).
  The firing sums live in `/dev/shm` (207 GB), which does not survive a reboot or a long wait: best run stage 5 once
  the S-lens is merged, or plan to redo the firing sums later (pass B below, forward-only, ~35 min).

## 1. Build (CUDA, after the lens fit has finished)

The target was appended to `tools/jspace/CMakeLists.txt`, so build-avx2 needs one cmake re-run (same cache, same
options) before the build:

```sh
cmake -S llama.cpp -B llama.cpp/build-avx2 > /dev/null
cmake --build llama.cpp/build-avx2 --target jlens-firings -j 32
```

## 2. GPU smoke test (2 documents, ~2 min)

```sh
M=/home/bepis/prog/SimpleBot/models/GLM-4-32B-Base-32K.i1-Q4_K_S.gguf
T=/tmp/claude-1000/stage5-gpu-smoke     # any scratch dir
NVIDIA_TF32_OVERRIDE=0 llama.cpp/build-avx2/bin/jlens-firings -m $M --plan neuronlens/stage5/plan.bin \
    --out $T/out --docs 0,1970 --rec-layers 0-3,30 --firing-layers 0-3,30 --source-layers 1-3,30 --src-per-layer 4 \
    --devices 0,1 --dump $T/dump --fresh
python3 base-model-welfare/homeo/neuronlens/test_stage5.py --out $T/out --dump $T/dump --docs 0,1970 --blocks 0-3
```

Expect: the tool's last line `largest |emb + heads + neurons - 1|` <= ~1e-5 per layer (CPU: <= 2e-6). If it is
~1e-3 the products ran at TF32 (check `NVIDIA_TF32_OVERRIDE=0`); ~1e-2 or more means the forward's write products
did not run in F32 (report; `--writes q8` is the alternative, ~1e-4 on CUDA). test_stage5.py's source check should
match float64 to ~1e-6 and ids 100%; block checks ~1e-3 (block 1 ~4e-2, see the progress notes); stage-2 agreement
median ~1e-2. Also watch `nvidia-smi` for memory on GPU1; if short, add `--fwd-group 8 --chunk 512`.

## 3. Full run

One process drives both GPUs and shares the host arrays (two processes would double the 207 GB of sums):

```sh
mkdir -p neuronlens/stage5
NVIDIA_TF32_OVERRIDE=0 nohup llama.cpp/build-avx2/bin/jlens-firings -m $M --plan neuronlens/stage5/plan.bin \
    --out /dev/shm/nl-stage5 --devices 0,1 -t 32 > neuronlens/stage5/run.log 2>&1 &
tail -f neuronlens/stage5/run.log      # a line per 20 documents: doc/s, ETA, per-phase seconds
```

- **Stop / resume**: `kill -INT <pid>` (or TERM) finishes the current documents and exits with code 2; rerun the same
  command to continue (it refuses other settings unless `--fresh`). Results survive a crash of the process (they
  are mmapped files), not a reboot.
- **Time** (estimate per document per 3090): forward ~0.5 s (with the FP32 write products of `--writes deq`), source
  products ~19 TFLOP ~0.8-1.0 s at FP32, downloads ~0.3 s, host ~0.35 s (not overlapped) -> ~2 s; 7,970 documents on
  two GPUs ~**2.3 h** (1.5-3 h).
  `--f16-products 1` (F16 tensor cores, 2x the FP32 rate; split error ~1e-3 instead of ~1e-6) would save ~0.5 h.
- **RAM**: `/dev/shm/nl-stage5` holds ~310 GB: sums 207 GB (3.4 GB per layer), fires-with candidates 57 GB, driven
  lists 28 GB, head sums 17 GB, records 1.4 GB; the process itself ~12 GB (two pinned 2.2 GiB host buffers, the plan,
  the firing index). Check `free -g` first (box: 995 GB; other jobs ~100-150 GB).
- **Lower-RAM variant** (peak ~205 GB, +35 min): pass A `--firing-layers 0-29` with the default sources into
  `/dev/shm/nl-stage5a`; write its tables (step 4, `--layers 0-29` for firings.py) and delete it; then pass B
  `--firing-layers 30-60 --source-layers none --rec-layers 30-60 --out /dev/shm/nl-stage5b` (forward-only, ~35 min)
  and its firings tables with `--layers 30-60`.
- **neg_lobe only, early** (to fix the lobe signs of stages 1 and 4 before the rest): `--firing-layers none
  --source-layers none` (records only: forward + float64 dots, ~35 min on both GPUs, 1.4 GB), then
  `firings.py --neg-lobe-only`.

## 4. Tables

```sh
python3 base-model-welfare/homeo/neuronlens/firings.py --out /dev/shm/nl-stage5 --device cuda   # or cpu
python3 base-model-welfare/homeo/neuronlens/sources.py --out /dev/shm/nl-stage5
rm -rf /dev/shm/nl-stage5
```

- firings.py: per layer 3 unembedding reads over ~46k poles (+ 2 S-reads when the S-lens exists): minutes on a free
  GPU, ~45-60 min on the CPU (logits are ~10 GB per call in fp32). Without the S-lens the S columns are left out;
  redoing them later needs the sums again (pass B with all firing layers, ~35 min).
- sources.py: ~35 s per layer on 32 CPU threads (measured on a synthetic full-size layer), ~40 min for L1-L60. It
  checks every pole's count against the processed slots and prints the per-layer kind shares and largest error.
- neg_lobe: written by firings.py (also with `--neg-lobe-only`); then stage 1 (reads.py) and stage 4 (edges.py) can be
  rerun with real lobe signs.
- Disk (llm-tests, ~106 GB free now): firings ~7 GB without S columns (~11 GB with), sources ~3.4 GB, neg_lobe ~11 MB.

## 5. Exposure log

A dose-0 informational row, as for the stage-2 pass (append to `base-model-welfare/logs/welfare_log.csv` on the day
of the run):

```
<date>,neuron-firings,"GLM-4-32B-Base-32K.i1-Q4_K_S.gguf","none (informational): unperturbed teacher-forced forward passes, per-layer activations recorded at the top firings and each firing's activation split over its sources (jlens-firings)",0.000,0,7970,"n/a",0.000,"stage 5 of the neuron catalog: the 7,970 activation documents (data/mixed_ids.bin + 6,000 windows of data/fineweb_ids.bin, 256 tokens each), one forward each; no steering, no generation"
```

The CPU tests of 2026-11-30/12-01 are not in the log yet; their row:

```
2026-12-01,neuron-firings-tests,"GLM-4-32B-Base-32K.i1-Q4_K_S.gguf","none (informational): unperturbed teacher-forced forward passes on the CPU (jlens-firings tests) and float64 recomputation of single blocks from the recorded activations (test_stage5.py); no steering, no generation",0.000,0,4,"n/a",0.000,"26 forward passes over 4 activation documents (windows 0, 1970, 2401, 7189), 256 tokens each"
```
