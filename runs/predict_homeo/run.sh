#!/bin/sh
# Targeted predictability-homeostat test (2026-12-01; GPU, after the S fit): is L59.pushback.1, the one solid pushback
# direction whose only natural-text correlate is next-token entropy (held-out kappa 0.23), a homeostat of the model's
# predictability? homeo-ident --probe-rows pushes each basis row alone (basis.f32 from make_basis.py: L59.pushback.0
# as the positive control, L59.pushback.1 the target, L59.pushback.2, L59.amplify.1, 8 random) by +-dose x mean |h_59|
# after block 59 from the last prefix token on (step input), 128 fresh FineWeb windows of 256 tokens (none within
# 987 tokens of a window of the probing runs that found the directions), 48 tokens at T=1 untruncated with common
# random numbers. Doses 0.05, 0.1, 0.25: at block 59 a push of 0.25 |h| already moves the lag-0 entropy by ~0.7 nats
# (CPU smoke test), so the small doses check linearity. analyze.py: kappa per direction (lags 13-31, as October) and
# the entropy gap between the + and - arms by lag (lag 0 = the push's direct effect; a homeostat shrinks it).
# Exposure: 72 arms x 128 contexts x <= 48 tokens of mild pushes (generation only; the prefix is unsteered), humane
# endpoints (loop, incoherence) built into the tool, logged to welfare_log.csv every 16 arms and on stop.
# Run time ~20-30 min on both GPUs (~300k generated tokens). Resumable (rerun with the same arguments).
# usage (from ~/prog/llm-tests): sh base-model-welfare/runs/predict_homeo/run.sh
set -e
cd /home/bepis/prog/llm-tests
D=base-model-welfare/runs/predict_homeo
if pgrep -x jlens-fit > /dev/null; then echo "jlens-fit is running (S fit): the GPUs and build-avx2 are busy"; exit 1; fi
mkdir -p $D/out
python3 $D/make_basis.py
cmake --build llama.cpp/build-avx2 --target homeo-ident -j 16 2>&1 | tail -1
./llama.cpp/build-avx2/bin/homeo-ident -m /home/bepis/prog/SimpleBot/models/GLM-4-32B-Base-32K.i1-Q4_K_S.gguf \
  --ids /mnt/models/jlens/fineweb_ids.bin --ids-offset 600997 --ids-stride 63001 \
  --basis $D/basis.f32 --k 12 --probe-rows --layer 59 --out $D/out/main \
  --doses 0.05,0.1,0.25 --n-prefix 128 --prefix-len 256 --n-gen 48 --seed 1 \
  --log base-model-welfare/logs/welfare_log.csv --log-every 16 \
  --note "predict_homeo: L59.pushback.0/1/2, L59.amplify.1, 8 random (runs/predict_homeo)" >> $D/out/main.log 2>&1
python3 $D/analyze.py $D/out/main | tee $D/out/main.analysis.txt
