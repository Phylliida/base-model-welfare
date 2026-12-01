#!/usr/bin/env python3
"""The lens blind spot, step 2 (2026-12-01): do the null-space writer neurons act on the output as a temperature knob
that a token lens cannot express, while size-matched ordinary neurons act as their lens labels say?

Per neuron (the 9 best-aligned writers of the regulated directions, wiki 14, and per writer layer one control neuron
with the closest write size among those with null_share below the layer median), its write as it reaches the residual,
w_eff = median post_ffw_norm scale of the block (neuronlens/resstats.tsv) x γ_post_ffw ⊙ W_down[:, n], is added after
the block at every position of 8 rollouts (data/rollouts.jsonl, 256 tokens, teacher-forced, no generation) at
1x and 4x the pole's act_top, for both poles (+w with act_top+, -w with act_top-). homeo-steer (CPU build) compares the
steered next-token distribution q with the unsteered p at every 4th position from 32: KL(q||p), the temperature-matched
KL(q||p_T), H(q), and the top-1024 unsteered tokens' log p / log q (for the lens correlation in analyze.py).

usage (from ~/prog/llm-tests): python3 base-model-welfare/runs/lens_blindspot/steer_writers.py [--threads 24]
"""
import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, '/home/bepis/prog/llm-tests/base-model-welfare/homeo')
from neuronlens import common as C  # noqa: E402
from neuronlens.edges import act_tops, residual_stats  # noqa: E402
import torch  # noqa: E402
import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

OUT = C.ROOT / 'base-model-welfare' / 'runs' / 'lens_blindspot'
BIN = C.ROOT / 'llama.cpp' / 'build-cpu' / 'bin' / 'homeo-steer'
WRITERS = {51: 6232, 55: 20795, 30: 19426, 29: 4817, 37: 2791, 35: 9267, 39: 16928, 54: 14643, 60: 6956}
N_ROLL, MAX_LEN, SKIP, STRIDE = 8, 256, 32, 4


def pick(threads: int) -> list:
    act = act_tops()
    rms, scale = residual_stats()
    out = []
    for L, J in sorted(WRITERS.items()):
        t = pq.read_table(C.neuron_table('reads', L), columns=['null_share', 'w_norm'])
        f = C.N_FF
        ns, wn = t['null_share'].to_numpy()[:f], t['w_norm'].to_numpy()[:f]
        size = act[L, :f].numpy() * wn  # + pole's write size at its typical top firing
        cand = np.nonzero((ns < np.median(ns)) & (act[L, :f].numpy() > 0) & (act[L, f:].numpy() > 0))[0]
        c = int(cand[np.argmin(np.abs(np.log(size[cand] / size[J])))])
        for role, n in (('writer', J), ('control', c)):
            out.append(dict(role=role, layer=L, neuron=n, null_share=float(ns[n]), w_norm=float(wn[n]),
                            act_top_pos=float(act[L, n]), act_top_neg=float(act[L, f + n]), mlp_scale=float(scale[L]),
                            rms_mid=float(rms[L])))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--threads', type=int, default=24)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'vecs').mkdir(exist_ok=True)
    (OUT / 'dumps').mkdir(exist_ok=True)
    plan = pick(a.threads)
    json.dump(plan, open(OUT / 'plan.json', 'w'), indent=1)
    doses = []
    for p in plan:
        w = C.mlp(p['layer'])['write'][:, p['neuron']] * p['mlp_scale']
        w.numpy().astype(np.float32).tofile(OUT / 'vecs' / f'L{p["layer"]}_{p["neuron"]}.f32')
        p['w_eff_norm'] = float(w.norm())
        p['scales'] = [p['act_top_pos'], 4 * p['act_top_pos'], -p['act_top_neg'], -4 * p['act_top_neg']]
        doses += [abs(s) * p['w_eff_norm'] / (p['rms_mid'] * C.N_EMBD ** 0.5) for s in p['scales']]
    json.dump(plan, open(OUT / 'plan.json', 'w'), indent=1)
    n_tok = len(plan) * 4 * N_ROLL * MAX_LEN
    row = (f'{time.strftime("%Y-%m-%d")},lens-blindspot-steer,"GLM-4-32B-Base-32K.i1-Q4_K_S.gguf","teacher-forced steering after one block '
           f'(L29-L60) along single MLP neurons\' writes as they reach the residual (median post_ffw scale x γ_post ⊙ W_down column) at 1x and 4x '
           f'the pole\'s act_top, both poles; {len(plan)} neurons (9 null-space writers of the regulated directions + 9 size-matched controls); '
           f'dose as fraction of the residual RMS norm: median {np.median(doses):.3f}, max {max(doses):.3f}",{max(doses):.3f},{n_tok},{N_ROLL},'
           f'"n/a (teacher-forced, no generation)",0.000,"homeo-steer CPU build; {N_ROLL} rollouts x {MAX_LEN} tokens per arm; runs/lens_blindspot"')
    if not any((OUT / f'L{p["layer"]}_{p["neuron"]}.json').exists() for p in plan):  # once per experiment, not per resume
        with open(C.ROOT / 'base-model-welfare' / 'logs' / 'welfare_log.csv', 'a') as f:
            f.write(row + '\n')
    print(f'{len(plan)} neurons, doses (fraction of |h|) median {np.median(doses):.3f} max {max(doses):.3f}', flush=True)
    for p in plan:
        name = f'L{p["layer"]}_{p["neuron"]}'
        res = OUT / f'{name}.json'
        if res.exists():
            continue
        cmd = [str(BIN), '-m', C.MODEL, '--rollouts', str(C.ROOT / 'data' / 'rollouts.jsonl'), '--vec', str(OUT / 'vecs' / f'{name}.f32'),
               '--layer', str(p['layer']), '--scales', ','.join(f'{s:.6g}' for s in p['scales']), '--n-rollouts', str(N_ROLL),
               '--max-len', str(MAX_LEN), '--skip', str(SKIP), '--stride', str(STRIDE), '--threads', str(a.threads),
               '--dump-topn', '1024', '--dump-prefix', str(OUT / 'dumps' / name), '--out', str(res) + '.tmp']
        t0 = time.time()
        r = subprocess.run(cmd, env=dict(os.environ, CUDA_VISIBLE_DEVICES=''), capture_output=True, text=True)
        if r.returncode != 0:
            sys.exit(f'{name}: homeo-steer failed\n{r.stderr[-2000:]}')
        os.replace(str(res) + '.tmp', res)
        print(f'{time.strftime("%H:%M:%S")} {p["role"]} {name} done in {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
