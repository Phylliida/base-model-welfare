#!/usr/bin/env python3
"""For every regulated direction in probes/directions/score/probe_dirs (183 directions at blocks 27-60), the MLP neurons
most aligned with it, from the weights alone:
  writers: blocks L-2..L, cos(gamma_post_ffw * W_down[:, j], u)   (their output lands in the residual at block L's output)
  readers: blocks L+1..L+3, cos(gamma_ffn * gate row j, u)        (their gate reads the normalized residual)
with a chance baseline (the same maxima for random unit directions; for 6144-d vectors over 23,040 neurons about 0.06).
Writes neuronlens/direction_neurons.json: {name: {writers: [[L, j, cos], ...], readers: [...]}, "_baseline": {...}}.
homeo/neurons_query.py --neuron L:J shows any of them with their top firings once the activation pass exists.

usage: direction_neurons.py [--top 20]
"""
import json
import sys

import torch
import numpy as np

ROOT = '/home/bepis/prog/llm-tests/'
MODEL = '/home/bepis/prog/SimpleBot/models/GLM-4-32B-Base-32K.i1-Q4_K_S.gguf'
sys.path.insert(0, ROOT + 'llama.cpp/gguf-py')
from gguf import GGUFReader  # noqa: E402
from gguf.quants import dequantize  # noqa: E402

torch.set_num_threads(16)
TOP = int(sys.argv[sys.argv.index('--top') + 1]) if '--top' in sys.argv else 20
rd = GGUFReader(MODEL)
T = {t.name: t for t in rd.tensors}


def W(name):
    t = T[name]
    return torch.from_numpy(np.ascontiguousarray(dequantize(t.data, t.tensor_type).reshape([int(x) for x in reversed(t.shape)]), dtype=np.float32))


meta = json.load(open(ROOT + 'base-model-welfare/probes/directions/score/probe_dirs.json'))
U = torch.from_numpy(np.fromfile(ROOT + 'base-model-welfare/probes/directions/score/probe_dirs.f32', dtype=np.float32).reshape(-1, meta['n_embd']))
U = U / U.norm(dim=1, keepdim=True)
layers = meta['layers']
names = meta['names']
R = torch.randn(64, U.shape[1], generator=torch.Generator().manual_seed(0))
R = R / R.norm(dim=1, keepdim=True)
out = {n: {'layer': l, 'writers': [], 'readers': []} for n, l in zip(names, layers)}
base = {'writers': [], 'readers': []}
need = sorted(set(b for l in layers for b in range(l - 2, l + 4) if 0 <= b < len(T) and f'blk.{b}.ffn_up.weight' in T))
for b in need:
    wr = [i for i, l in enumerate(layers) if l - 2 <= b <= l]
    rr = [i for i, l in enumerate(layers) if l + 1 <= b <= l + 3]
    if wr:
        wd = W(f'blk.{b}.ffn_down.weight') * W(f'blk.{b}.post_ffw_norm.weight')[:, None]  # [d, f]
        wd = wd / wd.norm(dim=0, keepdim=True)
        c = U[wr] @ wd
        for k, i in enumerate(wr):
            v, j = c[k].abs().topk(TOP)
            out[names[i]]['writers'] += [[b, int(jj), float(c[k, jj])] for jj in j]
        base['writers'].append(float((R @ wd).abs().max(1).values.mean()))
        del wd
    if rr:
        up = W(f'blk.{b}.ffn_up.weight')
        g = W(f'blk.{b}.ffn_norm.weight')
        a = up[:up.shape[0] // 2] * g
        a = a / a.norm(dim=1, keepdim=True)  # [f, d]
        c = U[rr] @ a.T
        for k, i in enumerate(rr):
            v, j = c[k].abs().topk(TOP)
            out[names[i]]['readers'] += [[b, int(jj), float(c[k, jj])] for jj in j]
        base['readers'].append(float((R @ a.T).abs().max(1).values.mean()))
        del up, a
    print(f'block {b}: {len(wr)} writer / {len(rr)} reader directions', flush=True)
for n in out:
    for key in ('writers', 'readers'):
        out[n][key].sort(key=lambda x: -abs(x[2]))
        out[n][key] = out[n][key][:TOP]
out['_baseline'] = {k: float(np.mean(v)) for k, v in base.items()}
json.dump(out, open(ROOT + 'neuronlens/direction_neurons.json', 'w'), indent=1)
best_w = sorted(((abs(out[n]['writers'][0][2]), n) for n in names), reverse=True)
print(f'chance max |cos| per block: writers {out["_baseline"]["writers"]:.3f}, readers {out["_baseline"]["readers"]:.3f}')
print('most aligned writers:', [(n, round(c, 3)) for c, n in best_w[:10]])
