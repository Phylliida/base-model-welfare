#!/usr/bin/env python3
"""Capture for the causal-write-modes pilot (wiki page 16).

For each pure ancestral rollout (gen.py: 16 natural seed tokens + 128 sampled), run the float32 forward of the quantized
model's own weights (homeo/neuronlens/torch_glm.py), then the backward of the log-likelihood of the sampled tokens. The
targets are samples of the same weights, so the gradient at a residual is a score (zero mean given the prefix) and its
second moment the Fisher information of the future text with respect to that residual, up to the sampler's difference:
gen.py samples from llama.cpp, whose 8-bit rounding of matmul inputs differs from this float32 forward by KL ~2.7e-3 per
token on average (torch_glm's validation), so E[g] = 0 holds only approximately; the analysis tests it against a null.

Horizon convention: row s's score sums the targets s+1..T-1, so early rows carry long horizons and late rows nearly
next-token ones; G pooled over rows mixes horizons 1..127. Horizon-resolved Fishers need target-masked backward passes.

At each block L in --layers, rows for positions 16..T-2 (positions below 16 are sinks; position T-1 has no future target):
    L{L}_att    attention's residual write (enters at the mid-block residual)
    L{L}_mlp    the MLP's residual write (enters at the block output)
    L{L}_gmid   score at the mid-block residual  (d log p(future sampled tokens) / d mid)
    L{L}_gout   score at the block output
    L{L}_h      the block output itself (the state, for state-covariance comparisons)
writes as float16 (they come out of RMSNorms, so bounded), scores and states as float32, [rows, 6144], appended per
rollout; index.jsonl has one line per finished rollout (rid, rows), and
ll.f32 the log-prob of each position's next (sampled) token. Resumable: files are cut back to the indexed rows on start.

    NL_MODEL=.../models/GLM-4-32B-Base-32K.i1-Q4_K_S.gguf capture.py rollouts.jsonl OUTDIR [--layers 3,40] [--threads 32]
    [--max-layer N]  (smoke tests only: run blocks [0, N) and read logits there)
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, '/home/bepis/prog/llm-tests/base-model-welfare/homeo')
import torch  # noqa: E402
from neuronlens import torch_glm as TG  # noqa: E402

SKIP = 16
KINDS = ('att', 'mlp', 'gmid', 'gout', 'h')
F16_KINDS = ('att', 'mlp')
F16_MAX = 60000.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('rollouts')
    ap.add_argument('out')
    ap.add_argument('--layers', default='3,40')
    ap.add_argument('--threads', type=int, default=32)
    ap.add_argument('--max-layer', type=int, default=61)
    a = ap.parse_args()
    keep = sorted(int(x) for x in a.layers.split(','))
    nl = a.max_layer
    assert keep[-1] < nl
    os.makedirs(a.out, exist_ok=True)

    rolls = [json.loads(l) for l in open(a.rollouts)]
    ipath = os.path.join(a.out, 'index.jsonl')
    done = [json.loads(l) for l in open(ipath)] if os.path.exists(ipath) else []
    nrows = sum(d['rows'] for d in done)
    D = TG.D
    files = {}
    for L in keep:
        for k in KINDS:
            nb = 2 if k in F16_KINDS else 4
            p = os.path.join(a.out, f'L{L:02d}_{k}.{"f16" if nb == 2 else "f32"}')
            if os.path.exists(p):
                os.truncate(p, nrows * D * nb)
            files[L, k] = open(p, 'ab')
    llp = os.path.join(a.out, 'll.f32')
    if os.path.exists(llp):
        os.truncate(llp, nrows * 4)
    fll = open(llp, 'ab')
    findex = open(ipath, 'a')
    done_rids = {d['rid'] for d in done}
    todo = [r for r in rolls if r['rid'] not in done_rids]
    print(f'{len(done)} done ({nrows} rows), {len(todo)} to go; layers {keep}', flush=True)

    t0 = time.time()
    m = TG.GLM(threads=a.threads, layers=range(nl))
    print(f'load {time.time() - t0:.0f} s', flush=True)

    t0 = time.time()
    for i, r in enumerate(todo):
        tok = torch.as_tensor(r['prompt_ids'] + r['tokens'], dtype=torch.long)
        T = tok.shape[0]
        h = m.embed(tok)
        got = {}
        for l in range(nl):
            if l < keep[0]:
                with torch.no_grad():
                    h = m.block(l, h)
                continue
            att = m.attn_write(l, h)
            mid = h + att
            if l == keep[0]:
                mid = mid.detach().requires_grad_(True)
            if l in keep:
                mid.retain_grad()
            mlp, _, _ = m.mlp_write(l, mid)
            h = mid + mlp
            if l in keep:
                h.retain_grad()
                got[l] = (att.detach(), mlp.detach(), mid, h)
        logits = m.head(h[SKIP - 1:T - 1])          # with --max-layer < 61, read after block nl-1 (smoke tests)
        lp = logits.log_softmax(-1).gather(1, tok[SKIP:, None])[:, 0]     # row s predicts token s + 1, s = 15..T-2
        lp.sum().backward()
        rows = slice(SKIP, T - 1)                                           # positions 16..T-2
        for L in keep:
            att, mlp, mid, hh = got[L]
            for k, x in zip(KINDS, (att, mlp, mid.grad, hh.grad, hh.detach())):
                x = x[rows]
                if k in F16_KINDS:
                    mx = float(x.abs().max())
                    if mx > F16_MAX:
                        raise RuntimeError(f'rid {r["rid"]}: L{L} {k} max {mx:.0f} exceeds float16')
                    x = x.to(torch.float16)
                files[L, k].write(x.contiguous().numpy().tobytes())
        fll.write(lp.detach()[1:].numpy().astype(np.float32).tobytes())    # positions 16..T-2
        for f in list(files.values()) + [fll]:
            f.flush()
        findex.write(json.dumps({'rid': r['rid'], 'rows': T - 1 - SKIP}) + '\n')
        findex.flush()
        if (i + 1) % 10 == 0 or i + 1 == len(todo):
            el = time.time() - t0
            print(f'{time.strftime("%H:%M:%S")} {i + 1}/{len(todo)}  {el / (i + 1):.1f} s/rollout  '
                  f'll/token {lp.mean().item():.3f}', flush=True)


if __name__ == '__main__':
    main()
