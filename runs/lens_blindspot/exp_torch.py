#!/usr/bin/env python3
"""The lens blind spot, step 2 on the float32 forward (homeo/neuronlens/torch_glm.py), 2026-12-01. The first attempt
(steer_writers.py, llama.cpp CPU build) sat on its 8-bit rounding floor: a write at 0.01x act_top after block 29 gave KL
2.4e-3, the same as at 1x, so that run was stopped after 3 neurons.

Same 18 neurons (plan.json: the 9 null-space writers of the regulated directions and 9 size-matched controls), same
writes (median post_ffw scale x γ_post ⊙ W_down[:, n]) added after the neuron's block at every position, at 1x and 4x
the pole's act_top, both poles; plus the exact first-order effect (torch.func.jvp) of the 1x write. Text: 8 windows of
256 tokens at offset 512 of rollouts 0-7 of data/mixed_ids.bin (no openings); eval rows every 4th position from 32.

Per run, over the eval rows, with p the unsteered next-token distribution and d = log q - log p over the whole
vocabulary: KL(q||p), dH, the relative change of the final residual's RMS (what a null-space write does to the final
norm), and a p-weighted least-squares decomposition of d on
  temp: z - E_p[z], the first-order effect of a temperature change (z the unsteered logits),
  lens: l - E_p[l], the R-lens read of the added write (W_U · rmsnorm(J_L (±w), γ_final)), as a token shift,
with R² for each alone and both, and the temperature coefficient (eps > 0: sharper, < 0: flatter). Medians over rows.
Before the experiment: window 0's logits against llama.cpp's (homeo-steer --dump-raw, floor/ref_*), expecting only the
8-bit noise (KL ~1e-3).

usage (from ~/prog/llm-tests): python3 base-model-welfare/runs/lens_blindspot/exp_torch.py [--threads 24]
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, '/home/bepis/prog/llm-tests/base-model-welfare/homeo')
sys.path.insert(0, '/home/bepis/prog/llm-tests/base-model-welfare/runs/lens_blindspot')
from neuronlens import common as C  # noqa: E402
from neuronlens.torch_glm import GLM  # noqa: E402
import torch  # noqa: E402
import numpy as np  # noqa: E402

OUT = C.ROOT / 'base-model-welfare' / 'runs' / 'lens_blindspot'
T, SKIP, STRIDE = 256, 32, 4
ROWS = torch.arange(SKIP, T - 1, STRIDE)


def windows() -> list:
    ids = np.fromfile(C.ROOT / 'data' / 'mixed_ids.bin', dtype=np.int32)
    return [torch.from_numpy(ids[2048 * r + 512: 2048 * r + 512 + T].astype(np.int64)) for r in range(8)]


def wls(d, X, p):
    """p-weighted least squares of d [V] on the columns of X [V, k] (all centred under p); returns R²."""
    sw = p.sqrt()
    A, b = X * sw[:, None], d * sw
    coef = torch.linalg.lstsq(A, b[:, None]).solution[:, 0]
    return 1 - ((b - A @ coef).pow(2).sum() / b.pow(2).sum().clamp_min(1e-30)).item(), coef


def decompose(z, zq, lens) -> dict:
    """z, zq [rows, V] unsteered / steered logits; lens [V]. Medians over rows."""
    lp, lq = z.log_softmax(-1), zq.log_softmax(-1)
    p, q = lp.exp(), lq.exp()
    out = {'kl': [], 'dH': [], 'r2_temp': [], 'r2_lens': [], 'r2_both': [], 'eps': []}
    for i in range(z.shape[0]):
        d = lq[i] - lp[i]
        t = z[i] - (p[i] * z[i]).sum()
        le = lens - (p[i] * lens).sum()
        d = d - (p[i] * d).sum()
        out['kl'].append((q[i] * (lq[i] - lp[i])).sum().item())
        out['dH'].append((-(q[i] * lq[i]).sum() + (p[i] * lp[i]).sum()).item())
        r2t, ct = wls(d, t[:, None], p[i])
        r2l, _ = wls(d, le[:, None], p[i])
        r2b, _ = wls(d, torch.stack([t, le], 1), p[i])
        out['r2_temp'].append(r2t); out['r2_lens'].append(r2l); out['r2_both'].append(r2b); out['eps'].append(ct[0].item())
    return {k: float(np.median(v)) if k not in ('kl', 'dH') else float(np.mean(v)) for k, v in out.items()}


def validate(m: GLM, win) -> None:
    ref = OUT / 'floor' / 'ref_raw.f16'
    meta = json.load(open(OUT / 'floor' / 'ref_raw.f16.json'))
    a = torch.from_numpy(np.fromfile(ref, dtype=np.float16).astype(np.float32).reshape(meta['n_positions'], meta['n_vocab']))
    hs = m.run(m.embed(win), 0, C.N_LAYER)
    z = m.head(hs[C.N_LAYER], ROWS[:a.shape[0]])
    lp, la = z.log_softmax(-1), a.log_softmax(-1)
    kl = (la.exp() * (la - lp)).sum(-1)
    print(f'validation vs llama.cpp (window 0, {a.shape[0]} rows): KL(llama||torch) mean {kl.mean():.2e} max {kl.max():.2e}, '
          f'top-1 agreement {(z.argmax(-1) == a.argmax(-1)).float().mean():.3f}', flush=True)
    if kl.mean() > 0.02:
        sys.exit('the float32 forward does not match llama.cpp')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--threads', type=int, default=24)
    a = ap.parse_args()
    plan = json.load(open(OUT / 'plan.json'))
    t0 = time.time()
    m = GLM(threads=a.threads)
    print(f'weights loaded in {time.time() - t0:.0f}s', flush=True)
    wins = windows()
    with torch.no_grad():
        validate(m, wins[0])
    J = C.Lens('R_out')
    layers = sorted({p['layer'] for p in plan})
    base = []
    with torch.no_grad():
        for w in wins:
            hs = m.run(m.embed(w), 0, C.N_LAYER, keep=set(layers))
            base.append({'h': {L: hs[L] for L in layers}, 'z': m.head(hs[C.N_LAYER], ROWS),
                         'rms': hs[C.N_LAYER][ROWS].pow(2).mean(-1).sqrt()})
    print(f'baseline over {len(wins)} windows done, {time.time() - t0:.0f}s', flush=True)
    res_path = OUT / 'torch_results.json'
    rows = json.load(open(res_path)) if res_path.exists() else []
    done = {(r['layer'], r['neuron']) for r in rows}
    for p in plan:
        L, n = p['layer'], p['neuron']
        if (L, n) in done:
            continue
        w = torch.from_numpy(np.fromfile(OUT / 'vecs' / f'L{L}_{n}.f32', dtype=np.float32))
        for sign, act in ((1.0, p['act_top_pos']), (-1.0, p['act_top_neg'])):
            with torch.no_grad():
                tt = J[L] @ (sign * w)
                lens = m.out @ (tt * torch.rsqrt(tt.pow(2).mean() + 1e-6) * m.out_norm)
            acc = {}
            for kind, dose in (('exact', 1), ('exact', 4), ('linear', 1)):
                delta = sign * dose * act * w
                parts, drms = [], []
                for b in base:
                    if kind == 'exact':
                        with torch.no_grad():
                            hf = m.run(b['h'][L] + delta, L + 1, C.N_LAYER)[C.N_LAYER]
                            zq = m.head(hf, ROWS)
                            drms.append((hf[ROWS].pow(2).mean(-1).sqrt() / b['rms'] - 1).mean().item())
                    else:
                        _, dz = m.jvp_head(b['h'][L], L + 1, delta, ROWS)
                        zq = b['z'] + dz.detach()
                    parts.append((b['z'], zq))
                z = torch.cat([x[0] for x in parts]); zq = torch.cat([x[1] for x in parts])
                st = decompose(z, zq, lens)
                if drms:
                    st['drms'] = float(np.mean(drms))
                acc[f'{kind}{dose}'] = st
            rows.append(dict(role=p['role'], layer=L, neuron=n, pole='+' if sign > 0 else '-', null_share=p['null_share'],
                             frac_h=act * p['w_eff_norm'] / (p['rms_mid'] * C.N_EMBD ** 0.5), **acc))
        tmp = res_path.with_suffix('.json.tmp')
        json.dump(rows, open(tmp, 'w'), indent=1)
        os.replace(tmp, res_path)
        e = rows[-2]['exact1']
        print(f'{time.strftime("%H:%M:%S")} {p["role"]} L{L}:{n} done ({time.time() - t0:.0f}s): + pole 1x KL {e["kl"]:.2e} '
              f'r2_temp {e["r2_temp"]:.2f} r2_lens {e["r2_lens"]:.2f} drms {e.get("drms", 0):+.4f}', flush=True)


if __name__ == '__main__':
    main()
