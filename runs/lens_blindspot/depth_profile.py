#!/usr/bin/env python3
"""Where the network absorbs the regulated-direction writes (2026-12-01): the depth profile of a write's first-order
perturbation, block by block, in the float32 forward (homeo/neuronlens/torch_glm.py).

Per neuron of plan.json (9 writers, 9 size-matched controls) and window (4 rollout windows, as exp_torch.py), the unit
write û = w / |w| (w: median post_ffw scale x γ_post ⊙ W_down[:, n]) is added after the neuron's block L at every
position; torch.func.jvp gives the first-order change of every later block's two residual writes (attention, MLP) and
MLP activations. Per later block m, over positions 1..255 (relative to the injected size):
  att[m], mlp[m]: the block's attention / MLP write change projected on û (negative: it cancels the write)
  along[m]:       1 + the sum of those up to m: what is left of the write along û after block m
  norm[m]:        |dh_m| / |δ|, the perturbation's whole size
and, for the MLP blocks, each neuron's share of the projection under the LN rule (da_j s_pf γ_post ⊙ W_down[:, j] · û,
the post-norm's own derivative left out; its sum is printed next to the exact value): the top cancelling and reinforcing
neurons, flagged when they are best-aligned writers of a regulated direction (neuronlens/direction_neurons.json).
First order is exact for these doses (exp_torch.py: linear / exact KL 0.92-1.11), so one pass per neuron serves both
poles and all doses.

usage (from ~/prog/llm-tests): python3 base-model-welfare/runs/lens_blindspot/depth_profile.py [--threads 24]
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
from exp_torch import windows  # noqa: E402
import torch  # noqa: E402
import numpy as np  # noqa: E402

OUT = C.ROOT / 'base-model-welfare' / 'runs' / 'lens_blindspot'
N_WIN = 4


def family() -> dict:
    """(layer, neuron) -> the regulated directions it is among the 3 best-aligned writers of (|cos| >= 0.2)."""
    out = {}
    try:
        dn = json.load(open(C.ROOT / 'neuronlens' / 'direction_neurons.json'))
    except FileNotFoundError:
        return out
    for name, d in dn.items():
        ws = d.get('writers') if isinstance(d, dict) else None
        for lw, nw, cos in (ws if isinstance(ws, list) else [])[:3]:
            if abs(cos) >= 0.2:
                out.setdefault((int(lw), int(nw)), []).append(name)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--threads', type=int, default=24)
    a = ap.parse_args()
    plan = json.load(open(OUT / 'plan.json'))
    fam = family()
    t0 = time.time()
    m = GLM(threads=a.threads)
    print(f'weights loaded in {time.time() - t0:.0f}s; {len(fam)} regulated-direction writer neurons known', flush=True)
    wins = windows()[:N_WIN]
    layers = sorted({p['layer'] for p in plan})
    base = []
    with torch.no_grad():
        for w in wins:
            hs = m.run(m.embed(w), 0, C.N_LAYER, keep=set(layers))
            base.append({L: hs[L] for L in layers})
    print(f'baseline residuals done, {time.time() - t0:.0f}s', flush=True)
    res_path = OUT / 'depth_profile.json'
    results = json.load(open(res_path)) if res_path.exists() else []
    done = {(r['layer'], r['neuron']) for r in results}
    for p in plan:
        L, n = p['layer'], p['neuron']
        if (L, n) in done or L >= C.N_LAYER - 1:
            continue
        w = torch.from_numpy(np.fromfile(OUT / 'vecs' / f'L{L}_{n}.f32', dtype=np.float32))
        u = w / w.norm()
        blocks = list(range(L + 1, C.N_LAYER))
        with torch.no_grad():
            # per later block: v_m = W_down_mᵀ (γ_post_m ⊙ û), each neuron's write projected on û
            v = {mm: m.w[mm]['ffn_down'].T @ (m.w[mm]['post_ffw_norm'] * u) for mm in blocks}
        att_p = np.zeros(len(blocks)); mlp_p = np.zeros(len(blocks)); norm_p = np.zeros(len(blocks)); ln_p = np.zeros(len(blocks))
        contrib = {mm: torch.zeros(C.N_FF) for mm in blocks}
        for b in base:
            h0 = b[L]
            T = h0.shape[0]

            def f(x):
                atts, mlps, acts, spfs, hs_ = [], [], [], [], []
                h = x
                for mm in blocks:
                    at, ml, ac, sp = m.block_parts(mm, h)
                    h = h + at + ml
                    atts.append(at); mlps.append(ml); acts.append(ac); spfs.append(sp); hs_.append(h)
                return torch.stack(atts), torch.stack(mlps), torch.stack(acts), torch.stack(spfs), torch.stack(hs_)
            (pa, pm, pac, psp, ph), (ta, tm, tac, _, th) = torch.func.jvp(f, (h0,), (u.expand_as(h0),))
            with torch.no_grad():
                pos = slice(1, T)
                att_p += (ta[:, pos] @ u).mean(1).numpy() / len(base)
                mlp_p += (tm[:, pos] @ u).mean(1).numpy() / len(base)
                norm_p += th[:, pos].norm(dim=-1).mean(1).numpy() / len(base)
                for i, mm in enumerate(blocks):
                    cj = (tac[i, pos] * psp[i, pos, None]).mean(0) * v[mm]  # [F]: each neuron's LN-rule share
                    contrib[mm] += cj / len(base)
                    ln_p[i] += cj.sum().item() / len(base)
            del pa, pm, pac, psp, ph, ta, tm, tac, th
        along = 1 + np.cumsum(att_p + mlp_p)
        allc = torch.cat([contrib[mm] for mm in blocks])
        order = allc.argsort()
        def name(k):
            mm, j = blocks[int(k) // C.N_FF], int(k) % C.N_FF
            return dict(layer=mm, neuron=j, share=float(allc[k]), family=fam.get((mm, j), []))
        r = dict(role=p['role'], layer=L, neuron=n, blocks=blocks, att=att_p.tolist(), mlp=mlp_p.tolist(), along=along.tolist(),
                 norm=norm_p.tolist(), mlp_ln_rule=ln_p.tolist(), att_total=float(att_p.sum()), mlp_total=float(mlp_p.sum()),
                 cancel=[name(k) for k in order[:12]], reinforce=[name(k) for k in order.flip(0)[:6]])
        results.append(r)
        tmp = res_path.with_suffix('.json.tmp')
        json.dump(results, open(tmp, 'w'), indent=1)
        os.replace(tmp, res_path)
        top = ', '.join(f"L{c['layer']}:{c['neuron']} {c['share']:+.3f}{'*' if c['family'] else ''}" for c in r['cancel'][:5])
        print(f"{time.strftime('%H:%M:%S')} {p['role']} L{L}:{n}: left along û after block 60 {along[-1]:+.3f} "
              f"(attention {att_p.sum():+.3f}, MLP {mlp_p.sum():+.3f}; LN-rule MLP sum {ln_p.sum():+.3f}); cancellers {top}", flush=True)


if __name__ == '__main__':
    main()
