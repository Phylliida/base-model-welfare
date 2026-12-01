#!/usr/bin/env python3
"""The lens blind spot, step 2 analysis: per neuron and dose (steer_writers.py), how much of the steering effect on the
next-token distribution is a temperature change, and how well the neuron's R-lens read predicts it.

Per run (neuron, pole, dose), over the eval positions:
- KL(q||p) and the temperature-matched KL(q||p_T) from homeo-steer; temp_share_kl = 1 - KL(q||p_T) / KL(q||p).
- From the top-1024 unsteered tokens per position (dumps): d = log q - log p (centred over those tokens), and
  r2_temp: the variance of d explained by a linear function of log p (a temperature change shifts log p by
  (1/T - 1)(log p - c)); slope: that coefficient (> 0: sharpening, < 0: flattening);
  r_lens: Pearson r between d and the R-lens read of the added write, W_U · rmsnorm(J_L (±w), γ_final) over the same
  tokens (neuron-lens's causal check, r_med); r2_both: d on log p and the lens read together.
- dH: entropy of q minus entropy of p over the top-1024 tokens (renormalized; they hold most of the mass).
Medians over positions; then writers vs controls.

usage (from ~/prog/llm-tests): python3 base-model-welfare/runs/lens_blindspot/analyze.py
"""
import json
import sys

sys.path.insert(0, '/home/bepis/prog/llm-tests/base-model-welfare/homeo')
from neuronlens import common as C  # noqa: E402
import torch  # noqa: E402
import numpy as np  # noqa: E402

OUT = C.ROOT / 'base-model-welfare' / 'runs' / 'lens_blindspot'
TOPN = 1024


def lens_logits(L: int, w: torch.Tensor, J, wu: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
    t = J[L] @ w
    t = t * torch.rsqrt(t.pow(2).mean() + 1e-6) * gamma
    return wu @ t  # [V]


def per_position(dump: np.ndarray, lens: np.ndarray) -> dict:
    ids, lp, lq = dump['id'], dump['lp'].astype(np.float64), dump['lq'].astype(np.float64)
    d = lq - lp
    d = d - d.mean(1, keepdims=True)
    x = lp - lp.mean(1, keepdims=True)
    le = lens[ids]
    le = le - le.mean(1, keepdims=True)

    def r(a, b):
        return (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1) + 1e-30)
    slope = (d * x).sum(1) / (x * x).sum(1)
    r2_temp = r(d, x) ** 2
    rl = r(d, le)
    # joint fit d ~ a x + b le (both centred), per position
    sxx, sll, sxl = (x * x).sum(1), (le * le).sum(1), (x * le).sum(1)
    sdx, sdl, sdd = (d * x).sum(1), (d * le).sum(1), (d * d).sum(1)
    det = sxx * sll - sxl ** 2 + 1e-30
    a, b = (sdx * sll - sdl * sxl) / det, (sdl * sxx - sdx * sxl) / det
    r2_both = (a * sdx + b * sdl) / (sdd + 1e-30)
    pp, pq = np.exp(lp), np.exp(lq)
    pp, pq = pp / pp.sum(1, keepdims=True), pq / pq.sum(1, keepdims=True)
    dH = -(pq * np.log(pq + 1e-30)).sum(1) + (pp * np.log(pp + 1e-30)).sum(1)
    return dict(r2_temp=np.median(r2_temp), slope=np.median(slope), r_lens=np.median(rl), r2_both=np.median(r2_both),
                dH=np.mean(dH))


def main() -> None:
    plan = json.load(open(OUT / 'plan.json'))
    wu = C.W('output.weight')
    gamma = C.W('output_norm.weight')
    J = C.Lens('R_out')
    dt = np.dtype([('id', '<i4'), ('lp', '<f4'), ('lq', '<f4')])
    rows = []
    for p in plan:
        name = f'L{p["layer"]}_{p["neuron"]}'
        try:
            res = json.load(open(OUT / f'{name}.json'))
        except FileNotFoundError:
            continue
        w = torch.from_numpy(np.fromfile(OUT / 'vecs' / f'{name}.f32', dtype=np.float32))
        lens = {s: lens_logits(p['layer'], s * w, J, wu, gamma).numpy() for s in (1.0, -1.0)}
        for sc in res['scales']:
            s = sc['scale']
            dump = np.fromfile(OUT / 'dumps' / f'{name}_s{s:g}.bin', dtype=dt).reshape(-1, TOPN)
            st = per_position(dump, lens[1.0 if s > 0 else -1.0])
            pole_act = p['act_top_pos'] if s > 0 else p['act_top_neg']
            rows.append(dict(role=p['role'], layer=p['layer'], neuron=p['neuron'], pole='+' if s > 0 else '-',
                             dose=round(abs(s) / max(pole_act, 1e-9)), frac_h=abs(s) * p['w_eff_norm'] / (p['rms_mid'] * C.N_EMBD ** 0.5),
                             kl=sc['KL_q_p'], temp_share_kl=1 - sc['KL_q_pT'] / max(sc['KL_q_p'], 1e-12), T=sc['T_geomean'], **st))
    json.dump(rows, open(OUT / 'results.json', 'w'), indent=1)
    print('role     neuron      pole dose |h|frac   KL     temp_share  r2_temp slope   r_lens r2_both   dH')
    for r in rows:
        print(f'{r["role"]:8s} L{r["layer"]}:{r["neuron"]:<6d} {r["pole"]}   {r["dose"]}x  {r["frac_h"]:.3f}  {r["kl"]:.4f}   {r["temp_share_kl"]:+.2f}      '
              f'{r["r2_temp"]:.2f}  {r["slope"]:+.3f}  {r["r_lens"]:+.2f}   {r["r2_both"]:.2f}  {r["dH"]:+.3f}')
    for dose in (1, 4):
        for role in ('writer', 'control'):
            sel = [r for r in rows if r['role'] == role and r['dose'] == dose]
            if not sel:
                continue
            m = lambda k: np.median([r[k] for r in sel])
            print(f'{dose}x {role:8s} (n={len(sel):2d}): median KL {m("kl"):.4f}, temp_share {m("temp_share_kl"):+.2f}, r2_temp {m("r2_temp"):.2f}, '
                  f'r_lens {m("r_lens"):+.2f}, r2_both {m("r2_both"):.2f}, |dH| {np.median([abs(r["dH"]) for r in sel]):.3f}')


if __name__ == '__main__':
    with torch.no_grad():
        main()
