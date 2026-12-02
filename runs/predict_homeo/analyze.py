#!/usr/bin/env python3
"""Analysis of the predictability-homeostat test (run.sh; homeo-ident --probe-rows output OUT.{bin,meta.json}).

Per dose and direction p (basis row p, pushed alone by +-dose x |h|):
  kappa_p     -(dproj(+) - dproj(-))[p] / (2 dose |h|), the fraction of the sustained push along u_p that the model
              undoes through what it writes (ident_fit.py's self-kappa with z = e_p), averaged over lags in a window
              and over prefixes; SE over prefixes. Lag-0 response must be 0.
  entropy     odd part (H(+) - H(-)) / 2 of the next-token entropy per lag, per unit dose. Lag 0 is the push's direct
              effect (no token written yet); later lags add the effect of what was written. A predictability
              homeostat shrinks the gap with lag (its writing counteracts the push); an amplifier grows it.
              Even part (H(+) + H(-)) / 2 - H(unsteered) shows the nonlinear (both-sign) effect.
  by sign     H(arm) - H(unsteered) for each sign, at lag 0 and averaged over lags 1-47 (nats), since the response
              need not be symmetric.
Writes OUT.analysis.json; prints the tables. Directions are named from basis.json next to this script.

usage (from ~/prog/llm-tests): python3 base-model-welfare/runs/predict_homeo/analyze.py OUT_PREFIX
"""
import json
import os
import sys

import torch  # noqa: F401  (torch first: it loads the libz numpy needs on this machine)
import numpy as np  # noqa: E402

WINDOWS = [(1, 12), (13, 31), (32, 47)]
ENT_BINS = [(0, 0), (1, 4), (5, 12), (13, 31), (32, 47)]


def load(prefix):
    m = json.load(open(prefix + '.meta.json'))
    NP, G, K, rb = m['n_prefix'], m['n_gen'], m['k'], m['record_bytes']
    raw = open(prefix + '.bin', 'rb').read()
    recs = []
    for r in range(len(raw) // rb):
        b, o = raw[r * rb:(r + 1) * rb], 0
        dproj = np.frombuffer(b, np.float16, NP * G * K, o).reshape(NP, G, K).astype(np.float64); o += NP * G * K * 2
        dnorm = np.frombuffer(b, np.float32, NP * G, o).reshape(NP, G).astype(np.float64); o += NP * G * 4
        ent = np.frombuffer(b, np.float32, NP * G, o).reshape(NP, G).astype(np.float64); o += NP * G * 4
        tok = np.frombuffer(b, np.int32, NP * G, o).reshape(NP, G); o += NP * G * 4
        fd = np.frombuffer(b, np.int32, NP, o); o += NP * 4
        ep = np.frombuffer(b, np.int32, NP, o); o += NP * 4
        assert o == rb
        ent = np.where(tok >= 0, ent, np.nan)  # after an endpoint
        recs.append(dict(dproj=dproj, dnorm=dnorm, ent=ent, tok=tok, first_div=fd, endpoint=ep))
    return m, recs


def mean_se(x):
    """x [NP]: mean and SE over prefixes, NaN-aware."""
    x = x[~np.isnan(x)]
    return (float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))) if len(x) > 1 else (float('nan'), float('nan'))


def main():
    prefix = sys.argv[1]
    m, recs = load(prefix)
    K, P, G, hn = m['k'], m['n_probe'], m['n_gen'], m['resid_norm']
    assert m.get('probe_rows'), 'not a --probe-rows run'
    names = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'basis.json')))['rows'][:K]
    base = recs[0]
    res = {'meta': {k: m[k] for k in ('layer', 'k', 'n_prefix', 'n_gen', 'doses', 'resid_norm')}, 'names': names,
           'records_done': len(recs), 'doses': {}}
    print(f"layer {m['layer']}, {m['n_prefix']} prefixes, {G} generated, |h| {hn:.1f}; {len(recs)} of {1 + len(m['doses']) * P * 2} records")
    for di, dose in enumerate(m['doses']):
        a = dose * hn
        out = {}
        print(f'\n=== dose {dose} (push {a:.1f})')
        hdr = f"{'direction':16s} " + ' '.join(f'kappa {w0}-{w1:<9d}' for w0, w1 in WINDOWS) + ' | ' + \
              ' '.join(f'dH/dose {b0}-{b1:<6d}' for b0, b1 in ENT_BINS) + ' | even dH 13-31 | div by lag 4 | endpoints'
        print(hdr)
        for p in range(P):
            ip, im = 1 + (di * P + p) * 2, 2 + (di * P + p) * 2
            if im >= len(recs):
                break
            rp, rm = recs[ip], recs[im]
            r = (rp['dproj'][:, :, p] - rm['dproj'][:, :, p]) / (2 * a)  # [NP, G]
            lag0 = float(np.nanmax(np.abs(np.concatenate([rp['dproj'][:, 0], rm['dproj'][:, 0]]))))
            kap = {f'{w0}-{min(w1, G - 1)}': mean_se(-np.nanmean(r[:, w0:w1 + 1], axis=1)) for w0, w1 in WINDOWS if w0 < G}
            odd = (rp['ent'] - rm['ent']) / 2 / dose
            even = (rp['ent'] + rm['ent']) / 2 - base['ent']
            ent = {f'{b0}-{min(b1, G - 1)}': mean_se(np.nanmean(odd[:, b0:b1 + 1], axis=1)) for b0, b1 in ENT_BINS if b0 < G}
            ev = mean_se(np.nanmean(even[:, 13:32], axis=1)) if G > 31 else (float('nan'), float('nan'))
            div4 = float(np.mean([(x['first_div'] >= 0) & (x['first_div'] <= 4) for x in (rp, rm)]))
            n_ep = int(sum((x['endpoint'] > 0).sum() for x in (rp, rm)))
            by_sign = {sg: {'lag0': mean_se(x['ent'][:, 0] - base['ent'][:, 0]),
                            'lags1+': mean_se(np.nanmean(x['ent'][:, 1:] - base['ent'][:, 1:], axis=1))} for sg, x in (('+', rp), ('-', rm))}
            out[names[p]] = {'kappa': kap, 'lag0_max': lag0, 'odd_entropy_per_dose': ent, 'even_entropy_13_31': ev,
                             'entropy_by_sign': by_sign, 'diverged_by_lag4': div4, 'endpoints': n_ep}
            print(f'{names[p]:16s} ' + ' '.join(f'{v[0]:+.3f}+-{v[1]:.3f}    ' for v in kap.values()) + ' | ' +
                  ' '.join(f'{v[0]:+.2f}+-{v[1]:.2f}    ' for v in ent.values()) + f' | {ev[0]:+.3f}+-{ev[1]:.3f} | '
                  f'{div4:.2f} | {n_ep}' + (f'   (lag-0 response {lag0:.2g}: should be ~0)' if lag0 > 1e-3 * a else ''))
        rnd = [v['kappa']['13-31'][0] for k, v in out.items() if k.startswith('random') and '13-31' in v['kappa']]
        if rnd:
            print(f'random directions, kappa 13-31: mean {np.nanmean(rnd):+.3f}, range {np.nanmin(rnd):+.3f} .. {np.nanmax(rnd):+.3f} (n {len(rnd)})')
        print('entropy change by sign, H(arm) - H(unsteered) in nats: lag 0 | mean over lags 1+')
        for k, v in out.items():
            b = v['entropy_by_sign']
            print(f"  {k:16s} +u: {b['+']['lag0'][0]:+.3f} | {b['+']['lags1+'][0]:+.3f}+-{b['+']['lags1+'][1]:.3f}    "
                  f"-u: {b['-']['lag0'][0]:+.3f} | {b['-']['lags1+'][0]:+.3f}+-{b['-']['lags1+'][1]:.3f}")
        res['doses'][str(dose)] = out
    json.dump(res, open(prefix + '.analysis.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
