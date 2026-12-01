#!/usr/bin/env python3
"""Stage 1 of the neuron-lens port, neurons: weight-only reads of every pole through the lenses
(neuronlens/catalog/glm-4-32b-base-32k/neurons/reads/L{LL}.parquet, their schema).

Ported from stdlogits/neuron-lens (`scripts/08_reads.py` `neurons`, `neuron_lens/readout.py`,
`neuron_lens/neurons.py`), MIT License, Copyright (c) 2026 a9lim and treetowntree. Per pole (+w, -w):
- write_R(_z): the write through the R-lens, softmax(W_U · norm(J^out_L w)) (the logit lens at the last layer,
  where our J^out_60 is the identity);
- write_S(_z): the write as a covector through the S-lens to the layer's output, ±w · K^out_L (e_v - ē);
- write_orth_R/S(_z): the same of the write minus its components along the neuron's gate and up rows;
- read_R(_z): the read direction â ± b̂ (the up row alone, ∓b̂, on SiLU's negative lobe) through J^mid_L;
- read_S(_z): the read direction through the S-lens to the MLP input, c · K^mid_L (e_v - ē);
- w_norm, cos_gate_up, cos_write_gate, cos_write_up, null_share, vocab_skew, vocab_kurt.
`_z` lists z-score each token across the layer's poles (the read_R halves separately, read_S across all 2f).

GLM specifics: the write is γ_post_ffw ⊙ W_down[:, n], the read rows are the fused ffn_up's gate / up rows times
ffn_norm's γ (common.mlp); no softcap; final-norm eps 1e-6 as theirs. The S columns need the S-lens files
(lensfit/slens_exact{,.mid}.jlns); without them they are left out and the layer can be redone later. Lobe signs
default to +1 until the acts tables carry neg_lobe (common.lobe_signs); the source is in the file metadata.

usage (from ~/prog/llm-tests): python3 base-model-welfare/homeo/neuronlens/reads.py --layers 0-60 [--device cuda]
       [--threads 48]   |   ... reads.py --show 51:6232,55:20795   (print a few neurons' reads from the tables)
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from neuronlens import common as C  # noqa: E402
import torch  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

NULL_SHARE = 0.01  # the bottom 1% of W_U diag(γ)'s singular directions
EPS = 1e-6         # their final-norm eps for reads


def rms_norm_columns(t: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
    return t * torch.rsqrt(t.pow(2).mean(0, keepdim=True) + EPS) * gamma[:, None]


def transport(vectors: torch.Tensor, jacobian: torch.Tensor | None) -> torch.Tensor:
    vectors = vectors.float()
    return vectors if jacobian is None else jacobian.to(vectors.device, torch.float32) @ vectors


def layer_reads(vectors, unembed, gamma, jacobian=None, *, signs=(1, -1), k=10, kz=8, chunk=1024) -> dict:
    """Their `readout.layer_reads` (no softcap): per sign, top-k softmax probabilities / ids and the top-kz ids / values
    by layer-contrastive z (each token's logit z-scored across the columns); skew and kurtosis for sign +."""
    gamma = gamma.to(vectors.device, torch.float32)
    t = rms_norm_columns(transport(vectors, jacobian), gamma)
    logits = unembed @ t.to(unembed.dtype)
    n = logits.shape[1]
    total = torch.zeros(logits.shape[0], device=logits.device)
    sq = torch.zeros_like(total)
    for s in range(0, n, chunk):
        lg = logits[:, s:s + chunk].float()
        total += lg.sum(1)
        sq += lg.pow(2).sum(1)
    mean = total / n
    std = (sq / n - mean.pow(2)).clamp_min(1e-8).sqrt()
    out = {'ids': {s: [] for s in signs}, 'probs': {s: [] for s in signs},
           'zids': {s: [] for s in signs}, 'z': {s: [] for s in signs}, 'skew': [], 'kurt': []}
    for s in range(0, n, chunk):
        lg = logits[:, s:s + chunk].float()
        z = (lg - mean[:, None]) / std[:, None]
        for sign in signs:
            top, idx = (sign * lg).topk(k, dim=0)
            out['probs'][sign].append((top - (sign * lg).logsumexp(0, keepdim=True)).exp().T.cpu())
            out['ids'][sign].append(idx.T.cpu())
            zt = (sign * z).topk(kz, dim=0)
            out['zids'][sign].append(zt.indices.T.cpu())
            out['z'][sign].append(zt.values.T.cpu())
        c = lg - lg.mean(0, keepdim=True)
        var = c.pow(2).mean(0)
        out['skew'].append((c.pow(3).mean(0) / var.pow(1.5)).cpu())
        out['kurt'].append((c.pow(4).mean(0) / var.pow(2)).cpu())
    return {key: {s: torch.cat(v[s]) for s in signs} if isinstance(v, dict) else torch.cat(v) for key, v in out.items()}


def s_tops(cov: torch.Tensor, emb: torch.Tensor, signs, k: int, chunk: int = 2048) -> dict:
    """Their `readout.s_tops`: S-lens reads of unit covector rows over the kept centred embeddings, per sign the top
    raw scores and the top layer-contrastive z (each token's score z-scored across the rows)."""
    n, dev = len(cov), cov.device
    s1, s2 = torch.zeros(len(emb), device=dev), torch.zeros(len(emb), device=dev)
    for s in range(0, n, chunk):
        sc = (cov[s:s + chunk].to(emb.dtype) @ emb.T).float()
        s1 += sc.sum(0)
        s2 += sc.pow(2).sum(0)
    mean = s1 / n
    std = (s2 / n - mean.pow(2)).clamp_min(1e-12).sqrt()
    out = {(kind, sign): [] for kind in ('raw', 'z') for sign in signs}
    for s in range(0, n, chunk):
        sc = (cov[s:s + chunk].to(emb.dtype) @ emb.T).float()
        for sign in signs:
            out['raw', sign].append((sign * sc).topk(k, dim=1))
            out['z', sign].append((sign * (sc - mean) / std).topk(k, dim=1))
    return {key: (torch.cat([x.indices for x in v]).cpu(), torch.cat([x.values for x in v]).cpu()) for key, v in out.items()}


def read_rows(a, b, lobe):
    """[2f, d]: â ± b̂, and the up row alone, ∓b̂, for poles on SiLU's negative lobe."""
    return torch.where(lobe.to(a)[:, None] < 0, torch.cat([-b, b]), torch.cat([a + b, a - b]))


def write_cosines(write, a, b, lobe):
    w = (write / write.norm(dim=0, keepdim=True)).T
    x, y = (w * a).sum(1), (w * b).sum(1)
    return torch.cat([x, -x]) * lobe.to(x), torch.cat([y, y]) * lobe.to(x)


def orthogonal_write(write, a, b):
    b2 = b - (a * b).sum(1, keepdim=True) * a
    b2 = b2 / b2.norm(dim=1, keepdim=True)
    w = write.T
    return (w - (w * a).sum(1, keepdim=True) * a - (w * b2).sum(1, keepdim=True) * b2).T


def run(layers: list, dev: str) -> None:
    lowp = torch.float16 if dev.startswith('cuda') else torch.float32  # their fp16 products; fp32 on the CPU
    keep = C.kept()
    print(f'kept {len(keep)} of {len(C.raw_vocab())} tokens; device {dev}', flush=True)
    wu_full = C.W('output.weight')
    gamma = C.W('output_norm.weight').to(dev)
    unembed = wu_full[keep].to(dev, lowp)
    wu = wu_full * C.W('output_norm.weight')
    null = torch.linalg.eigh((wu.T @ wu).double())[1][:, :max(1, int(NULL_SHARE * wu.shape[1]))].float().to(dev)  # ascending
    del wu, wu_full
    emb = C.W('token_embd.weight')[keep]
    emb = (emb - emb.mean(0)).to(dev, lowp)
    J_out, J_mid = C.Lens('R_out'), C.Lens('R_mid')
    has_s = C.have_lens('S_out') and C.have_lens('S_mid')
    K_out, K_mid = (C.Lens('S_out'), C.Lens('S_mid')) if has_s else (None, None)
    print(f'R-lens {C.LENS["R_out"]} (+ mid); S-lens {"%s (+ mid)" % C.LENS["S_out"] if has_s else "absent: no S columns"}', flush=True)
    for layer in layers:
        t0 = time.perf_counter()
        w = C.mlp(layer)
        wd = w['write'].to(dev)
        f = wd.shape[1]
        a, b = w['gate'], w['up']
        a, b = (a / a.norm(dim=1, keepdim=True)).to(dev), (b / b.norm(dim=1, keepdim=True)).to(dev)
        del w
        lobe, lobe_src = C.lobe_signs(layer)
        cols = C.neuron_keys(layer, f)
        w_norm, cos_gate_up = wd.norm(dim=0).cpu(), (a * b).sum(1).cpu()
        cos_gate, cos_up = write_cosines(wd, a, b, lobe.to(dev))
        cols['w_norm'] = C.pa.array(torch.cat([w_norm, w_norm]).numpy())
        cols['cos_gate_up'] = C.pa.array(torch.cat([cos_gate_up, cos_gate_up]).numpy())
        cols['cos_write_gate'], cols['cos_write_up'] = C.pa.array(cos_gate.cpu().numpy()), C.pa.array(cos_up.cpu().numpy())
        cols['null_share'] = C.pa.array(torch.cat([((null.T @ wd).pow(2).sum(0) / wd.pow(2).sum(0)).cpu()] * 2).numpy())
        logit = layer_reads(wd, unembed, gamma, None, signs=(1,), k=1, kz=1)
        cols['vocab_skew'] = C.pa.array(torch.cat([logit['skew'], -logit['skew']]).numpy())
        cols['vocab_kurt'] = C.pa.array(torch.cat([logit['kurt'], logit['kurt']]).numpy())
        jo = J_out[layer].to(dev)
        r = layer_reads(wd, unembed, gamma, jo, k=C.TOP, kz=C.TOP)
        C.put(cols, 'write_R', keep[torch.cat([r['ids'][1], r['ids'][-1]])], torch.cat([r['probs'][1], r['probs'][-1]]))
        C.put(cols, 'write_R_z', keep[torch.cat([r['zids'][1], r['zids'][-1]])], torch.cat([r['z'][1], r['z'][-1]]))
        orth = orthogonal_write(wd, a, b)
        if has_s:
            ko = K_out[layer].to(dev)
            sw = (ko.T @ wd).T  # [f, d_in]: each write as a covector on the embeddings
            s = s_tops(sw / sw.norm(dim=1, keepdim=True), emb, (1, -1), C.TOP)
            for kind, name in (('raw', 'write_S'), ('z', 'write_S_z')):
                C.put(cols, name, keep[torch.cat([s[kind, 1][0], s[kind, -1][0]])], torch.cat([s[kind, 1][1], s[kind, -1][1]]))
            del sw
        r = layer_reads(orth, unembed, gamma, jo, k=C.TOP, kz=C.TOP)
        C.put(cols, 'write_orth_R', keep[torch.cat([r['ids'][1], r['ids'][-1]])], torch.cat([r['probs'][1], r['probs'][-1]]))
        C.put(cols, 'write_orth_R_z', keep[torch.cat([r['zids'][1], r['zids'][-1]])], torch.cat([r['z'][1], r['z'][-1]]))
        if has_s:
            so = (ko.T @ orth).T
            s = s_tops(so / so.norm(dim=1, keepdim=True), emb, (1, -1), C.TOP)
            for kind, name in (('raw', 'write_orth_S'), ('z', 'write_orth_S_z')):
                C.put(cols, name, keep[torch.cat([s[kind, 1][0], s[kind, -1][0]])], torch.cat([s[kind, 1][1], s[kind, -1][1]]))
            del so, ko
        del orth, jo
        c = read_rows(a, b, lobe.to(dev))  # [2f, d]: the read directions, + poles then -
        jm = J_mid[layer].to(dev)
        reads = [layer_reads(c[i * f:(i + 1) * f].T, unembed, gamma, jm, signs=(1,), k=C.TOP, kz=C.TOP) for i in (0, 1)]
        C.put(cols, 'read_R', keep[torch.cat([r['ids'][1] for r in reads])], torch.cat([r['probs'][1] for r in reads]))
        C.put(cols, 'read_R_z', keep[torch.cat([r['zids'][1] for r in reads])], torch.cat([r['z'][1] for r in reads]))
        del jm, reads
        if has_s:
            cs = c @ K_mid[layer].to(dev)
            s = s_tops(cs / cs.norm(dim=1, keepdim=True), emb, (1,), C.TOP)
            for kind, name in (('raw', 'read_S'), ('z', 'read_S_z')):
                C.put(cols, name, keep[s[kind, 1][0]], s[kind, 1][1])
            del cs
        meta = {'R_out': C.LENS['R_out'], 'R_mid': C.LENS['R_mid'], 'S_out': C.LENS['S_out'] if has_s else 'none',
                'S_mid': C.LENS['S_mid'] if has_s else 'none', 'lobe': lobe_src, 'kept': len(keep), 'model': C.MODEL}
        C.write(cols, C.neuron_table('reads', layer), meta)
        print(f'{time.strftime("%H:%M:%S")} neurons L{layer}: {2 * f} poles in {time.perf_counter() - t0:.0f}s', flush=True)


def show(spec: str, k: int = 8) -> None:
    """Print the token lists of a few neurons (L:J[,L:J...]) from the reads tables."""
    for item in spec.split(','):
        L, J = map(int, item.split(':'))
        p = C.neuron_table('reads', L)
        if not p.exists():
            print(f'L{L}: no reads table')
            continue
        t = pq.read_table(p)
        names = [n[:-4] for n in t.column_names if n.endswith('_str')]
        f = len(t) // 2
        print(f'== L{L}:{J}  w_norm {t["w_norm"][J].as_py():.3f}  cos_gate_up {t["cos_gate_up"][J].as_py():+.3f}  '
              f'null_share {t["null_share"][J].as_py():.3f}  vocab_skew {t["vocab_skew"][J].as_py():+.2f}  '
              f'vocab_kurt {t["vocab_kurt"][J].as_py():.1f}')
        for row, pole in ((J, '+'), (f + J, '-')):
            print(f'  pole {pole}  cos_write_gate {t["cos_write_gate"][row].as_py():+.3f}  cos_write_up {t["cos_write_up"][row].as_py():+.3f}')
            for n in names:
                print(f'    {n:15s} {t[n + "_str"][row].as_py()}')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--layers')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--threads', type=int, default=48)
    ap.add_argument('--show')
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.show:
        show(a.show)
    if a.layers:
        with torch.no_grad():
            run(C.parse_layers(a.layers), a.device)


if __name__ == '__main__':
    main()
