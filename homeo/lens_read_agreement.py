#!/usr/bin/env python3
"""Read-level agreement between the two halves of a lens fit (neuron-lens's lens validation, findings section 1):
for random MLP neurons, the top tokens of their S read (input side) / R write read (output side) from each half.

S read  (block L neuron): c . K (e_v - e_mean), c = unit(gate_row * g_mid) + unit(up_row * g_mid); K = S-lens at block
        L-1's output (approximating their MLP-input site), or with
        --s-halves on .mid.jlns fits the S-lens at block L's MLP input (their site)
R write (block L neuron): W_U . rms_norm(J_L w, g_final), w = W_down[:, n] * g_post_ffw; J_L = R-lens at block L's output
Each half normalized by its own position count; scale does not matter for either read. Baselines: the same reads
with the lens replaced by the identity (embedding read / logit lens).
"""
import struct
import sys

import torch
import numpy as np

sys.path.insert(0, '/home/bepis/prog/llm-tests/llama.cpp/gguf-py')
from gguf import GGUFReader  # noqa: E402
from gguf.quants import dequantize  # noqa: E402

torch.set_num_threads(32)
ROOT = '/home/bepis/prog/llm-tests/'
NE = 6144
rd = GGUFReader('/home/bepis/prog/SimpleBot/models/GLM-4-32B-Base-32K.i1-Q4_K_S.gguf')
T = {t.name: t for t in rd.tensors}


def W(name):  # dequantized, numpy order (ne1, ne0): rows are ggml rows
    t = T[name]
    a = dequantize(t.data, t.tensor_type).reshape([int(x) for x in reversed(t.shape)])
    return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))


def hdr(p):
    with open(p, 'rb') as f:
        return struct.unpack('<4I2Q', f.read(32))


def mm(p):
    return np.memmap(p, dtype=np.float32, mode='r', offset=32, shape=(61, NE, NE))  # [l, j, i] = M[i, j]


# kept tokens: >= 5 occurrences in our corpora
ids = np.concatenate([np.fromfile(ROOT + 'data/mixed_ids.bin', dtype=np.int32), np.fromfile(ROOT + 'data/fineweb_ids.bin', dtype=np.int32)])
emb = W('token_embd.weight')                         # [V, d]
V = emb.shape[0]
counts = np.bincount(ids, minlength=V)[:V]
kept = torch.from_numpy(np.nonzero(counts >= 5)[0])
print(f'vocab {V}, kept {len(kept)}', flush=True)
emb_c = emb[kept] - emb[kept].mean(0)
emb_c = emb_c.half()
gen = torch.Generator().manual_seed(0)


def agree(sa, sb, k=10):
    ta, tb = sa.topk(k, dim=1).indices, sb.topk(k, dim=1).indices
    top1 = (ta[:, 0] == tb[:, 0]).float().mean().item()
    ov = np.mean([len(set(x.tolist()) & set(y.tolist())) / k for x, y in zip(ta, tb)])
    return top1, ov


def s_reads(c, K):  # c [n, d] covectors at block L-1's output, K [d_layer, d_emb] (None: identity)
    cs = c if K is None else c @ K
    cs = cs / cs.norm(dim=1, keepdim=True)
    return (cs.half() @ emb_c.T).float()


def s_lens(halves=None):
    p0, p1 = halves or (ROOT + 'lensfit/keep.slens_rollout_mixed.s0of2.jlns', ROOT + 'lensfit/keep.slens_rollout_mixed.s1of2.jlns')
    n0, n1 = hdr(p0)[5], hdr(p1)[5]
    a, b = mm(p0), mm(p1)
    return lambda l: (torch.from_numpy(a[l].T.copy()) / n0, torch.from_numpy(b[l].T.copy()) / n1)


def run_s(layers, n=256, halves=None):
    # MLP-input fits (.mid.jlns) read block L's own MLP input; block-output fits read block L-1's output
    mid = bool(halves) and all(h.endswith('.mid.jlns') for h in halves)
    get = s_lens(halves)
    title = f'{halves[0].split("/")[-1]} vs {halves[1].split("/")[-1]}' if halves else '2026-11-11 S-lens, even vs odd windows'
    print(f'== S read (input side), {title}{" (MLP-input site)" if mid else ""}; top-1 agreement / top-10 overlap')
    for L in layers:
        up = W(f'blk.{L}.ffn_up.weight')               # [2 f, d]
        g = W(f'blk.{L}.ffn_norm.weight')
        f = up.shape[0] // 2
        sel = torch.randperm(f, generator=gen)[:n]
        a = up[sel] * g
        b = up[f + sel] * g
        c = a / a.norm(dim=1, keepdim=True) + b / b.norm(dim=1, keepdim=True)
        KA, KB = get(L if mid else L - 1)
        sA, sB, sI = s_reads(c, KA), s_reads(c, KB), s_reads(c, None)
        h = agree(sA, sB); iA = agree(sA, sI); iB = agree(sB, sI)
        print(f'  block {L:2d}: halves {h[0]:.2f} / {h[1]:.2f}   vs identity read: even {iA[0]:.2f} / {iA[1]:.2f}, odd {iB[0]:.2f} / {iB[1]:.2f}', flush=True)
        del up


def target_block(arr):  # the R-lens target block: the last stored block (J_target = the identity, sampled)
    return max(l for l in range(arr.shape[0]) if np.any(arr[l, :4]))


def cv(J, JT):
    """Identity control variate. J_target = (1/N) sum u u^T exactly (E = I), so J - beta (J_target - I) stays unbiased.
    The probes' sampling noise enters J through its scalar (identity) part, so beta = tr(J) / d is the best scalar
    coefficient (fitted per block on the v2 halves it matched the mean diagonal: 0.20 at block 5, 0.46 at 40, 1.01 at 58)."""
    beta = torch.diagonal(J).mean()
    return J - beta * (JT - torch.eye(NE))


def run_r(layers, n=256, halves=None, use_cv=False):
    if halves:  # two independent fits (e.g. the shards of one fit), each normalized by its own position count
        pa, pb = halves
        na, nb_ = hdr(pa)[5], hdr(pb)[5]
        a, b = mm(pa), mm(pb)
        getB = lambda L: torch.from_numpy(b[L].T.copy()) / nb_
        title = f'{pa.split("/")[-1]} vs {pb.split("/")[-1]}'
    else:
        pa, pm = '/mnt/models/jlens/rlens_rollout_w128.jlns', '/mnt/models/jlens/rlens_rollout_mixed.jlns'
        na, nm = hdr(pa)[5], hdr(pm)[5]
        a, m = mm(pa), mm(pm)
        getB = lambda L: (torch.from_numpy(m[L].T.copy()) - torch.from_numpy(a[L].T.copy())) / (nm - na)
        title = 'old R-lens, windows 0-1999 vs 2000-3929'
    getA = lambda L: torch.from_numpy(a[L].T.copy()) / na
    if use_cv:
        ta, tb = target_block(a), target_block(b if halves else m)
        JAT, JBT = getA(ta), getB(tb)
        getA0, getB0 = getA, getB
        getA, getB = (lambda L: cv(getA0(L), JAT)), (lambda L: cv(getB0(L), JBT))
        title += f', identity control variate (target blocks {ta}, {tb})'
    wu = W('output.weight')[kept].half()               # [kept, d]
    gf = W('output_norm.weight')
    print(f'== R write (output side), {title}; top-1 agreement / top-10 overlap')
    for L in layers:
        down = W(f'blk.{L}.ffn_down.weight')           # [d, f]
        gp = W(f'blk.{L}.post_ffw_norm.weight')
        f = down.shape[1]
        sel = torch.randperm(f, generator=gen)[:n]
        w = (down[:, sel] * gp[:, None]).T             # [n, d] write vectors
        JA = getA(L)                                   # J[i, j]: target i <- block L j
        JB = getB(L)
        def reads(J):
            y = w if J is None else w @ J.T           # rows (J w)^T
            y = y / y.pow(2).mean(dim=1, keepdim=True).add(1e-6).sqrt() * gf
            return (y.half() @ wu.T).float()
        rA, rB, rI = reads(JA), reads(JB), reads(None)
        h = agree(rA, rB); iA = agree(rA, rI); iB = agree(rB, rI)
        print(f'  block {L:2d}: halves {h[0]:.2f} / {h[1]:.2f}   vs logit lens: A {iA[0]:.2f} / {iA[1]:.2f}, B {iB[0]:.2f} / {iB[1]:.2f}', flush=True)
        del down


# usage: lens_read_agreement.py [s] [r] [--r-halves A.jlns B.jlns] [--s-halves A.jlns B.jlns] [--cv]
#   s: the 2026-11-11 S-lens halves, r: the old R-lens's two fits (paths above), --r-halves: any two R-lens fits,
#   --s-halves: any two S-lens fits (both .mid.jlns: the MLP-input site, block L's own input)
#   --cv: R reads with the identity control variate (J - J_target + I)
# Caveat for 'r': the old jlens-fit seeded its probe stream once per run, so the continuation (windows 2000+) reused
# the first run's probe vectors and the two "fits" share noise; their agreement is inflated. Use independent shards.
# First results (2026-11-12): S read halves top-1 0.62 at block 1, 0.09 at 2, ~0 from 4; R write halves 0.01-0.05 at
# blocks 5-20, 0.16 at 40, 0.45-0.48 at 50-55 (neuron-lens's Qwen lenses: 0.89-0.99)
if __name__ == '__main__':
    if 's' in sys.argv[1:]:
        run_s((1, 2, 4, 8, 12, 16, 24, 40))
    if 'r' in sys.argv[1:]:
        run_r((5, 10, 20, 30, 40, 43, 50, 55), use_cv='--cv' in sys.argv)
    if '--s-halves' in sys.argv:
        i = sys.argv.index('--s-halves')
        run_s((1, 2, 4, 8, 12, 16, 24, 30, 40, 50, 55), halves=(sys.argv[i + 1], sys.argv[i + 2]))
    if '--r-halves' in sys.argv:
        i = sys.argv.index('--r-halves')
        run_r((5, 10, 20, 30, 40, 43, 50, 55), halves=(sys.argv[i + 1], sys.argv[i + 2]), use_cv='--cv' in sys.argv)
