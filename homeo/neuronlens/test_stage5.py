#!/usr/bin/env python3
"""Checks of stage 5 (`jlens-firings`) against independent computations, on a CPU test run with --dump.

  python3 test_stage5.py --out OUT --dump DUMP [--ref-dump DUMP2] [--docs 0,1970] [--blocks 0-3]

1. sources: every dumped source firing recomputed in float64 from the dumped taps (z~, a~, the norm scales, h_mid)
   and weights dequantized by gguf-py (an implementation independent of ggml's): r_g.x, r_u.x, the embedding share, the
   head shares, the neuron shares (sum and the top-256 list), and the recomposition emb + heads + neurons = h_mid.
2. blocks: each block in --blocks recomputed in float64 from the previous block's tapped output (block 0 from the
   embeddings): attention (NORM rope on 64 of 128 dims, GQA, causal softmax), z, the post-attention scale, h_mid, the
   activations, the post-MLP scale and output, against the taps.
3. stage 2: the activation at each top firing of the dumped layers (our forward on this backend) against top_val from
   the stage-2 pass (libllama's GLM4 graph on the GPU).
4. tool outputs: rec (r_g.x, r_u.x, mean x^2, s_pf) and the firing sums of poles with one firing, against the taps.
5. --ref-dump: the taps of a run without the int8 round-trip (the forward must be unchanged by it).
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from neuronlens import common as C  # noqa: E402
from neuronlens import stage5_io as IO  # noqa: E402
import torch  # noqa: E402
import numpy as np  # noqa: E402

D, F, H, HD, HKV, NROT, EPS = C.N_EMBD, C.N_FF, C.N_HEAD, 128, C.N_HEAD_KV, 64, 1e-5


class Taps:
    """doc{d}.taps.f32: per layer 0..Lmax z~ [T][d], spa [T], hmid [T][d], a~ [T][f], spf [T], mlp [T][d], raw a [T][f];
    then hfinal [T][d]. z~ / a~ are the int8 round-trips the writes use (equal to z / raw a without --q8-roundtrip)."""

    def __init__(self, path, T=256):
        n_layer_bytes = T * (3 * D + 2 * F + 2)
        a = np.fromfile(path, dtype=np.float32)
        self.Lmax = (len(a) - T * D) // n_layer_bytes - 1
        assert (self.Lmax + 1) * n_layer_bytes + T * D == len(a), path
        self.l = []
        o = 0
        for _ in range(self.Lmax + 1):
            t = {}
            for name, n in (('z', D), ('spa', 1), ('hmid', D), ('a', F), ('spf', 1), ('mlp', D), ('araw', F)):
                t[name] = a[o:o + T * n].reshape(T, n) if n > 1 else a[o:o + T]
                o += T * n
            self.l.append(t)
        self.hfinal = a[o:o + T * D].reshape(T, D)


def parse_src(path):
    out = []
    lines = open(path).read().splitlines()
    for i in range(0, len(lines), 4):
        h = lines[i].split()
        kv = {h[j]: h[j + 1] for j in range(1, len(h) - 1, 2)}
        rec = {k: (int(v) if k in ('L', 'row', 'k', 'pos') else float(v)) for k, v in kv.items()}
        rec['heads_v'] = np.array([float(x) for x in lines[i + 1].split()[1:]])
        rec['driven'] = [(int(x.split(':')[0]), float(x.split(':')[1])) for x in lines[i + 2].split()[1:]]
        rec['with'] = [int(x) for x in lines[i + 3].split()[1:]]
        out.append(rec)
    return out


_W = {}


def W64(name):
    if name not in _W:
        _W[name] = C.W(name).double()
    return _W[name]


def gamma(name):
    return C.W(name).double()


def rel(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-30))


def check_sources(taps, recs, tokens, report):
    """Every dumped firing's split recomputed in float64, streaming the source layers (one layer's weights at a time)."""
    worst = {'dg': 0, 'emb': 0, 'heads': 0, 'nsum': 0, 'sum1': 0, 'recomp': 0, 'top_ids': 1.0, 'top_val': 0}
    emb_w = C.W('token_embd.weight')
    st = []
    for r in recs:
        M, row, pos = r['L'], r['row'], r['pos']
        n = row % F
        up = C.W(f'blk.{M}.ffn_up.weight')
        g = gamma(f'blk.{M}.ffn_norm.weight')
        rg, ru = up[n].double() * g, up[F + n].double() * g
        del up
        x = torch.from_numpy(taps.l[M]['hmid'][pos]).double()
        dg, du = float(rg @ x), float(ru @ x)
        worst['dg'] = max(worst['dg'], abs(dg - r['dg']) / abs(dg), abs(du - r['du']) / abs(du))
        c = 0.5 * (rg / dg + ru / du)
        e_vec = emb_w[int(tokens[pos])].double()
        st.append({'r': r, 'x': x, 'c': c, 'e': float(c @ e_vec), 'recomp': e_vec.clone(), 'heads': [], 'shares': []})
    for l in range(max(r['L'] for r in recs) + 1):
        wo = C.W(f'blk.{l}.attn_output.weight').double()  # [d_out, z]
        gpa = gamma(f'blk.{l}.post_attention_norm.weight')
        wd = C.W(f'blk.{l}.ffn_down.weight').double() if any(r['L'] > l for r in recs) else None  # [d, f]
        gpf = gamma(f'blk.{l}.post_ffw_norm.weight')
        for q in st:
            M, pos, c = q['r']['L'], q['r']['pos'], q['c']
            if l <= M:
                z = torch.from_numpy(taps.l[l]['z'][pos]).double()
                s = float(taps.l[l]['spa'][pos])
                q['heads'].append(((wo.T @ (c * gpa)) * z * s).view(H, HD).sum(1))
                q['recomp'] += gpa * (wo @ z) * s
            if l < M:
                a = torch.from_numpy(taps.l[l]['a'][pos]).double()
                s = float(taps.l[l]['spf'][pos])
                q['shares'].append((wd.T @ (c * gpf)) * a * s)
                q['recomp'] += gpf * (wd @ a) * s
        del wo, wd
    for q in st:
        r, x = q['r'], q['x']
        M, row, pos = r['L'], r['row'], r['pos']
        heads, shares, e = torch.cat(q['heads']), torch.cat(q['shares']), q['e']
        nsum = float(shares.sum())
        worst['emb'] = max(worst['emb'], abs(e - r['emb']))
        worst['heads'] = max(worst['heads'], float((heads - torch.from_numpy(r['heads_v'])).abs().max()))
        worst['nsum'] = max(worst['nsum'], abs(nsum - r['neurons']))
        worst['sum1'] = max(worst['sum1'], abs(e + float(heads.sum()) + nsum - 1))
        worst['recomp'] = max(worst['recomp'], float((q['recomp'] - x).norm() / x.norm()))
        # the top-256 list: ids (pole by the raw activation's sign) and values
        a_all = torch.cat([torch.from_numpy(taps.l[l]['araw'][pos]) for l in range(M)])
        pid = torch.arange(M * F) // F * 2 * F + torch.arange(M * F) % F + F * (a_all < 0).long()
        top = shares.abs().topk(256).indices
        ref = {int(pid[i]): float(shares[i]) for i in top}
        got = dict(r['driven'])
        common_ids = set(ref) & set(got)
        worst['top_ids'] = min(worst['top_ids'], len(common_ids) / 256)
        worst['top_val'] = max(worst['top_val'], max(abs(ref[i] - got[i]) for i in common_ids))
        if len(common_ids) < 256:
            kth = float(shares.abs()[top[-1]])
            miss = [abs(got[i]) for i in set(got) - set(ref)]
            report.append(f'  L{M} row {row}: {256 - len(common_ids)} ids differ at the 256th |share| ({kth:.3e}); '
                          f'the tool has {min(miss):.3e}-{max(miss):.3e} there')
        report.append(f'  L{M} row {row} pos {pos}: emb {e:+.4f} heads {float(heads.sum()):+.4f} neurons {nsum:+.4f} '
                      f'(sum - 1 = {e + float(heads.sum()) + nsum - 1:+.1e}); top source share {float(shares.abs().max()):.3f}, '
                      f'sum |share| {float(shares.abs().sum()) + float(heads.abs().sum()):.2f}')
    return worst


def rope_norm(x, pos):
    """ggml NORM-mode rope on the first NROT dims of each head: x [T, n_heads, HD]."""
    i = torch.arange(NROT // 2, dtype=torch.float64)
    theta = pos[:, None].double() * (10000.0 ** (-2 * i / NROT))[None]  # [T, 32]
    cos, sin = theta.cos()[:, None], theta.sin()[:, None]
    y = x.clone()
    x0, x1 = x[..., 0:NROT:2], x[..., 1:NROT:2]
    y[..., 0:NROT:2] = x0 * cos - x1 * sin
    y[..., 1:NROT:2] = x0 * sin + x1 * cos
    return y


def rms_norm(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w


def check_block(taps, l, tokens, report):
    T = taps.l[0]['hmid'].shape[0]
    if l == 0:
        h = C.W('token_embd.weight')[torch.from_numpy(tokens.astype(np.int64))].double()
    else:
        h = torch.from_numpy(taps.l[l - 1]['hmid'] + taps.l[l - 1]['mlp']).double()
    x = rms_norm(h, gamma(f'blk.{l}.attn_norm.weight'))
    q = (x @ W64(f'blk.{l}.attn_q.weight').T).view(T, H, HD)
    k = (x @ W64(f'blk.{l}.attn_k.weight').T).view(T, HKV, HD)
    v = (x @ W64(f'blk.{l}.attn_v.weight').T).view(T, HKV, HD)
    pos = torch.arange(T)
    q, k = rope_norm(q, pos), rope_norm(k, pos)
    kh = k[:, torch.arange(H) // (H // HKV)]  # [T, H, HD]
    vh = v[:, torch.arange(H) // (H // HKV)]
    s = torch.einsum('qhd,khd->hqk', q, kh) / HD ** 0.5
    s = s.masked_fill(torch.triu(torch.ones(T, T, dtype=torch.bool), 1)[None], float('-inf'))
    p = s.softmax(-1)
    z = torch.einsum('hqk,khd->qhd', p, vh).reshape(T, D)
    att = z @ W64(f'blk.{l}.attn_output.weight').T
    spa = torch.rsqrt(att.pow(2).mean(-1) + EPS)
    hmid = h + att * spa[:, None] * gamma(f'blk.{l}.post_attention_norm.weight')
    y = rms_norm(hmid, gamma(f'blk.{l}.ffn_norm.weight'))
    gu = y @ W64(f'blk.{l}.ffn_up.weight').T
    a = torch.nn.functional.silu(gu[:, :F]) * gu[:, F:]
    mr = a @ W64(f'blk.{l}.ffn_down.weight').T
    spf = torch.rsqrt(mr.pow(2).mean(-1) + EPS)
    mlp = mr * spf[:, None] * gamma(f'blk.{l}.post_ffw_norm.weight')
    t = taps.l[l]
    out = {}
    for name, ref in (('z', z), ('spa', spa), ('hmid', hmid), ('araw', a), ('spf', spf), ('mlp', mlp)):
        got = torch.from_numpy(np.asarray(t[name])).double().reshape(ref.shape)
        out[name] = float(((got - ref).norm() / ref.norm()))
    report.append(f'  block {l}: relative Frobenius error of the taps vs float64 torch: ' +
                  ', '.join(f'{k} {v:.2e}' for k, v in out.items()))
    return out


# their release's schemas (footers of qwen3-8b neurons/{firings,sources}/L08.parquet, read 2026-11-30)
READS = ['before_R', 'before_R_z', 'before_S', 'before_S_z', 'mlp_R', 'mlp_R_z', 'mlp_S', 'mlp_S_z', 'pred', 'pred_z']
FIRINGS_SCHEMA = [('layer', 'int16'), ('neuron', 'int16'), ('pole', 'int8'), ('n_firings', 'int16'), ('parallel', 'float'),
                  ('orthogonal', 'float')] + [x for r in READS for x in ((f'{r}_ids', 'fixed_size_list<element: int32>[64]'),
                                                                        (f'{r}_val', 'fixed_size_list<element: float>[64]'),
                                                                        (f'{r}_str', 'string'))]
SOURCES_SCHEMA = [('layer', 'int16'), ('neuron', 'int16'), ('pole', 'int8'), ('n_contexts', 'int16'), ('emb_share', 'float'),
                  ('neurons_share', 'float'), ('heads_share', 'float'),
                  ('driven_head_layer', 'fixed_size_list<element: int16>[64]'), ('driven_head', 'fixed_size_list<element: int16>[64]'),
                  ('driven_head_share', 'fixed_size_list<element: float>[64]'), ('driven_layer', 'fixed_size_list<element: int16>[64]'),
                  ('driven_neuron', 'fixed_size_list<element: int16>[64]'), ('driven_pole', 'fixed_size_list<element: int8>[64]'),
                  ('driven_share', 'fixed_size_list<element: float>[64]'), ('with_layer', 'fixed_size_list<element: int16>[64]'),
                  ('with_neuron', 'fixed_size_list<element: int16>[64]'), ('with_pole', 'fixed_size_list<element: int8>[64]'),
                  ('with_lift', 'fixed_size_list<element: float>[64]'), ('with_co', 'fixed_size_list<element: float>[64]')]


def schema_diff(path, expected):
    import pyarrow.parquet as pq
    got = [(f.name, str(f.type)) for f in pq.read_schema(path)]
    exp_names = [n for n, _ in expected]
    missing = [n for n in exp_names if n not in dict(got)]
    extra = [n for n, _ in got if n not in exp_names]
    wrong = [(n, t, dict(expected)[n]) for n, t in got if n in dict(expected) and dict(expected)[n] != t]
    order_ok = [n for n, _ in got if n in exp_names] == [n for n in exp_names if n in dict(got)]
    return missing, extra, wrong, order_ok


def check_tables(catalog, plan, out, dumps, report):
    """The parquet tables against their schema and the dumped per-firing values (poles with one processed firing).
    dumps: {doc: (Taps, parsed src records)}."""
    import pyarrow.parquet as pq
    from neuronlens import firings as FI
    done = out.done()
    f = out.n_ff
    for L in out.firing_layers:
        p = catalog / 'neurons' / 'firings' / f'L{L:02d}.parquet'
        missing, extra, wrong, order_ok = schema_diff(p, FIRINGS_SCHEMA)
        t = pq.read_table(p)
        keys = C.neuron_keys(L)
        keys_ok = all(t.column(k).combine_chunks().equals(keys[k]) for k in ('layer', 'neuron', 'pole'))
        lay = plan.layer(L)
        valid = (np.asarray(lay['top_val']) > 0) & done[np.asarray(lay['top_doc'])]
        cnt_ok = np.array_equal(t.column('n_firings').to_numpy(), valid.sum(1))
        fired = valid.sum(1) > 0
        ids = t.column('before_R_ids').combine_chunks().flatten().to_numpy().reshape(len(t), -1)
        vals = t.column('before_R_val').combine_chunks().flatten().to_numpy().reshape(len(t), -1)
        strs = t.column('before_R_str').to_pylist()
        pad_ok = bool((ids[~fired] == -1).all() and np.isnan(vals[~fired]).all() and all(strs[i] == '' for i in np.nonzero(~fired)[0]))
        full_ok = bool((ids[fired] >= 0).all() and np.isfinite(vals[fired]).all())
        par = t.column('parallel').to_numpy()
        par_ok = bool(np.isfinite(par[fired]).all() and np.isnan(par[~fired]).all())
        report.append(f'  firings L{L}: rows {len(t)}, keys in order {keys_ok}, schema missing {missing or "-"} extra '
                      f'{extra or "-"} wrong types {wrong or "-"} order {order_ok}; n_firings {cnt_ok}; padding {pad_ok}, '
                      f'full lists {full_ok}; parallel finite where fired {par_ok}')
        # parallel / orthogonal of single-firing poles, recomputed from the taps with whole vectors
        w = C.mlp(L)
        worst = 0.0
        for row in np.nonzero(valid.sum(1) == 1)[0][:20]:
            k = int(np.nonzero(valid[row])[0][0])
            doc, pos = int(lay['top_doc'][row, k]), int(lay['top_pos'][row, k])
            if doc not in dumps:
                continue
            tp = dumps[doc][0]
            x = torch.from_numpy(tp.l[L]['hmid'][pos]).double()
            n = row % f
            rg, ru, wr = w['gate'][n].double(), w['up'][n].double(), w['write'][:, n].double()
            kk = 1 / x.pow(2).mean().sqrt()
            g, u = float(rg @ x) * kk, float(ru @ x) * kk
            sg = torch.nn.functional.silu(torch.tensor(g, dtype=torch.float64)) / g
            c = 0.5 * sg * (u * rg + g * ru) * kk
            spf = float(tp.l[L]['spf'][pos])
            pr = float(c @ wr) * spf
            orth = float((c.norm() ** 2 * wr.norm() ** 2 - (c @ wr) ** 2).clamp_min(0).sqrt()) * spf
            worst = max(worst, abs(pr - par[row]) / max(abs(pr), 1e-9),
                        abs(orth - t.column('orthogonal')[row].as_py()) / max(abs(orth), 1e-9))
        report.append(f'    parallel / orthogonal of single-firing poles vs whole-vector float64: worst relative {worst:.2e}')
        # neg_lobe vs the dumped h_mid
        nl = pq.read_table(catalog / 'neurons' / 'acts' / f'L{L:02d}.parquet', columns=['neg_lobe']).column(0).to_numpy()
        worst_nl = 0.0
        for row in np.nonzero(fired)[0][:200]:
            size, neg = 0.0, 0.0
            for k in np.nonzero(valid[row])[0]:
                doc, pos = int(lay['top_doc'][row, k]), int(lay['top_pos'][row, k])
                if doc not in dumps:
                    size = -1
                    break
                gg = float(w['gate'][row % f].double() @ torch.from_numpy(dumps[doc][0].l[L]['hmid'][pos]).double())
                v = float(lay['top_val'][row, k])
                size += v
                neg += v * (gg < 0)
            if size > 0:
                worst_nl = max(worst_nl, abs(neg / size - nl[row]))
        report.append(f'    neg_lobe vs the sign of r_g.x from the dumped h_mid: worst difference {worst_nl:.2e}')
    for M in out.source_layers:
        p = catalog / 'neurons' / 'sources' / f'L{M:02d}.parquet'
        missing, extra, wrong, order_ok = schema_diff(p, SOURCES_SCHEMA)
        t = pq.read_table(p)
        keys = C.neuron_keys(M)
        keys_ok = all(t.column(k).combine_chunks().equals(keys[k]) for k in ('layer', 'neuron', 'pole'))
        slots = out.slots(M)
        n = slots.sum(1)
        col = lambda name: t.column(name).combine_chunks().flatten().to_numpy().reshape(len(t), -1)
        worst = {'emb': 0.0, 'heads': 0.0, 'neurons': 0.0, 'driven': 0.0, 'driven_ids': 1.0, 'head_ids': 1.0, 'with_ids': 1.0}
        recs = {}
        for doc, (tp, rs) in dumps.items():
            for r in rs:
                if r['L'] == M:
                    recs[(r['row'], r['k'])] = (doc, r)
        rate = plan.rates().reshape(-1)
        floor = 1.0 / plan.n_tokens
        for row in np.nonzero(n == 1)[0]:
            k = int(np.nonzero(slots[row])[0][0])
            if (row, k) not in recs:
                continue
            doc, r = recs[(row, k)]
            worst['emb'] = max(worst['emb'], abs(t.column('emb_share')[row].as_py() - r['emb']))
            worst['heads'] = max(worst['heads'], abs(t.column('heads_share')[row].as_py() - r['heads_v'].sum()))
            worst['neurons'] = max(worst['neurons'], abs(t.column('neurons_share')[row].as_py() - r['neurons']))
            ref = sorted(r['driven'], key=lambda x: -abs(x[1]))[:64]
            lay_, neu, pol, sh = col('driven_layer')[row], col('driven_neuron')[row], col('driven_pole')[row], col('driven_share')[row]
            got = {int(l) * 2 * f + int(nn) + (f if pp < 0 else 0): float(v) for l, nn, pp, v in zip(lay_, neu, pol, sh)}
            worst['driven_ids'] = min(worst['driven_ids'], len(set(got) & {i for i, _ in ref}) / 64)
            worst['driven'] = max(worst['driven'], max(abs(got.get(i, np.nan) - v) for i, v in ref))
            hv = torch.from_numpy(r['heads_v'])
            top_h = set(hv.abs().topk(64).indices.tolist())
            got_h = {int(a) * H + int(b) for a, b in zip(col('driven_head_layer')[row], col('driven_head')[row])}
            worst['head_ids'] = min(worst['head_ids'], len(top_h & got_h) / 64)
            wl = sorted(r['with'], key=lambda i: (-1 / max(rate[i], floor), i))[:64]
            got_w = {int(l) * 2 * f + int(nn) + (f if pp < 0 else 0) for l, nn, pp in zip(col('with_layer')[row], col('with_neuron')[row], col('with_pole')[row]) if l >= 0}
            if wl:
                worst['with_ids'] = min(worst['with_ids'], len(got_w & set(wl)) / len(wl))
        silent = n == 0
        pad_ok = bool((col('driven_layer')[silent] == -1).all() and (col('driven_pole')[silent] == 0).all()
                      and np.isnan(col('driven_share')[silent]).all() and (col('driven_head')[silent] == -1).all())
        report.append(f'  sources L{M}: rows {len(t)}, keys in order {keys_ok}, schema missing {missing or "-"} extra {extra or "-"} '
                      f'wrong {wrong or "-"} order {order_ok}; padding {pad_ok}; single-firing poles vs dump: ' +
                      ', '.join(f'{k} {v:.2e}' for k, v in worst.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--dump', required=True)
    ap.add_argument('--ref-dump')
    ap.add_argument('--docs', default='0,1970')
    ap.add_argument('--blocks', default='0-3')
    ap.add_argument('--plan', default=str(C.ROOT / 'neuronlens/stage5/plan.bin'))
    ap.add_argument('--threads', type=int, default=32)
    ap.add_argument('--tables', help='a catalog folder written from --out by firings.py / sources.py: check its tables')
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    plan = IO.Plan(a.plan)
    out = IO.Out(a.out)
    toks = plan.doc_tokens(C.ROOT)
    report = []
    if a.tables:
        dumps = {doc: (Taps(f'{a.dump}/doc{doc}.taps.f32'), parse_src(f'{a.dump}/doc{doc}.src.txt')) for doc in C.parse_layers(a.docs)}
        check_tables(C.Path(a.tables), plan, out, dumps, report)
        print('\n'.join(report))
        return
    for doc in C.parse_layers(a.docs):
        taps = Taps(f'{a.dump}/doc{doc}.taps.f32')
        recs = parse_src(f'{a.dump}/doc{doc}.src.txt')
        print(f'== document {doc}: {len(recs)} dumped source firings, taps of layers 0-{taps.Lmax}', flush=True)
        if a.ref_dump:
            ref = Taps(f'{a.ref_dump}/doc{doc}.taps.f32')
            for name in ('hmid', 'mlp', 'spa', 'spf'):
                d = max(rel(taps.l[l][name], ref.l[l][name]) for l in range(taps.Lmax + 1))
                print(f'  round-trip vs none, {name}: max relative difference {d:.2e}')
            print(f'  round-trip vs none, h_final: {rel(taps.hfinal, ref.hfinal):.2e}')
        w = check_sources(taps, recs, toks[doc], report)
        print('  sources vs float64 torch (gguf-py weights): ' + ', '.join(f'{k} {v:.2e}' for k, v in w.items()), flush=True)
        for l in C.parse_layers(a.blocks):
            if l <= taps.Lmax:
                check_block(taps, l, toks[doc], report)
        # stage-2 agreement and rec / sums
        rows_checked, worst_rel, rel_all = 0, 0.0, []
        worst_rec, worst_sum = 0.0, 0.0
        done = out.done()
        for L in range(taps.Lmax + 1):
            lay = plan.layer(L)
            hit = np.argwhere((np.asarray(lay['top_doc']) == doc) & (np.asarray(lay['top_val']) > 0))
            rec = out.rec(L) if L in out.rec_layers else None
            sums = out.sums(L) if L in out.firing_layers else None
            for row, k in hit:
                pos = int(lay['top_pos'][row, k])
                val = float(lay['top_val'][row, k])
                n, sign = row % F, (1 if row < F else -1)
                ours = sign * float(taps.l[L]['araw'][pos, n])
                rel_all.append(abs(ours - val) / max(abs(val), 1e-6))
                rows_checked += 1
                if rec is not None:
                    xx = taps.l[L]['hmid'][pos].astype(np.float64)
                    r = rec[row, k]
                    worst_rec = max(worst_rec, abs(r[2] - (xx ** 2).mean()) / (xx ** 2).mean(), abs(r[3] - taps.l[L]['spf'][pos]) / taps.l[L]['spf'][pos])
                if sums is not None:
                    docs_of = np.asarray(lay['top_doc'])[row]
                    fired = (np.asarray(lay['top_val'])[row] > 0) & done[docs_of]
                    if fired.sum() == 1:  # only this firing reached the sums
                        xx = taps.l[L]['hmid'][pos].astype(np.float64)
                        ref_b = xx / np.sqrt((xx ** 2).mean())
                        worst_sum = max(worst_sum, rel(sums[0, row], ref_b))
        rel_all = np.array(rel_all)
        print(f'  stage-2 top_val vs our activation at {rows_checked} firings of layers 0-{taps.Lmax}: median relative '
              f'difference {np.median(rel_all):.2e}, 99th pct {np.percentile(rel_all, 99):.2e}, max {rel_all.max():.2e}')
        print(f'  rec (mean x^2, s_pf) vs taps: {worst_rec:.2e}; firing sums (poles with one firing) vs taps: {worst_sum:.2e}')
    print('\n'.join(report))


if __name__ == '__main__':
    with torch.no_grad():
        main()
