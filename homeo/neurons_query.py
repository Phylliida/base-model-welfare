#!/usr/bin/env python3
"""Query the per-neuron activation state of homeo-neurons (llama.cpp tools/homeo): one or more shard files are merged
(sums and counts add, top firings merge).

  neurons_query.py STATE [STATE ...] --neuron L:J [--pole +|-] [--k 8]     stats and top contexts of one neuron
  neurons_query.py STATE [STATE ...] --random L N [--k 3]                   N random neurons of block L
  neurons_query.py STATE [STATE ...] --direction NAME [--n 8] [--k 3]       the neurons of blocks L-2..L whose write
        (gamma_post_ffw * W_down column) is most aligned with a regulated direction from
        probes/directions/score/probe_dirs (NAME as in its json, e.g. L40.pushback.0), and the neurons of blocks
        L+1..L+3 whose read (gamma_ffn * gate row) is

Per neuron and pole: mean / std of the raw activation, act_top (median of the top 24 document maxima, neuron-lens's
TYPICAL), rate (share of positions past act_top / 4, from the quarter-octave counts) and the top contexts with the
firing token in [[ ]].
"""
import json
import struct
import sys

import torch  # noqa: F401  (numpy on this box needs torch's libz loaded first)
import numpy as np

ROOT = '/home/bepis/prog/llm-tests/'
MODEL = '/home/bepis/prog/SimpleBot/models/GLM-4-32B-Base-32K.i1-Q4_K_S.gguf'
N_BINS = 83
EDGES = np.array([0.0] + [2.0 ** (k / 4) for k in range(-40, 41)])  # bin b holds [EDGES[b-1], EDGES[b])


class State:
    def __init__(self, paths):
        self.parts = [self._read(p) for p in paths]
        h = self.parts[0]
        self.n_layer, self.n_ff, self.topk = h['n_layer'], h['n_ff'], h['topk']
        self.files = h['files']
        self.n_positions = sum(p['n_positions'] for p in self.parts)

    @staticmethod
    def _read(path):
        f = open(path, 'rb')
        magic, ver, nl, nf, k, nb = struct.unpack('<6I', f.read(24))
        if magic != 0x534E524E or ver != 1 or nb != N_BINS:
            sys.exit(f'{path}: not a homeo-neurons state')
        n_docs, n_pos = struct.unpack('<2Q', f.read(16))
        n_files, = struct.unpack('<I', f.read(4))
        files = []
        for _ in range(n_files):
            w, nd, ln = struct.unpack('<IQI', f.read(16))
            files.append((f.read(ln).decode(), w, nd))
        off = f.tell()
        per_layer = nf * 16 + 2 * nb * nf * 4 + 2 * nf * k * (4 + 4 + 2)
        return dict(path=path, n_layer=nl, n_ff=nf, topk=k, n_docs=n_docs, n_positions=n_pos, files=files, off=off,
                    per_layer=per_layer)

    def layer(self, L):
        """sum, sumsq, counts [2, nb, nf], top_val/doc/pos [2, nf, K] (merged over the parts)"""
        nf, k = self.n_ff, self.topk
        sums, sqs, cnt, tv, td, tp = 0, 0, 0, [], [], []
        for p in self.parts:
            o = p['off'] + L * p['per_layer']
            mm = lambda dt, n, at: np.memmap(p['path'], dtype=dt, mode='r', offset=at, shape=(n,))
            sums = sums + mm(np.float64, nf, o); o += nf * 8
            sqs = sqs + mm(np.float64, nf, o); o += nf * 8
            cnt = cnt + mm(np.uint32, 2 * N_BINS * nf, o).astype(np.int64).reshape(2, N_BINS, nf); o += 2 * N_BINS * nf * 4
            tv.append(mm(np.float32, 2 * nf * k, o).reshape(2, nf, k)); o += 2 * nf * k * 4
            td.append(mm(np.int32, 2 * nf * k, o).reshape(2, nf, k)); o += 2 * nf * k * 4
            tp.append(mm(np.int16, 2 * nf * k, o).reshape(2, nf, k))
        tv, td, tp = np.concatenate(tv, 2), np.concatenate(td, 2), np.concatenate(tp, 2)
        order = np.argsort(-tv, axis=2)[:, :, :k]
        take = lambda a: np.take_along_axis(a, order, 2)
        return sums, sqs, cnt, take(tv), take(td), take(tp)


def bytes_to_unicode():
    bs = list(range(ord('!'), ord('~') + 1)) + list(range(ord('¡'), ord('¬') + 1)) + list(range(ord('®'), ord('ÿ') + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


class Text:
    def __init__(self, files):
        sys.path.insert(0, ROOT + 'llama.cpp/gguf-py')
        from gguf import GGUFReader
        r = GGUFReader(MODEL)
        f = r.fields['tokenizer.ggml.tokens']
        dec = bytes_to_unicode()
        self.tok = [bytes(dec.get(ch, 0) for ch in bytes(f.parts[i]).decode('utf-8', errors='replace')) for i in f.data]
        self.files = files
        self.ids = [np.fromfile(p, dtype=np.int32) for p, _, _ in files]

    def window(self, doc):
        for (p, w, nd), ids in zip(self.files, self.ids):
            if doc < nd:
                return ids[doc * w:(doc + 1) * w]
            doc -= nd
        raise IndexError

    def context(self, doc, pos, before=24, after=6):
        w = self.window(doc)
        s = lambda a, b: b''.join(self.tok[t] for t in w[a:b]).decode('utf-8', errors='replace')
        out = s(max(0, pos - before), pos) + '[[' + s(pos, pos + 1) + ']]' + s(pos + 1, pos + 1 + after)
        return out.replace('\n', '\\n')


def stats(st, lay, j, pole):
    sums, sqs, cnt, tv, td, tp = lay
    n = st.n_positions
    mean = sums[j] / n
    std = np.sqrt(max(sqs[j] / n - mean ** 2, 0))
    vals = tv[pole, j][np.isfinite(tv[pole, j])]
    act_top = max(float(tv[pole, j][12]), 0.0)  # theirs: torch.median of the -inf padded top 24 = the 13th largest
    thr = act_top / 4
    c = cnt[pole, :, j]  # counts of sign(pole) * act per bin; bin b holds [EDGES[b-1], EDGES[b])
    b = int(np.searchsorted(EDGES, thr, side='right'))  # thr lies in bin b
    above = c[b + 1:].sum()
    if 1 <= b < N_BINS - 1:
        lo, hi = EDGES[b - 1], EDGES[b]
        above += c[b] * (hi - thr) / (hi - lo)
    return dict(mean=mean, std=std, act_top=act_top, rate=above / n, pos_share=c.sum() / n)


def show(st, txt, lay, L, j, poles=(0, 1), k=3, label=''):
    for pole in poles:
        s = stats(st, lay, j, pole)
        tv, td, tp = lay[3][pole, j], lay[4][pole, j], lay[5][pole, j]
        print(f'  L{L}:{j} {"+-"[pole]}{label}  act_top {s["act_top"]:.3g}  rate {s["rate"]:.2e}  mean {s["mean"]:+.3g}  std {s["std"]:.3g}')
        for i in range(min(k, len(tv))):
            if not np.isfinite(tv[i]):
                break
            print(f'      {tv[i]:8.3g}  {txt.context(int(td[i]), int(tp[i]))!r}')


def dequant(name):
    sys.path.insert(0, ROOT + 'llama.cpp/gguf-py')
    from gguf import GGUFReader
    from gguf.quants import dequantize
    r = GGUFReader(MODEL)
    t = next(t for t in r.tensors if t.name == name)
    return dequantize(t.data, t.tensor_type).reshape([int(x) for x in reversed(t.shape)]).astype(np.float32)


def main():
    args = sys.argv[1:]
    paths = [a for a in args if a.endswith('.bin')]
    opt = lambda name, default=None: args[args.index(name) + 1] if name in args else default
    k = int(opt('--k', 3))
    st = State(paths)
    txt = Text(st.files)
    print(f'{len(paths)} part(s), {st.n_layer} blocks x {st.n_ff} neurons, {st.n_positions} positions')
    if '--neuron' in args:
        L, j = map(int, opt('--neuron').split(':'))
        poles = {'+': (0,), '-': (1,)}.get(opt('--pole'), (0, 1))
        show(st, txt, st.layer(L), L, j, poles, int(opt('--k', 8)))
    if '--random' in args:
        i = args.index('--random')
        L, n = int(args[i + 1]), int(args[i + 2])
        lay = st.layer(L)
        for j in np.random.default_rng(0).choice(st.n_ff, n, replace=False):
            show(st, txt, lay, L, int(j), (0,), k)
    if '--direction' in args:
        name = opt('--direction')
        meta = json.load(open(ROOT + 'base-model-welfare/probes/directions/score/probe_dirs.json'))
        i = meta['names'].index(name)
        u = np.fromfile(ROOT + 'base-model-welfare/probes/directions/score/probe_dirs.f32', dtype=np.float32).reshape(-1, meta['n_embd'])[i]
        u = u / np.linalg.norm(u)
        L0 = meta['layers'][i]
        d = next(x for x in meta['directions'] if x['name'] == name)
        print(f'direction {name} (block {L0}, {d.get("side")}, family {d.get("family_label")}): {d.get("reading", "")[:200]}')
        n = int(opt('--n', 8))
        for L in range(max(0, L0 - 2), L0 + 1):  # writers: their MLP output lands in the residual at block L's output
            wd = dequant(f'blk.{L}.ffn_down.weight') * dequant(f'blk.{L}.post_ffw_norm.weight')[:, None]  # [d, f]
            cos = (u @ wd) / np.linalg.norm(wd, axis=0)
            lay = st.layer(L)
            print(f'== writers in block {L}: top |cos(write, u)| (the pole whose activation pushes along +u first)')
            for j in np.argsort(-np.abs(cos))[:n]:
                show(st, txt, lay, L, int(j), (0, 1) if cos[j] > 0 else (1, 0), k, label=f'  cos {cos[j]:+.3f}')
        for L in range(L0 + 1, min(st.n_layer, L0 + 4)):  # readers: gate rows through the MLP-input norm
            up = dequant(f'blk.{L}.ffn_up.weight')
            g = dequant(f'blk.{L}.ffn_norm.weight')
            a = up[:up.shape[0] // 2] * g  # [f, d]
            cos = (a @ u) / np.linalg.norm(a, axis=1)
            lay = st.layer(L)
            print(f'== readers in block {L}: top |cos(gate row * gamma, u)|')
            for j in np.argsort(-np.abs(cos))[:n]:
                show(st, txt, lay, L, int(j), (0,), k, label=f'  cos {cos[j]:+.3f}')


if __name__ == '__main__':
    main()
