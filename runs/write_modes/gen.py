#!/usr/bin/env python3
"""Pure ancestral rollouts for the causal-write-modes pilot (wiki page 16).

Seeds: 16-token natural-text prefixes from lensfit/mixed_ids_off512.bin (the lens fits' token stream), at random
non-overlapping offsets. Each rollout samples N_NEW tokens with only the temperature sampler (T = 1; no top-k / top-p /
min-p / typical / penalties), as homeo/gen_rollouts_ml.py does. End-of-text is sampled like any token and sampling
continues after it. Token ids are recorded, so no retokenization.

Needs a llama-server of the same GGUF on a private port, e.g. on the CPU so the GPU fit is untouched:
    CUDA_VISIBLE_DEVICES= llama.cpp/build-avx2/bin/llama-server -m models/GLM-4-32B-Base-32K.i1-Q4_K_S.gguf \
        -ngl 0 -t 32 -c 8192 --parallel 16 --port 8091
(never port 8055: that port is a lazy launcher for the user's own server)

    gen.py OUT.jsonl --n 200 [--server http://127.0.0.1:8091] [--seed 20261211]
"""
import argparse
import json
import random
import threading
import time
import urllib.request

import numpy as np

STREAM = '/home/bepis/prog/llm-tests/lensfit/mixed_ids_off512.bin'
N_SEED, N_NEW = 16, 128


def post(server, path, payload, timeout=3600):
    req = urllib.request.Request(server + path, data=json.dumps(payload).encode(),
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--n', type=int, default=200)
    ap.add_argument('--server', default='http://127.0.0.1:8091')
    ap.add_argument('--seed', type=int, default=20261211)
    ap.add_argument('--threads', type=int, default=16)
    a = ap.parse_args()
    assert ':8055' not in a.server, 'port 8055 is the lazy launcher of the user\'s own server'

    ids = np.fromfile(STREAM, dtype=np.int32)
    rng = random.Random(a.seed)
    blocks = list(range(len(ids) // 512))                    # one seed per 512-token block: no overlaps
    rng.shuffle(blocks)
    starts = blocks[:a.n]                                    # a prefix of one fixed order, so --n can grow later
    jobs = [dict(rid=i, offset=s * 512, prompt_ids=[int(t) for t in ids[s * 512:s * 512 + N_SEED]],
                 seed=a.seed + i) for i, s in enumerate(starts)]

    done = set()
    try:
        for line in open(a.out):
            done.add(json.loads(line)['rid'])
    except FileNotFoundError:
        pass
    jobs = [j for j in jobs if j['rid'] not in done]
    print(f'{len(done)} done, {len(jobs)} to go', flush=True)

    lock, fout, t0, n_done = threading.Lock(), open(a.out, 'a'), time.time(), [0]

    def one(j):
        toks, n_end, seg = [], 0, 0
        while len(toks) < N_NEW:
            payload = {'prompt': j['prompt_ids'] + toks, 'n_predict': N_NEW - len(toks), 'temperature': 1.0,
                       'samplers': ['temperature'], 'top_k': 0, 'top_p': 1.0, 'min_p': 0.0, 'typical_p': 1.0,
                       'repeat_penalty': 1.0, 'presence_penalty': 0.0, 'frequency_penalty': 0.0, 'dry_multiplier': 0.0,
                       'xtc_probability': 0.0, 'mirostat': 0, 'seed': j['seed'] * 1000 + seg, 'return_tokens': True,
                       'cache_prompt': True}
            seg += 1
            o = post(a.server, '/completion', payload)
            new = o['tokens']
            if not new:
                raise RuntimeError(f'rid {j["rid"]}: empty completion ({o.get("stop_type")})')
            toks += new
            if o.get('stop_type') == 'eos':
                n_end += 1
            elif o.get('stop_type') != 'limit':
                raise RuntimeError(f'rid {j["rid"]}: stopped early ({o.get("stop_type")})')
        rec = dict(j, tokens=toks[:N_NEW], n_end=n_end)
        with lock:
            fout.write(json.dumps(rec) + '\n')
            fout.flush()
            n_done[0] += 1
            if n_done[0] % 20 == 0 or n_done[0] == len(jobs):
                el = time.time() - t0
                print(f'{time.strftime("%H:%M:%S")} {n_done[0]}/{len(jobs)} rollouts, '
                      f'{n_done[0] * N_NEW / el:.0f} tok/s', flush=True)

    it, it_lock = iter(jobs), threading.Lock()

    def worker():
        while True:
            with it_lock:
                j = next(it, None)
            if j is None:
                return
            one(j)

    ths = [threading.Thread(target=worker) for _ in range(a.threads)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()


if __name__ == '__main__':
    main()
