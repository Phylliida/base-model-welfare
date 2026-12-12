"""Timing check for the causal-write-modes pilot (wiki page 16): float32 forward + backward of one window's
log-likelihood, keeping gradients at the mid-block and block-output residuals of blocks 3 and 40."""
import os, sys, time
sys.path.insert(0, '/home/bepis/prog/llm-tests/base-model-welfare/homeo')
import numpy as np
import torch
from neuronlens import torch_glm as TG

t0 = time.time()
m = TG.GLM(threads=int(os.environ.get('THREADS', 32)))
print(f'load {time.time() - t0:.0f} s', flush=True)
ids = np.fromfile('/home/bepis/prog/llm-tests/lensfit/mixed_ids_off512.bin', dtype=np.int32)
print('stream', ids.shape, int(ids.max()), flush=True)
T, KEEP = 144, (3, 40)
for trial in range(2):
    tok = torch.as_tensor(ids[trial * T:(trial + 1) * T].astype(np.int64))
    t1 = time.time()
    h = m.embed(tok)
    grads = {}
    for l in range(61):
        if l < KEEP[0]:
            with torch.no_grad():
                h = m.block(l, h)
            continue
        att = m.attn_write(l, h)
        mid = h + att
        if l == KEEP[0]:
            mid = mid.detach().requires_grad_(True)   # leaf: gradients downstream of block 3's mid residual
        if l in KEEP:
            mid.retain_grad(); grads[(l, 'mid')] = mid
        mlp, _, _ = m.mlp_write(l, mid)
        h = mid + mlp
        if l in KEEP:
            h.retain_grad(); grads[(l, 'out')] = h
    lp = m.head(h[:-1]).log_softmax(-1)
    ll = lp.gather(1, tok[1:, None]).sum()
    t2 = time.time()
    ll.backward()
    t3 = time.time()
    print(f'trial {trial}: forward {t2 - t1:.1f} s, backward {t3 - t2:.1f} s, ll/token {ll.item() / (T - 1):.3f}, '
          f'|g| at L3 out {grads[(3, "out")].grad.norm(dim=1).median():.3g}', flush=True)
