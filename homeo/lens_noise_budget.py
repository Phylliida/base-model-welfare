#!/usr/bin/env python3
# run from ~/prog/llm-tests: python3 base-model-welfare/homeo/lens_noise_budget.py (R-lens v2 halves + runs/lens_diag/window_norms_R.*)
# Noise budget of the R-lens v2 (with the identity control variate): window spread vs probe sampling, and the samples
# needed for neuron-lens's split-half (<= 0.06, exact probing on 1,000 documents).
# per half: noise^2 = (s_w^2 + v_p / P) / W, s_w^2 = E|J_w|^2 - |J|^2, v_p = (d+1)(E|J_w|^2 - d beta^2), beta = tr J / d
import torch  # noqa
import numpy as np, struct
ne = 6144
D = 'base-model-welfare/runs/lens_diag/'
wn = np.concatenate([np.loadtxt(D + f'window_norms_R.s{s}.tsv') for s in (0, 1)])[:, 1:]   # [windows, blocks] |J_w^T u|
Ew = (wn ** 2).mean(0)
def hdr(p):
    with open(p, 'rb') as f: return struct.unpack('<4I2Q', f.read(32))
p0, p1 = 'lensfit/keep.rlens_rollout_mixed_v2.s0of2.jlns', 'lensfit/keep.rlens_rollout_mixed_v2.s1of2.jlns'
h0, h1 = hdr(p0), hdr(p1)
a = np.memmap(p0, dtype=np.float32, mode='r', offset=32, shape=(61, ne * ne))
b = np.memmap(p1, dtype=np.float32, mode='r', offset=32, shape=(61, ne * ne))
eye = np.zeros(ne * ne); eye[::ne + 1] = 1
TA, TB = a[59].astype(np.float64) / h0[5] - eye, b[59].astype(np.float64) / h1[5] - eye
W_half, P = 3941 / 2, 16
print('block | |J|   tr/d  window spread s_w/|J|  probe sd/|J| per probe | split-half meas / model | windows for 0.06: exact, 16 random+cv, 64 random+cv')
for l in (5, 10, 20, 30, 40, 43, 45, 50, 55, 58):
    A, B = a[l].astype(np.float64) / h0[5], b[l].astype(np.float64) / h1[5]
    beta = (A[::ne + 1].mean() + B[::ne + 1].mean()) / 2
    A, B = A - A[::ne + 1].mean() * TA, B - B[::ne + 1].mean() * TB
    J2 = float(A @ B)
    sh = np.linalg.norm(A - B) / (np.linalg.norm(A + B) / 2)
    sw2 = Ew[l] - J2
    vp = (ne + 1) * (Ew[l] - ne * beta ** 2)
    model = np.sqrt(2 * (sw2 + vp / P) / W_half / J2)
    n_t2 = (0.06 ** 2) * J2 / 2                     # target noise^2 per half
    need = lambda Pp: 2 * (sw2 + (vp / Pp if Pp else 0)) / n_t2
    print(f'  {l:3d} | {np.sqrt(J2):6.1f} {beta:5.3f} {np.sqrt(max(sw2, 0) / J2):8.2f} {np.sqrt(vp / J2):16.1f} | {sh:6.3f} / {model:6.3f} | {need(0):9.0f} {need(16):9.0f} {need(64):9.0f}', flush=True)
