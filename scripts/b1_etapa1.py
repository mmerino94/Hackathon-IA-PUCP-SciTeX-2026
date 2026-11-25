"""B1 · etapa 1: gran escala (bloques 5×5) del pronóstico del ensamble, para la etapa 2 (scripts/run_b1.py).

Construye las dos bases subidas y guarda su gran escala (archivos chicos, ~1 MB) y, aparte, el campo completo (para
mezclar después; no se sube a git):
  liviano_enc: 6 piezas, pesos encogidos al promedio (λ = 0.5), 00 UTC aparte con gfs_interp e init00
  23_libre:    los 23 modelos del registro, pesos libres
OOF = ensamble honesto (pesos con los otros cortes); test = pesos con los 3 cortes (como las submissions).
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np

from hackathon import registry
from hackathon.data import ARTIFACTS, FOLDS, P, load, oof_rows, test_rows
from hackathon.ensemble import blend, fit_weights
from hackathon.metrics import score

d = load(); OOF, TEST = oof_rows(d), test_rows(d)
Y = d.Y.reshape(d.n_tr, P, 4)[OOF]; hr, hr_te = d.times[OOF].hour.values, d.times[TEST].hour.values
t = d.times[OOF]; fid = np.zeros(len(OOF), int)
for k, (a, b) in enumerate(FOLDS):
    fid[(t >= a) & (t < b)] = k
LIV = ["mos_full", "rrr_opt2", "unet_optuna_6s", "unet_v2", "unet_brrr_6s", "unet_opt30_cnn_6s"]
REG = [n for n in registry.list_models() if not n.startswith("b1_")]
L = {n: registry.load_model(n)[:2] for n in set(REG)}
G = [[0], [3, 6, 9, 12, 15, 18, 21]]


def ensamble(pool, lam, solo_00=("gfs_interp", "init00")):
    o = np.empty_like(Y); te = np.empty((len(TEST), P, 4), np.float32)
    for g in G:
        m, mt = np.isin(hr, g), np.isin(hr_te, g)
        nm = list(pool) + ([n for n in solo_00 if n not in pool] if 0 in g else [])
        Po, Pt = [L[n][0][m] for n in nm], [L[n][1][mt] for n in nm]

        def enc(W):
            if lam >= 1:
                return W
            U = ((W > 0.02).astype(float) if 0 in g else np.ones_like(W)); U /= U.sum(0, keepdims=True)
            return lam * W + (1 - lam) * U
        out = np.empty_like(Po[0])
        for k in range(3):
            mk = fid[m] == k
            out[mk] = blend([p[mk] for p in Po], enc(fit_weights([p[~mk] for p in Po], Y[m][~mk])))
        o[m] = out
        te[mt] = blend(Pt, enc(fit_weights(Po, Y[m])))
    return o, te


def gruesa(A):
    return A.astype(np.float64).reshape(len(A), 14, 5, 7, 5, 4).mean((2, 4)).astype(np.float32)


os.makedirs(os.path.join(ARTIFACTS, "b1"), exist_ok=True)
for nombre, pool, lam in (("liviano_enc", LIV, 0.5), ("23_libre", REG, 1.0)):
    o, te = ensamble(pool, lam)
    print(f"{nombre}: CV honesto {score(o, Y)[0]:.4f}", flush=True)
    np.savez(os.path.join(ARTIFACTS, "b1", f"etapa1_{nombre}.npz"), oof=gruesa(o), test=gruesa(te))
    np.save(os.path.join(ARTIFACTS, "b1", f"base_{nombre}_oof.npy"), o)
    np.save(os.path.join(ARTIFACTS, "b1", f"base_{nombre}_test.npy"), te)
print("ok artifacts/b1/")
