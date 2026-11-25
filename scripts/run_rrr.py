"""Regresión de rango reducido sobre los residuos WRF − MOS (sugerencia del experto 2, 24 nov).

En vez de corregir cada píxel por separado, aprende K patrones espaciales recurrentes de corrección
(SVD de los residuos del entrenamiento, ponderados por los denominadores de la métrica) y predice sus
coeficientes desde el GFS con una ridge por hora del día:

    Y(t) ≈ B(t) + Σ_j â_j(t) · φ_j,      â(t) = ridge_h( PCA del GFS en t−3, t, t+3 )

Es una familia distinta (lineal, de rango bajo, comparte información entre píxeles). Las bases φ y la PCA
se ajustan solo con el entrenamiento de cada corte. K y λ se eligen con los cortes 1–2.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np

from hackathon import registry
from hackathon.data import ARTIFACTS, OFICIAL, P, fold_masks, load, oof_rows, shift_idx, test_rows

KS = (32, 64, 128)
LAMS = (100.0, 300.0, 1000.0, 3000.0)
N_PCS = 40

d = load()
OOF, TEST = oof_rows(d), test_rows(d)
hours = d.times.hour.values
Yf = d.Y.reshape(d.n_tr, P, 4).astype(np.float64)
Xf = d.X.reshape(d.n, -1).astype(np.float64)
lagged = np.concatenate([Xf[shift_idx(d.times, h, d.n_tr)] for h in (-3, 0, 3)], 1)
sc = np.tile(OFICIAL, P)                                              # escala de la métrica por columna (P·4)


def fit_predict(k_fold: int, pred_rows: np.ndarray) -> dict:
    tr, _ = fold_masks(d, k_fold)
    tr_rows = np.where(tr)[0]
    B = np.load(os.path.join(ARTIFACTS, "mos", f"B_k{k_fold}.npy"), mmap_mode="r")
    R = (Yf[tr_rows] - np.asarray(B[tr_rows], dtype=np.float64)).reshape(len(tr_rows), -1) / sc
    Rm = R.mean(0)
    _, _, Vt = np.linalg.svd(R - Rm, full_matrices=False)             # patrones espaciales φ (filas de Vt)
    mu, sd = lagged[tr_rows].mean(0), lagged[tr_rows].std(0) + 1e-9
    Z = (lagged - mu) / sd
    _, S, Wt = np.linalg.svd(Z[tr_rows], full_matrices=False)
    F = Z @ Wt[:N_PCS].T / S[:N_PCS] * np.sqrt(len(tr_rows))           # PCA del GFS (varianza 1)
    Bp = np.asarray(B[pred_rows], dtype=np.float64)
    out = {}
    for K in KS:
        A = (R - Rm) @ Vt[:K].T                                       # coeficientes en el entrenamiento
        for lam in LAMS:
            coef = np.empty((len(pred_rows), K))
            for h in range(24):
                mt, mp = hours[tr_rows] == h, hours[pred_rows] == h
                if not mp.any():
                    continue
                Xt = np.column_stack([np.ones(mt.sum()), F[tr_rows[mt]]])
                Xp = np.column_stack([np.ones(mp.sum()), F[pred_rows[mp]]])
                reg = lam * np.eye(Xt.shape[1]); reg[0, 0] = 0
                beta = np.linalg.solve(Xt.T @ Xt + reg, Xt.T @ A[mt])
                coef[mp] = Xp @ beta
            corr = (coef @ Vt[:K] + Rm) * sc
            pr = Bp + corr.reshape(len(pred_rows), P, 4)
            pr[..., 0] = np.clip(pr[..., 0], 0, 100)
            out[(K, lam)] = pr.astype(np.float32)
    return out


oof = {}
for k in (0, 1, 2):
    _, va = fold_masks(d, k)
    sel = np.isin(OOF, np.where(va)[0])
    res = fit_predict(k, OOF[sel])
    for key, pr in res.items():
        oof.setdefault(key, np.empty((len(OOF), P, 4), np.float32))[sel] = pr
best = None
for key, o in oof.items():
    cv = registry.evaluate(d, o)
    s12 = (cv["corte1"] + cv["corte2"]) / 2
    print(f"K={key[0]:3d} λ={key[1]:6.1f} · cortes {cv['corte1']:.4f} / {cv['corte2']:.4f} / {cv['corte3']:.4f} · total {cv['total']:.4f}", flush=True)
    if best is None or s12 > best[0]:
        best = (s12, key)
key = best[1]
print("elegido con cortes 1–2:", key, flush=True)
test = fit_predict(-1, TEST)[key]
registry.save(d, "rrr", oof[key], test, {"familia": "rango_reducido", "K": key[0], "lam": key[1], "n_pcs": N_PCS})
