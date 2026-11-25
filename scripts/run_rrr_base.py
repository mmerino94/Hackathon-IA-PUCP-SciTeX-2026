"""Base mejorada para las redes: B' = MOS + corrección de rango reducido (RRR), con cross-fitting temporal.

Para cada corte k: en las filas de entrenamiento, B' es fuera de muestra (RRR ajustada en los otros 4 bloques
temporales); en el resto de filas (validación, test), RRR se ajusta con todo el entrenamiento del corte.
Así la red residual entrena sobre una base con la misma distribución que en validación y test.
Escribe artifacts/mos/Brrr_k{k}.npy. Hiperparámetros: experiments/optuna/rrr_best_r2.json (mejor lineal).
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np

from hackathon.data import ARTIFACTS, OFICIAL, P, REPO, fold_masks, load, shift_idx
from hackathon.features import build_context

ap = argparse.ArgumentParser()
ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, -1])
ap.add_argument("--bloques", type=int, default=5)
a = ap.parse_args()

prm = json.load(open(os.path.join(REPO, "experiments", "optuna", "rrr_best_r2.json")))["mejor"]
LAGS = {"c": (-3, 0, 3), "m": (-6, -3, 0, 3), "l": (-12, -6, -3, 0, 3), "xl": (-24, -12, -6, -3, 0, 3)}[prm["lags"]]
d = load()
ctx = build_context(d)
hours = d.times.hour.values
Yf = d.Y.reshape(d.n_tr, P, 4).astype(np.float64)
Xf = d.X.reshape(d.n, -1).astype(np.float64)
lagged = np.concatenate([Xf[shift_idx(d.times, h, d.n_tr)] for h in LAGS], 1)
extra_all = np.column_stack([ctx.gamma * 1000, ctx.dmeans]).astype(np.float64)
sc = np.tile(OFICIAL, P)


def rrr_fit_predict(fit_rows: np.ndarray, pred_rows: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Corrección RRR (en unidades físicas) para pred_rows, ajustada solo con fit_rows."""
    R = (Yf[fit_rows] - B[fit_rows]).reshape(len(fit_rows), -1) / sc
    Rm = R.mean(0)
    Rc = R - Rm
    _, _, Vt = np.linalg.svd(Rc, full_matrices=False)
    V = Vt[: prm["K"]]
    A = Rc @ V.T
    del R, Rc, Vt
    mu, sd = lagged[fit_rows].mean(0), lagged[fit_rows].std(0) + 1e-9
    Z = (lagged - mu) / sd
    _, S, Wt = np.linalg.svd(Z[fit_rows], full_matrices=False)
    F = Z @ Wt[: prm["npc"]].T / S[: prm["npc"]] * np.sqrt(len(fit_rows))
    if prm["extra"]:
        em, es = extra_all[fit_rows].mean(0), extra_all[fit_rows].std(0) + 1e-9
        F = np.concatenate([F, (extra_all - em) / es], 1)
    coef = np.zeros((len(pred_rows), prm["K"]))
    for h in range(24):
        mt, mp = hours[fit_rows] == h, hours[pred_rows] == h
        if not mp.any():
            continue
        Xt = np.column_stack([np.ones(mt.sum()), F[fit_rows[mt]]])
        Xp = np.column_stack([np.ones(mp.sum()), F[pred_rows[mp]]])
        reg = prm["lam"] * np.eye(Xt.shape[1]); reg[0, 0] = 0
        coef[mp] = Xp @ np.linalg.solve(Xt.T @ Xt + reg, Xt.T @ A[mt])
    out = np.empty((len(pred_rows), P, 4), np.float32)
    for s in range(0, len(pred_rows), 200):                            # por partes para no gastar memoria
        out[s:s + 200] = ((coef[s:s + 200] @ V + Rm) * sc).reshape(-1, P, 4)
    return out


for k in a.folds:
    t0 = time.time()
    tr, _ = fold_masks(d, k)
    tr_rows = np.where(tr)[0]
    B = np.load(os.path.join(ARTIFACTS, "mos", f"B_k{k}.npy"))
    Bn = B.copy()
    B64 = B.astype(np.float64)
    other = np.setdiff1d(np.arange(d.n), tr_rows)
    Bn[other] += rrr_fit_predict(tr_rows, other, B64)
    for blk in np.array_split(tr_rows, a.bloques):                    # cross-fitting en bloques temporales
        fit = np.setdiff1d(tr_rows, blk)
        Bn[blk] += rrr_fit_predict(fit, blk, B64)
    del B64
    Bn[..., 0] = np.clip(Bn[..., 0], 0, 100)
    np.save(os.path.join(ARTIFACTS, "mos", f"Brrr_k{k}.npy"), Bn.astype(np.float32))
    print(f"corte {k}: base RRR lista ({time.time() - t0:.0f}s)", flush=True)
