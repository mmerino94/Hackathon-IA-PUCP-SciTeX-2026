"""Paso 1 (26 nov): etapas 1 de OTRA familia (no redes) para la gran escala, buscando diversidad.

  ridge: anomalía de la gran escala (respecto de la media por hora) ← PCs del GFS en varias horas + 00 UTC del día
  gbm:   LightGBM por cada EOF de la anomalía de la gran escala (escalada por c_k) ← los mismos PCs + la hora
  tabpfn: lo mismo con TabPFN (27 nov; modelo preentrenado público, solo con datos sintéticos)

Todo con origen móvil (cada corte entrena solo con el pasado; PCA, medias y escalas ajustadas con esas filas).
Mide cada una sola y combinada (pesos convexos por variable, honestos) con el ensamble del producto + la red dp.
Guarda artifacts/b1/etapa1_{ridge,gbm}{,_b7}.npz (oof de los 3 cortes + test con todo el train).
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
import pandas as pd

from hackathon.data import ARTIFACTS, NC, NR, OFICIAL, fold_masks, load, oof_rows, shift_idx, test_rows
from hackathon.ensemble import fit_weights

ap = argparse.ArgumentParser()
ap.add_argument("--modelos", nargs="+", default=["ridge", "gbm"])
ap.add_argument("--kpc", type=int, default=30)
ap.add_argument("--keof", type=int, default=24)
ap.add_argument("--sin-test", action="store_true")
a = ap.parse_args()
t0 = time.time()
d = load(); OOF, TEST = oof_rows(d), test_rows(d)
fid = np.zeros(len(OOF), int)
for k in range(3):
    fid[np.isin(OOF, np.where(fold_masks(d, k)[1])[0])] = k
LAGS = [-12, -9, -6, -3, -2, -1, 0, 1, 2, 3, 6]
idx = [shift_idx(d.times, h, d.n_tr) if h else np.arange(d.n) for h in LAGS]
pos = pd.Series(np.arange(d.n), index=d.times); i0 = pos.reindex(d.times.normalize()).values
idx.append(np.where(np.isnan(i0), np.arange(d.n), i0).astype(int))
Xf = d.X.reshape(d.n, -1).astype(np.float64)                    # (n, 884)
hora = d.times.hour.values; H = np.eye(24)[hora]
C = np.asarray(OFICIAL)


def gruesa(A, b):
    return A.reshape(len(A), NR // b, b, NC // b, b, 4).mean((2, 4))


YC = {b: gruesa(d.Y.astype(np.float64), b).reshape(d.n_tr, -1, 4) for b in (5, 7)}   # (n_tr, celdas, 4)
pt = lambda p, y: 1 - (np.sqrt(((p - y) ** 2).reshape(-1, 4).mean(0)) / C).mean()


def rasgos(tr):
    """PCs del GFS (ajustados con las filas tr) en cada hora desplazada → (n, kpc·(lags+1))."""
    mu, sd = Xf[tr].mean(0), Xf[tr].std(0) + 1e-6
    Z = (Xf - mu) / sd
    _, _, Vt = np.linalg.svd(Z[tr], full_matrices=False)
    P = Z @ Vt[: a.kpc].T                                          # (n, kpc)
    F = np.concatenate([P[ix] for ix in idx], 1)
    return (F - F[tr].mean(0)) / (F[tr].std(0) + 1e-6)


def ajustar_predecir(modelo, tr, filas, b):
    y = YC[b][tr]                                                  # (ntr, celdas, 4)
    mh = np.stack([y[hora[tr] == h].mean(0) for h in range(24)])   # media por hora (24, celdas, 4)
    an = (y - mh[hora[tr]]) / C                                    # anomalía escalada por c_k
    F = rasgos(tr)
    if modelo == "ridge":
        Z = np.column_stack([F[tr], H[tr]]); Zp = np.column_stack([F[filas], H[filas]])
        lam = 300.0
        W = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ an.reshape(len(tr), -1))
        pa = (Zp @ W).reshape(len(filas), -1, 4)
    else:   # "gbm" (LightGBM) o "tabpfn" (TabPFN, preentrenado solo con datos sintéticos): uno por cada EOF
        A = an.reshape(len(tr), -1); am = A.mean(0)
        _, s, Vt = np.linalg.svd(A - am, full_matrices=False)
        E = Vt[: a.keof]; coef = (A - am) @ E.T                    # (ntr, keof)
        Zt = np.column_stack([F[tr], hora[tr]]); Zp = np.column_stack([F[filas], hora[filas]])
        pc = np.zeros((len(filas), a.keof))
        for j in range(a.keof):
            if modelo == "tabpfn":
                import torch
                from tabpfn import TabPFNRegressor
                m = TabPFNRegressor(device="cuda" if torch.cuda.is_available() else "cpu", ignore_pretraining_limits=True)
            else:
                import lightgbm as lgb
                m = lgb.LGBMRegressor(n_estimators=500, learning_rate=0.03, num_leaves=15, min_child_samples=20,
                                      subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0, verbose=-1, n_jobs=8)
            m.fit(Zt, coef[:, j]); pc[:, j] = m.predict(Zp)
        pa = (pc @ E + am).reshape(len(filas), -1, 4)
    p = mh[hora[filas]] + pa * C
    p[..., 0] = np.clip(p[..., 0], 0, 100)
    return p


Yv = {b: YC[b][OOF] for b in (5, 7)}
REF = {b: [np.load(os.path.join(ARTIFACTS, "b1", f"{n}{'' if b == 5 else '_b7'}.npz"))["oof"].astype(np.float64).reshape(len(OOF), -1, 4)
           for n in ("etapa1_final_liviano_enc", "etapa1_dp")] for b in (5, 7)}


def honesto(po, y):
    h = np.empty_like(po[0])
    for k in range(3):
        W = fit_weights([p[fid != k] for p in po], y[fid != k]); h[fid == k] = sum(W[i][None, None, :] * p[fid == k] for i, p in enumerate(po))
    return h


NUEVOS = {}
for modelo in a.modelos:
    for b in (5, 7):
        oof = np.empty((len(OOF), (NR // b) * (NC // b), 4))
        for k in range(3):
            tr, va = fold_masks(d, k); tr = np.where(tr[: d.n_tr])[0]; mva = fid == k
            oof[mva] = ajustar_predecir(modelo, tr, OOF[mva], b)
        NUEVOS[modelo, b] = oof
        y = Yv[b]; ref = honesto(REF[b], y); con = honesto(REF[b] + [oof], y)
        print(f"{modelo} bloque {b}: sola {pt(oof, y):.4f} (cortes {[round(pt(oof[fid == k], y[fid == k]), 4) for k in range(3)]}) · "
              f"ensamble+dp {pt(ref, y):.4f} → +{modelo} {pt(con, y):.4f} · dif {pt(con, y) - pt(ref, y):+.4f} · por corte "
              f"{[round(pt(con[fid == k], y[fid == k]) - pt(ref[fid == k], y[fid == k]), 4) for k in range(3)]} · {time.time() - t0:.0f}s", flush=True)
        if not a.sin_test:
            te = ajustar_predecir(modelo, np.arange(d.n_tr), TEST, b)
            sh = (len(OOF), NR // b, NC // b, 4)
            np.savez(os.path.join(ARTIFACTS, "b1", f"etapa1_{modelo}{'' if b == 5 else '_b7'}.npz"),
                     oof=oof.reshape(sh).astype(np.float32), test=te.reshape(len(TEST), NR // b, NC // b, 4).astype(np.float32))
if len(a.modelos) > 1:
    for b in (5, 7):
        y = Yv[b]; ref = honesto(REF[b], y); con = honesto(REF[b] + [NUEVOS[m, b] for m in a.modelos], y)
        print(f"todas bloque {b}: {pt(ref, y):.4f} → {pt(con, y):.4f} · dif {pt(con, y) - pt(ref, y):+.4f} · por corte "
              f"{[round(pt(con[fid == k], y[fid == k]) - pt(ref[fid == k], y[fid == k]), 4) for k in range(3)]}", flush=True)
print(f"listo en {(time.time() - t0) / 60:.1f} min", flush=True)
