"""Diagnóstico del forzamiento del WRF (hipótesis de los expertos, 24 nov).

El WRF arranca a las 00 UTC y luego lo mueven sus fronteras. Si esas fronteras vienen del GFS cada 6 h
(00, 06, 12, 18 UTC) interpoladas en el tiempo, o de un solo ciclo de 00Z, el WRF "siente" algo distinto
de la serie horaria X(t) que le damos al modelo. Se prueba con el MOS (ridge por píxel, solo GFS):

  A) X(t)                         (lo de siempre)
  B) X_6h(t)                      (X interpolado linealmente entre las horas sinópticas que encierran a t)
  C) X(t) + X_6h(t) + saltos      (saltos de ciclo acumulados desde las 00 UTC)
  D) X(t) + X a las 00 UTC del día (estado del ciclo de arranque) + horas desde el arranque

Se ajusta por hora evaluada (03, 06, …, 21 UTC), con los cortes 1–3, y se compara el RMSE/c por variable.
También calcula el error del ensamble actual según la distancia al borde del dominio (zona de relajación).
Escribe experiments/diag_forzamiento.json.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import pandas as pd

from hackathon.data import ARTIFACTS, FOLDS, NC, NR, OFICIAL, P, REPO, VARS, fold_masks, load, oof_rows, shift_idx
from hackathon.features import build_context

d = load()
ctx = build_context(d)
n, n_tr = d.n, d.n_tr
t = d.times
hours = t.hour.values
I = ctx.I.astype(np.float64)                                          # (n, P, 4) GFS interpolado
Yf = d.Y.reshape(n_tr, P, 4).astype(np.float64)


def row_at(h: int) -> np.ndarray:
    """Índice de la fila con la hora del día h del mismo día (o la más cercana disponible)."""
    out = np.arange(n)
    for lo, hi in [(0, n_tr), (n_tr, n)]:
        ts = t[lo:hi]
        pos = pd.Series(np.arange(lo, hi), index=ts)
        tgt = ts.normalize() + pd.Timedelta(hours=h)
        look = pos.reindex(tgt).to_numpy(dtype=np.float64, copy=True)
        miss = np.isnan(look)
        look[miss] = np.arange(lo, hi)[miss]
        out[lo:hi] = look.astype(int)
    return out


# X_6h: interpolación lineal entre las horas sinópticas 00/06/12/18 que encierran a t
syn = {h: row_at(h) for h in (0, 6, 12, 18)}
nxt = shift_idx(t, 24, n_tr)                                          # 00 UTC del día siguiente ≈ t+24 en la misma hora
X6 = np.empty_like(I)
for h in range(24):
    m = hours == h
    h0 = (h // 6) * 6
    a = (h - h0) / 6.0
    r0 = syn[h0][m]
    if h0 + 6 < 24:
        r1 = syn[h0 + 6][m]
    else:                                                             # entre 18 y 24: usa las 00 UTC del día siguiente
        r1 = shift_idx(t, 24 - h, n_tr)[m]
    X6[m] = (1 - a) * I[r0] + a * I[r1]

# Saltos de ciclo: cambio en 05→06, 11→12 y 17→18 menos la tendencia típica de esa hora; suma acumulada desde 00 UTC
prev = shift_idx(t, -1, n_tr)
dX = I - I[prev]
J = np.zeros_like(I)
tr_all = np.arange(n_tr)
for h in (6, 12, 18):
    m = hours == h
    J[m] = dX[m] - dX[tr_all][hours[:n_tr] == h].mean(0)
Jcum = np.zeros_like(I)
for h in range(24):
    m = hours == h
    acc = np.zeros((m.sum(), P, 4))
    for hh in (6, 12, 18):
        if h >= hh:
            acc += J[row_at(hh)[m]]
    Jcum[m] = acc
X00 = I[syn[0]]
lead = hours.astype(np.float64)


def feats(kind: str, rows: np.ndarray, v: int) -> np.ndarray:
    base = {"A": [I[rows]], "B": [X6[rows]], "C": [I[rows], X6[rows], Jcum[rows]],
            "D": [I[rows], X00[rows]]}[kind]
    F = np.concatenate(base, -1)                                      # (r, P, 4·k)
    return F


def ridge(Ftr, ytr, Fte, lam=10.0):
    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6
    Z = (Ftr - mu) / sd
    my = ytr.mean(0)
    G = np.einsum("npk,npj->pkj", Z, Z)
    h_ = np.einsum("npk,np->pk", Z, ytr - my)
    W = np.linalg.solve(G + lam * len(Ftr) / 100 * np.eye(Z.shape[-1])[None], h_[..., None])[..., 0]
    return np.einsum("npk,pk->np", (Fte - mu) / sd, W) + my


res = {}
for H in (3, 6, 9, 12, 15, 18, 21):
    sse = {k: np.zeros(4) for k in "ABCD"}
    cnt = 0
    for k in range(3):
        tr, va = fold_masks(d, k)
        rtr = np.where(tr[:n_tr] & (hours[:n_tr] == H))[0]
        rva = np.where(va[:n_tr] & (hours[:n_tr] == H))[0]
        cnt += len(rva) * P
        for kind in "ABCD":
            for v in range(4):
                p = ridge(feats(kind, rtr, v), Yf[rtr, :, v], feats(kind, rva, v))
                sse[kind][v] += ((p - Yf[rva, :, v]) ** 2).sum()
    res[f"{H:02d}"] = {kind: (np.sqrt(sse[kind] / cnt) / OFICIAL).round(4).tolist() for kind in "ABCD"}
    print(f"{H:02d} UTC · " + " · ".join(f"{kind} {np.round(res[f'{H:02d}'][kind], 3)}" for kind in "ABCD"), flush=True)

# Error del ensamble actual según la distancia al borde del dominio
ens_p = os.path.join(ARTIFACTS, "ens", "mejor_oof.npy")
borde = {}
if os.path.exists(ens_p):
    OOF = oof_rows(d)
    E = np.load(ens_p).astype(np.float64) - Yf[OOF]
    rr, cc = np.mgrid[0:NR, 0:NC]
    dist = np.minimum.reduce([rr, NR - 1 - rr, cc, NC - 1 - cc]).ravel()
    for lo, hi in [(0, 1), (1, 3), (3, 6), (6, 10), (10, 99)]:
        m = (dist >= lo) & (dist < hi)
        borde[f"{lo}-{hi - 1}"] = (np.sqrt((E[:, m] ** 2).reshape(-1, 4).mean(0)) / OFICIAL).round(4).tolist()
        print(f"distancia al borde {lo}-{hi - 1} celdas: RMSE/c {np.round(borde[f'{lo}-{hi - 1}'], 3)}", flush=True)
json.dump({"por_hora": res, "borde": borde,
           "leyenda": {"A": "X(t)", "B": "X_6h(t)", "C": "X(t)+X_6h(t)+saltos acumulados", "D": "X(t)+X(00 UTC del día)"}},
          open(os.path.join(REPO, "experiments", "diag_forzamiento.json"), "w"), indent=1)
