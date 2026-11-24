"""Modelo de inicialización para las 00 UTC.

El WRF del reto se reinicia cada día a las 00 UTC desde el GFS: a esa hora sus mapas son casi el GFS
interpolado (error del viento ~0.13 en unidades de la métrica, contra ~0.9 el resto del día). Este modelo
emula ese arranque con una regresión ridge por píxel, ajustada SOLO con las horas 00 UTC:

- U y V: las 16 celdas GFS más cercanas de U y de V (aprende la interpolación y una posible rotación).
- T: las 16 celdas de T + la T corregida por altura (gradiente térmico dinámico) + el gradiente.
- RH: las 16 celdas de RH + la RH y la T corregidas por altura.

Guarda un modelo "init00" en el registro con `solo_00utc = true`: sus predicciones valen solo a las 00 UTC
(el resto de filas lleva el GFS interpolado y no se usa). compare.py lo usa en un ensamble aparte para esa hora.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np

from hackathon import registry
from hackathon.data import GC, GR, NC, NR, OFICIAL, P, VARS, fold_masks, load, oof_rows, test_rows
from hackathon.features import build_context

LAMS = (0.3, 1.0, 3.0, 10.0, 30.0, 100.0)


def neighbors(d) -> np.ndarray:
    """Índices planos (P, 16) de las 4×4 celdas GFS alrededor de cada píxel WRF."""
    dlat, dlon = d.glat[0] - d.glat[1], d.glon[1] - d.glon[0]
    nb = np.zeros((P, 16), int)
    for r in range(NR):
        i0 = int(np.clip(np.floor((d.glat[0] - d.wlat[r]) / dlat) - 1, 0, GR - 4))
        for c in range(NC):
            j0 = int(np.clip(np.floor((d.wlon[c] - d.glon[0]) / dlon) - 1, 0, GC - 4))
            nb[r * NC + c] = [(i0 + a) * GC + (j0 + b) for a in range(4) for b in range(4)]
    return nb


def design(ctx, rows: np.ndarray, nb: np.ndarray, var: int) -> np.ndarray:
    """Matriz de features (len(rows), P, k) para la variable `var`."""
    X = ctx.d.X.reshape(ctx.d.n, GR * GC, 4)[rows].astype(np.float64)       # (r, 221, 4)
    der = ctx.derived(rows)
    if var in (2, 3):
        parts = [X[:, nb, 2], X[:, nb, 3]]
    elif var == 1:
        g = np.broadcast_to(ctx.gamma[rows][:, None, None].astype(np.float64), (len(rows), P, 1))
        parts = [X[:, nb, 1], der["t_phys"][..., None], g]
    else:
        parts = [X[:, nb, 0], der["rh_phys"][..., None], der["t_phys"][..., None]]
    return np.concatenate(parts, -1)


def ridge_fit(F: np.ndarray, y: np.ndarray, lam: float):
    """Ridge por píxel con intercepto libre. F (n, P, k), y (n, P). Devuelve (mu_F, sd_F, mu_y, W)."""
    mu, sd = F.mean(0), F.std(0) + 1e-6
    Z = (F - mu) / sd
    my = y.mean(0)
    G = np.einsum("npk,npj->pkj", Z, Z)
    h = np.einsum("npk,np->pk", Z, y - my)
    k = F.shape[-1]
    W = np.linalg.solve(G + lam * len(F) / 100 * np.eye(k)[None], h[..., None])[..., 0]
    return mu, sd, my, W


def ridge_pred(model, F: np.ndarray) -> np.ndarray:
    mu, sd, my, W = model
    return np.einsum("npk,pk->np", (F - mu) / sd, W) + my


def choose_lambda(F: np.ndarray, y: np.ndarray, n_blocks: int = 5) -> float:
    blocks = np.array_split(np.arange(len(F)), n_blocks)
    sse = {}
    for lam in LAMS:
        s = 0.0
        for b in blocks:
            m = np.ones(len(F), bool); m[b] = False
            s += ((ridge_pred(ridge_fit(F[m], y[m], lam), F[b]) - y[b]) ** 2).sum()
        sse[lam] = s
    return min(sse, key=sse.get)


d = load()
ctx = build_context(d)
nb = neighbors(d)
OOF, TEST = oof_rows(d), test_rows(d)
hours = d.times.hour.values
Yf = d.Y.reshape(d.n_tr, P, 4).astype(np.float64)
oof = ctx.I[OOF].copy()
test = ctx.I[TEST].copy()
lams_used = {}
for k in (0, 1, 2, -1):
    tr, va = fold_masks(d, k)
    tr_rows = np.where(tr & (hours == 0))[0]
    if k >= 0:
        sel = np.isin(OOF, np.where(va & (hours == 0))[0])
        pr_rows = OOF[sel]
    else:
        sel = hours[TEST] == 0
        pr_rows = TEST[sel]
    out = np.empty((len(pr_rows), P, 4))
    for v in range(4):
        F = design(ctx, tr_rows, nb, v)
        y = Yf[tr_rows, :, v]
        lam = choose_lambda(F, y)
        lams_used[f"corte{k}_{VARS[v]}"] = lam
        out[..., v] = ridge_pred(ridge_fit(F, y, lam), design(ctx, pr_rows, nb, v))
    out[..., 0] = np.clip(out[..., 0], 0, 100)
    if k >= 0:
        oof[sel] = out
        Yv = Yf[pr_rows]
        r = np.sqrt(((out - Yv) ** 2).reshape(-1, 4).mean(0)) / OFICIAL
        r0 = np.sqrt(((ctx.I[pr_rows] - Yv) ** 2).reshape(-1, 4).mean(0)) / OFICIAL
        print(f"corte {k + 1} · 00 UTC · {len(tr_rows)} días de entrenamiento · RMSE/c init00 {r.round(3)} · GFS interp {r0.round(3)}", flush=True)
    else:
        test[sel] = out
print("λ:", lams_used)
registry.save(d, "init00", oof, test, {"familia": "init00", "solo_00utc": True, "lams": lams_used,
                                       "nota": "solo vale a las 00 UTC; el resto de filas es GFS interpolado"})
