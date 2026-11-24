"""Baselines y MOS: climatología, GFS interpolado, sesgo píxel×hora, MOS básico y MOS completo.
Guarda la base B (MOS completo) de cada corte para los modelos residuales."""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np

from hackathon.data import ARTIFACTS, FOLDS, P, fold_masks, load, oof_rows, test_rows
from hackathon.features import build_context
from hackathon.mos import mos_base
from hackathon import registry

t0 = time.time()
d = load()
ctx = build_context(d)
Yf = d.Y.reshape(d.n_tr, P, 4)
h = d.hours
OOF, TEST = oof_rows(d), test_rows(d)
os.makedirs(os.path.join(ARTIFACTS, "mos"), exist_ok=True)

# Baselines simples
outs = {n: (np.empty((len(OOF), P, 4), np.float32), None) for n in ["clim", "gfs_interp", "sesgo_pixel_hora"]}
for k in list(range(len(FOLDS))) + [-1]:
    tr, va = fold_masks(d, k)
    rows = OOF[np.isin(OOF, np.where(va)[0])] if k >= 0 else TEST
    clim = np.stack([Yf[tr[: d.n_tr] & (h[: d.n_tr] == q)].mean(0) for q in range(24)])
    bias = np.stack([(Yf - ctx.I[: d.n_tr])[tr[: d.n_tr] & (h[: d.n_tr] == q)].mean(0) for q in range(24)])
    preds = {"clim": clim[h[rows]], "gfs_interp": ctx.I[rows], "sesgo_pixel_hora": ctx.I[rows] + bias[h[rows]]}
    for n, p in preds.items():
        if k >= 0:
            outs[n][0][np.isin(OOF, rows)] = p
        else:
            outs[n] = (outs[n][0], p)
for n, (o, t) in outs.items():
    registry.save(d, n, o, t, {"familia": "baseline"})

# MOS básico (como en el EDA) y MOS completo (lags −3…+3, física derivada, EOF, γ dinámico)
for kind in ["basic", "full"]:
    oof = np.empty((len(OOF), P, 4), np.float32)
    info = {}
    for k in list(range(len(FOLDS))) + [-1]:
        t1 = time.time()
        tr, va = fold_masks(d, k)
        B, inf = mos_base(ctx, tr, kind=kind)
        info[f"corte{k + 1}" if k >= 0 else "final"] = inf
        if k >= 0:
            sel = np.isin(OOF, np.where(va)[0])
            oof[sel] = B[OOF[sel]]
        else:
            test = B[TEST]
        if kind == "full":
            np.save(os.path.join(ARTIFACTS, "mos", f"B_k{k}.npy"), B)
        print(f"MOS {kind} corte {k}: λ={inf['lam']} ({time.time() - t1:.0f}s)", flush=True)
        del B
    registry.save(d, f"mos_{kind}", oof, test, {"familia": "MOS", "detalle": info})
print(f"listo en {time.time() - t0:.0f}s")
