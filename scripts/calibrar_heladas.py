"""Probabilidad de helada calibrada para el producto (Qasa).

Toma las predicciones fuera de muestra (3 cortes) del ensamble liviano con pesos encogidos y aprende cómo se
equivoca en la temperatura mínima nocturna (00–13 UTC = 19–08 h en Lima), por banda de altura:

    P(mínima real < u) = logística(mínima predicha, mínima predicha², altura)     una por banda y umbral

(La versión con la distribución empírica del error por banda, sin condicionar en la mínima predicha,
exageraba la probabilidad entre 3,500 y 4,500 m: BSS −0.76 y +0.23 contra +0.18 y +0.29 de la logística.)

Se valida de forma honesta: la distribución del error de cada corte se aprende con los otros dos.
Reporta Brier, Brier skill score contra la frecuencia climatológica de la banda y la curva de confiabilidad,
para los umbrales 0 °C y −3 °C. Guarda los coeficientes (ajustados con los 3 cortes) en
artifacts/producto/calibracion_tmin.json, que usa el aplicativo.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import pandas as pd

from hackathon import registry
from hackathon.data import ARTIFACTS, FOLDS, P, load, oof_rows
from hackathon.ensemble import blend, fit_weights

POOL = ["mos_full", "rrr_opt2", "unet_optuna_6s", "unet_v2", "unet_brrr_6s", "unet_opt30_cnn_6s"]
EXTRA00 = ["gfs_interp", "init00"]
LAM = 0.5                                                   # encogimiento de los pesos hacia el promedio
BANDAS = [(-1e9, 3500), (3500, 4000), (4000, 4500), (4500, 1e9)]
NOMBRES = ["< 3,500 m", "3,500–4,000 m", "4,000–4,500 m", "> 4,500 m"]
UMBRALES = [0.0, -3.0]
HORAS_PRED = [3, 6, 9, 12]

import argparse
ap = argparse.ArgumentParser()
ap.add_argument("--oof", default=None, help="OOF honesto (n_oof, P, 4) de otro modelo; por defecto, el liviano sin B1")
ap.add_argument("--salida", default=os.path.join(ARTIFACTS, "producto", "calibracion_tmin.json"))
args = ap.parse_args()

d = load()
OOF = oof_rows(d)
t = d.times[OOF]
hr = t.hour.values
Y = d.Y.reshape(d.n_tr, P, 4)[OOF]
fid = np.zeros(len(OOF), int)
for k, (a, b) in enumerate(FOLDS):
    fid[(t >= pd.Timestamp(a)) & (t < pd.Timestamp(b))] = k
L = {n: registry.load_model(n)[0] for n in POOL + EXTRA00} if args.oof is None else {}


def shrink(W, names, es00):
    if es00:
        Wu = (W > 0.02).astype(float)
        Wu /= Wu.sum(0, keepdims=True)
    else:
        Wu = np.full_like(W, 1.0 / len(names))
    return LAM * W + (1 - LAM) * Wu


# Ensamble fuera de muestra (mismo procedimiento que la submission ens_liviano_enc), o el OOF dado con --oof
ens = np.empty_like(Y) if args.oof is None else np.load(args.oof).astype(Y.dtype)
assert ens.shape == Y.shape
for g in (([0], [3, 6, 9, 12, 15, 18, 21]) if args.oof is None else ()):
    m = np.isin(hr, g)
    names = POOL + (EXTRA00 if 0 in g else [])
    Po = [L[n][m] for n in names]
    f = fid[m]
    out = np.empty_like(Po[0])
    for k in np.unique(f):
        mk = f == k
        W = shrink(fit_weights([p[~mk] for p in Po], Y[m][~mk]), names, 0 in g)
        out[mk] = blend([p[mk] for p in Po], W)
    ens[m] = out

# Mínima nocturna: predicha (horas 03–12 UTC) y real (todas las horas 00–13 UTC del WRF)
Tall = d.Y[..., 1].reshape(d.n_tr, P) - 273.15
tall = d.times[: d.n_tr]
fecha = t.normalize()
noches, pred_min, real_min, fold_n = [], [], [], []
for D in np.unique(fecha):
    mp = (fecha == D) & np.isin(hr, HORAS_PRED)
    if mp.sum() < len(HORAS_PRED):
        continue
    mr = (tall >= D) & (tall <= D + pd.Timedelta(hours=13))
    if mr.sum() < 10:
        continue
    noches.append(D)
    pred_min.append((ens[mp][..., 1] - 273.15).min(0))
    real_min.append(Tall[mr].min(0))
    fold_n.append(fid[mp][0])
pred_min, real_min, fold_n = np.array(pred_min), np.array(real_min), np.array(fold_n)
z = np.asarray(d.dem, dtype=np.float64).reshape(-1)
banda = np.digitize(z, [b[1] for b in BANDAS[:-1]])
err = real_min - pred_min                                     # (noches, P)
print(f"{len(noches)} noches · RMSE de la mínima nocturna por banda:",
      {NOMBRES[b]: round(float(np.sqrt((err[:, banda == b] ** 2).mean())), 2) for b in range(4)}, flush=True)

from sklearn.linear_model import LogisticRegression


def feats(pm, zz):
    return np.column_stack([pm, pm ** 2 / 10, zz / 1000])


def ajustar(pm, zz, y):
    """Logística por banda; si hay muy pocas heladas, devuelve la frecuencia observada como constante."""
    if y.sum() < 5:
        return {"constante": float(y.mean())}
    m = LogisticRegression(C=1.0, max_iter=2000).fit(feats(pm, zz), y)
    return {"coef": m.coef_[0].round(6).tolist(), "intercepto": float(m.intercept_[0])}


def predecir(modelo, pm, zz):
    if "constante" in modelo:
        return np.full(len(pm), modelo["constante"])
    return 1 / (1 + np.exp(-(feats(pm, zz) @ np.array(modelo["coef"]) + modelo["intercepto"])))


res, modelos = {}, {}
for u in UMBRALES:
    res[u], modelos[str(u)] = {}, {}
    print(f"\n=== Umbral {u:+.0f} °C ===")
    for b in range(4):
        mb = banda == b
        zz = lambda sel: np.tile(z[mb], sel.sum())
        p_all, o_all, c_all = [], [], []
        for k in range(3):
            tr, te = fold_n != k, fold_n == k
            ytr = (real_min[tr][:, mb] < u).ravel()
            mod = ajustar(pred_min[tr][:, mb].ravel(), zz(tr), ytr)
            p_all.append(predecir(mod, pred_min[te][:, mb].ravel(), zz(te)))
            o_all.append((real_min[te][:, mb] < u).ravel().astype(float))
            c_all.append(np.full(len(o_all[-1]), ytr.mean()))
        p, o, c = map(np.concatenate, (p_all, o_all, c_all))
        brier, brier_c = float(((p - o) ** 2).mean()), float(((c - o) ** 2).mean())
        bss = 1 - brier / brier_c if brier_c > 0 else float("nan")
        bins = np.digitize(p, [0.1, 0.3, 0.5, 0.7, 0.9])
        rel = {f"{lo:.0%}–{hi:.0%}": (round(float(o[bins == i].mean()), 3), int((bins == i).sum()))
               for i, (lo, hi) in enumerate(zip([0, .1, .3, .5, .7, .9], [.1, .3, .5, .7, .9, 1])) if (bins == i).any()}
        res[u][NOMBRES[b]] = dict(frecuencia=round(float(o.mean()), 4), brier=round(brier, 4),
                                  bss=None if np.isnan(bss) else round(bss, 3), confiabilidad=rel)
        print(f"{NOMBRES[b]:14s} frecuencia {o.mean():6.1%} · Brier {brier:.4f} · BSS vs climatología {bss:+.2f}")
        print(f"   confiabilidad (rango de prob. predicha → frecuencia observada, n): {rel}")
        yall = (real_min[:, mb] < u).ravel()
        modelos[str(u)][NOMBRES[b]] = ajustar(pred_min[:, mb].ravel(), np.tile(z[mb], len(pred_min)), yall)

os.makedirs(os.path.dirname(args.salida), exist_ok=True)
cal = {"metodo": "logistica por banda: P(min<u) = 1/(1+exp(-(c0*pm + c1*pm^2/10 + c2*z/1000 + b)))",
       "bandas_m": [[float(a), float(b)] for a, b in BANDAS], "nombres": NOMBRES, "horas_pred_utc": HORAS_PRED,
       "modelos": modelos, "validacion": {str(u): v for u, v in res.items()}, "noches": len(noches),
       "rmse_min_nocturna": {NOMBRES[b]: round(float(np.sqrt((err[:, banda == b] ** 2).mean())), 3) for b in range(4)}}
if args.oof is not None:
    cal["oof"] = os.path.basename(args.oof)
json.dump(cal, open(args.salida, "w"), indent=1, ensure_ascii=False)
print(f"\nguardado {args.salida}")
