"""B1 · submission: ensamble base + B1 lineal + una o más redes de B1, con pesos convexos por variable y por grupo de
horas (00 UTC aparte: ahí la base, con el modelo de arranque init00, es casi perfecta y B1 la diluía).

  base:      artifacts/b1/base_<base>_{oof,test}.npy        (scripts/b1_etapa1.py)
  B1 lineal: ridge gran escala 5×5 VERDADERA → 3 km (λ = 100), aplicado a la gran escala de la base
  B1 red:    artifacts/models/<red>_<base>/{oof,test}.npy   (scripts/run_b1.py / scripts/modal_b1.py)

Uso:  python scripts/b1_submission.py --base liviano_enc --red b1_gfs_r2
      python scripts/b1_submission.py --base 23_libre --red b1_gfs_r2 b1_gfs_r1_b7
Escribe submissions/ens_<base>_<redes>.csv y artifacts/b1/pesos_<base>_<redes>.json.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import pandas as pd

from hackathon import registry
from hackathon.data import ARTIFACTS, FOLDS, P, REPO, VARS, fold_masks, load, oof_rows, test_rows
from hackathon.ensemble import blend, fit_weights, honest_stack
from hackathon.metrics import score

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)
ap.add_argument("--red", required=True, nargs="+")
ap.add_argument("--lam", type=float, default=100.0)
ap.add_argument("--guardar", action="store_true", help="guarda OOF honesto y test de la mezcla (etapa 1 de un B1 iterado)")
a = ap.parse_args()
etiqueta = "_".join(r.replace("b1_", "") for r in a.red)

d = load(); OOF, TEST = oof_rows(d), test_rows(d)
Y = d.Y.reshape(d.n_tr, P, 4)[OOF]; t = d.times[OOF]
hr, hr_te = t.hour.values, d.times[TEST].hour.values
fid = np.zeros(len(OOF), int)
for k, (x, y) in enumerate(FOLDS):
    fid[(t >= x) & (t < y)] = k
bo = np.load(os.path.join(ARTIFACTS, "b1", f"base_{a.base}_oof.npy"))
bt = np.load(os.path.join(ARTIFACTS, "b1", f"base_{a.base}_test.npy"))
redes = [registry.load_model(f"{r}_{a.base}")[:2] for r in a.red]

Yf = d.Y.astype(np.float64).reshape(d.n_tr, -1)
H = np.eye(24)[d.times.hour.values]
gr = lambda A: A.astype(np.float64).reshape(len(A), 14, 5, 7, 5, 4).mean((2, 4)).reshape(len(A), -1)
co = gr(d.Y)


def ridge(tr, Fx, filas_x):
    mu, sd = co[tr].mean(0), co[tr].std(0) + 1e-9
    Ztr = np.column_stack([(co[tr] - mu) / sd, H[tr] * 3]); ym = Yf[tr].mean(0)
    W = np.linalg.solve(Ztr.T @ Ztr + a.lam * np.eye(Ztr.shape[1]), Ztr.T @ (Yf[tr] - ym))
    p = (np.column_stack([(Fx - mu) / sd, H[filas_x] * 3]) @ W + ym).reshape(-1, P, 4)
    p[..., 0] = np.clip(p[..., 0], 0, 100)
    return p.astype(np.float32)


lo = np.empty_like(bo)
for k in range(3):
    tr, va = fold_masks(d, k); tr = np.where(tr[: d.n_tr])[0]; mva = np.isin(OOF, np.where(va)[0])
    lo[mva] = ridge(tr, gr(bo[mva]), OOF[mva])
lt = ridge(np.arange(d.n_tr), gr(bt), TEST)

nombres = ["base", "b1_lineal"] + a.red
piezas_o = [bo, lo] + [r[0] for r in redes]
piezas_t = [bt, lt] + [r[1] for r in redes]
hon = np.empty_like(bo); te = np.empty_like(bt); pesos = {}
for grupo, horas in (("00utc", [0]), ("resto", [3, 6, 9, 12, 15, 18, 21])):
    m, mt = np.isin(hr, horas), np.isin(hr_te, horas)
    po = [p[m] for p in piezas_o]
    hon[m] = honest_stack(po, Y[m], fid[m])
    W = fit_weights(po, Y[m])
    te[mt] = blend([p[mt] for p in piezas_t], W)
    pesos[grupo] = {n: [round(float(v), 3) for v in W[i]] for i, n in enumerate(nombres)}
cv = score(hon, Y)[0]
print(f"[{a.base}] base {score(bo, Y)[0]:.4f} · + B1 lineal + {', '.join(a.red)} (00 UTC aparte): CV honesto {cv:.4f} · "
      f"por corte {[round(score(hon[fid == k], Y[fid == k])[0], 4) for k in range(3)]}")
print("pesos (RH, T, U, V):", json.dumps(pesos))
json.dump({"base": a.base, "redes": a.red, "lam": a.lam, "pesos": pesos, "cv_honesto": round(cv, 4)},
          open(os.path.join(ARTIFACTS, "b1", f"pesos_{a.base}_{etiqueta}.json"), "w"), indent=1)

ref = pd.read_csv(os.path.join(REPO, "submissions", "ens_23_libre.csv"))
parts = ref["id"].str.split("_", expand=True)
tkey = pd.Series(np.arange(len(TEST)), index=d.times[TEST].strftime("%Y%m%d%H"))
ti = tkey.reindex(parts[0]).values.astype(int); px = parts[1].astype(int).values * 35 + parts[2].astype(int).values
out = pd.DataFrame({"id": ref["id"]})
for k, v in enumerate(VARS):
    out[v] = te[ti, px, k].round(3)
assert len(out) == 646800 and out[VARS].notna().all().all()
dest = os.path.join(REPO, "submissions", f"ens_{a.base}_{etiqueta}.csv")
out.to_csv(dest, index=False)
print("ok", dest)
if a.guardar:   # etapa 1 para un B1 iterado: gran escala de la mezcla (5×5 y 7×7) + campo completo
    def g_(A, br):
        return A.astype(np.float64).reshape(len(A), 70 // br, br, 35 // br, br, 4).mean((2, 4)).astype(np.float32)
    nom = f"iter_{a.base}"
    np.save(os.path.join(ARTIFACTS, "b1", f"base_{nom}_oof.npy"), hon); np.save(os.path.join(ARTIFACTS, "b1", f"base_{nom}_test.npy"), te)
    np.savez(os.path.join(ARTIFACTS, "b1", f"etapa1_{nom}.npz"), oof=g_(hon, 5), test=g_(te, 5))
    np.savez(os.path.join(ARTIFACTS, "b1", f"etapa1_{nom}_b7.npz"), oof=g_(hon, 7), test=g_(te, 7))
    print("etapa 1 iterada guardada:", nom)
