"""B1 · submission: ensamble base + B1 lineal + B1 red, con pesos convexos por variable ajustados con el OOF.

  base:      artifacts/b1/base_<base>_{oof,test}.npy        (scripts/b1_etapa1.py)
  B1 lineal: ridge gran escala 5×5 VERDADERA → 3 km (λ = 100), aplicado a la gran escala de la base
  B1 red:    artifacts/models/<red>_<base>/{oof,test}.npy   (scripts/run_b1.py)

Uso:  python scripts/b1_submission.py --base liviano_enc --red b1_unet
Escribe submissions/ens_<base>_<red>.csv y artifacts/b1/pesos_<base>_<red>.json.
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
ap.add_argument("--red", required=True)
ap.add_argument("--lam", type=float, default=100.0)
a = ap.parse_args()

d = load(); OOF, TEST = oof_rows(d), test_rows(d)
Y = d.Y.reshape(d.n_tr, P, 4)[OOF]; t = d.times[OOF]
fid = np.zeros(len(OOF), int)
for k, (x, y) in enumerate(FOLDS):
    fid[(t >= x) & (t < y)] = k
bo = np.load(os.path.join(ARTIFACTS, "b1", f"base_{a.base}_oof.npy"))
bt = np.load(os.path.join(ARTIFACTS, "b1", f"base_{a.base}_test.npy"))
ro, rt, _ = registry.load_model(f"{a.red}_{a.base}")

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

piezas_o, piezas_t = [bo, lo, ro], [bt, lt, rt]
hon = honest_stack(piezas_o, Y, fid)
W = fit_weights(piezas_o, Y)
te = blend(piezas_t, W)
print(f"[{a.base}] base {score(bo, Y)[0]:.4f} · + B1 lineal + {a.red}: CV honesto {score(hon, Y)[0]:.4f} · "
      f"por corte {[round(score(hon[fid == k], Y[fid == k])[0], 4) for k in range(3)]}")
pesos = {n: [round(float(v), 3) for v in W[i]] for i, n in enumerate(["base", "b1_lineal", a.red])}
print("pesos por variable (RH, T, U, V):", pesos)
json.dump({"base": a.base, "red": a.red, "lam": a.lam, "pesos": pesos, "cv_honesto": round(score(hon, Y)[0], 4)},
          open(os.path.join(ARTIFACTS, "b1", f"pesos_{a.base}_{a.red}.json"), "w"), indent=1)

ref = pd.read_csv(os.path.join(REPO, "submissions", "ens_23_libre.csv"))
parts = ref["id"].str.split("_", expand=True)
tkey = pd.Series(np.arange(len(TEST)), index=d.times[TEST].strftime("%Y%m%d%H"))
ti = tkey.reindex(parts[0]).values.astype(int); px = parts[1].astype(int).values * 35 + parts[2].astype(int).values
out = pd.DataFrame({"id": ref["id"]})
for k, v in enumerate(VARS):
    out[v] = te[ti, px, k].round(3)
assert len(out) == 646800 and out[VARS].notna().all().all()
dest = os.path.join(REPO, "submissions", f"ens_{a.base}_{a.red}.csv")
prev = os.path.join(REPO, "submissions", f"ens_{a.base}_b1.csv")
if os.path.exists(prev):
    pv = pd.read_csv(prev)
    print(f"diferencia media vs ens_{a.base}_b1:", {v: round(float((out[v] - pv[v]).abs().mean()), 3) for v in VARS})
out.to_csv(dest, index=False)
print("ok", dest)
