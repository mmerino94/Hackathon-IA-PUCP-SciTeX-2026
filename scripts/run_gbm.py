"""LightGBM residual sobre el MOS en los 3 cortes + ajuste final.

  python scripts/run_gbm.py --name gbm_resid
  python scripts/run_gbm.py --name gbm_resid_adv --weights adversarial
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np

from hackathon import registry
from hackathon.data import ARTIFACTS, P, fold_masks, load, oof_rows, test_rows
from hackathon.features import add_forcing, add_solar, build_context
from hackathon.gbm import DEFAULT, fit_predict
from hackathon.metrics import score

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--params", default="{}")
ap.add_argument("--frac", type=float, default=0.2)
ap.add_argument("--weights", default="none", choices=["none", "adversarial", "recency"])
ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, -1])
ap.add_argument("--temper", type=float, default=0.35, help="potencia de los pesos adversariales (1 = crudos)")
ap.add_argument("--drop", default="", help="prefijos de features a excluir, separados por coma")
ap.add_argument("--solar", action="store_true", help="agrega features de sol en laderas y eje de valle")
ap.add_argument("--forcing", action="store_true", help="agrega el GFS a las 00 UTC del día y los saltos de ciclo acumulados")
ap.add_argument("--halflife", type=float, default=30.0, help="vida media (días) de los pesos por cercanía")
a = ap.parse_args()

params = dict(DEFAULT, **json.loads(a.params))
t0 = time.time()
d = load()
ctx = build_context(d)
if a.solar:
    ctx = add_solar(ctx)
if a.forcing:
    ctx = add_forcing(ctx)
OOF, TEST = oof_rows(d), test_rows(d)
Yf = d.Y.reshape(d.n_tr, P, 4)
w_all = None
if a.weights == "adversarial":
    w_all = np.load(os.path.join(ARTIFACTS, "adversarial_weights.npy")) ** a.temper
    w_all = w_all / w_all[: d.n_tr].mean()
oof = np.full((len(OOF), P, 4), np.nan, np.float32)
test = None
imps = {}
for k in a.folds:
    t1 = time.time()
    tr, va = fold_masks(d, k)
    tr_rows = np.where(tr)[0]
    B = np.load(os.path.join(ARTIFACTS, "mos", f"B_k{k}.npy"))
    rows = OOF[np.isin(OOF, np.where(va)[0])] if k >= 0 else TEST
    w = w_all
    if a.weights == "recency":   # vida media de 30 días contando desde el final del corte
        age = (d.times[tr_rows].max() - d.times).total_seconds().values / 86400
        w = 0.5 ** (np.clip(age, 0, None) / a.halflife)
    pred, imp = fit_predict(ctx, B, tr_rows, rows, params, frac=a.frac, seed=k + 10, weights=w,
                            drop=tuple(x for x in a.drop.split(",") if x))
    imps[f"corte{k}"] = imp
    if k >= 0:
        oof[np.isin(OOF, rows)] = pred
        print(f"  corte {k}: {score(pred, Yf[rows])[0]:.4f} ({time.time() - t1:.0f}s)", flush=True)
    else:
        test = pred
        print(f"  final listo ({time.time() - t1:.0f}s)", flush=True)
    del B
if test is not None and not np.isnan(oof).any():
    registry.save(d, a.name, oof, test, {"familia": "LightGBM", "params": params, "frac": a.frac,
                                         "pesos": a.weights, "solar": a.solar, "forcing": a.forcing, "excluidas": a.drop, "temper": a.temper, "halflife": a.halflife, "importancias": imps,
                                         "minutos": round((time.time() - t0) / 60, 1)})
print(f"[{a.name}] listo en {(time.time() - t0) / 60:.1f} min", flush=True)
