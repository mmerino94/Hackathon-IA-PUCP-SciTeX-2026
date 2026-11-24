"""Optuna para LightGBM residual. Objetivo: score oficial promedio de los cortes 1 y 2 (el 3 queda fuera).
Usa una muestra más chica (frac) para explorar rápido; el modelo final se reentrena con más datos.

  python scripts/optuna_gbm.py --hours 7 --frac 0.08
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import optuna

from hackathon.data import ARTIFACTS, P, fold_masks, load, oof_rows
from hackathon.features import build_context
from hackathon.gbm import DEFAULT, fit_predict
from hackathon.metrics import score

ap = argparse.ArgumentParser()
ap.add_argument("--hours", type=float, default=6.0)
ap.add_argument("--frac", type=float, default=0.08)
ap.add_argument("--jobs", type=int, default=4)
a = ap.parse_args()

out_dir = os.path.join(ARTIFACTS, "optuna")
os.makedirs(out_dir, exist_ok=True)
d = load()
ctx = build_context(d)
OOF = oof_rows(d)
Yf = d.Y.reshape(d.n_tr, P, 4)
data = {}
for k in (0, 1):
    tr, va = fold_masks(d, k)
    data[k] = (np.load(os.path.join(ARTIFACTS, "mos", f"B_k{k}.npy")), np.where(tr)[0], OOF[np.isin(OOF, np.where(va)[0])])


def objective(t: optuna.Trial) -> float:
    lr = t.suggest_float("learning_rate", 0.02, 0.12, log=True)
    params = dict(DEFAULT, n_jobs=a.jobs, learning_rate=lr,
                  n_estimators=t.suggest_int("n_estimators", 300, 1500, step=100),
                  num_leaves=t.suggest_int("num_leaves", 31, 511, log=True),
                  min_child_samples=t.suggest_int("min_child_samples", 50, 2000, log=True),
                  colsample_bytree=t.suggest_float("colsample_bytree", 0.3, 0.9),
                  subsample=t.suggest_float("subsample", 0.5, 0.95),
                  reg_lambda=t.suggest_float("reg_lambda", 1e-3, 30, log=True),
                  max_bin=t.suggest_categorical("max_bin", [63, 127, 255]))
    t.set_user_attr("params", params)
    scores = []
    t0 = time.time()
    for step, k in enumerate((0, 1)):
        B, tr_rows, rows = data[k]
        pred, _ = fit_predict(ctx, B, tr_rows, rows, params, frac=a.frac, seed=0)
        scores.append(score(pred, Yf[rows])[0])
        t.report(float(np.mean(scores)), step)
        if t.should_prune():
            raise optuna.TrialPruned()
    print(f"ensayo {t.number}: {np.mean(scores):.4f} ({time.time() - t0:.0f}s) {t.params}", flush=True)
    return float(np.mean(scores))


study = optuna.create_study(study_name="gbm", direction="maximize",
                            storage=f"sqlite:///{os.path.join(out_dir, 'gbm.db')}", load_if_exists=True,
                            sampler=optuna.samplers.TPESampler(seed=1, multivariate=True, n_startup_trials=8),
                            pruner=optuna.pruners.MedianPruner(n_startup_trials=5))
if len(study.trials) == 0:
    study.enqueue_trial({"learning_rate": 0.05, "n_estimators": 700, "num_leaves": 127, "min_child_samples": 200,
                         "colsample_bytree": 0.7, "subsample": 0.8, "reg_lambda": 1.0, "max_bin": 127})
study.optimize(objective, timeout=a.hours * 3600, gc_after_trial=True)
study.trials_dataframe().to_csv(os.path.join(out_dir, "gbm_trials.csv"), index=False)
best = study.best_trial
with open(os.path.join(out_dir, "gbm_best.json"), "w") as f:
    json.dump({"score_cortes_1_2": best.value, "params": best.user_attrs["params"], "n_ensayos": len(study.trials)}, f, indent=1)
print("MEJOR:", best.value, best.params, flush=True)
