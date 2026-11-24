"""Búsqueda de hiperparámetros de la red residual con Optuna.

- Objetivo: score oficial promedio en los cortes 1 y 2 (16 may – 15 jun). El corte 3 (16–30 jun) queda
  fuera para confirmar sin sesgo de selección.
- Muestreador TPE multivariado + poda por mediana (si el corte 1 ya va peor que la mediana, se corta).
- La configuración base se evalúa primero para que la búsqueda parta de una referencia conocida.

  python scripts/optuna_nn.py --hours 6 --study unet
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
from hackathon.metrics import score
from hackathon.nn import BASE_CFG, Tensors, get_device, predict, train

ap = argparse.ArgumentParser()
ap.add_argument("--study", default="unet")
ap.add_argument("--hours", type=float, default=6.0)
ap.add_argument("--trials", type=int, default=200)
ap.add_argument("--space", default="v1", choices=["v1", "v2"],
                help="v2: rango ampliado alrededor del ganador de v1 (más ancho, más regularización, ventanas de 24 h)")
a = ap.parse_args()

LAGSETS = {"corto": [-1, 0, 1], "medio": [-3, -2, -1, 0, 1, 2, 3], "largo": [-6, -4, -3, -2, -1, 0, 1, 2, 3],
           "muy_largo": [-12, -9, -6, -4, -3, -2, -1, 0, 1, 2, 3]}
COARSE = {"corto": [-2, -1, 0, 1], "medio": [-6, -3, -2, -1, 0, 1, 2, 3], "largo": [-12, -9, -6, -3, -2, -1, 0, 1, 2, 3],
          "muy_largo": [-24, -18, -12, -9, -6, -3, -2, -1, 0, 1, 2, 3]}
out_dir = os.path.join(ARTIFACTS, "optuna")
os.makedirs(out_dir, exist_ok=True)
dev = get_device()
d = load()
ctx = build_context(d)
OOF = oof_rows(d)
Yf = d.Y.reshape(d.n_tr, P, 4)
union = dict(BASE_CFG, lags_fine=sorted(set(sum(LAGSETS.values(), []))),
             lags_coarse=sorted(set(sum(COARSE.values(), []))), gru_hist=24, gru_fut=3)
cache = {}
for k in (0, 1):
    tr, va = fold_masks(d, k)
    B = np.load(os.path.join(ARTIFACTS, "mos", f"B_k{k}.npy"))
    cache[k] = (Tensors(ctx, B, np.where(tr)[0], union, dev), np.where(tr)[0], OOF[np.isin(OOF, np.where(va)[0])])
    del B


def make_cfg_v2(t: optuna.Trial) -> dict:
    """Rango ampliado: la v1 eligió el ancho máximo, la ventana más larga y ruido cerca del tope."""
    lagset = t.suggest_categorical("ventana", ["largo", "muy_largo"])
    return dict(BASE_CFG,
                lags_fine=LAGSETS[lagset], lags_coarse=COARSE[lagset], coarse="gru", gru_hist=24, gru_fut=3,
                width=t.suggest_categorical("width", [64, 96, 128]),
                coarse_width=t.suggest_categorical("coarse_width", [32, 48, 64]),
                dropout=t.suggest_float("dropout", 0.1, 0.4),
                lr=t.suggest_float("lr", 4e-4, 3e-3, log=True),
                wd=t.suggest_float("wd", 1e-6, 1e-3, log=True),
                batch=t.suggest_categorical("batch", [16, 32]),
                epochs=t.suggest_categorical("epochs", [24, 32, 40]),
                noise=t.suggest_float("noise", 0.05, 0.25),
                ema=t.suggest_categorical("ema", [0.995, 0.998]))
    # run_align y eval_weight se probaron el 24 nov (Jorge, semillas 0-2): no suman ni solos ni en el ensamble


def make_cfg(t: optuna.Trial) -> dict:
    if a.space == "v2":
        return make_cfg_v2(t)
    lagset = t.suggest_categorical("ventana", list(LAGSETS))
    cfg = dict(BASE_CFG,
               lags_fine=LAGSETS[lagset], lags_coarse=COARSE[lagset],
               coarse=t.suggest_categorical("coarse", ["cnn", "gru"]),
               width=t.suggest_categorical("width", [32, 48, 64]),
               coarse_width=t.suggest_categorical("coarse_width", [16, 32, 48]),
               dropout=t.suggest_float("dropout", 0.0, 0.25),
               lr=t.suggest_float("lr", 4e-4, 5e-3, log=True),
               wd=t.suggest_float("wd", 1e-6, 1e-2, log=True),
               batch=t.suggest_categorical("batch", [16, 32, 64]),
               epochs=t.suggest_categorical("epochs", [16, 24, 32]),
               noise=t.suggest_float("noise", 0.0, 0.12),
               ema=t.suggest_categorical("ema", [0.99, 0.995, 0.998]))
    return cfg


def objective(t: optuna.Trial) -> float:
    cfg = make_cfg(t)
    t.set_user_attr("cfg", cfg)
    scores = []
    t0 = time.time()
    for step, k in enumerate((0, 1)):
        T, tr_rows, rows = cache[k]
        T.cfg = cfg
        model = train(T, cfg, tr_rows, seed=0, verbose=False)
        s = score(predict(model, T, rows), Yf[rows])[0]
        scores.append(s)
        t.report(float(np.mean(scores)), step)
        if t.should_prune():
            raise optuna.TrialPruned()
    print(f"ensayo {t.number}: {np.mean(scores):.4f} ({time.time() - t0:.0f}s) {t.params}", flush=True)
    return float(np.mean(scores))


study = optuna.create_study(study_name=a.study, direction="maximize",
                            storage=f"sqlite:///{os.path.join(out_dir, a.study + '.db')}", load_if_exists=True,
                            sampler=optuna.samplers.TPESampler(seed=0, multivariate=True, n_startup_trials=8),
                            pruner=optuna.pruners.MedianPruner(n_startup_trials=6, n_warmup_steps=0))
if len(study.trials) == 0 and a.space == "v2":
    # Punto de partida: el ganador de v1 (ensayo 30), sin y con alineación a la corrida del WRF
    v1 = {"ventana": "largo", "width": 64, "coarse_width": 32, "dropout": 0.17, "lr": 1.18e-3, "wd": 4.2e-5,
          "batch": 32, "epochs": 24, "noise": 0.107, "ema": 0.995}
    study.enqueue_trial(v1)                                   # ganador de v1, como referencia
    study.enqueue_trial(dict(v1, width=96, dropout=0.25, noise=0.15))
elif len(study.trials) == 0:
    study.enqueue_trial({"ventana": "medio", "coarse": "cnn", "width": 48, "coarse_width": 32, "dropout": 0.05,
                         "lr": 2e-3, "wd": 1e-4, "batch": 32, "epochs": 24, "noise": 0.03, "ema": 0.995})
    study.enqueue_trial({"ventana": "largo", "coarse": "gru", "width": 48, "coarse_width": 32, "dropout": 0.05,
                         "lr": 2e-3, "wd": 1e-4, "batch": 32, "epochs": 24, "noise": 0.03, "ema": 0.995})
study.optimize(objective, n_trials=a.trials, timeout=a.hours * 3600, gc_after_trial=True)
df = study.trials_dataframe()
df.to_csv(os.path.join(out_dir, f"{a.study}_trials.csv"), index=False)
best = study.best_trial
with open(os.path.join(out_dir, f"{a.study}_best.json"), "w") as f:
    json.dump({"score_cortes_1_2": best.value, "params": best.params, "cfg": best.user_attrs["cfg"],
               "n_ensayos": len(study.trials)}, f, indent=1)
# Las 3 mejores configuraciones distintas (para ensamblar diversidad)
# Solo ensayos completos: los podados guardan como valor el score parcial del corte 1 (más fácil) y no son comparables
done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
top = sorted(done, key=lambda t: -t.value)[:3]
with open(os.path.join(out_dir, f"{a.study}_top3.json"), "w") as f:
    json.dump([{"score": t.value, "cfg": t.user_attrs["cfg"]} for t in top], f, indent=1)
print("MEJOR:", best.value, best.params, flush=True)
