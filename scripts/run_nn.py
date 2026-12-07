"""Entrena una red residual en los 3 cortes + ajuste final y guarda OOF y test (promedio de semillas).

Ejemplo:
  python scripts/run_nn.py --name unet_cnn --seeds 0 1 2
  python scripts/run_nn.py --name unet_gru --cfg '{"coarse": "gru"}'
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np

from hackathon import registry
from hackathon.data import ARTIFACTS, FOLDS, P, fold_masks, load, oof_rows, test_rows
from hackathon.features import build_context
from hackathon.metrics import score
from hackathon.nn import BASE_CFG, Tensors, get_device, predict, train

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--cfg", default="{}")
ap.add_argument("--seeds", type=int, nargs="+", default=[0])
ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, -1])
ap.add_argument("--epochs", type=int, default=None)
ap.add_argument("--no-save", action="store_true")
ap.add_argument("--save-weights", action="store_true", help="guarda los pesos del ajuste final (para el producto)")
ap.add_argument("--base", default="", help='"rrr" usa la base MOS + rango reducido (artifacts/mos/Brrr_k*.npy)')
ap.add_argument("--bag", action="store_true", help="cada semilla entrena con un remuestreo por semanas (bagging por bloques)")
a = ap.parse_args()

cfg = dict(BASE_CFG, **json.loads(a.cfg))
if a.epochs:
    cfg["epochs"] = a.epochs
if os.environ.get("SCITEX_EPOCAS"):
    cfg["epochs"] = int(os.environ["SCITEX_EPOCAS"])   # solo la prueba rápida del notebook; sin la variable no cambia nada
dev = get_device()
print(f"[{a.name}] dispositivo={dev} cfg={cfg}", flush=True)
t0 = time.time()
d = load()
ctx = build_context(d)
OOF, TEST = oof_rows(d), test_rows(d)
oof = np.full((len(OOF), P, 4), np.nan, np.float32)
test = None
Yf = d.Y.reshape(d.n_tr, P, 4)
for k in a.folds:
    tr, va = fold_masks(d, k)
    tr_rows = np.where(tr)[0]
    B = np.load(os.path.join(ARTIFACTS, "mos", f"B{a.base}_k{k}.npy"))
    T = Tensors(ctx, B, tr_rows, cfg, dev)
    del B
    rows = OOF[np.isin(OOF, np.where(va)[0])] if k >= 0 else TEST
    preds = []
    for s in a.seeds:
        t1 = time.time()
        fit_rows = tr_rows
        if a.bag:   # bootstrap de semanas completas: decorrelaciona más que cambiar solo la semilla
            rng = np.random.default_rng(1000 + s)
            wk = ((d.times[tr_rows] - d.times[tr_rows].min()).days // 7).values
            ws = np.unique(wk)
            pick = rng.choice(ws, len(ws), replace=True)
            fit_rows = np.concatenate([tr_rows[wk == w_] for w_ in pick])
        model = train(T, cfg, fit_rows, seed=s, verbose=(s == a.seeds[0]))
        preds.append(predict(model, T, rows))
        if k < 0 and a.save_weights:
            import torch
            wdir = registry.model_dir(a.name)
            torch.save({"state_dict": {n_: v.cpu() for n_, v in model.state_dict().items()}, "cfg": cfg,
                        "stats": T.stats, "seed": s, "base": a.base}, os.path.join(wdir, f"pesos_s{s}.pt"))
        msg = f"  corte {k} semilla {s}: {time.time() - t1:.0f}s"
        if k >= 0:
            msg += f" · score {score(preds[-1], Yf[rows])[0]:.4f}"
        print(msg, flush=True)
    pm = np.mean(preds, 0)
    if k >= 0:
        oof[np.isin(OOF, rows)] = pm
        print(f"  corte {k} (promedio de {len(preds)} semillas): {score(pm, Yf[rows])[0]:.4f}", flush=True)
    else:
        test = pm
    del T
if not a.no_save and test is not None and not np.isnan(oof).any():
    registry.save(d, a.name, oof, test, {"familia": "red", "cfg": cfg, "semillas": a.seeds,
                                         "minutos": round((time.time() - t0) / 60, 1)})
print(f"[{a.name}] listo en {(time.time() - t0) / 60:.1f} min", flush=True)
