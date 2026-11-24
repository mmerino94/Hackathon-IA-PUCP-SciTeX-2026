"""Pseudo-etiquetas: la red también entrena con horas sin etiqueta, usando como objetivo lo que predice el ensamble.

Idea: el test es época seca y el train no. Si la red ve las entradas del test (con la predicción del ensamble como
etiqueta suave), se adapta a ese clima. Se valida simulándolo en cortes pasados:

  --modo sim   : para cada corte k, entrena (a) solo con su pasado y (b) con su pasado + las horas de validación del
                 corte con la etiqueta del ensamble OOF. Compara ambas, y el promedio 50/50 con el ensamble, en esas horas.
  --modo final : entrena con todo el train + las horas del test con la etiqueta del ensamble y predice el test.

El "profesor" es artifacts/ens/mejor_oof.npy y mejor_test.npy (los escribe compare.py).
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np

from hackathon.data import ARTIFACTS, P, fold_masks, load, oof_rows, test_rows
from hackathon.features import build_context
from hackathon.metrics import score
from hackathon.nn import BASE_CFG, Tensors, get_device, predict, train

ap = argparse.ArgumentParser()
ap.add_argument("--modo", choices=["sim", "final"], default="sim")
ap.add_argument("--cfg", default="{}")
ap.add_argument("--folds", type=int, nargs="+", default=[1, 2])
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--peso", type=float, default=0.5, help="peso de las filas pseudo-etiquetadas en la pérdida")
ap.add_argument("--name", default="unet_pseudo")
a = ap.parse_args()

cfg = dict(BASE_CFG, **json.loads(a.cfg))
dev = get_device()
d = load()
ctx = build_context(d)
OOF, TEST = oof_rows(d), test_rows(d)
Yf = d.Y.reshape(d.n_tr, P, 4)
prof_oof = np.load(os.path.join(ARTIFACTS, "ens", "mejor_oof.npy"))
prof_test = np.load(os.path.join(ARTIFACTS, "ens", "mejor_test.npy"))
out = {}
t0 = time.time()
if a.modo == "sim":
    for k in a.folds:
        tr, va = fold_masks(d, k)
        tr_rows = np.where(tr)[0]
        sel = np.isin(OOF, np.where(va)[0])
        rows = OOF[sel]
        B = np.load(os.path.join(ARTIFACTS, "mos", f"B_k{k}.npy"))
        res = {}
        for variante in ("base", "pseudo"):
            T = Tensors(ctx, B, tr_rows, cfg, dev)
            fit_rows = tr_rows
            if variante == "pseudo":
                T.set_pseudo(rows, prof_oof[sel], a.peso)
                fit_rows = np.concatenate([tr_rows, rows])
            preds = [predict(train(T, cfg, fit_rows, seed=s, verbose=False), T, rows) for s in a.seeds]
            res[variante] = np.mean(preds, 0)
            del T
        Yv = Yf[rows]
        sc = lambda A: score(A, Yv)[0]
        out[f"corte{k + 1}"] = {"ensamble": sc(prof_oof[sel]), "red_base": sc(res["base"]), "red_pseudo": sc(res["pseudo"]),
                                "50/50 ens+base": sc((prof_oof[sel] + res["base"]) / 2),
                                "50/50 ens+pseudo": sc((prof_oof[sel] + res["pseudo"]) / 2),
                                "80/20 ens+pseudo": sc(0.8 * prof_oof[sel] + 0.2 * res["pseudo"])}
        print(f"corte {k + 1}: " + " · ".join(f"{n} {v:.4f}" for n, v in out[f'corte{k + 1}'].items()), flush=True)
        np.save(os.path.join(ARTIFACTS, "ens", f"pseudo_sim_k{k}.npy"), res["pseudo"])
        np.save(os.path.join(ARTIFACTS, "ens", f"base_sim_k{k}.npy"), res["base"])
        del B
else:
    tr, _ = fold_masks(d, -1)
    tr_rows = np.where(tr)[0]
    B = np.load(os.path.join(ARTIFACTS, "mos", "B_k-1.npy"))
    T = Tensors(ctx, B, tr_rows, cfg, dev)
    T.set_pseudo(TEST, prof_test, a.peso)
    preds = [predict(train(T, cfg, np.concatenate([tr_rows, TEST]), seed=s, verbose=False), T, TEST) for s in a.seeds]
    np.save(os.path.join(ARTIFACTS, "ens", f"{a.name}_test.npy"), np.mean(preds, 0))
with open(os.path.join(ARTIFACTS, "ens", f"pseudo_{a.modo}.json"), "w") as f:
    json.dump({"cfg": cfg, "peso": a.peso, "semillas": a.seeds, "resultados": out,
               "minutos": round((time.time() - t0) / 60, 1)}, f, indent=1)
print(f"listo en {(time.time() - t0) / 60:.1f} min", flush=True)
