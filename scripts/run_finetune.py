"""Ajuste fino con repetición (sugerencia del experto 1): tras entrenar con todo, 3 épocas con lr bajo sobre las
últimas 3 semanas del entrenamiento, mezcladas mitad y mitad con horas antiguas (para no olvidar).

Se simula en cortes pasados: para el corte k, entrena la red base con su pasado, la ajusta con sus últimas
3 semanas y compara ambas (y su promedio) en la validación del corte. --final hace lo mismo con todo el train
y predice el test.
"""
import argparse
import copy
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import pandas as pd
import torch

from hackathon.data import ARTIFACTS, P, fold_masks, load, oof_rows, test_rows
from hackathon.features import build_context
from hackathon.metrics import score
from hackathon.nn import BASE_CFG, Tensors, get_device, metric_loss, predict, train

ap = argparse.ArgumentParser()
ap.add_argument("--cfg", default="{}")
ap.add_argument("--folds", type=int, nargs="+", default=[1, 2])
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--dias", type=int, default=21)
ap.add_argument("--epocas", type=int, default=3)
ap.add_argument("--lr_factor", type=float, default=0.1)
a = ap.parse_args()

cfg = dict(BASE_CFG, **json.loads(a.cfg))
dev = get_device()
d = load()
ctx = build_context(d)
OOF, TEST = oof_rows(d), test_rows(d)
Yf = d.Y.reshape(d.n_tr, P, 4)


def finetune(model, T, tr_rows, seed):
    rng = np.random.default_rng(seed)
    t_end = d.times[tr_rows].max()
    recent = tr_rows[d.times[tr_rows] > t_end - pd.Timedelta(days=a.dias)]
    old = np.setdiff1d(tr_rows, recent)
    m = copy.deepcopy(model).train()
    for p_ in m.parameters():
        p_.requires_grad_(True)
    opt = torch.optim.AdamW(m.parameters(), lr=cfg["lr"] * a.lr_factor, weight_decay=cfg["wd"])
    ema = copy.deepcopy(model).eval()
    bs = cfg["batch"]
    for ep in range(a.epocas):
        rows = np.concatenate([recent, rng.choice(old, len(recent), replace=False)])
        perm = rng.permutation(rows)
        for s in range(0, len(perm), bs):
            idx = perm[s:s + bs]
            fine, coarse, g, Bp = T.batch(idx, noise=cfg.get("noise", 0.0))
            pred = Bp + T.to_phys(m(fine, coarse, g, T.grid))
            loss = metric_loss(pred, T.Y[torch.as_tensor(idx, device=T.dev)], T.C)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), m.parameters()):
                    pe.mul_(0.99).add_(pm.detach(), alpha=0.01)
    return ema


out = {}
t0 = time.time()
for k in a.folds:
    tr, va = fold_masks(d, k)
    tr_rows = np.where(tr)[0]
    B = np.load(os.path.join(ARTIFACTS, "mos", f"B_k{k}.npy"))
    T = Tensors(ctx, B, tr_rows, cfg, dev)
    rows = OOF[np.isin(OOF, np.where(va)[0])] if k >= 0 else TEST
    base, fino = [], []
    for s in a.seeds:
        mb = train(T, cfg, tr_rows, seed=s, verbose=False)
        base.append(predict(mb, T, rows))
        fino.append(predict(finetune(mb, T, tr_rows, s), T, rows))
    pb, pf = np.mean(base, 0), np.mean(fino, 0)
    np.save(os.path.join(ARTIFACTS, "ens", f"ft_base_k{k}.npy"), pb)
    np.save(os.path.join(ARTIFACTS, "ens", f"ft_fino_k{k}.npy"), pf)
    if k >= 0:
        Yv = Yf[rows]
        out[f"corte{k + 1}"] = {"base": score(pb, Yv)[0], "ajuste_fino": score(pf, Yv)[0], "promedio": score((pb + pf) / 2, Yv)[0]}
        print(f"corte {k + 1}: " + " · ".join(f"{n} {v:.4f}" for n, v in out[f'corte{k + 1}'].items()), flush=True)
    del T, B
with open(os.path.join(ARTIFACTS, "ens", "finetune.json"), "w") as f:
    json.dump({"cfg": cfg, "dias": a.dias, "epocas": a.epocas, "lr_factor": a.lr_factor, "resultados": out,
               "minutos": round((time.time() - t0) / 60, 1)}, f, indent=1)
print(f"listo en {(time.time() - t0) / 60:.1f} min", flush=True)
