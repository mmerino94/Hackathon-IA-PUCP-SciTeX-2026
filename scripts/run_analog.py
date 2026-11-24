"""Ensamble por análogos (AnEn): para cada hora busca en el entrenamiento las K horas más parecidas
(misma hora del día, GFS de t−3, t y t+3 h parecido) y promedia cómo el WRF corrigió al MOS en esas horas.

pred(t) = B(t) + Σ_j w_j · (Y_j − B_j),   j = K vecinos más cercanos en el espacio de componentes principales del GFS.

Es una familia totalmente distinta a las redes y a LightGBM (no paramétrica): su valor está en equivocarse distinto.
K y la ventana de horas se eligen con los cortes 1–2; el corte 3 queda para confirmar.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np

from hackathon import registry
from hackathon.data import ARTIFACTS, P, fold_masks, load, oof_rows, shift_idx, test_rows
from hackathon.metrics import score

ap = argparse.ArgumentParser()
ap.add_argument("--ks", type=int, nargs="+", default=[5, 10, 20, 40])
ap.add_argument("--n_pcs", type=int, default=30)
a = ap.parse_args()

d = load()
OOF, TEST = oof_rows(d), test_rows(d)
hours = d.times.hour.values
Yf = d.Y.reshape(d.n_tr, P, 4).astype(np.float32)
Xf = d.X.reshape(d.n, -1).astype(np.float64)
lagged = np.concatenate([Xf[shift_idx(d.times, h, d.n_tr)] for h in (-3, 0, 3)], 1)


def analog_predict(k_fold: int, pred_rows: np.ndarray, Ks, ventana: int) -> dict:
    tr, _ = fold_masks(d, k_fold)
    tr_rows = np.where(tr)[0]
    B = np.load(os.path.join(ARTIFACTS, "mos", f"B_k{k_fold}.npy"), mmap_mode="r")
    mu, sd = lagged[tr_rows].mean(0), lagged[tr_rows].std(0) + 1e-9
    Z = (lagged - mu) / sd
    _, S, Vt = np.linalg.svd(Z[tr_rows], full_matrices=False)
    pcs = Z @ Vt[: a.n_pcs].T / S[: a.n_pcs] * np.sqrt(len(tr_rows))     # componentes con varianza 1
    R = Yf[tr_rows] - np.asarray(B[tr_rows])                               # cómo corrigió el WRF al MOS
    out = {K: np.empty((len(pred_rows), P, 4), np.float32) for K in Ks}
    Bp = np.asarray(B[pred_rows])
    for h in np.unique(hours[pred_rows]):
        q = np.where(hours[pred_rows] == h)[0]
        dh = np.abs(((hours[tr_rows] - h) + 12) % 24 - 12)
        cand = np.where(dh <= ventana)[0]
        D = ((pcs[pred_rows[q]][:, None, :] - pcs[tr_rows[cand]][None]) ** 2).sum(-1)   # (q, c)
        order = np.argsort(D, 1)
        for K in Ks:
            nn_ = order[:, :K]
            w = 1.0 / (np.take_along_axis(D, nn_, 1) + 1e-6)
            w /= w.sum(1, keepdims=True)
            corr = np.einsum("qk,qkpv->qpv", w, R[cand[nn_]])
            out[K][q] = Bp[q] + corr
    for K in Ks:
        out[K][..., 0] = np.clip(out[K][..., 0], 0, 100)
    return out


best = None
for ventana in (0, 1):
    oof = {K: np.empty((len(OOF), P, 4), np.float32) for K in a.ks}
    for k in (0, 1, 2):
        _, va = fold_masks(d, k)
        sel = np.isin(OOF, np.where(va)[0])
        res = analog_predict(k, OOF[sel], a.ks, ventana)
        for K in a.ks:
            oof[K][sel] = res[K]
    for K in a.ks:
        cv = registry.evaluate(d, oof[K])
        s12 = (cv["corte1"] + cv["corte2"]) / 2
        print(f"ventana ±{ventana} h · K={K:3d} · cortes {cv['corte1']:.4f} / {cv['corte2']:.4f} / {cv['corte3']:.4f} · total {cv['total']:.4f}", flush=True)
        if best is None or s12 > best[0]:
            best = (s12, ventana, K, oof[K])
_, ventana, K, oof_best = best
print(f"elegido con cortes 1–2: ventana ±{ventana} h, K={K}", flush=True)
test = analog_predict(-1, TEST, [K], ventana)[K]
registry.save(d, "analog", oof_best, test, {"familia": "analogos", "K": K, "ventana_h": ventana, "n_pcs": a.n_pcs})
