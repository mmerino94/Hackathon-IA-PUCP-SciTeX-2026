"""29 nov (noche), opción 1a (Fable B.2, versión corta): U-Net de la base con canales físicos del GFS en la entrada gruesa.

Igual que run_nn.py, pero la entrada gruesa (GFS 17×13: RH, T, U, V) suma los 9 canales físicos de
etapa1_fisica.canales_gfs (gradientes de T, divergencia, vorticidad, dos deformaciones, rapidez, advección de T y déficit
de presión de vapor), estandarizados de forma global con las filas de entrenamiento del corte, como en A'''.
NO toca src/hackathon/nn.py (lo usa la app): las clases se extienden aquí y train() usa la red extendida.
Configuraciones de unet_optuna_6s (GRU) y unet_opt30_cnn_6s (CNN). La base MOS (B_k*.npy) se lee de
artifacts/models/_mos/ (volumen de Modal) o, si no está, de artifacts/mos/.

  modal run scripts/modal_b1.py --gpus "run_nn_fis.py --tipo gru --seeds 0 1 2; run_nn_fis.py --tipo cnn --seeds 0 1 2"
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch

import hackathon.nn as hnn
from hackathon import registry
from hackathon.data import ARTIFACTS, P, fold_masks, load, oof_rows, test_rows
from hackathon.features import build_context
from hackathon.metrics import score
from etapa1_fisica import canales_gfs

COMUN = {"lags_fine": [-6, -4, -3, -2, -1, 0, 1, 2, 3], "lags_coarse": [-12, -9, -6, -3, -2, -1, 0, 1, 2, 3], "gru_hist": 24,
         "gru_fut": 3, "width": 64, "coarse_width": 32, "dropout": 0.16977812493813982, "lr": 0.0011834589057587623,
         "wd": 4.217804492753891e-05, "batch": 32, "epochs": 24, "noise": 0.10692520200738766, "ema": 0.995}
TIPOS = {"gru": dict(COMUN, coarse="gru"), "cnn": dict(COMUN, coarse="cnn")}   # = unet_optuna_6s y unet_opt30_cnn_6s


class TensorsFis(hnn.Tensors):
    """Tensors + canales físicos estandarizados (globales por canal, filas de entrenamiento del corte) en Xc."""

    def __init__(self, ctx, B, tr_rows, cfg, dev, fis):
        super().__init__(ctx, B, tr_rows, cfg, dev)
        tr = np.sort(tr_rows); sub = tr[:: max(1, len(tr) // 600)]
        mu = fis[sub].mean((0, 2, 3)); sd = fis[sub].std((0, 2, 3)) + 1e-9
        Z = np.clip((fis - mu[None, :, None, None]) / sd[None, :, None, None], -5, 5).astype(np.float32)
        self.Xc = torch.cat([self.Xc, torch.as_tensor(Z, device=dev)], 1)          # (n, 4 + 9, 17, 13)


class DownscaleNetFis(hnn.DownscaleNet):
    """La misma red, con la entrada gruesa agrandada para los canales físicos."""

    def __init__(self, cfg, c_fine, gdim):
        super().__init__(cfg, c_fine, gdim)
        nf, cw = int(cfg["n_fis"]), cfg["coarse_width"]
        self.coarse = hnn.ConvGRU(6 + nf, cw) if cfg["coarse"] == "gru" else hnn.CoarseCNN((4 + nf) * len(cfg["lags_coarse"]), cw)


hnn.DownscaleNet = DownscaleNetFis      # train() construye la red por este nombre

ap = argparse.ArgumentParser()
ap.add_argument("--tipo", choices=list(TIPOS), required=True)
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, -1])
a = ap.parse_args()
nombre = f"unetfis_{a.tipo}"
cfg = dict(hnn.BASE_CFG, **TIPOS[a.tipo], n_fis=9)
dev = hnn.get_device()
print(f"[{nombre}] dispositivo={dev} cfg={cfg}", flush=True)
t0 = time.time()
d = load(); ctx = build_context(d)
OOF, TEST = oof_rows(d), test_rows(d)
FIS = canales_gfs(d.X.astype(np.float64), d.glat, d.glon).astype(np.float32)     # (n, 9, 17, 13)
print(f"  canales físicos {FIS.shape} · {time.time() - t0:.0f}s", flush=True)
oof = np.full((len(OOF), P, 4), np.nan, np.float32); test = None
Yf = d.Y.reshape(d.n_tr, P, 4)
for k in a.folds:
    tr, va = fold_masks(d, k); tr_rows = np.where(tr)[0]
    fb = os.path.join(ARTIFACTS, "models", "_mos", f"B_k{k}.npy")
    B = np.load(fb if os.path.exists(fb) else os.path.join(ARTIFACTS, "mos", f"B_k{k}.npy"))
    T = TensorsFis(ctx, B, tr_rows, cfg, dev, FIS)
    del B
    rows = OOF[np.isin(OOF, np.where(va)[0])] if k >= 0 else TEST
    preds = []
    for s in a.seeds:
        t1 = time.time()
        model = hnn.train(T, cfg, tr_rows, seed=s, verbose=(s == a.seeds[0]))
        preds.append(hnn.predict(model, T, rows))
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
    del T; torch.cuda.empty_cache() if torch.cuda.is_available() else None
fid = np.full(len(OOF), -1)
for k in range(3):
    fid[np.isin(OOF, np.where(fold_masks(d, k)[1])[0])] = k
cv = score(oof, Yf[OOF])[0] if not np.isnan(oof).any() else float("nan")
cortes = [round(score(oof[fid == k], Yf[OOF][fid == k])[0], 4) for k in range(3)] if not np.isnan(oof).any() else []
if test is not None and not np.isnan(oof).any():
    registry.save(d, nombre, oof, test, {"familia": "red", "cfg": cfg, "semillas": a.seeds, "canales_fisicos": 9,
                                         "minutos": round((time.time() - t0) / 60, 1)})
print(f"[{nombre}] listo en {(time.time() - t0) / 60:.1f} min · CV oficial {cv:.5f} · cortes {cortes}", flush=True)
