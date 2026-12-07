"""Línea 2 de Opus (27 nov): gran escala PREDICHA y honesta para las filas de entrenamiento (cross-fitting).

Para cada corte externo k, las filas de entrenamiento (todo lo anterior a la validación) se parten en K bloques
contiguos en el tiempo. La red de etapa 1 (misma configuración que A') se entrena sin el bloque j y sin una franja de
`--purga` horas a cada lado, y predice el bloque j. Así cada fila de entrenamiento recibe una gran escala ĉ como la
que B1 verá en validación y en test (predicha, con su error real), en vez de la verdadera + ruido.

Salida: artifacts/models/_crossfit/cf_k{k}.npz con filas, b5 (n, 14, 7, 4) y b7 (n, 10, 5, 4).
Uso (GPU): python scripts/crossfit_etapa1.py --corte 0 --k 5 --seeds 0 1
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
import pandas as pd

import run_etapa1 as e1
from hackathon.data import ARTIFACTS, fold_masks, load
from hackathon.nn import get_device

ap = argparse.ArgumentParser()
ap.add_argument("--corte", type=int, required=True)
ap.add_argument("--k", type=int, default=5)
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
ap.add_argument("--purga", type=int, default=24)
ap.add_argument("--cfg", default=json.dumps({"width": 96, "dropout": 0.25, "wd": 0.01, "epochs": 40, "ruido_x": 0.2}))
a = ap.parse_args()
cfg = dict(e1.CFG, **json.loads(a.cfg)); dev = get_device()
t0 = time.time()
d = load()
D = e1.Datos(d, dev, cfg)
tr, _ = fold_masks(d, a.corte)
filas = np.where(tr[: d.n_tr])[0]
tf = pd.DatetimeIndex(d.times[filas])
orden = np.argsort(tf.values); filas, tf = filas[orden], tf[orden]
bloques = np.array_split(np.arange(len(filas)), a.k)
out = {5: np.zeros((len(filas), 14, 7, 4), np.float32), 7: np.zeros((len(filas), 10, 5, 4), np.float32)}
print(f"[crossfit corte {a.corte}] dispositivo={dev} · {len(filas)} filas de entrenamiento · K={a.k} · purga {a.purga} h · "
      f"semillas {a.seeds}", flush=True)
for j, bj in enumerate(bloques):
    ini, fin = tf[bj[0]], tf[bj[-1]]
    pg = pd.Timedelta(hours=a.purga)
    ent = filas[(tf < ini - pg) | (tf > fin + pg)]
    preds = {5: [], 7: []}
    for s in a.seeds:
        m = e1.entrenar(D, cfg, ent, s)
        pr = e1.predecir(D, m, filas[bj])
        for b in (5, 7):
            preds[b].append(pr[b])
    for b in (5, 7):
        out[b][bj] = np.mean(preds[b], 0)
    print(f"  bloque {j + 1}/{a.k} ({ini:%d %b} – {fin:%d %b}, entrena con {len(ent)} filas) · {(time.time() - t0) / 60:.1f} min", flush=True)
dest = os.path.join(ARTIFACTS, "models", "_crossfit"); os.makedirs(dest, exist_ok=True)
np.savez(os.path.join(dest, f"cf_k{a.corte}.npz"), filas=filas, b5=out[5], b7=out[7])
yc = e1.gruesa(d.Y.astype(np.float64), 5)[filas]
print(f"  puntaje de la gran escala cross-fit (15 km) en el train del corte: {e1.puntaje(out[5], yc):.4f} · listo en "
      f"{(time.time() - t0) / 60:.1f} min", flush=True)
