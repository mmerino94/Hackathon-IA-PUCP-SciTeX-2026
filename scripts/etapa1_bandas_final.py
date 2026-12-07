"""28 nov · ronda 5 (Fable B.1): etapa 1 final con bandas de altura (variantes bnd5 / bnd3 de etapa1_fisica.py).

Entrena las semillas en los 3 cortes (OOF honesto: cada corte solo con lo anterior) y en todo el train (test), y guarda
las 4 salidas (bloques de 15 y 21 km, banda alta y banda baja de 15 km) y los pesos del ajuste final:
  artifacts/models/_e1fis_final/etapa1_<nombre>_bandas.npz   (oof_<k>, test_<k> con k ∈ 5, 7, a5, b5)
  artifacts/models/_e1fis_final/etapa1_<nombre>_pesos_s<semilla>.pt
GPU:  python scripts/etapa1_bandas_final.py --variante bnd5 --nombre fisbb --seeds 0 1 2 3 4 5 6 7
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
import torch

import etapa1_fisica as ef
import run_etapa1 as e1
from hackathon.data import ARTIFACTS, fold_masks, load, oof_rows, test_rows
from hackathon.nn import get_device

ap = argparse.ArgumentParser()
ap.add_argument("--variante", default="bnd5")
ap.add_argument("--nombre", default="fisbb")
ap.add_argument("--seeds", type=int, nargs="+", default=list(range(8)))
a = ap.parse_args()
out = os.path.join(ARTIFACTS, "models", "_e1fis_final"); os.makedirs(out, exist_ok=True)
t0 = time.time(); d = load(); OOF, TEST = oof_rows(d), test_rows(d); dev = get_device()
cfg = dict(e1.CFG, **ef.VARIANTES[a.variante]); assert cfg.get("bandas")
if os.environ.get("SCITEX_EPOCAS"):
    cfg["epochs"] = int(os.environ["SCITEX_EPOCAS"])   # solo la prueba rápida del notebook; sin la variable no cambia nada
D = ef.DatosF(d, dev, cfg)
claves = [5, 7] + [k for k in D.mallas if k in ef.EXTRA_PRIN]
oof = {k: np.full((len(OOF),) + D.forma[k] + (4,), np.nan, np.float32) for k in claves}; test = {}
print(f"[{a.nombre}] variante {a.variante} · salidas {claves} · semillas {a.seeds}", flush=True)
for corte in (0, 1, 2, -1):
    tr, va = fold_masks(d, corte); filas = np.where(tr[: d.n_tr])[0]
    mva = np.isin(OOF, np.where(va)[0]) if corte >= 0 else None
    objetivo = OOF[mva] if corte >= 0 else TEST
    acc = {k: [] for k in claves}
    for s in a.seeds:
        t1 = time.time(); m = ef.entrenar(D, cfg, filas, s); pr = ef.predecir(D, m, objetivo)
        for k in claves:
            acc[k].append(pr[k])
        if corte < 0:
            torch.save({"state_dict": {n_: v.cpu() for n_, v in m.state_dict().items()}, "cfg": cfg, "seed": s},
                       os.path.join(out, f"etapa1_{a.nombre}_pesos_s{s}.pt"))
        print(f"  corte {corte} semilla {s}: {time.time() - t1:.0f}s", flush=True)
    for k in claves:
        if corte >= 0:
            oof[k][mva] = np.mean(acc[k], 0)
        else:
            test[k] = np.mean(acc[k], 0).astype(np.float32)
assert all(not np.isnan(v).any() for v in oof.values())
np.savez(os.path.join(out, f"etapa1_{a.nombre}_bandas.npz"), **{f"oof_{k}": v for k, v in oof.items()},
         **{f"test_{k}": v for k, v in test.items()})
print(f"[{a.nombre}] guardado etapa1_{a.nombre}_bandas.npz · {(time.time() - t0) / 60:.1f} min", flush=True)
