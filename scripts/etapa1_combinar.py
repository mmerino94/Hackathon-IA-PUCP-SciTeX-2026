"""Segunda ronda, fase 2: gran escala combinada = mezcla convexa por variable de varias etapas 1 (ensamble del producto +
redes de etapa 1), con pesos honestos para el OOF (otros cortes) y pesos de los 3 cortes para el test.

  python scripts/etapa1_combinar.py --nombre mix2 --piezas etapa1_final_liviano_enc etapa1_dp etapa1_e1_bXX ...
(cada pieza es artifacts/b1/<pieza>.npz y <pieza>_b7.npz). Guarda artifacts/b1/etapa1_<nombre>{,_b7}.npz y
artifacts/b1/etapa1_<nombre>_pesos.json (los pesos que usa el producto).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np

from hackathon.data import ARTIFACTS, NC, NR, OFICIAL, fold_masks, load, oof_rows
from hackathon.ensemble import fit_weights

ap = argparse.ArgumentParser()
ap.add_argument("--nombre", required=True)
ap.add_argument("--piezas", nargs="+", required=True)
ap.add_argument("--dir", default=os.path.join(ARTIFACTS, "b1"))
a = ap.parse_args()
d = load(); OOF = oof_rows(d)
fid = np.zeros(len(OOF), int)
for k in range(3):
    fid[np.isin(OOF, np.where(fold_masks(d, k)[1])[0])] = k
pt = lambda p, y: 1 - (np.sqrt(((p - y) ** 2).reshape(-1, 4).mean(0)) / OFICIAL).mean()
salida = {"piezas": a.piezas, "pesos": {}}
for b, suf in ((5, ""), (7, "_b7")):
    y = d.Y.astype(np.float64).reshape(d.n_tr, NR // b, b, NC // b, b, 4).mean((2, 4))[OOF].reshape(len(OOF), -1, 4)
    Z = [np.load(os.path.join(a.dir, f"{p}{suf}.npz")) for p in a.piezas]
    po = [z["oof"].astype(np.float64).reshape(len(OOF), -1, 4) for z in Z]
    pt_ = [z["test"].astype(np.float64).reshape(len(z["test"]), -1, 4) for z in Z]
    hon = np.empty_like(po[0])
    for k in range(3):
        W = fit_weights([p[fid != k] for p in po], y[fid != k])
        hon[fid == k] = sum(W[i][None, None, :] * p[fid == k] for i, p in enumerate(po))
    W = fit_weights(po, y)
    te = sum(W[i][None, None, :] * p for i, p in enumerate(pt_))
    hon[..., 0] = np.clip(hon[..., 0], 0, 100); te[..., 0] = np.clip(te[..., 0], 0, 100)
    sh = (NR // b, NC // b, 4)
    np.savez(os.path.join(a.dir, f"etapa1_{a.nombre}{suf}.npz"), oof=hon.reshape(len(OOF), *sh).astype(np.float32),
             test=te.reshape(len(te), *sh).astype(np.float32))
    salida["pesos"][f"b{b}"] = {p: W[i].round(6).tolist() for i, p in enumerate(a.piezas)}
    solo = {p: round(pt(po[i], y), 4) for i, p in enumerate(a.piezas)}
    print(f"bloque {b}: combinación honesta {pt(hon, y):.4f} · por corte {[round(pt(hon[fid == k], y[fid == k]), 4) for k in range(3)]}"
          f" · piezas solas {solo}", flush=True)
    print(f"  pesos (RH, T, U, V): " + " · ".join(f"{p} {np.round(W[i], 2).tolist()}" for i, p in enumerate(a.piezas)), flush=True)
json.dump(salida, open(os.path.join(a.dir, f"etapa1_{a.nombre}_pesos.json"), "w"), indent=1)
print(f"ok etapa1_{a.nombre}{{,_b7}}.npz y etapa1_{a.nombre}_pesos.json", flush=True)
