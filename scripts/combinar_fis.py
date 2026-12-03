"""Lote del 28 nov: promedia redes de etapa 1 con canales físicos (salidas de etapa1_fisica.py --final) y las combina por
variable con la gran escala de A' (mixdp), como run_etapa1: α honesto por corte para el OOF y α global para el test.

  python scripts/combinar_fis.py --redes fisx fisy --nombre mixfisxy
Lee y escribe en artifacts/models/_e1fis_final (volumen de Modal). Corre en Modal (CPU).
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np

import run_etapa1 as e1
from hackathon.data import ARTIFACTS, fold_masks, load, oof_rows
from hackathon.ensemble import convex_weights

ap = argparse.ArgumentParser()
ap.add_argument("--redes", nargs="+", required=True)
ap.add_argument("--nombre", required=True)
a = ap.parse_args()
DIR = os.path.join(ARTIFACTS, "models", "_e1fis_final"); B1d = os.path.join(ARTIFACTS, "b1")
d = load(); OOF = oof_rows(d)
fid = np.zeros(len(OOF), int)
for k in range(3):
    fid[np.isin(OOF, np.where(fold_masks(d, k)[1])[0])] = k
for b in (5, 7):
    suf = "" if b == 5 else "_b7"
    y = e1.gruesa(d.Y.astype(np.float64), b)[OOF]
    R = [np.load(os.path.join(DIR, f"etapa1_{n}{suf}.npz")) for n in a.redes]
    red = {c: np.mean([r[c].astype(np.float64) for r in R], 0) for c in ("oof", "test")}
    ref = np.load(os.path.join(B1d, f"etapa1_mixdp{suf}.npz"))
    ro, rt = ref["oof"].astype(np.float64), ref["test"].astype(np.float64)
    alfa = lambda m: np.clip([((y[m][..., v] - ro[m][..., v]) * (red["oof"][m][..., v] - ro[m][..., v])).sum()
                              / (((red["oof"][m][..., v] - ro[m][..., v]) ** 2).sum() + 1e-12) for v in range(4)], 0, 1)
    mix = np.empty_like(ro)
    for k in range(3):
        mix[fid == k] = ro[fid == k] + alfa(fid != k) * (red["oof"][fid == k] - ro[fid == k])
    ag = alfa(np.ones(len(OOF), bool)); mt = rt + ag * (red["test"] - rt)
    for M in (mix, mt):
        M[..., 0] = np.clip(M[..., 0], 0, 100)
    s = lambda p: e1.puntaje(p, y)
    print(f"bloque {b}: " + " · ".join(f"{n} {s(np.load(os.path.join(DIR, f'etapa1_{n}{suf}.npz'))['oof'].astype(np.float64)):.4f}" for n in a.redes)
          + f" · promedio {s(red['oof']):.4f} · mixdp {s(ro):.4f} · combinada {s(mix):.4f} · α {np.round(ag, 2)} · por corte "
          f"{[round(e1.puntaje(mix[fid == k], y[fid == k]) - e1.puntaje(ro[fid == k], y[fid == k]), 4) for k in range(3)]}", flush=True)
    np.savez(os.path.join(DIR, f"etapa1_{a.nombre}{suf}.npz"), oof=mix.astype(np.float32), test=mt.astype(np.float32))
    print(f"  guardado etapa1_{a.nombre}{suf}.npz", flush=True)
