"""Segunda ronda (26 nov), fase 1: búsqueda de la red de etapa 1 (scripts/run_etapa1.py) en los 3 cortes.

Para cada configuración: 2 semillas × 3 cortes; guarda el OOF (bloques 5 y 7) y los puntajes por corte de
  - la red sola y
  - la combinación honesta con la gran escala del ensamble del producto (α por variable ajustado con los otros cortes),
que es lo que importa para B1. Selección anidada después: elegir con los cortes 1-2, confirmar con el 3.

  python scripts/etapa1_busqueda.py --configs '<json: {nombre: cfg}>' --seeds 0 1 --out artifacts/models/_e1busq
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np

import run_etapa1 as e1
from hackathon.data import ARTIFACTS, fold_masks, load, oof_rows
from hackathon.nn import get_device

REF = {5: os.path.join(ARTIFACTS, "b1", "etapa1_final_liviano_enc.npz"), 7: os.path.join(ARTIFACTS, "b1", "etapa1_final_liviano_enc_b7.npz")}


def alfa(y, ref, red, m):
    return np.clip([((y[m][..., v] - ref[m][..., v]) * (red[m][..., v] - ref[m][..., v])).sum()
                    / (((red[m][..., v] - ref[m][..., v]) ** 2).sum() + 1e-12) for v in range(4)], 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--out", default=os.path.join(ARTIFACTS, "models", "_e1busq"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    d = load(); OOF = oof_rows(d); dev = get_device()
    fid = np.zeros(len(OOF), int)
    for k in range(3):
        fid[np.isin(OOF, np.where(fold_masks(d, k)[1])[0])] = k
    Yv = {b: e1.gruesa(d.Y.astype(np.float64), b)[OOF] for b in e1.BLOQUES}
    R = {b: np.load(REF[b])["oof"].astype(np.float64) for b in e1.BLOQUES}
    for nombre, c in json.loads(a.configs).items():
        if os.path.exists(os.path.join(a.out, f"{nombre}.json")):
            continue
        t0 = time.time(); cfg = dict(e1.CFG, **c)
        D = e1.Datos(d, dev, cfg)
        oof = {b: np.zeros((len(OOF), e1.NR // b, e1.NC // b, 4)) for b in e1.BLOQUES}
        extra = {}
        for k in range(3):
            tr, va = fold_masks(d, k); filas = np.where(tr[: d.n_tr])[0]; mva = fid == k
            for s in a.seeds:
                pr = e1.predecir(D, e1.entrenar(D, cfg, filas, s), OOF[mva])
                for b in e1.BLOQUES:
                    oof[b][mva] += pr[b] / len(a.seeds)
                for kx, vx in pr.items():
                    if kx not in e1.BLOQUES:
                        extra.setdefault(kx, np.zeros((len(OOF),) + vx.shape[1:]))[mva] += vx / len(a.seeds)
        res = {"cfg": c, "minutos": None}
        for b in e1.BLOQUES:
            y, ref, red = Yv[b], R[b], oof[b]
            mix = np.empty_like(ref)
            for k in range(3):
                mix[fid == k] = ref[fid == k] + alfa(y, ref, red, fid != k) * (red[fid == k] - ref[fid == k])
            res[f"b{b}"] = {"red": [round(e1.puntaje(red[fid == k], y[fid == k]), 5) for k in range(3)],
                            "mix": [round(e1.puntaje(mix[fid == k], y[fid == k]), 5) for k in range(3)],
                            "ref": [round(e1.puntaje(ref[fid == k], y[fid == k]), 5) for k in range(3)],
                            "red_total": round(e1.puntaje(red, y), 5), "mix_total": round(e1.puntaje(mix, y), 5)}
            np.save(os.path.join(a.out, f"{nombre}_b{b}.npy"), red.astype(np.float32))
        for kx, vx in extra.items():
            np.save(os.path.join(a.out, f"{nombre}_b{kx}.npy"), vx.astype(np.float32))
        res["minutos"] = round((time.time() - t0) / 60, 1)
        json.dump(res, open(os.path.join(a.out, f"{nombre}.json"), "w"), indent=1)
        print(f"{nombre}: mezcla b5 {res['b5']['mix_total']:.4f} (cortes {res['b5']['mix']}) · b7 {res['b7']['mix_total']:.4f} · "
              f"red b5 {res['b5']['red_total']:.4f} · {res['minutos']} min", flush=True)


if __name__ == "__main__":
    main()
