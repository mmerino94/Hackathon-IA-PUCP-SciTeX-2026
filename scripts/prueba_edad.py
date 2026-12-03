"""Prueba de edad (Opus, 30 nov): ¿la ventaja de la estandarización por celda y hora (A5) sobre la global (A''')
se mantiene cuando la climatología es más vieja, como en el test (julio–agosto)?

Etapa 1 sola (red, gran escala 15 km), entrenada SOLO con el pasado de cada origen (purga de 24 h) y con μ, σ' por
celda y hora calculadas con ese mismo pasado. Predice el corte siguiente (edad corta) y los posteriores (edad larga):
  origen 16 may: corte 1 (16–31 may), corte 2 (1–15 jun), corte 3 (16–30 jun)
  origen  1 jun: corte 2, corte 3
Configuraciones: A3 (global), A5 (6 canales por celda y hora), A5kin (solo 4 cinemáticos, propuesta de Hydrogen).
En A5 y A5kin también se predice con la μ RENORMALIZADA (media de los 30 días de GFS anteriores al corte predicho,
σ' del entrenamiento), sin reentrenar: si recupera la ventaja perdida, lo que envejece es la normalización.

  GPU:  python scripts/prueba_edad.py --config A5 --seeds 0 1 2     (salida en artifacts/models/_edad/<config>.json)
  CPU:  python scripts/prueba_edad.py --resumen
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
import pandas as pd
import torch

import etapa1_fisica as ef
import run_etapa1 as e1
from hackathon.data import ARTIFACTS, FOLDS, load, oof_rows
from hackathon.nn import get_device

OUT = os.path.join(ARTIFACTS, "models", "_edad")
CONF = {"A3": ef.M_BASE, "A5": {**ef.M_BASE, "fis_anom": True, "fis_anom_idx": [0, 1, 2, 3, 4, 5]},
        "A5kin": {**ef.M_BASE, "fis_anom": True, "fis_anom_idx": [2, 3, 4, 5]}}
ORIGENES = {"o16may": FOLDS[0][0], "o01jun": FOLDS[1][0]}


def renormalizado(d, cfg, ntr_an, inicio):
    """Canales físicos de A5/A5kin con μ de los 30 días anteriores a `inicio` (σ' del entrenamiento)."""
    X = d.X.astype(np.float64); ntr = d.n_tr; horas = d.times.hour.values
    Fz = ef.canales_gfs(X, d.glat, d.glon, ext=True)
    mu, sd = Fz[:ntr].mean((0, 2, 3), keepdims=True), Fz[:ntr].std((0, 2, 3), keepdims=True) + 1e-9
    Fs = (Fz - mu) / sd
    idx = cfg["fis_anom_idx"]; t = d.times
    ven = (t >= pd.Timestamp(inicio) - pd.Timedelta(days=30)) & (t < pd.Timestamp(inicio))
    for h in range(24):
        m_tr = (np.arange(len(t)) < ntr_an) & (horas == h); m_v = ven & (horas == h); m = horas == h
        if m_tr.sum() < 5 or m_v.sum() < 3:
            continue
        Ftr = Fz[m_tr][:, idx]; s2 = Ftr.var(0)
        sg = np.maximum(np.sqrt(0.5 * s2 + 0.5 * s2.mean((1, 2), keepdims=True)), 1e-6)
        Fs[np.ix_(m, idx)] = np.clip((Fz[m][:, idx] - Fz[m_v][:, idx].mean(0)) / sg, -5, 5)
    return torch.tensor(Fs, dtype=torch.float32)


def correr(nombre, semillas):
    d = load(); dev = get_device(); OOF = oof_rows(d); t = d.times
    y5 = e1.gruesa(d.Y.astype(np.float64), 5)
    fid = {k: OOF[(t[OOF] >= FOLDS[k][0]) & (t[OOF] < FOLDS[k][1])] for k in range(3)}
    res = {}
    for on, fecha in ORIGENES.items():
        cfg = dict(e1.CFG, **CONF[nombre], anom_hasta=fecha)
        D = ef.DatosF(d, dev, cfg)
        ntr_an = int((t[: d.n_tr] < fecha).sum())
        filas = np.where(t[: d.n_tr] < pd.Timestamp(fecha) - pd.Timedelta(hours=24))[0]
        objetivos = [k for k in range(3) if FOLDS[k][0] >= fecha]
        fis_orig = D.fis
        ren = {k: renormalizado(d, cfg, ntr_an, FOLDS[k][0]).to(dev) for k in objetivos} if cfg.get("fis_anom") else {}
        for s in semillas:
            m = ef.entrenar(D, cfg, filas, s)
            for k in objetivos:
                D.fis = fis_orig
                p = ef.predecir(D, m, fid[k])[5].astype(np.float64)
                res.setdefault(f"{on}|c{k + 1}", []).append(p)
                if k in ren:
                    D.fis = ren[k]
                    p = ef.predecir(D, m, fid[k])[5].astype(np.float64)
                    res.setdefault(f"{on}|c{k + 1}|ren", []).append(p)
            D.fis = fis_orig
            print(f"  {nombre} {on} semilla {s} listo", flush=True)
    out = {}
    for clave, lst in res.items():
        k = int(clave.split("|")[1][1]) - 1
        out[clave] = round(float(e1.puntaje(np.mean(lst, 0), y5[fid[k]])), 5)
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(os.path.join(OUT, f"{nombre}.json"), "w"), indent=1)
    print(json.dumps(out, indent=1), flush=True)


def resumen():
    R = {n: json.load(open(os.path.join(OUT, f"{n}.json"))) for n in CONF if os.path.exists(os.path.join(OUT, f"{n}.json"))}
    # edad = días entre el punto medio del train (18 feb → origen) y el punto medio del corte predicho
    t0 = pd.Timestamp("2024-02-18")
    def edad(on, k):
        o = pd.Timestamp(ORIGENES[on]); a, b = pd.Timestamp(FOLDS[k][0]), pd.Timestamp(FOLDS[k][1])
        return int(((a + (b - a) / 2) - (t0 + (o - t0) / 2)).days)
    print(f"{'origen':8s} {'predice':8s} {'edad':>5s} | " + " | ".join(f"{n:>7s}" for n in R) +
          " | A5−A3 | A5kin−A3 | A5−A3 renorm | A5kin−A3 renorm", flush=True)
    for on in ORIGENES:
        for k in range(3):
            c = f"{on}|c{k + 1}"
            if c not in R.get("A3", {}):
                continue
            v = {n: R[n].get(c) for n in R}; vr = {n: R[n].get(c + "|ren") for n in R}
            g = lambda a, b: f"{a - b:+.4f}" if a is not None and b is not None else "   —   "
            print(f"{on:8s} corte {k + 1:<2d} {edad(on, k):5d} | " + " | ".join(f"{v[n]:.4f}" for n in R) +
                  f" | {g(v.get('A5'), v['A3'])} | {g(v.get('A5kin'), v['A3'])} | {g(vr.get('A5'), v['A3'])} | "
                  f"{g(vr.get('A5kin'), v['A3'])}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="A5")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--resumen", action="store_true")
    a = ap.parse_args()
    resumen() if a.resumen else correr(a.config, a.seeds)
