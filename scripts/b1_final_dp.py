"""Modelo del producto con la etapa 1 profunda (A', público 0.51938) armado SOLO con pesos guardados (regla 3).

Cadena (la misma que debe correr la app):
  1. base liviano (motor, pesos en motor/redes)                       → campo de 3 km Yb
  2. gran escala de Yb (bloques 5 y 7)  +  red de etapa 1 (5 semillas) → mezcla por variable (α) = etapa 1 "mixdp"
     (la red se corre con hackathon.etapa1_red.predecir_pesos, la misma función que usa la app)
  3. B1 lineal (b1_lineal_final.npz, el mismo de final-2) sobre la gran escala 5×5
  4. 12 redes B1: r2 (bloque 5) y r2_b7 (bloque 7), 6 semillas cada una, sobre mixdp
  5. mezcla convexa por variable, 00 UTC aparte (pesos_final_dp.json, sin redondear)

Este script: guarda la normalización de la etapa 1, rehace cada pieza del test desde los pesos y la compara con la
submission subida, recalcula los pesos exactos de la mezcla y el OOF honesto (para recalibrar la helada) y escribe
submissions/ens_final_dp.csv.   Uso: python scripts/b1_final_dp.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
import pandas as pd
import torch

import run_b1
import run_etapa1 as e1
from hackathon import registry
from hackathon.etapa1_red import predecir_pesos
from hackathon.data import ARTIFACTS, FOLDS, P, REPO, VARS, fold_masks, load, oof_rows, test_rows
from hackathon.ensemble import blend, fit_weights, honest_stack
from hackathon.metrics import score

B1 = os.path.join(ARTIFACTS, "b1"); MD = os.path.join(ARTIFACTS, "models")
D1 = os.path.join(MD, "etapa1_dp")                       # pesos de la red de etapa 1
REDES = {"dp_r2": ["b1_gfs_r2_kaggle_pesos", "b1_gfs_r2_s345_kaggle_pesos"],
         "dp_r2_b7": ["b1_gfs_r2_b7_kaggle_pesos", "b1_gfs_r2_b7_s345_kaggle_pesos"]}
OOFS = {"dp_r2": ["b1_gfs_r2_mixdp", "b1_gfs_r2_s345_mixdp"], "dp_r2_b7": ["b1_gfs_r2_b7_mixdp", "b1_gfs_r2_b7_s345_mixdp"]}
d = load(); OOF, TEST = oof_rows(d), test_rows(d)
Y = d.Y.reshape(d.n_tr, P, 4)[OOF]; t = d.times[OOF]; hr, hr_te = t.hour.values, d.times[TEST].hour.values
fid = np.zeros(len(OOF), int)
for k, (x, y) in enumerate(FOLDS):
    fid[(t >= x) & (t < y)] = k
GRUPOS = (("00utc", [0]), ("resto", [3, 6, 9, 12, 15, 18, 21]))
dif = lambda a, b: f"dif. máx {np.abs(np.asarray(a, np.float64) - b).max():.2e} · media {np.abs(np.asarray(a, np.float64) - b).mean():.2e}"
g_ = lambda A, br: A.astype(np.float64).reshape(len(A), 70 // br, br, 35 // br, br, 4).mean((2, 4))

# ---- 1-2) etapa 1 desde los pesos
e1.guardar_normalizacion(d, os.path.join(D1, "etapa1_dp_normalizacion.npz"))
tt = d.times[d.n_tr:]
pr = predecir_pesos(d.X[d.n_tr:], tt, D1, "dp", dev="cpu")
dp_t = {b: pr[b][TEST - d.n_tr] for b in (5, 7)}
for b, suf in ((5, ""), (7, "_b7")):
    print(f"red de etapa 1 bloque {b} (test) vs la usada en la submission: {dif(dp_t[b], np.load(os.path.join(B1, f'etapa1_dp{suf}.npz'))['test'])}", flush=True)
bt = np.load(os.path.join(B1, "base_final_liviano_enc_test.npy"))                  # base del motor (pesos en motor/redes)
alfa = json.load(open(os.path.join(B1, "etapa1_mixdp_pesos.json")))["pesos"]
mix_t = {}
for b, suf in ((5, ""), (7, "_b7")):
    w = alfa[f"b{b}"]
    mix_t[b] = np.asarray(w["etapa1_final_liviano_enc"]) * g_(bt, b) + np.asarray(w["etapa1_dp"]) * dp_t[b]
    mix_t[b][..., 0] = np.clip(mix_t[b][..., 0], 0, 100)
    print(f"etapa 1 combinada bloque {b} (test) vs la usada: {dif(mix_t[b], np.load(os.path.join(B1, f'etapa1_mixdp{suf}.npz'))['test'])}", flush=True)

# ---- 3) B1 lineal (mismos coeficientes que final-2: ridge gran escala verdadera 5×5 → 3 km, λ = 100)
L = np.load(os.path.join(B1, "b1_lineal_final.npz")); H = np.eye(24)


def lineal(campo_g5, horas):
    p = (np.column_stack([(campo_g5.reshape(len(campo_g5), -1) - L["mu"]) / L["sd"], H[horas] * 3]) @ L["W"] + L["ym"]).reshape(-1, P, 4)
    p[..., 0] = np.clip(p[..., 0], 0, 100)
    return p.astype(np.float32)


lin_t = lineal(mix_t[5], hr_te)

# ---- 4) redes B1 desde los pesos
dev = torch.device("cpu"); Dcache = {}
red_t = {}
for pieza, dirs in REDES.items():
    preds = []
    for dd in dirs:
        for f in sorted(os.listdir(os.path.join(MD, dd))):
            ck = torch.load(os.path.join(MD, dd, f), map_location=dev, weights_only=False); cfg = ck["cfg"]
            clave = json.dumps(cfg, sort_keys=True)
            if clave not in Dcache:
                Dcache[clave] = run_b1.Datos(d, dev, cfg)
            D = Dcache[clave]
            m = run_b1.B1Net(cfg["width"], cfg["dropout"], cin=ck["cin"], gdim=ck["gdim"]); m.load_state_dict(ck["state_dict"]); m.eval()
            with torch.no_grad():
                preds.append(run_b1.predecir(D, m, mix_t[cfg["bloque"]].astype(np.float32), TEST, cfg=cfg))
    red_t[pieza] = np.mean(preds, 0)
    ref = np.mean([np.load(os.path.join(MD, n, "test.npy")) for n in OOFS[pieza]], 0)
    print(f"redes {pieza} ({len(preds)} semillas, test) vs las usadas: {dif(red_t[pieza], ref)}", flush=True)

# ---- 5) pesos exactos de la mezcla + OOF honesto
bo = np.load(os.path.join(B1, "base_liviano_enc_oof.npy"))
eo = np.load(os.path.join(B1, "etapa1_mixdp.npz"))["oof"].astype(np.float64)
co = g_(d.Y, 5).reshape(d.n_tr, -1); Yf = d.Y.astype(np.float64).reshape(d.n_tr, -1); Hh = np.eye(24)[d.times.hour.values]
lin_o = np.empty_like(bo)
for k in range(3):   # B1 lineal honesto (ridge ajustado solo con el pasado de cada corte)
    tr, va = fold_masks(d, k); tr = np.where(tr[: d.n_tr])[0]; mva = np.isin(OOF, np.where(va)[0])
    mu, sd = co[tr].mean(0), co[tr].std(0) + 1e-9
    Z = np.column_stack([(co[tr] - mu) / sd, Hh[tr] * 3]); ym = Yf[tr].mean(0)
    W = np.linalg.solve(Z.T @ Z + 100.0 * np.eye(Z.shape[1]), Z.T @ (Yf[tr] - ym))
    p = (np.column_stack([(eo[mva].reshape(mva.sum(), -1) - mu) / sd, Hh[OOF[mva]] * 3]) @ W + ym).reshape(-1, P, 4)
    p[..., 0] = np.clip(p[..., 0], 0, 100); lin_o[mva] = p
red_o = {pz: np.mean([registry.load_model(n)[0] for n in ns], 0) for pz, ns in OOFS.items()}
nombres = ["base", "b1_lineal", "dp_r2", "dp_r2_b7"]
po, pt = [bo, lin_o, red_o["dp_r2"], red_o["dp_r2_b7"]], [bt, lin_t, red_t["dp_r2"], red_t["dp_r2_b7"]]
hon = np.empty_like(po[0]); te = np.empty((len(TEST), P, 4)); pesos = {}
for grupo, horas in GRUPOS:
    m, mt = np.isin(hr, horas), np.isin(hr_te, horas)
    hon[m] = honest_stack([p[m] for p in po], Y[m], fid[m]); W = fit_weights([p[m] for p in po], Y[m])
    te[mt] = blend([p[mt] for p in pt], W)
    pesos[grupo] = {n: W[i].tolist() for i, n in enumerate(nombres)}
print(f"modelo final dp: CV honesto {score(hon, Y)[0]:.4f} · por corte {[round(score(hon[fid == k], Y[fid == k])[0], 4) for k in range(3)]}", flush=True)
json.dump({"piezas": nombres, "pesos": pesos, "cv_honesto": round(score(hon, Y)[0], 4),
           "uso": "por grupo de hora (00utc, resto) y pieza: pesos por variable [RH, T, U, V]; suman 1 por variable"},
          open(os.path.join(B1, "pesos_final_dp.json"), "w"), indent=1)
np.save(os.path.join(B1, "oof_honesto_final_dp.npy"), hon.astype(np.float32))

# ---- submission rehecha desde los pesos vs la subida
sub = pd.read_csv(os.path.join(REPO, "submissions", "ens_etapa1dp_simple.csv")); parts = sub["id"].str.split("_", expand=True)
tkey = pd.Series(np.arange(len(TEST)), index=d.times[TEST].strftime("%Y%m%d%H"))
ti = tkey.reindex(parts[0]).values.astype(int); px = parts[1].astype(int).values * 35 + parts[2].astype(int).values
out = pd.DataFrame({"id": sub["id"]})
for k, v in enumerate(VARS):
    out[v] = te[ti, px, k].round(3)
assert len(out) == 646800 and out[VARS].notna().all().all()
out.to_csv(os.path.join(REPO, "submissions", "ens_final_dp.csv"), index=False)
print("submission desde los pesos vs la subida (0.51938):",
      {v: (round(float((out[v] - sub[v]).abs().max()), 4), round(float((out[v] - sub[v]).abs().mean()), 5)) for v in VARS}, flush=True)
print("ok submissions/ens_final_dp.csv · artifacts/b1/pesos_final_dp.json · artifacts/b1/oof_honesto_final_dp.npy", flush=True)
