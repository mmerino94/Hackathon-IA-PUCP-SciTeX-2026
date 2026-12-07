"""Base liviano del modelo del producto: ensamble de 6 piezas con pesos convexos encogidos al promedio (λ = 0.5) y las
00 UTC aparte (con gfs_interp e init00). Junta los pasos de scripts/b1_etapa1.py (liviano_enc) y scripts/b1_final.py base.

  OOF  = ensamble honesto (pesos de cada corte ajustados con los otros dos) de las predicciones de validación del registro
  test = el motor de la app (coeficientes de motor/ + redes con pesos guardados en motor/redes/) con los pesos del ensamble
         ajustados con los 3 cortes; es exactamente lo que corre el producto
Escribe:
  motor/redes/<red>/pesos_s*.pt             copia de los pesos del ajuste final de las 4 redes (run_nn.py --save-weights)
  motor/ensamble.json                        pesos del ensamble (los usa el motor; app/qasa/pronostico.py)
  artifacts/b1/base_liviano_enc_oof.npy      base de 3 km, OOF honesto
  artifacts/b1/base_final_liviano_enc_test.npy  base de 3 km en el test, desde el motor
  artifacts/b1/etapa1_final_liviano_enc{,_b7}.npz  su gran escala (bloques de 15 y 21 km), entrada de la etapa 1
Requiere: run_mos.py, run_init00.py, optuna_rrr.py (rrr_opt2), las 4 redes (run_nn.py) y exportar_motor.py.
"""
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np

from hackathon import registry
from hackathon.data import ARTIFACTS, FOLDS, P, REPO, load, oof_rows, test_rows
from hackathon.ensemble import blend, fit_weights
from hackathon.metrics import score
from hackathon.w70t import base_liviano

LIV = ["mos_full", "rrr_opt2", "unet_optuna_6s", "unet_v2", "unet_brrr_6s", "unet_opt30_cnn_6s"]
SOLO00 = ["gfs_interp", "init00"]
REDES = ["unet_optuna_6s", "unet_v2", "unet_brrr_6s", "unet_opt30_cnn_6s"]
LAM = 0.5
MOTOR = os.path.join(REPO, "motor"); B1 = os.path.join(ARTIFACTS, "b1"); os.makedirs(B1, exist_ok=True)

d = load(); OOF, TEST = oof_rows(d), test_rows(d)
Y = d.Y.reshape(d.n_tr, P, 4)[OOF]; t = d.times[OOF]; hr = t.hour.values
fid = np.zeros(len(OOF), int)
for k, (x, y) in enumerate(FOLDS):
    fid[(t >= x) & (t < y)] = k
L = {n: registry.load_model(n)[0] for n in LIV + SOLO00}

# 1) pesos de las redes al motor
for n in REDES:
    dst = os.path.join(MOTOR, "redes", n); os.makedirs(dst, exist_ok=True)
    fs = sorted(f for f in os.listdir(registry.model_dir(n)) if f.startswith("pesos_s"))
    assert fs, f"sin pesos guardados de {n} (run_nn.py --save-weights)"
    for f in fs:
        shutil.copy2(os.path.join(registry.model_dir(n), f), os.path.join(dst, f))
    print(f"motor/redes/{n}: {len(fs)} semillas", flush=True)

# 2) ensamble encogido: OOF honesto y pesos con los 3 cortes (como b1_etapa1.ensamble)
o = np.empty_like(Y); pesos = {}
for grupo, g in (("00utc", [0]), ("general", [3, 6, 9, 12, 15, 18, 21])):
    m = np.isin(hr, g); nm = LIV + (SOLO00 if 0 in g else [])
    Po = [L[n][m] for n in nm]

    def enc(W):
        U = ((W > 0.02).astype(float) if 0 in g else np.ones_like(W)); U /= U.sum(0, keepdims=True)
        return LAM * W + (1 - LAM) * U
    out = np.empty_like(Po[0])
    for k in range(3):
        mk = fid[m] == k
        out[mk] = blend([p[mk] for p in Po], enc(fit_weights([p[~mk] for p in Po], Y[m][~mk])))
    o[m] = out
    W = enc(fit_weights(Po, Y[m])); pesos[grupo] = {n: W[i].tolist() for i, n in enumerate(nm)}
json.dump(pesos, open(os.path.join(MOTOR, "ensamble.json"), "w"), indent=1)
np.save(os.path.join(B1, "base_liviano_enc_oof.npy"), o)
print(f"base liviano: CV honesto {score(o, Y)[0]:.4f} · cortes {[round(score(o[fid == k], Y[fid == k])[0], 4) for k in range(3)]}", flush=True)

# 3) test desde el motor (lo mismo que corre la app)
Yb = base_liviano(d.X[d.n_tr:], d.times[d.n_tr:], MOTOR)
bt = Yb[TEST - d.n_tr].astype(np.float32)
np.save(os.path.join(B1, "base_final_liviano_enc_test.npy"), bt)
g_ = lambda A, b: A.astype(np.float64).reshape(len(A), 70 // b, b, 35 // b, b, 4).mean((2, 4)).astype(np.float32)
for b, suf in ((5, ""), (7, "_b7")):
    np.savez(os.path.join(B1, f"etapa1_final_liviano_enc{suf}.npz"), oof=g_(o, b), test=g_(bt, b))
print("ok: motor/ensamble.json, motor/redes/, artifacts/b1/base_*_liviano_enc_*.npy, etapa1_final_liviano_enc{,_b7}.npz", flush=True)
