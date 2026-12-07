"""29 nov (noche): ¿la corrección del sesgo de T de W70 rinde más por altitud o por píxel que solo por hora?
Usa W70 guardado por eval_sesgo.py (_ultimo/w70_oof_test.npz). Validación secuencial honesta: corte 1 ← corte 0 y
corte 2 ← cortes 0–1 (solo el pasado). Arma _ultimo/ens_W70_sesgo_T_<modo>.csv para las variantes que superen a «hora».
Corre en Modal (CPU): modal run scripts/modal_b1.py --script diag_sesgo_t.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import pandas as pd

from hackathon.data import ARTIFACTS, VARS, load, oof_rows, test_rows
from hackathon.metrics import score

d = load(); OOF, TEST = oof_rows(d), test_rows(d)
MD = os.path.join(ARTIFACTS, "models")
z = np.load(os.path.join(MD, "_ultimo", "w70_oof_test.npz"))
Wo, Wt, Y = z["oof"].astype(np.float64), z["test"].astype(np.float64), z["y"].astype(np.float64)
fid, hr, hr_te = z["fid"], z["hr"], z["hr_te"]
P = Wo.shape[1]
dem = np.asarray(d.dem, np.float64).reshape(-1)
assert len(dem) == P
print(f"W70 CV {score(Wo, Y)[0]:.8f}", flush=True)
ET = Wo[..., 1] - Y[..., 1]
HORAS = list(range(0, 24, 3))
d2 = dem.reshape(14, 5, 7, 5); alta_b = (d2 > np.median(d2, axis=(1, 3), keepdims=True)).reshape(-1)
cuant = lambda n: [(dem >= lo) & (dem <= hi) if i == 0 else (dem > lo) & (dem <= hi)
                   for i, (lo, hi) in enumerate(zip(np.quantile(dem, np.linspace(0, 1, n + 1))[:-1], np.quantile(dem, np.linspace(0, 1, n + 1))[1:]))]
GR = {"altitud 2": cuant(2), "altitud 3": cuant(3), "altitud 5": cuant(5), "banda": [alta_b, ~alta_b]}


def corr(cortes_, modo, k=1.0):
    m = np.isin(fid, cortes_); C = np.zeros((24, P))
    for h in HORAS:
        e = ET[m & (hr == h)]; sh = e.mean()
        if modo == "hora":
            C[h] = sh
        elif modo in GR:
            for g in GR[modo]:
                C[h, g] = e[:, g].mean()
        else:                                       # «píxel k»: por píxel, contraído hacia la media de la hora
            C[h] = sh + k * (e.mean(0) - sh)
    return C


def aplica(W, horas, C, enc=1.0):
    out = W.copy(); out[..., 1] -= enc * C[horas]
    return out


def ds(kf, cortes_, modo, k=1.0, enc=1.0):
    m = fid == kf
    return score(aplica(Wo[m], hr[m], corr(cortes_, modo, k), enc), Y[m])[0] - score(Wo[m], Y[m])[0]


n1, n2 = (fid == 1).sum(), (fid == 2).sum()
MODOS = [("hora", 1.0), ("altitud 2", 1.0), ("altitud 3", 1.0), ("altitud 5", 1.0), ("banda", 1.0),
         ("píxel", 0.25), ("píxel", 0.5), ("píxel", 1.0)]
print("\nΔ score al corregir T (positivo = mejora): corte 1 ← 0 · corte 2 ← 0–1 · media ponderada", flush=True)
R = {}
for modo, k in MODOS:
    for enc in (0.5, 1.0):
        a1, a2 = ds(1, [0], modo, k, enc), ds(2, [0, 1], modo, k, enc)
        med = (a1 * n1 + a2 * n2) / (n1 + n2); R[(modo, k, enc)] = med
        print(f"  {modo + (f' k={k}' if modo == 'píxel' else ''):14s} × {enc:.1f}: {a1:+.5f} · {a2:+.5f} · media {med:+.5f}", flush=True)

print("\nsesgo de T por hora y grupo de altitud (media de los 3 cortes, K):", flush=True)
for h in HORAS:
    m = hr == h
    print(f"  {h:02d} UTC  tercios {[round(float(ET[m][:, g].mean()), 3) for g in GR['altitud 3']]} · "
          f"banda alta/baja {[round(float(ET[m][:, g].mean()), 3) for g in GR['banda']]}", flush=True)

ss = pd.read_csv(os.path.join(os.path.dirname(ARTIFACTS), "data", "sample_submission.csv"), usecols=["id"])
parts = ss["id"].str.split("_", expand=True); tt = d.times[TEST]
tkey = pd.Series(np.arange(len(TEST)), index=tt.strftime("%Y%m%d%H"))
ti = tkey.reindex(parts[0]).values.astype(int); px = parts[1].astype(int).values * 35 + parts[2].astype(int).values


def csv(te, nombre):
    out = pd.DataFrame({"id": ss["id"]})
    for k_, v in enumerate(VARS):
        out[v] = np.clip(te[ti, px, k_], 0, 100).round(3) if k_ == 0 else te[ti, px, k_].round(3)
    assert out[VARS].notna().all().all()
    dest = os.path.join(MD, "_ultimo", nombre); out.to_csv(dest, index=False)
    print(f"  → {dest}", flush=True)


ref = R[("hora", 1.0, 1.0)]
mejores = sorted([(v, c) for c, v in R.items() if v >= ref + 0.0002], reverse=True)[:2]
print(f"\nreferencia (por hora × 1.0): media {ref:+.5f} · variantes que la superan por ≥ 0.0002: {len(mejores)}", flush=True)
for v, (modo, k, enc) in mejores:
    nom = f"ens_W70_sesgo_T_{modo.replace(' ', '')}{f'_k{k}' if modo == 'píxel' else ''}_{int(enc * 100)}.csv".replace("í", "i")
    csv(aplica(Wt, hr_te, corr([0, 1, 2], modo, k), enc), nom)
print("\nlisto", flush=True)
