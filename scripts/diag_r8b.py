"""1 dic, ronda 8 · dos cribados en CPU.

1. Fable 2.1 · encoger las anomalías del viento hacia la climatología: p_k = clim + k·(p − clim), con clim = media del WRF
   del train por píxel y hora, y un solo k común a U y V. El ECM es cuadrático en k:
       ECM(k) = ECM(1) + 2(k − 1)·A + (k − 1)²·D,   A = media((p − y)(p − clim)),   D = media((p − clim)²)
   Se mide en el CV: k óptimo por corte (clim solo con el pasado), su desvío entre ventanas de 10 días (la vara de la
   compuerta de Fable) y lo que costaría o daría la sonda k = 0.9. Arma _ultimo/ens_W70T_RH120_k90.csv para un posible envío.
2. Hydrogen P1 (paso A) · estado intermedio «canónico»: los K patrones de 3 km más predecibles linealmente desde el GFS
   (regresión ridge de rango reducido sobre el campo WRF normalizado y centrado por hora). Por corte, solo con el pasado:
   oráculo de esos K patrones contra el de K componentes principales, puntaje de la predicción lineal, correlación de sus
   errores con la mitad A''' y lo que suma como pieza. Compuerta de Hydrogen: oráculo > 0.73 y correlación < 0.985.
Usa _ultimo/w70_oof_test.npz y _ultimo/fam3_mitades.npz. Corre en Modal (CPU): modal run scripts/modal_b1.py --script diag_r8b.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd

from hackathon.data import ARTIFACTS, FOLDS, OFICIAL, P, VARS, load, oof_rows, shift_idx, test_rows
from hackathon.metrics import score
from etapa1_fisica import canales_gfs

t0 = time.time()
d = load(); OOF, TEST = oof_rows(d), test_rows(d); ntr = d.n_tr; C = np.asarray(OFICIAL, np.float64)
MD = os.path.join(ARTIFACTS, "models")
z = np.load(os.path.join(MD, "_ultimo", "w70_oof_test.npz"))
Wo, Wt, Y, fid, hr, hr_te = z["oof"].astype(np.float64), z["test"].astype(np.float64), z["y"].astype(np.float64), z["fid"], z["hr"], z["hr_te"]
Yall = d.Y.reshape(ntr, P, 4); horas_tr = d.times[:ntr].hour.values; HORAS = list(range(0, 24, 3))
dia = pd.factorize(d.times[OOF].normalize())[0]; nd = dia.max() + 1
rmse = np.sqrt(((Wo - Y) ** 2).reshape(-1, 4).mean(0)); F = 1 / (8 * rmse * C)
S0 = score(Wo, Y)[0]

# ------------------------------------------------------------------ 1. encoger el viento hacia la climatología
print(f"1 · encoger U y V hacia la climatología por píxel y hora (W70 CV {S0:.5f})", flush=True)


def clima(filas):
    out = np.zeros((24, P, 2))
    for q in HORAS:
        out[q] = Yall[filas[horas_tr[filas] == q]][..., 2:].astype(np.float64).mean(0)
    return out


An = np.zeros((len(OOF), 2)); Dn = np.zeros((len(OOF), 2)); Cl = np.zeros((len(OOF), P, 2))
for k in range(3):
    tr = np.where(d.times[:ntr] < pd.Timestamp(FOLDS[k][0]))[0]; cl = clima(tr); m = fid == k
    Cl[m] = cl[hr[m]]
dev = Wo[..., 2:] - Cl; err = Wo[..., 2:] - Y[..., 2:]
An = (err * dev).mean(1); Dn = (dev ** 2).mean(1)                                 # por fila OOF y variable (U, V)


def k_opt(m):
    a = (F[2:] * An[m].mean(0)).sum(); dd = (F[2:] * Dn[m].mean(0)).sum()
    return 1 - a / dd, a * a / dd                                                  # k óptimo y ganancia de score


for k in range(3):
    ko, g = k_opt(fid == k); print(f"  corte {k}: k óptimo {ko:.3f} · ganancia en el óptimo {g:+.5f}", flush=True)
ko, g = k_opt(np.ones(len(fid), bool))
print(f"  los 3 cortes: k óptimo {ko:.3f} · ganancia {g:+.5f} · distancia² a la climatología U {Dn[:, 0].mean():.3f} · V {Dn[:, 1].mean():.3f}", flush=True)
for kk in (0.8, 0.9, 0.95):
    out = Wo.copy(); out[..., 2:] = Cl + kk * dev
    print(f"  k = {kk}: Δ CV {score(out, Y)[0] - S0:+.5f} · cortes {[round(score(out[fid == c], Y[fid == c])[0] - score(Wo[fid == c], Y[fid == c])[0], 5) for c in range(3)]}", flush=True)
kv = [k_opt(np.isin(dia, np.arange(s, s + 10)))[0] for s in range(nd - 9)]
print(f"  k óptimo en ventanas seguidas de 10 días: media {np.mean(kv):.3f} · desvío {np.std(kv):.3f} · mín {np.min(kv):.3f} · máx {np.max(kv):.3f}"
      f" → la compuerta de Fable pide |k − 1| > {3 * np.std(kv):.3f} en el público", flush=True)
# test: climatología con todo el train; CSV de la sonda k = 0.9 sobre W70T + 1.2 %RH
clt = clima(np.arange(ntr))[hr_te]; devt = Wt[..., 2:] - clt; Dt = (devt ** 2).mean((0, 1))
bT = np.zeros(24)
for q in HORAS:
    bT[q] = (Wo[hr == q][..., 1] - Y[hr == q][..., 1]).mean()
base = Wt.copy(); base[..., 1] -= bT[hr_te][:, None]; base[..., 0] = np.clip(base[..., 0] + 1.198, 0, 100)
son = base.copy(); son[..., 2:] = clt + 0.9 * devt
rp = np.array([0.57, 0.66]) * C[2:]; Fp = 1 / (8 * rp * C[2:])
print(f"  test: distancia² a la climatología U {Dt[0]:.3f} · V {Dt[1]:.3f} → si en julio el óptimo fuera k = 1, la sonda k = 0.9 daría "
      f"{-(0.01 * (Fp * Dt).sum()):+.5f} en el público; si fuera k = 0.9, {+(0.01 * (Fp * Dt).sum()):+.5f}; con k = 0.8, {+(0.03 * (Fp * Dt).sum()):+.5f}", flush=True)
ss = pd.read_csv(os.path.join(os.path.dirname(ARTIFACTS), "data", "sample_submission.csv"), usecols=["id"])
parts = ss["id"].str.split("_", expand=True); tkey = pd.Series(np.arange(len(TEST)), index=d.times[TEST].strftime("%Y%m%d%H"))
ti = tkey.reindex(parts[0]).values.astype(int); px = parts[1].astype(int).values * 35 + parts[2].astype(int).values
df = pd.DataFrame({"id": ss["id"]})
for k_, vv in enumerate(VARS):
    df[vv] = son[ti, px, k_].round(3)
assert df[VARS].notna().all().all()
df.to_csv(os.path.join(MD, "_ultimo", "ens_W70T_RH120_k90.csv"), index=False)
print(f"  → _ultimo/ens_W70T_RH120_k90.csv · cambio RMS frente a W70T + 1.2: U {np.sqrt(((son - base)[..., 2] ** 2).mean()):.3f} · V {np.sqrt(((son - base)[..., 3] ** 2).mean()):.3f} m/s"
      f" · {time.time() - t0:.0f} s", flush=True)

# ------------------------------------------------------------------ 2. estado canónico (ridge de rango reducido)
print("\n2 · patrones de 3 km más predecibles desde el GFS (ridge de rango reducido), por corte y solo con el pasado", flush=True)
A3 = np.load(os.path.join(MD, "_ultimo", "fam3_mitades.npz"))["A3_oof"].astype(np.float64)
X = d.X.astype(np.float64); crudo = np.moveaxis(X, -1, 1).reshape(d.n, -1)
fis = canales_gfs(X, d.glat, d.glon, True).reshape(d.n, -1)
im, ip = shift_idx(d.times, -3, ntr), shift_idx(d.times, 3, ntr)
PHI = np.concatenate([crudo, fis, crudo[im], crudo[ip]], 1)                       # (n, 5746)
Ys = (Yall.astype(np.float64) / C).reshape(ntr, -1)                               # (n_tr, 9800)
cvs = lambda p, y: 1 - np.sqrt(((p - y) ** 2).reshape(len(p), P, 4).reshape(-1, 4).mean(0)).mean()   # ya normalizado por c
RES = {}; pred = {K: np.zeros((len(OOF), P * 4)) for K in (24, 32, 48)}; ora = {}
for k in range(3):
    tr = np.where(d.times[:ntr] < pd.Timestamp(FOLDS[k][0]))[0]; m = fid == k; va = OOF[m]
    mu, sd = PHI[tr].mean(0), PHI[tr].std(0) + 1e-9
    U_, s_, Vt = np.linalg.svd((PHI[tr] - mu) / sd, full_matrices=False); nc = 200
    Z = U_[:, :nc] * np.sqrt(len(tr)); Zv = ((PHI[va] - mu) / sd) @ Vt[:nc].T / s_[:nc] * np.sqrt(len(tr))
    Mh = np.stack([Ys[tr[horas_tr[tr] == q]].mean(0) if (horas_tr[tr] == q).any() else np.zeros(P * 4) for q in range(24)])
    Yc = Ys[tr] - Mh[horas_tr[tr]]; Yv = Ys[va] - Mh[horas_tr[va]]; yv = Ys[va]
    mejor = None
    for lam_f in (0.3, 1.0, 3.0):
        L = np.linalg.cholesky(Z.T @ Z + lam_f * len(tr) * np.eye(nc)); M = np.linalg.solve(L, Z.T @ Yc)
        Um, sm, Vm = np.linalg.svd(M, full_matrices=False)
        s_lin = cvs(Zv @ np.linalg.solve(L.T, M) + Mh[horas_tr[va]], yv)
        if mejor is None or s_lin > mejor[0]:
            mejor = (s_lin, lam_f, L, Um, sm, Vm)
    s_lin, lam_f, L, Um, sm, Vm = mejor
    _, _, Vp = np.linalg.svd(Yc, full_matrices=False)                             # componentes principales del WRF centrado
    fila = [f"corte {k} ({len(tr)} horas de entrenamiento, λ = {lam_f} n): ridge completo {s_lin:.4f}"]
    for K in (24, 32, 48, 98, 196):
        o_r = cvs(Yv @ Vm[:K].T @ Vm[:K] + Mh[horas_tr[va]], yv); o_p = cvs(Yv @ Vp[:K].T @ Vp[:K] + Mh[horas_tr[va]], yv)
        ora.setdefault(K, []).append((o_r, o_p)); fila.append(f"K {K}: oráculo canónico {o_r:.4f} · PCA {o_p:.4f}")
        if K in pred:
            pred[K][m] = Zv @ np.linalg.solve(L.T, (Um[:, :K] * sm[:K]) @ Vm[:K]) + Mh[horas_tr[va]]
    print("  " + " · ".join(fila) + f" · {time.time() - t0:.0f} s", flush=True)
print("  oráculo medio de los 3 cortes: " + " · ".join(f"K {K}: canónico {np.mean([a for a, _ in v]):.4f} / PCA {np.mean([b for _, b in v]):.4f}" for K, v in ora.items()), flush=True)
e3 = ((A3 - Y) / C).ravel(); sA3 = score(A3, Y)[0]
for K in (24, 32, 48):
    pk = (pred[K].reshape(len(OOF), P, 4) * C); pk[..., 0] = np.clip(pk[..., 0], 0, 100)
    rho = np.corrcoef(((pk - Y) / C).ravel(), e3)[0, 1]
    # peso convexo por variable, ajustado con los otros dos cortes
    mix = A3.copy()
    for c in range(3):
        o = fid != c
        for v in range(4):
            dv = (pk[o][..., v] - A3[o][..., v]); w = float(np.clip(((Y[o][..., v] - A3[o][..., v]) * dv).sum() / ((dv ** 2).sum() + 1e-12), 0, 1))
            mix[fid == c, :, v] = A3[fid == c][..., v] + w * (pk[fid == c][..., v] - A3[fid == c][..., v])
    print(f"  K {K}: predicción lineal sola {score(pk, Y)[0]:.5f} (A''' {sA3:.5f}) · correlación de errores con A''' {rho:.4f} · "
          f"como pieza de A''' {score(mix, Y)[0] - sA3:+.5f} {[round(score(mix[fid == c], Y[fid == c])[0] - score(A3[fid == c], Y[fid == c])[0], 5) for c in range(3)]}", flush=True)
print(f"\nlisto · {time.time() - t0:.0f} s", flush=True)
