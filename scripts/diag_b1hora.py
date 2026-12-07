"""28 nov (meta 0.53): B1 lineal con un mapa por hora UTC (gran escala → 3 km), contraído hacia el mapa global.

  β_h = β_global + (Z_hᵀZ_h + λ_h·I)⁻¹ Z_hᵀ (Y_h − Z_h β_global),  filas de la hora h ± 1
Oráculo (gran escala verdadera) y con la gran escala de A5 (etapa1_mixfisb.npz), CV con origen móvil (honesto).
Corre en Modal (CPU): modal run scripts/modal_b1.py --script diag_b1hora.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np

from hackathon.data import ARTIFACTS, EVAL_HOURS, OFICIAL, fold_masks, load, oof_rows

d = load(); ntr = d.n_tr; hr = d.times.hour.values; C = np.asarray(OFICIAL)
OOF = oof_rows(d); pos = {r: i for i, r in enumerate(OOF)}
Yf = d.Y.astype(np.float64).reshape(ntr, -1)
CO = d.Y.astype(np.float64).reshape(ntr, 14, 5, 7, 5, 4).mean((2, 4)).reshape(ntr, -1)
E5 = np.load(os.path.join(ARTIFACTS, "b1", "etapa1_mixfisb.npz"))["oof"].astype(np.float64).reshape(len(OOF), -1)
H = np.eye(24)[hr]


def sc(p, y):
    return 1 - (np.sqrt(((p - y) ** 2).reshape(-1, 4).mean(0)) / C).mean()


def ajuste(filas, lams):
    mu, sd = CO[filas].mean(0), CO[filas].std(0) + 1e-9
    Z = np.column_stack([(CO[filas] - mu) / sd, H[filas] * 3]); ym = Yf[filas].mean(0)
    Bg = np.linalg.solve(Z.T @ Z + 100 * np.eye(Z.shape[1]), Z.T @ (Yf[filas] - ym))
    Bh = {}
    for e in EVAL_HOURS:
        m = np.isin(hr[filas], [(e - 1) % 24, e, (e + 1) % 24]); Zh = Z[m]; R = Yf[filas][m] - ym - Zh @ Bg
        G = Zh.T @ Zh; ZR = Zh.T @ R
        Bh[e] = {lam: Bg + np.linalg.solve(G + lam * np.eye(G.shape[0]), ZR) for lam in lams}
    return mu, sd, ym, Bg, Bh


def predice(fit, F, filas_h, lam):
    mu, sd, ym, Bg, Bh = fit
    Z = np.column_stack([(F - mu) / sd, H[filas_h] * 3]); out = np.empty((len(F), Yf.shape[1]))
    for e in EVAL_HOURS:
        m = hr[filas_h] == e
        out[m] = Z[m] @ (Bg if lam is None else Bh[e][lam]) + ym
    return out


LAMS = [300.0, 1000.0, 3000.0, 10000.0, 30000.0]
res = {"oráculo": {}, "A5": {}}
for k in range(3):
    tr, va = fold_masks(d, k); filas = np.where(tr[:ntr])[0]
    ev = np.where(va[:ntr] & np.isin(hr[:ntr], EVAL_HOURS))[0]
    fit = ajuste(filas, LAMS); e5 = E5[[pos[r] for r in ev]]
    for lam in [None] + LAMS:
        res["oráculo"].setdefault(lam, []).append(sc(predice(fit, CO[ev], ev, lam), Yf[ev]))
        res["A5"].setdefault(lam, []).append(sc(predice(fit, e5, ev, lam), Yf[ev]))
    print(f"corte {k} listo", flush=True)
for nom, r in res.items():
    print(f"\nB1 lineal con gran escala {nom}:", flush=True)
    g = np.array(r[None])
    for lam, v in r.items():
        v = np.array(v)
        print(f"  {'global' if lam is None else f'por hora λ={lam:g}':22s} cortes {np.round(v, 4).tolist()} · media {v.mean():.4f} · "
              f"Δ {np.round(v - g, 4).tolist()} (media {(v - g).mean():+.4f})", flush=True)
print("\nlisto", flush=True)
