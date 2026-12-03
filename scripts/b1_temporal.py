"""¿Ayuda el contexto temporal de la gran escala en la etapa 2 de B1? (propuesta 5.1 del experto B, no medida)

B1 lineal actual: ridge (gran escala verdadera 5×5 en t) → 3 km.  Variante: gran escala en t−3, t y t+3.
Se entrena con la verdad y se aplica a la gran escala de la mezcla subida (etapa 1), en los 3 cortes (honesto).
Mide: oráculo (con la gran escala verdadera) y efecto dentro de la mezcla subida. Corre en Modal (CPU).
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import pandas as pd

exec(open(os.path.join(os.path.dirname(__file__), "diag_expertos.py")).read().split("for base in (\"liviano_enc\", \"23_libre\"):")[0])
from hackathon.data import shift_idx

grt = lambda A: A.astype(np.float64).reshape(len(A), 14, 5, 7, 5, 4).mean((2, 4)).reshape(len(A), -1)
CO = grt(d.Y)                                                    # gran escala verdadera, filas de train (n_tr, 392)
lag = {h: shift_idx(d.times, h, d.n_tr)[: d.n_tr] for h in (-3, 3)}
pos = pd.Series(np.arange(len(OOF)), index=t)                   # vecinos ±3 h dentro del OOF (misma ventana validada)


def vecino_oof(h):
    v = pos.reindex(t + pd.Timedelta(hours=h)).values
    return np.where(np.isnan(v), np.arange(len(OOF)), v).astype(int)


VO = {h: vecino_oof(h) for h in (-3, 3)}


def ridge_fit(F, filas, lam):
    mu, sd = F[filas].mean(0), F[filas].std(0) + 1e-9
    Z = np.column_stack([(F[filas] - mu) / sd, H[filas] * 3]); ym = Yf[filas].mean(0)
    return mu, sd, ym, np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (Yf[filas] - ym))


def ridge_pred(fit, F, filas_h):
    mu, sd, ym, W = fit
    p = (np.column_stack([(F - mu) / sd, H[filas_h] * 3]) @ W + ym).reshape(-1, P, 4); p[..., 0] = np.clip(p[..., 0], 0, 100)
    return p


def b1_lineal(ec_oof, temporal, lam, verdad=False):
    """ec_oof: gran escala (n_oof, 392) de la etapa 1 en las filas OOF."""
    Ftr = np.column_stack([CO, CO[lag[-3]], CO[lag[3]]]) if temporal else CO
    src = grt(Y) if verdad else ec_oof
    Fva = np.column_stack([src, src[VO[-3]], src[VO[3]]]) if temporal else src
    out = np.empty((len(OOF), P, 4))
    for k in range(3):
        tr, va = fold_masks(d, k); tr = np.where(tr[: d.n_tr])[0]; mva = np.isin(OOF, np.where(va)[0])
        out[mva] = ridge_pred(ridge_fit(Ftr, tr, lam), Fva[mva], OOF[mva])
    return out


print("Oráculo (gran escala VERDADERA → 3 km, lineal):", flush=True)
for lam in (100, 1000):
    s1, s3 = score(b1_lineal(None, False, lam, True), Y)[0], score(b1_lineal(None, True, lam, True), Y)[0]
    print(f"  λ={lam}: solo t {s1:.4f} · t−3, t, t+3 {s3:.4f} · diferencia {s3 - s1:+.4f}", flush=True)
for base in ("liviano_enc", "23_libre"):
    bo = np.load(os.path.join(ARTIFACTS, "b1", f"base_{base}_oof.npy"))
    r2x6 = (L(f"b1_gfs_r2_{base}") + L(f"b1_gfs_r2_s345_{base}")) / 2
    r2b7x6 = (L(f"b1_gfs_r2_b7_{base}") + L(f"b1_gfs_r2_b7_s345_{base}")) / 2
    it, itb7 = L(f"b1_it_r2_iter_{base}"), L(f"b1_it_r2_b7_iter_{base}")
    ec = grt(bo)
    lin_t = b1_lineal(ec, False, 100); ref = st([bo, lin_t, r2x6, r2b7x6, it, itb7])
    print(f"\n==================== base {base} · referencia (lo subido): {score(ref, Y)[0]:.4f} · B1 lineal solo t: {score(lin_t, Y)[0]:.4f}", flush=True)
    for lam in (100, 300, 1000):
        lin3 = b1_lineal(ec, True, lam)
        print(f"  B1 lineal t−3, t, t+3 (λ={lam}) solo: {score(lin3, Y)[0]:.4f}", flush=True)
        rep(f"mezcla con B1 lineal temporal (λ={lam}) en lugar del actual", st([bo, lin3, r2x6, r2b7x6, it, itb7]), ref)
        rep(f"mezcla + B1 lineal temporal (λ={lam})", st([bo, lin_t, lin3, r2x6, r2b7x6, it, itb7]), ref)
print("\nlisto", flush=True)
