"""29 nov (noche), ronda 7: techo de los nuevos estados intermedios propuestos (solo oráculos, en CPU).

  A. Hydrogen P2 · bandas de valle/cresta (TPI = DEM − DEM suavizado 3×3) y de pendiente (∂z/∂x, ∂z/∂y): en cada bloque de
     15 km, media de los píxeles sobre y bajo la mediana del bloque, como las bandas de altura. Oráculo del B1 lineal (ridge
     λ = 100, perfecto pronóstico, 3 cortes) con las bandas de altura (referencia ≈ 0.747) y con cada partición nueva sumada.
     Compuerta de Hydrogen: ≥ 0.758.
  B. Astra · techo del viento a las 15, 18 y 21 UTC: W70 + Q·Qᵀ·(WRF − W70) en U y V, con Q = bandas de altura (2 columnas
     ortonormales por bloque) o bandas + contraste de pendiente dentro de cada banda (3 columnas; ∂z/∂x para U, ∂z/∂y para V,
     DEM suavizado 3×3). Compuertas de Astra: techo total ≥ +0.006 y la pendiente ≥ +0.0005 sobre las bandas.
Usa _ultimo/w70_oof_test.npz para B. Corre en Modal (CPU): modal run scripts/modal_b1.py --script diag_techo_r7.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

from hackathon.data import ARTIFACTS, FOLDS, P, fold_masks, load, oof_rows
from hackathon.metrics import score
from etapa1_fisica import matriz_banda

t0 = time.time()
d = load(); OOF = oof_rows(d); ntr = d.n_tr
Yall = d.Y.astype(np.float64).reshape(ntr, P, 4); Yf = Yall.reshape(ntr, -1); H = np.eye(24)[d.times.hour.values]
Y = Yall[OOF]; t = d.times[OOF]
fid = np.zeros(len(OOF), int)
for k, (a_, b_) in enumerate(FOLDS):
    fid[(t >= a_) & (t < b_)] = k
dem = d.dem.astype(np.float64)
assert dem.shape == (70, 35)


def suaviza3(f):
    p = np.pad(f, 1, mode="edge")
    return sum(p[i:i + f.shape[0], j:j + f.shape[1]] for i in range(3) for j in range(3)) / 9.0


ds = suaviza3(dem); tpi = dem - ds; gy, gx = np.gradient(ds)          # filas (norte–sur) y columnas (este–oeste)
PARTS = {"altura": dem, "TPI": tpi, "pendiente x": gx, "pendiente y": gy}
FEAT = {k: np.column_stack([np.einsum("cp,npv->ncv", matriz_banda(f, 5, s), Yall).reshape(ntr, -1) for s in (True, False)])
        for k, f in PARTS.items()}
print(f"estados verdaderos listos · {time.time() - t0:.0f} s", flush=True)


def oraculo(F, lam=100.0):
    out = np.empty((len(OOF), P, 4))
    for k in range(3):
        tr, va = fold_masks(d, k); tr = np.where(tr[:ntr])[0]; m_ = fid == k
        mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-9; ym = Yf[tr].mean(0)
        Z = np.column_stack([(F[tr] - mu) / sd, H[tr] * 3])
        B_ = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (Yf[tr] - ym))
        p = (np.column_stack([(F[OOF[m_]] - mu) / sd, H[OOF[m_]] * 3]) @ B_ + ym).reshape(-1, P, 4)
        p[..., 0] = np.clip(p[..., 0], 0, 100); out[m_] = p
    return score(out, Y)[0], [round(score(out[fid == k], Y[fid == k])[0], 4) for k in range(3)], score(out, Y)[1]


print("\nA · oráculo del B1 lineal con estados verdaderos (ridge λ = 100, 3 cortes)", flush=True)
COMB = {"bandas de altura (referencia)": ["altura"], "altura + TPI (valle/cresta)": ["altura", "TPI"],
        "altura + pendiente x": ["altura", "pendiente x"], "altura + pendiente y": ["altura", "pendiente y"],
        "altura + TPI + pendientes x e y": ["altura", "TPI", "pendiente x", "pendiente y"]}
REF = None
for n_, ks in COMB.items():
    s, c, pv = oraculo(np.column_stack([FEAT[k] for k in ks]))
    REF = s if REF is None else REF
    print(f"  {n_:34s} {s:.4f} ({s - REF:+.4f}) · cortes {c} · por variable {np.round(np.asarray(pv, dtype=float), 3).tolist()}"
          f" · {time.time() - t0:.0f} s", flush=True)

# ------------------------------------------------------------------ B. techo del viento de la tarde (Astra)
z = np.load(os.path.join(ARTIFACTS, "models", "_ultimo", "w70_oof_test.npz"))
Wo, hr = z["oof"].astype(np.float64), z["hr"]
assert np.allclose(z["y"], Y, atol=1e-3)
idx = np.arange(P).reshape(70, 35); demv = dem.ravel()


def base_Q(campo):
    cols = []
    for j in range(14):
        for i in range(7):
            px = idx[j * 5:(j + 1) * 5, i * 5:(i + 1) * 5].ravel(); zb = demv[px]; alta = zb >= np.median(zb)
            for sel in (alta, ~alta):
                v = np.zeros(P); v[px[sel]] = 1.0 / np.sqrt(sel.sum()); cols.append(v)
            if campo is not None:
                g = campo.ravel()[px].copy()
                for sel in (alta, ~alta):
                    g[sel] -= g[sel].mean()
                nrm = np.linalg.norm(g)
                if nrm > 1e-9:
                    v = np.zeros(P); v[px] = g / nrm; cols.append(v)
    return np.array(cols).T


Qb, QU, QV = base_Q(None), base_Q(gx), base_Q(gy)
assert np.allclose(QU.T @ QU, np.eye(QU.shape[1]), atol=1e-8) and np.allclose(QV.T @ QV, np.eye(QV.shape[1]), atol=1e-8)


def techo(Qu, Qv, horas):
    out = Wo.copy(); m = np.isin(hr, horas)
    for v, Q in ((2, Qu), (3, Qv)):
        R = Y[m][..., v] - Wo[m][..., v]
        out[m, :, v] = Wo[m][..., v] + (R @ Q) @ Q.T
    return score(out, Y)[0] - score(Wo, Y)[0]


print("\nB · techo del viento (U y V) con el WRF verdadero proyectado sobre la base (Δ score total)", flush=True)
for nom_h, horas in (("15, 18 y 21 UTC", [15, 18, 21]), ("las 8 horas", list(range(0, 24, 3)))):
    tb, tp = techo(Qb, Qb, horas), techo(QU, QV, horas)
    print(f"  {nom_h:16s} bandas {tb:+.5f} · bandas + pendiente {tp:+.5f} · aporte de la pendiente {tp - tb:+.5f}", flush=True)
print(f"\nlisto · {time.time() - t0:.0f} s", flush=True)
