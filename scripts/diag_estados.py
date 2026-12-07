"""28 nov · ronda 5: ¿qué estado intermedio tiene más techo? Oráculos del B1 lineal (estado verdadero → 3 km, ridge
conjunto como rfit, λ = 100 y 300), CV con origen móvil. Referencias: 15 km 0.7128 · 15 km × 2 bandas 0.7470 · cota PCA 196 0.8036.

  bandas2     media sobre y bajo la mediana del DEM de cada bloque de 15 km (lo que ya usamos)
  terciles3   media de cada tercil de altura dentro del bloque
  momentos    media + contrastes lineales este-oeste y norte-sur dentro del bloque (Terra, MWR)
  bandas+mom  bandas2 + los dos contrastes
  ladera4     2 bandas de altura × 2 orientaciones de la ladera (cara este / oeste según ∂z/∂x local)
Corre en Modal (CPU): modal run scripts/modal_b1.py --script diag_estados.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np

from hackathon.data import EVAL_HOURS, OFICIAL, fold_masks, load

d = load(); ntr = d.n_tr; HR = d.times.hour.values; C = np.asarray(OFICIAL)
Y4 = d.Y.astype(np.float64); Yf = Y4.reshape(ntr, -1); H = np.eye(24)[HR]; dem = d.dem.astype(np.float64)
gx = np.gradient(dem, axis=1)
sc = lambda p, y: 1 - (np.sqrt(((p - y) ** 2).reshape(-1, 4).mean(0)) / C).mean()


def matriz(grupos_fn, b=5):
    """grupos_fn(z_bloque, gx_bloque) → lista de máscaras (5×5) → matriz (n_estados, 2450) de medias o contrastes."""
    filas = []; idx = np.arange(70 * 35).reshape(70, 35)
    for j in range(70 // b):
        for i in range(35 // b):
            z = dem[j * b:(j + 1) * b, i * b:(i + 1) * b]; g = gx[j * b:(j + 1) * b, i * b:(i + 1) * b]
            px = idx[j * b:(j + 1) * b, i * b:(i + 1) * b]
            for w in grupos_fn(z, g):
                f = np.zeros(70 * 35); f[px.ravel()] = w.ravel(); filas.append(f)
    return np.array(filas)


def media(m):
    m = m.astype(float); return m / max(m.sum(), 1)


ii, jj = np.meshgrid(np.arange(5) - 2.0, np.arange(5) - 2.0, indexing="ij")
ESTADOS = {
    "15 km": lambda z, g: [np.ones((5, 5)) / 25],
    "bandas2": lambda z, g: [media(z >= np.median(z)), media(z < np.median(z))],
    "terciles3": lambda z, g: [media(z <= np.quantile(z, 1 / 3)), media((z > np.quantile(z, 1 / 3)) & (z <= np.quantile(z, 2 / 3))),
                               media(z > np.quantile(z, 2 / 3))],
    "momentos": lambda z, g: [np.ones((5, 5)) / 25, jj / np.sqrt((jj ** 2).sum()), ii / np.sqrt((ii ** 2).sum())],
    "bandas+mom": lambda z, g: [media(z >= np.median(z)), media(z < np.median(z)), jj / np.sqrt((jj ** 2).sum()), ii / np.sqrt((ii ** 2).sum())],
    "ladera4": lambda z, g: [media((z >= np.median(z)) & (g >= 0)), media((z >= np.median(z)) & (g < 0)),
                             media((z < np.median(z)) & (g >= 0)), media((z < np.median(z)) & (g < 0))],
}


def oraculo(S, lam):
    r = []
    for k in range(3):
        tr, va = fold_masks(d, k); fl = np.where(tr[:ntr])[0]; ev = np.where(va[:ntr] & np.isin(HR[:ntr], EVAL_HOURS))[0]
        mu, sd = S[fl].mean(0), S[fl].std(0) + 1e-9
        Z = np.column_stack([(S[fl] - mu) / sd, H[fl] * 3]); ym = Yf[fl].mean(0)
        B = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (Yf[fl] - ym))
        r.append(sc(np.column_stack([(S[ev] - mu) / sd, H[ev] * 3]) @ B + ym, Yf[ev]))
    return np.array(r)


for nom, fn in ESTADOS.items():
    Pm = matriz(fn)
    S = np.einsum("cp,npv->ncv", Pm, Y4.reshape(ntr, -1, 4)).reshape(ntr, -1)
    S = S[:, S.std(0) > 1e-9]                                       # quita estados vacíos (bloques sin píxeles en un grupo)
    for lam in (100.0, 300.0):
        r = oraculo(S, lam)
        print(f"  {nom:11s} {S.shape[1]:5d} rasgos λ={lam:g} · cortes {np.round(r, 4).tolist()} · media {r.mean():.4f}", flush=True)
print("listo", flush=True)
