"""29 nov (noche): dos posprocesos más sobre W70T (W70 + sesgo de T por hora; público 0.52642).

  1. Patrón espacial del sesgo: por variable y hora, el sesgo por píxel MENOS su media del dominio (solo la forma del mapa,
     sin el nivel, que en RH deriva entre cortes), contraído por k = 0.25, 0.5, 1.0.
  2. Rotación del viento: por hora (o una sola para todas), (U, V) corregidos = p + C·(p − μ), con C de 2×2 ajustada por
     mínimos cuadrados con los cortes anteriores (la diagonal es amplitud; lo nuevo son los términos cruzados).
Validación secuencial honesta (corte 1 ← 0, corte 2 ← 0–1) contra W70T con el sesgo de T de esos mismos cortes.
Usa _ultimo/w70_oof_test.npz. Corre en Modal (CPU): modal run scripts/modal_b1.py --script diag_patron.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np

from hackathon.data import ARTIFACTS
from hackathon.metrics import score

MD = os.path.join(ARTIFACTS, "models")
z = np.load(os.path.join(MD, "_ultimo", "w70_oof_test.npz"))
Wo, Y = z["oof"].astype(np.float64), z["y"].astype(np.float64)
fid, hr = z["fid"], z["hr"]
HORAS = list(range(0, 24, 3)); NV = ["RH", "T", "U", "V"]
n1, n2 = (fid == 1).sum(), (fid == 2).sum()
SEQ = ((1, [0]), (2, [0, 1]))
media = lambda r: (r[0] * n1 + r[1] * n2) / (n1 + n2)


def base(past):
    b = np.zeros(24)
    for h in HORAS:
        m = np.isin(fid, past) & (hr == h); b[h] = (Wo[m][..., 1] - Y[m][..., 1]).mean()
    out = Wo.copy(); out[..., 1] -= b[hr][:, None]
    return out


print("1 · patrón espacial del sesgo (sin el nivel), por variable (Δ contra W70T; corte 1 · corte 2 · media)", flush=True)
for v in range(4):
    for k in (0.25, 0.5, 1.0):
        r = []
        for kf, past in SEQ:
            B = base(past); E = B - Y; mf = np.isin(fid, past); m = fid == kf; alt = B[m].copy()
            for h in HORAS:
                pat = E[mf & (hr == h)][..., v].mean(0); pat = pat - pat.mean()
                alt[hr[m] == h, :, v] -= k * pat
            alt[..., 0] = np.clip(alt[..., 0], 0, 100)
            r.append(score(alt, Y[m])[0] - score(B[m], Y[m])[0])
        print(f"  {NV[v]:2s} k={k:<4}: {r[0]:+.5f} · {r[1]:+.5f} · media {media(r):+.5f}", flush=True)


def ajusta_C(B, filas):
    P_ = B[filas][..., 2:4].reshape(-1, 2); R = (Y[filas][..., 2:4] - B[filas][..., 2:4]).reshape(-1, 2)
    mu = P_.mean(0); X = P_ - mu
    return np.linalg.lstsq(X, R, rcond=None)[0], mu     # R ≈ X @ C  (C de 2×2)


print("\n2 · rotación/mezcla del viento (Δ contra W70T; corte 1 · corte 2 · media)", flush=True)
for pool in (False, True):
    for enc in (0.5, 1.0):
        r = []
        for kf, past in SEQ:
            B = base(past); mf = np.isin(fid, past); m = fid == kf; alt = B[m].copy()
            if pool:
                C, mu = ajusta_C(B, mf); alt[..., 2:4] += enc * ((B[m][..., 2:4] - mu) @ C)
            else:
                for h in HORAS:
                    C, mu = ajusta_C(B, mf & (hr == h)); mh = hr[m] == h
                    alt[mh, :, 2:4] += enc * ((B[m][mh][..., 2:4] - mu) @ C)
            r.append(score(alt, Y[m])[0] - score(B[m], Y[m])[0])
        print(f"  {'una para todas' if pool else 'por hora      '} × {enc:.1f}: {r[0]:+.5f} · {r[1]:+.5f} · media {media(r):+.5f}", flush=True)
C, _ = ajusta_C(base([0, 1, 2]), np.ones(len(fid), bool))
print(f"\n  C con los 3 cortes (una para todas): {np.round(C, 4).tolist()}", flush=True)
print("\nlisto", flush=True)
