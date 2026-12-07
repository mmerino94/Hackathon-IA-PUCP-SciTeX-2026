"""29 nov (noche): ¿el sesgo de T por hora depende del tipo de noche? Sobre W70T, el residuo medio de T de cada instante
(media del dominio) se regresa en la RH y la rapidez del viento predichas (media del dominio, misma hora), con los cortes
anteriores; la corrección es uniforme en el dominio. Validación secuencial honesta (corte 1 ← 0, corte 2 ← 0–1)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np

from hackathon.data import ARTIFACTS
from hackathon.metrics import score

z = np.load(os.path.join(ARTIFACTS, "models", "_ultimo", "w70_oof_test.npz"))
Wo, Y, fid, hr = z["oof"].astype(np.float64), z["y"].astype(np.float64), z["fid"], z["hr"]
HORAS = list(range(0, 24, 3)); n1, n2 = (fid == 1).sum(), (fid == 2).sum()
media = lambda r: (r[0] * n1 + r[1] * n2) / (n1 + n2)


def base(past):
    out = Wo.copy(); b = np.zeros(24)
    for h in HORAS:
        m = np.isin(fid, past) & (hr == h); b[h] = (Wo[m][..., 1] - Y[m][..., 1]).mean()
    out[..., 1] -= b[hr][:, None]
    return out


def rasgos(B, filas, cuales):
    rh = B[filas][..., 0].mean(1); ws = np.hypot(B[filas][..., 2], B[filas][..., 3]).mean(1)
    return np.column_stack([{"RH": rh, "viento": ws}[c] for c in cuales])


for cuales in (["RH"], ["viento"], ["RH", "viento"]):
    for horas_c in (HORAS, [3, 6, 9, 12]):
        for enc in (0.5, 1.0):
            r = []
            for kf, past in ((1, [0]), (2, [0, 1])):
                B = base(past); m = fid == kf; alt = B[m].copy()
                for h in horas_c:
                    mf = np.isin(fid, past) & (hr == h); X = rasgos(B, mf, cuales); mu = X.mean(0)
                    res = (Y[mf][..., 1] - B[mf][..., 1]).mean(1)           # residuo medio del dominio por instante
                    beta = np.linalg.lstsq(X - mu, res - res.mean(), rcond=None)[0]
                    mh = m & (hr == h); Xk = rasgos(B, mh, cuales)
                    alt[hr[m] == h, :, 1] += enc * ((Xk - mu) @ beta)[:, None]
                r.append(score(alt, Y[m])[0] - score(B[m], Y[m])[0])
            print(f"  {'+'.join(cuales):10s} {'todas las horas' if len(horas_c) == 8 else 'noche (03–12)  '} × {enc:.1f}: "
                  f"{r[0]:+.5f} · {r[1]:+.5f} · media {media(r):+.5f}", flush=True)
print("listo")
