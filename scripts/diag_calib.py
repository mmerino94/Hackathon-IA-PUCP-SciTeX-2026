"""29 nov (noche): dos posprocesos más sobre W70T (W70 + sesgo de T por hora; público 0.52642).

  1. RH coherente con la corrección de T: si el WRF está más frío con el mismo vapor de agua, su RH es mayor.
     RH' = RH · es(T) / es(T − b_T), entero o a la mitad (Clausius-Clapeyron).
  2. Calibración no lineal por niveles: residuo medio por decil de la predicción (deciles del ajuste), global o por hora,
     contraído por 0.5 o 1.0. Capta sesgos cerca de la saturación o en los extremos que una recta no ve.
Validación secuencial honesta (corte 1 ← 0, corte 2 ← 0–1) contra W70T con el sesgo de T de esos mismos cortes.
Usa _ultimo/w70_oof_test.npz. Corre en Modal (CPU): modal run scripts/modal_b1.py --script diag_calib.py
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
es = lambda T: 6.112 * np.exp(17.67 * (T - 273.15) / (T - 273.15 + 243.5))


def sesgo_T(past):
    b = np.zeros(24)
    for h in HORAS:
        m = np.isin(fid, past) & (hr == h); b[h] = (Wo[m][..., 1] - Y[m][..., 1]).mean()
    return b


def base(past):
    out = Wo.copy(); out[..., 1] -= sesgo_T(past)[hr][:, None]
    return out


print("1 · RH coherente con la corrección de T (Δ contra W70T; corte 1 · corte 2 · media)", flush=True)
for enc in (0.5, 1.0):
    r = []
    for kf, past in SEQ:
        B = base(past); m = fid == kf; alt = B[m].copy()
        f = es(Wo[m][..., 1]) / es(B[m][..., 1])                     # > 1 donde T bajó
        alt[..., 0] = np.clip(alt[..., 0] * (1 + enc * (f - 1)), 0, 100)
        r.append(score(alt, Y[m])[0] - score(B[m], Y[m])[0])
    print(f"  × {enc:.1f}: {r[0]:+.5f} · {r[1]:+.5f} · media {media(r):+.5f}", flush=True)
B3 = base([0, 1, 2])
print("  RH: sesgo por hora y corte, menos la media del corte (¿la RH de las 12 UTC sale baja respecto del resto?):", flush=True)
for h in HORAS:
    txt = []
    for k in range(3):
        mk = fid == k
        txt.append(round(float((B3[mk & (hr == h)][..., 0] - Y[mk & (hr == h)][..., 0]).mean() - (B3[mk][..., 0] - Y[mk][..., 0]).mean()), 2))
    print(f"    {h:02d} UTC {txt}", flush=True)


def calib(B, past, kf, v, por_hora, enc, nb=10):
    mf, m = np.isin(fid, past), fid == kf; alt = B[m].copy()
    grupos = [[h] for h in HORAS] if por_hora else [HORAS]
    for g in grupos:
        a, b_ = mf & np.isin(hr, g), np.isin(hr[m], g)
        p_fit = B[a][..., v].ravel(); r_fit = (Y[a][..., v] - B[a][..., v]).ravel()
        cortes = np.quantile(p_fit, np.linspace(0, 1, nb + 1)[1:-1])
        idx = np.digitize(p_fit, cortes); corr = np.array([r_fit[idx == i].mean() for i in range(nb)])
        corr = corr - (corr * np.bincount(idx, minlength=nb)).sum() / len(idx)     # sin el nivel global (ya va en W70T)
        P_ = alt[b_][..., v]; alt[b_, :, v] = P_ + enc * corr[np.digitize(P_, cortes)]
    alt[..., 0] = np.clip(alt[..., 0], 0, 100)
    return score(alt, Y[m])[0] - score(B[m], Y[m])[0]


print("\n2 · calibración no lineal por deciles de la predicción (sin el nivel; Δ contra W70T)", flush=True)
for v in range(4):
    for por_hora in (False, True):
        for enc in (0.5, 1.0):
            r = [calib(base(past), past, kf, v, por_hora, enc) for kf, past in SEQ]
            print(f"  {NV[v]:2s} {'por hora' if por_hora else 'global  '} × {enc:.1f}: {r[0]:+.5f} · {r[1]:+.5f} · media {media(r):+.5f}", flush=True)
print("\nlisto", flush=True)
