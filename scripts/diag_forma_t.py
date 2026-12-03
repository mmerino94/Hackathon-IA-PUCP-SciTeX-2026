"""29 nov (noche): ¿la corrección del sesgo de T también gana con FORMA por píxel? (como `diag_forma_rh.py` para la RH)

Hoy se resta a T un valor por hora (el sesgo OOF de esa hora), igual en todos los píxeles. Aquí: b_h × forma(píxel), con la
forma = sensibilidad de cada píxel al error medio del dominio (regresión por el origen del residuo de T sobre el residuo
medio del instante), estimada con todas las horas, por franja (00 · 03–12 · 15–21) o por hora.
Validación: nivel por hora y forma estimados sin el corte evaluado (cortes 0 · 1 · 2) y solo con el pasado (1 ← 0, 2 ← 0–1);
se compara contra la corrección por hora pareja estimada con las mismas filas.
Usa _ultimo/w70_oof_test.npz. Corre en Modal (CPU): modal run scripts/modal_b1.py --script diag_forma_t.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np

from hackathon.data import ARTIFACTS
from hackathon.metrics import score

z = np.load(os.path.join(ARTIFACTS, "models", "_ultimo", "w70_oof_test.npz"))
Wo, Y, fid, hr = z["oof"].astype(np.float64), z["y"].astype(np.float64), z["fid"], z["hr"]
HORAS = list(range(0, 24, 3)); P = Wo.shape[1]
res = Y[..., 1] - Wo[..., 1]; m = res.mean(1)
GRUPOS = {"todas las horas": [HORAS], "por franja": [[0], [3, 6, 9, 12], [15, 18, 21]], "por hora": [[h] for h in HORAS]}


def ajusta(fit, grupos):
    b = {h: float(-res[fit & (hr == h)].mean()) for h in HORAS}          # sesgo por hora (predicción − verdad)
    A = {}
    for g in grupos:
        s = fit & np.isin(hr, g); a = (m[s, None] * res[s]).sum(0) / (m[s] ** 2).sum()
        for h in g:
            A[h] = a
    return b, A


def delta(k, fit, grupos, kappa):
    mk = fid == k; b, A = ajusta(fit, grupos); u, s = Wo[mk].copy(), Wo[mk].copy(); hk = hr[mk]
    for h in HORAS:
        mh = hk == h
        u[mh, :, 1] -= b[h]; s[mh, :, 1] -= b[h] * (1 + kappa * (A[h] - 1))[None, :]
    return score(s, Y[mk])[0] - score(u, Y[mk])[0], score(u, Y[mk])[0] - score(Wo[mk], Y[mk])[0]


print("Δ score de «sesgo por hora × forma por píxel» contra «sesgo por hora parejo»", flush=True)
print("  forma y nivel sin el corte: cortes 0 · 1 · 2   |   solo con el pasado: corte 1 ← 0 · corte 2 ← 0–1", flush=True)
for nom, grupos in GRUPOS.items():
    for kappa in (0.25, 0.5, 1.0):
        loco = [delta(k, fid != k, grupos, kappa)[0] for k in range(3)]
        seq = [delta(1, fid == 0, grupos, kappa)[0], delta(2, fid < 2, grupos, kappa)[0]]
        print(f"  {nom:16s} × {kappa:<4}: {loco[0]:+.5f} · {loco[1]:+.5f} · {loco[2]:+.5f}   |   {seq[0]:+.5f} · {seq[1]:+.5f}", flush=True)
ref = [delta(k, fid != k, GRUPOS["todas las horas"], 0.0)[1] for k in range(3)]
print(f"\n  referencia: lo que gana la corrección por hora pareja sobre W70 (sin el corte): {[round(x, 5) for x in ref]}", flush=True)
b, A = ajusta(np.ones(len(fid), bool), GRUPOS["todas las horas"]); a = A[0]
print(f"  forma por píxel (todas las horas): mín {a.min():.2f} · p10 {np.quantile(a, 0.1):.2f} · mediana {np.median(a):.2f} · "
      f"p90 {np.quantile(a, 0.9):.2f} · máx {a.max():.2f} · desvío {a.std():.2f}", flush=True)
print("\nlisto", flush=True)
