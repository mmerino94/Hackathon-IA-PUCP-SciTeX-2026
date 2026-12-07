"""Métricas por variable (RH, T, U, V) de A' y de cada una de sus piezas, en validación honesta (3 cortes, 351 h).

Por variable: RMSE, RMSE/c (lo que entra a la métrica), R² total (contra la media global: incluye la variación
espacial que da el relieve) y R² de anomalías (contra la climatología por píxel y hora, ajustada solo con el train de
cada corte: cuánto explica el modelo más allá del ciclo diario medio de cada lugar). Referencias: GFS interpolado y
climatología. Corre en Modal (CPU): modal run scripts/modal_b1.py --script r2_por_variable.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np

_src = open(os.path.join(os.path.dirname(__file__), "eval_23dp.py")).read()
exec(_src.split("res = {")[0])          # Ap (piezas de A'), mezcla, d, OOF, Y, fid, hr, ...
from hackathon.data import interp_gfs

C = np.asarray(OFICIAL)
Y64 = Y.astype(np.float64)
# climatología honesta: media por píxel y hora con el train de cada corte
Yt = d.Y.reshape(d.n_tr, P, 4).astype(np.float64); htr = d.times[: d.n_tr].hour.values
clim = np.empty_like(Y64)
for k in range(3):
    tr, va = fold_masks(d, k); tr = np.where(tr[: d.n_tr])[0]; mva = fid == k
    for h in range(0, 24, 3):
        clim[mva & (hr == h)] = Yt[tr[htr[tr] == h]].mean(0)
gi = interp_gfs(d)[OOF].astype(np.float64)
base_o, lin_o, r2_o, b7_o = Ap[0]
M = {"Climatología (píxel y hora)": clim, "GFS interpolado": gi, "Ensamble base (liviano)": base_o, "B1 lineal": lin_o,
     "U-Net B1 15 km (r2 ×6)": r2_o, "U-Net B1 21 km (r2_b7 ×6)": b7_o, "A' (mezcla final)": mezcla(*Ap)[0]}
sse_clim = ((clim - Y64) ** 2).sum((0, 1))
sst = ((Y64 - Y64.mean((0, 1))) ** 2).sum((0, 1))
print(f"n = {len(OOF)} horas × {P} píxeles = {len(OOF) * P:,} observaciones por variable\n", flush=True)
for n, p in M.items():
    e2 = ((p.astype(np.float64) - Y64) ** 2).sum((0, 1)); r = np.sqrt(e2 / (len(OOF) * P))
    r2t = 1 - e2 / sst; r2a = 1 - e2 / sse_clim
    sc = 1 - (r / C).mean()
    fila = " · ".join(f"{v}: RMSE {r[i]:.3f} · RMSE/c {r[i] / C[i]:.3f} · R² {r2t[i]:.3f} · R² anom {r2a[i]:.3f}" for i, v in enumerate(VARS))
    print(f"{n} (score {sc:.4f})\n   {fila}", flush=True)
# R² de anomalías por hora para A' (dónde explica más y menos)
p = M["A' (mezcla final)"].astype(np.float64)
print("\nA': R² de anomalías por hora UTC (RH, T, U, V)", flush=True)
for h in range(0, 24, 3):
    m = hr == h
    r2h = 1 - ((p[m] - Y64[m]) ** 2).sum((0, 1)) / ((clim[m] - Y64[m]) ** 2).sum((0, 1))
    print(f"   {h:02d} UTC: {np.round(r2h, 3).tolist()}", flush=True)
print("\nlisto", flush=True)
