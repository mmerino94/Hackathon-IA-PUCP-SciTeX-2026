"""Detalle de dónde gana A'' contra A' (27 nov): RMSE/c por variable, por corte y por grupo de horas, en la final y en la
gran escala de la etapa 1 (mixdp → mixfisx). Corre en Modal (CPU)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np

_src = open(os.path.join(os.path.dirname(__file__), "eval_23dp.py")).read()
exec(_src.split("res = {")[0])

E = np.load(os.path.join(B1, "etapa1_mixfisx.npz")); lFo, lFt = lineal_sobre(E["oof"], E["test"])
rF, bF = par("b1fx_r2_mixfisx", "b1fx_r2_s345_mixfisx"), par("b1fx_r2_b7_mixfisx", "b1fx_r2_b7_s345_mixfisx")
hA = st(Ap[0]); hN = st([blo, lFo, rF[0], bF[0]])
C4 = np.asarray(OFICIAL); Y64 = Y.astype(np.float64); VN = ["RH", "T", "U", "V"]
rc = lambda p, y, m: np.sqrt(((p[m].astype(np.float64) - y[m]) ** 2).reshape(-1, 4).mean(0)) / C4
grupos = {"todas": np.ones(len(OOF), bool), "00": hr == 0, "03-09": np.isin(hr, [3, 6, 9]), "12-21": np.isin(hr, [12, 15, 18, 21])}
for k in range(3):
    grupos[f"corte {k + 1}"] = fid == k
print("FINAL: RMSE/c por variable, A' → A'' (Δ score = −¼ Σ ΔRMSE/c)", flush=True)
for g, m in grupos.items():
    a, n = rc(hA, Y64, m), rc(hN, Y64, m)
    print(f"  {g:8s} " + " · ".join(f"{VN[i]} {a[i]:.4f}→{n[i]:.4f} ({n[i] - a[i]:+.4f})" for i in range(4))
          + f" · Δscore {-(n - a).mean():+.4f}", flush=True)
yc = gr(Y64); mdp = np.load(os.path.join(B1, "etapa1_mixdp.npz"))["oof"].astype(np.float64); mfx = E["oof"].astype(np.float64)
fx = np.load(os.path.join(B1, "etapa1_fisx.npz"))["oof"].astype(np.float64); dp = np.load(os.path.join(B1, "etapa1_dp.npz"))["oof"].astype(np.float64)
print("\nGRAN ESCALA 15 km (etapa 1): RMSE/c por variable", flush=True)
for g, m in grupos.items():
    a, n = rc(mdp, yc, m), rc(mfx, yc, m)
    print(f"  {g:8s} mixdp→mixfisx " + " · ".join(f"{VN[i]} {a[i]:.4f}→{n[i]:.4f} ({n[i] - a[i]:+.4f})" for i in range(4)), flush=True)
a, n = rc(dp, yc, grupos["todas"]), rc(fx, yc, grupos["todas"])
print("  red de A' sola → red nueva sola: " + " · ".join(f"{VN[i]} {a[i]:.4f}→{n[i]:.4f}" for i in range(4)), flush=True)
print("\nGRAN ESCALA DE LA FINAL (bloques de 15 km): score", flush=True)
for g, m in grupos.items():
    a, n = rc(gr(hA), yc, m), rc(gr(hN), yc, m)
    print(f"  {g:8s} {1 - a.mean():.4f} → {1 - n.mean():.4f} ({a.mean() - n.mean():+.4f})", flush=True)
print("\nlisto", flush=True)
