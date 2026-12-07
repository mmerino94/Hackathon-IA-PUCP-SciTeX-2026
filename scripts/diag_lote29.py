"""Lote del 29 nov, CPU: diagnóstico R de Opus (¿cuánto de la mejora de L̂ dejan pasar las piezas de B1?) y score de
gran escala de la final de A', A'' y A''' (pedido de Terra). Corre en Modal (CPU)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np

_src = open(os.path.join(os.path.dirname(__file__), "eval_23dp.py")).read()
exec(_src.split("res = {")[0])

C4 = np.asarray(OFICIAL); Y64 = Y.astype(np.float64); VN = ["RH", "T", "U", "V"]; yc = gr(Y64)
def version(cl, pr):
    E = np.load(os.path.join(B1, f"etapa1_{cl}.npz")); lo, _ = lineal_sobre(E["oof"], E["test"])
    r_, b_ = par(f"{pr}_r2_{cl}", f"{pr}_r2_s345_{cl}"), par(f"{pr}_r2_b7_{cl}", f"{pr}_r2_b7_s345_{cl}")
    return E["oof"].astype(np.float64), {"B1 lineal": lo, "U-Net 15 km": r_[0], "U-Net 21 km": b_[0]}
LA = np.load(os.path.join(B1, "etapa1_mixdp.npz"))["oof"].astype(np.float64)
PA = {"B1 lineal": lAo, "U-Net 15 km": rA[0], "U-Net 21 km": bA[0]}
LZ, PZ = version("mixfisz", "b1fz"); LX, PX = version("mixfisx", "b1fx")
G = {"03-09": np.isin(hr, [3, 6, 9]), "12-21": np.isin(hr, [12, 15, 18, 21]), "sin 00": hr != 0}
print("Diagnóstico R (Opus): respuesta = cov(ΔP, ΔL) / var(ΔL), con ΔL = L̂(A''') − L̂(A') y ΔP = media de bloque de la pieza "
      "(A''' − A'), en 15 km. 1 = deja pasar toda la mejora de L̂", flush=True)
dL = LZ - LA
for n in PA:
    dP = gr(PZ[n]) - gr(PA[n])
    fila = []
    for g, m in G.items():
        rs = []
        for v in range(4):
            a, b = dP[m][..., v].ravel(), dL[m][..., v].ravel(); a = a - a.mean(); b = b - b.mean()
            rs.append(a @ b / (b @ b))
        fila.append(f"{g}: " + " ".join(f"{VN[v]} {rs[v]:.2f}" for v in range(4)))
    print(f"  {n:12s} " + " | ".join(fila), flush=True)
print("\n¿Cuesta la respuesta baja? RMSE/c de gran escala (sin 00 UTC) donde |ΔL| es grande (20 % mayor, por variable), A'''", flush=True)
m0 = hr != 0
for v in range(4):
    q = np.quantile(np.abs(dL[m0][..., v]), 0.8); sel = np.abs(dL[..., v]) >= q
    sel &= m0[:, None, None]
    txt = " · ".join(f"{n} {np.sqrt(((gr(PZ[n])[..., v] - yc[..., v])[sel] ** 2).mean()) / C4[v]:.4f}" for n in PZ)
    print(f"  {VN[v]}: L̂ {np.sqrt(((LZ[..., v] - yc[..., v])[sel] ** 2).mean()) / C4[v]:.4f} · {txt}", flush=True)
print("\nScore de gran escala de la FINAL (bloques de 15 km) y de L̂", flush=True)
for nom, L_, P_ in (("A'", LA, PA), ("A''", LX, PX), ("A'''", LZ, PZ)):
    h = st([blo] + [P_[n] for n in ("B1 lineal", "U-Net 15 km", "U-Net 21 km")])
    rf = np.sqrt(((gr(h) - yc) ** 2).reshape(-1, 4).mean(0)) / C4; rl = np.sqrt(((L_ - yc) ** 2).reshape(-1, 4).mean(0)) / C4
    print(f"  {nom:5s} final CV {score(h, Y)[0]:.4f} · gran escala de la final {1 - rf.mean():.4f} · L̂ {1 - rl.mean():.4f} · "
          f"final − L̂ {rl.mean() - rf.mean():+.4f}", flush=True)
print("\nlisto", flush=True)
