"""Línea 2 de Opus, paso 1 (27 nov): B1 lineal entrenado con la gran escala PREDICHA (cross-fit) en vez de la verdadera.

Hoy el B1 lineal es un ridge «gran escala verdadera 15 km → 3 km» que en validación recibe la gran escala predicha.
Aquí el ridge se ajusta con ĉ cross-fit (scripts/crossfit_etapa1.py) → aprende E[Y | ĉ] (calibración de regresión).
En validación recibe la red de etapa 1 (etapa1_dp) o la gran escala combinada (etapa1_mixdp).
Mide: la pieza sola, el proxy (base + B1 lineal) y la mezcla de A' con la pieza nueva (agregada o en reemplazo).
Si la mezcla mejora en los 3 cortes, el paso 2 es reentrenar las U-Net de B1 sobre ĉ cross-fit.
Corre en Modal (CPU): modal run scripts/modal_b1.py --script crossfit_eval.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np

_src = open(os.path.join(os.path.dirname(__file__), "eval_23dp.py")).read()
exec(_src.split("res = {")[0])          # Ap, mezcla, rfit, rpred, rep, lineal_sobre, d, OOF, TEST, Y, fid, hr, ...
from hackathon.metrics import score

B1d = os.path.join(ARTIFACTS, "b1"); CFd = os.path.join(MD, "_crossfit")
red = np.load(os.path.join(B1d, "etapa1_dp.npz")); mix = np.load(os.path.join(B1d, "etapa1_mixdp.npz"))
flat = lambda A: A.astype(np.float64).reshape(len(A), -1)
CF = {k: np.load(os.path.join(CFd, f"cf_k{k}.npz")) for k in (0, 1, 2, -1) if os.path.exists(os.path.join(CFd, f"cf_k{k}.npz"))}
print(f"cross-fit disponibles: {sorted(CF)}", flush=True)
g5 = lambda A: A.astype(np.float64).reshape(len(A), 14, 5, 7, 5, 4).mean((2, 4))
sc = lambda p, y: 1 - (np.sqrt(((p - y) ** 2).reshape(-1, 4).mean(0)) / np.asarray(OFICIAL)).mean()
for k in sorted(CF):
    f = CF[k]["filas"]
    print(f"  corte {k}: gran escala cross-fit en su train {sc(CF[k]['b5'].astype(np.float64), g5(d.Y[f])):.4f} ({len(f)} filas)", flush=True)
print(f"  referencia: red de etapa 1 en validación {sc(red['oof'].astype(np.float64), g5(d.Y[OOF])):.4f} · combinada "
      f"{sc(mix['oof'].astype(np.float64), g5(d.Y[OOF])):.4f}", flush=True)


def lineal_cf(entrada, lam):
    """Ridge ĉ_cf → Y por corte (honesto) y para el test (con el cross-fit del ajuste final, si existe)."""
    lo = np.empty((len(OOF), P, 4), np.float32)
    for k in range(3):
        _, va = fold_masks(d, k); mva = np.isin(OOF, np.where(va)[0])
        F = np.zeros((d.n_tr, 392)); F[CF[k]["filas"]] = flat(CF[k]["b5"])
        lo[mva] = rpred(rfit(F, CF[k]["filas"], lam), flat(entrada["oof"][mva]), OOF[mva])
    if -1 in CF:
        F = np.zeros((d.n_tr, 392)); F[CF[-1]["filas"]] = flat(CF[-1]["b5"])
        lt = rpred(rfit(F, CF[-1]["filas"], lam), flat(entrada["test"]), TEST)
    else:
        lt = np.zeros((len(TEST), P, 4), np.float32)
    return lo, lt


base_o, lin_o, r2_o, b7_o = Ap[0]; base_t, lin_t, r2_t, b7_t = Ap[1]
hA = mezcla(*Ap)[0]
print(f"\nA' (referencia): CV {score(hA, Y)[0]:.4f} · B1 lineal actual sola {score(lin_o, Y)[0]:.4f} · "
      f"proxy actual {score(mezcla([base_o, lin_o], [base_t, lin_t])[0], Y)[0]:.4f}", flush=True)
for nombre_e, ent in (("red", red), ("combinada", mix)):
    for lam in (100.0, 1000.0):
        lo, lt = lineal_cf(ent, lam)
        px = mezcla([base_o, lo], [base_t, lt])[0]
        print(f"\n--- B1 lineal cross-fit · entrada en validación: {nombre_e} · λ={lam:g}: sola {score(lo, Y)[0]:.4f} · "
              f"proxy {score(px, Y)[0]:.4f}", flush=True)
        rep("  A' + B1 lineal cross-fit (5 piezas)", mezcla(Ap[0] + [lo], Ap[1] + [lt])[0], hA)
        rep("  A' con el B1 lineal cross-fit en lugar del actual", mezcla([base_o, lo, r2_o, b7_o], [base_t, lt, r2_t, b7_t])[0], hA)
print("\nlisto", flush=True)
