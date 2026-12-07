"""Lote del 28 nov, fase 2: A'' = A' con la etapa 1 nueva (canales físicos, scripts/etapa1_fisica.py --final h_ext_r0).

  A'  = liviano + B1 lineal + r2×6 + r2_b7×6 sobre mixdp     (CV 0.5179, público 0.51938)
  A'' = liviano + B1 lineal + r2×6 + r2_b7×6 sobre mixfisx   (mixfisx = mixdp combinada por variable con la red nueva)
Regla de subida: ΔCV ≥ +0.003, IC90 > 0, mejora en los 3 cortes y el corte 3 sin empeorar más de 0.005.
Corre en Modal (CPU): modal run scripts/modal_b1.py --script eval_fisx.py ; arma _ultimo/ens_fisx*.csv.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np

_src = open(os.path.join(os.path.dirname(__file__), "eval_23dp.py")).read()
exec(_src.split("res = {")[0])          # Ap, Bp, mezcla, lineal_sobre, par, cortes, rep, csv, ...

CL, PR = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("mixfisx", "b1fx")    # gran escala y prefijo de las U-Net
print(f"gran escala {CL} · U-Net {PR}_*", flush=True)
E = np.load(os.path.join(B1, f"etapa1_{CL}.npz")); lFo, lFt = lineal_sobre(E["oof"], E["test"])
rF, bF = par(f"{PR}_r2_{CL}", f"{PR}_r2_s345_{CL}"), par(f"{PR}_r2_b7_{CL}", f"{PR}_r2_b7_s345_{CL}")
App = ([blo, lFo, rF[0], bF[0]], [blt, lFt, rF[1], bF[1]])
print(f"solas: B1 lineal {score(lAo, Y)[0]:.4f} → {score(lFo, Y)[0]:.4f} · r2×6 {score(rA[0], Y)[0]:.4f} → {score(rF[0], Y)[0]:.4f} · "
      f"b7×6 {score(bA[0], Y)[0]:.4f} → {score(bF[0], Y)[0]:.4f}", flush=True)
res = {"A'": mezcla(*Ap), "A''": mezcla(*App), "A' + A''": mezcla(Ap[0] + App[0][1:], Ap[1] + App[1][1:]),
       "B'": mezcla(*Bp)}
for n, r in res.items():
    print(f"  {n:10s} {cortes(r[0])}", flush=True)
rep(f"{CL} contra A'", res["A''"][0], res["A'"][0])
CL2, PR2 = (sys.argv[3], sys.argv[4]) if len(sys.argv) > 4 else ("mixfisx", "b1fx")   # segunda referencia
if CL != CL2:   # también contra la segunda referencia (por defecto A'': mixfisx, U-Net b1fx)
    E2 = np.load(os.path.join(B1, f"etapa1_{CL2}.npz")); l2o, l2t = lineal_sobre(E2["oof"], E2["test"])
    r2_, b2_ = par(f"{PR2}_r2_{CL2}", f"{PR2}_r2_s345_{CL2}"), par(f"{PR2}_r2_b7_{CL2}", f"{PR2}_r2_b7_s345_{CL2}")
    res[f"ref ({CL2})"] = mezcla([blo, l2o, r2_[0], b2_[0]], [blt, l2t, r2_[1], b2_[1]])
    a2 = res[f"ref ({CL2})"][0]
    print(f"  ref ({CL2}) {cortes(a2)}", flush=True)
    rep(f"{CL} contra {CL2}", res["A''"][0], a2)
rep("A' + A'' contra A'", res["A' + A''"][0], res["A'"][0])
for n in ("A''", "A' + A''"):
    dt = np.abs(res[n][1] - res["A'"][1]).reshape(-1, 4).mean(0)
    print(f"  {n}: diferencia media absoluta con A' en el test (RH, T, U, V) {np.round(dt, 4).tolist()}", flush=True)
csv(res["A''"][1], f"ens_{CL}.csv")
csv(res["A' + A''"][1], f"ens_{CL}_mas.csv")
json.dump({n: {"cv": round(score(r[0], Y)[0], 4), "pesos": r[2]} for n, r in res.items()},
          open(os.path.join(MD, "_ultimo", f"{CL}.json"), "w"), indent=1)
print("\nlisto", flush=True)
