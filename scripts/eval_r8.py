"""1 dic · ronda 8: cribado de la familia «por escena» (Hydrogen P3, ronda 7): canales físicos estandarizados dentro de cada
instante (bmve: los 6 cinemáticos; bmve14: los 14), contra el control pareado bmve_ref (= bmv3, familia global), 5 semillas.

Reutiliza scripts/eval_r11.py (gran escala de 15 y 21 km, bandas y B1 lineal de bandas, honesto por corte) y agrega lo que
decide si una representación sirve como FAMILIA nueva: correlación de errores con el control y lo que suma al combinarse.
Referencia de una familia que sí es distinta: q_ref (por celda y hora, la de A5; mismas semillas, ronda 11).
Compuerta de Hydrogen: correlación de errores con la global < 0.994 y mejora en los 3 cortes.
Uso: modal run scripts/modal_b1.py --script "eval_r8.py bmve_ref bmve bmve14 q_ref" (el primero es el control)."""
import os
import sys

_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_r11.py")).read()
exec(_src.split('print("\\nlisto"')[0])

print(f"\nComo familia nueva junto al control {NOMBRES[0]} (errores normalizados por c)", flush=True)
E = lambda p_, y_: ((np.asarray(p_, np.float64) - y_) / Cc).ravel()
c_ref5 = combo([ens[5], dp[5], LB(NOMBRES[0], 5)], yb[5]); s_ref5 = cv(c_ref5, yb[5])
pr = np.asarray(ref["_pl"], np.float64); s_ref = score(pr, Y)[0]
for n in NOMBRES[1:]:
    # gran escala de 15 km: red sola y lo que suma al ensamble del control
    rho5 = np.corrcoef(E(LB(n, 5), yb[5]), E(LB(NOMBRES[0], 5), yb[5]))[0, 1]
    c5 = combo([ens[5], dp[5], LB(NOMBRES[0], 5), LB(n, 5)], yb[5])
    d5 = [cv(c5[fid == k], yb[5][fid == k]) - cv(c_ref5[fid == k], yb[5][fid == k]) for k in range(3)]
    # a 3 km (B1 lineal de bandas): correlación, promedio simple y combinación convexa honesta
    pl = np.asarray(R[n]["_pl"], np.float64); rho3 = np.corrcoef(E(pl, Yv), E(pr, Yv))[0, 1]
    med = 0.5 * (pl + pr); cb = combo([pr, pl], Yv)
    dm = [score(med[fid == k], Y[fid == k])[0] - score(pr[fid == k], Y[fid == k])[0] for k in range(3)]
    dc = [score(cb[fid == k], Y[fid == k])[0] - score(pr[fid == k], Y[fid == k])[0] for k in range(3)]
    print(f"  {n:8s} 15 km: correlación de la red {rho5:.4f} · sumada al control {cv(c5, yb[5]) - s_ref5:+.5f} {[round(x, 4) for x in d5]}", flush=True)
    print(f"  {'':8s} 3 km (B1 lineal de bandas): correlación {rho3:.4f} · promedio 50/50 {score(med, Y)[0] - s_ref:+.5f} {[round(x, 4) for x in dm]}"
          f" · combinación convexa {score(cb, Y)[0] - s_ref:+.5f} {[round(x, 4) for x in dc]}", flush=True)
print("\nlisto", flush=True)
