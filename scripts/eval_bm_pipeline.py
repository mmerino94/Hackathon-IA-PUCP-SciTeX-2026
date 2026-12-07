"""28 nov · ronda 5: pipeline completo sobre la gran escala de la etapa 1 entrenada con bandas + contrastes.

  A5bm     = liviano + B1 lineal (LH) + temporal (LH) + U-Net b1fm sobre mixfisbm (+ B') + pieza de bandas de fisbm
  A'''bm   = liviano + B1 lineal (G) + temporal + U-Net b1fm sobre mixfiszm + pieza de bandas de fiszm
  P1bm     = promedio de las dos
Contra P1LHTBM (subido: público 0.52507) = promedio de A'''G + bandas(fiszm) y A5LH+B' + bandas(fisbm).
Corre en Modal (CPU); arma _ultimo/ens_pbm_*.csv.
"""
import os
import sys

_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_estados_final.py")).read()
exec(_src.split('VAR = {"G": {}')[0])

VAR = {"G": {}, "LH": {"tau": 60.0, "lam_h": 3000.0}}
p3, p5 = piezas("mixfisz", "b1fz"), piezas("mixfisb", "b1fb")
n3, n5 = piezas("mixfiszm", "b1fm"), piezas("mixfisbm", "b1fm")
qx5, qx3 = pieza_bandas("fisbm"), pieza_bandas("fiszm")
V = {}
V["A'''G + bandas bm"] = arma(p3["G"][0] + [qx3["LH"][0]], p3["G"][1] + [qx3["LH"][1]])
V["A5LH+B' + bandas bm"] = arma(p5["LH"][0] + [qx5["LH"][0]], p5["LH"][1] + [qx5["LH"][1]], True)
V["A'''bm G + bandas"] = arma(n3["G"][0] + [qx3["LH"][0]], n3["G"][1] + [qx3["LH"][1]])
V["A5bm LH+B' + bandas"] = arma(n5["LH"][0] + [qx5["LH"][0]], n5["LH"][1] + [qx5["LH"][1]], True)
# piezas viejas y nuevas juntas en cada mitad
V["A''' viejas+bm + bandas"] = arma(p3["G"][0] + n3["G"][0] + [qx3["LH"][0]], p3["G"][1] + n3["G"][1] + [qx3["LH"][1]])
V["A5 viejas+bm + B' + bandas"] = arma(p5["LH"][0] + n5["LH"][0] + [qx5["LH"][0]], p5["LH"][1] + n5["LH"][1] + [qx5["LH"][1]], True)
prom = lambda a_, b_: tuple((V[a_][i].astype(np.float64) + V[b_][i].astype(np.float64)) / 2 for i in range(2))
V["P1LHTBM (subido)"] = prom("A'''G + bandas bm", "A5LH+B' + bandas bm")
V["P1bm"] = prom("A'''bm G + bandas", "A5bm LH+B' + bandas")
V["P1bm mixto (A''' viejo, A5 nuevo)"] = prom("A'''G + bandas bm", "A5bm LH+B' + bandas")
V["P1 viejas+bm"] = prom("A''' viejas+bm + bandas", "A5 viejas+bm + B' + bandas")
print("\nCV honesto (8 decimales):", flush=True)
for n_, (ho, _) in V.items():
    print(f"  {n_:36s} CV {score(ho, Y)[0]:.8f} · cortes {[round(score(ho[fid == k], Y[fid == k])[0], 6) for k in range(3)]}", flush=True)
print("", flush=True)
ref = V["P1LHTBM (subido)"][0]
for n_ in ("P1bm", "P1bm mixto (A''' viejo, A5 nuevo)", "P1 viejas+bm"):
    rep(f"{n_} contra P1LHTBM", V[n_][0], ref)
rep("A5bm LH+B' + bandas contra A5LH+B' + bandas bm", V["A5bm LH+B' + bandas"][0], V["A5LH+B' + bandas bm"][0])
for n_ in ("P1bm", "P1bm mixto (A''' viejo, A5 nuevo)", "P1 viejas+bm", "A5bm LH+B' + bandas", "A5 viejas+bm + B' + bandas"):
    csv(V[n_][1], "ens_pbm_" + n_.replace("'", "p").replace("+", "mas").replace(" ", "_").replace("(", "").replace(")", "").replace(",", "") + ".csv")
print("\nlisto", flush=True)
