"""28 nov · ronda 5 (Fable B.1 paso 4): U-Net de B1 que ven el campo de bandas predichas (b1fbn sobre mixfisbm, b1fzn
sobre mixfiszm) dentro de P1LHTBM (público 0.52507).
  X1  P1LHTBM + las U-Net nuevas como piezas extra en cada mitad
  X2  cada mitad con piezas viejas + piezas sobre la gran escala nueva (lineales + U-Net con bandas) + pieza de bandas
Corre en Modal (CPU); arma _ultimo/ens_bndu_*.csv."""
import os
import sys

_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_estados_final.py")).read()
exec(_src.split('VAR = {"G": {}')[0])

VAR = {"G": {}, "LH": {"tau": 60.0, "lam_h": 3000.0}}
p3, p5 = piezas("mixfisz", "b1fz"), piezas("mixfisb", "b1fb")
n3, n5 = piezas("mixfiszm", "b1fzn"), piezas("mixfisbm", "b1fbn")
qx5, qx3 = pieza_bandas("fisbm"), pieza_bandas("fiszm")
print(f"  U-Net con bandas solas: A5 r2 {score(n5['G'][0][-3], Y)[0]:.5f} · b7 {score(n5['G'][0][-2], Y)[0]:.5f} · "
      f"A''' r2 {score(n3['G'][0][-3], Y)[0]:.5f} · b7 {score(n3['G'][0][-2], Y)[0]:.5f}", flush=True)
V = {}
V["A'''G + bandas"] = arma(p3["G"][0] + [qx3["LH"][0]], p3["G"][1] + [qx3["LH"][1]])
V["A5LH+B' + bandas"] = arma(p5["LH"][0] + [qx5["LH"][0]], p5["LH"][1] + [qx5["LH"][1]], True)
# X1: U-Net nuevas (índices 1 y 2 de las piezas: r2 y r2_b7) como extra
V["A'''G + bandas + U-Net bnd"] = arma(p3["G"][0] + [qx3["LH"][0]] + n3["G"][0][1:3], p3["G"][1] + [qx3["LH"][1]] + n3["G"][1][1:3])
V["A5LH+B' + bandas + U-Net bnd"] = arma(p5["LH"][0] + [qx5["LH"][0]] + n5["LH"][0][1:3], p5["LH"][1] + [qx5["LH"][1]] + n5["LH"][1][1:3], True)
# X2: piezas viejas + todas las piezas sobre la gran escala nueva
V["A''' viejas + nuevas + bandas"] = arma(p3["G"][0] + n3["G"][0] + [qx3["LH"][0]], p3["G"][1] + n3["G"][1] + [qx3["LH"][1]])
V["A5 viejas + nuevas + B' + bandas"] = arma(p5["LH"][0] + n5["LH"][0] + [qx5["LH"][0]], p5["LH"][1] + n5["LH"][1] + [qx5["LH"][1]], True)
prom = lambda a_, b_: tuple((V[a_][i].astype(np.float64) + V[b_][i].astype(np.float64)) / 2 for i in range(2))
P = {"P1LHTBM (subido)": prom("A'''G + bandas", "A5LH+B' + bandas"),
     "X1 P1LHTBM + U-Net bnd": prom("A'''G + bandas + U-Net bnd", "A5LH+B' + bandas + U-Net bnd"),
     "X2 viejas + nuevas": prom("A''' viejas + nuevas + bandas", "A5 viejas + nuevas + B' + bandas")}
print("\nCV honesto (8 decimales):", flush=True)
for n_, (ho, _) in {**{k: V[k] for k in V}, **P}.items():
    print(f"  {n_:36s} CV {score(ho, Y)[0]:.8f} · cortes {[round(score(ho[fid == k], Y[fid == k])[0], 6) for k in range(3)]}", flush=True)
print("", flush=True)
for n_ in ("X1 P1LHTBM + U-Net bnd", "X2 viejas + nuevas"):
    rep(f"{n_} contra P1LHTBM", P[n_][0], P["P1LHTBM (subido)"][0])
    csv(P[n_][1], "ens_bndu_" + n_.split()[0] + ".csv")
print("\nlisto", flush=True)
