"""28 nov · ronda 5: etapa 1 con más tareas auxiliares (bandas, contrastes, terciles y laderas; bmx5 / bmx3).
Junta las dos mitades de semillas (fisbxa + fisbxb, fiszxa + fiszxb), mide la gran escala y prueba como entrada del B1
lineal las bandas, los terciles o las laderas predichas. Referencia: P1LHTBM (público 0.52507).
Corre en Modal (CPU); arma _ultimo/ens_bmx_*.csv."""
import os
import sys

_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_estados_final.py")).read()
exec(_src.split('VAR = {"G": {}')[0])
from etapa1_fisica import matriz_grupo

for k_, (tipo, i_) in {**{f"t{i}": ("terc", i) for i in range(3)}, **{f"l{i}": ("lad", i) for i in range(4)}}.items():
    PM[k_] = matriz_grupo(dem, 5, tipo, i_)
    YS[k_] = banda(PM[k_], Yv); ens[k_] = (banda(PM[k_], base_o), banda(PM[k_], base_t)); CS[k_] = banda(PM[k_], Yall).reshape(ntr, -1)
for nom, partes in (("fisbx", ("fisbxa", "fisbxb")), ("fiszx", ("fiszxa", "fiszxb"))):
    zs = [np.load(os.path.join(FIN, f"etapa1_{p_}_bandas.npz")) for p_ in partes]
    np.savez(os.path.join(FIN, f"etapa1_{nom}_bandas.npz"), **{k: (zs[0][k].astype(np.float64) + zs[1][k].astype(np.float64)) / 2 for k in zs[0].files})
    print(f"{nom}: promedio de {partes} (4 + 4 semillas)", flush=True)

# gran escala de 15 km combinada con mixdp, contra fisbm
y5 = Yv.reshape(-1, 14, 5, 7, 5, 4).mean((2, 4)); R5 = np.load(os.path.join(B1d, "etapa1_mixdp.npz"))["oof"].astype(np.float64)
for nom in ("fisbm", "fisbx", "fiszm", "fiszx"):
    red = np.load(os.path.join(FIN, f"etapa1_{nom}_bandas.npz"))["oof_5"].astype(np.float64); mix = np.empty_like(red)
    for k in range(3):
        m_ = fid != k
        al = np.clip([((y5[m_][..., v] - R5[m_][..., v]) * (red[m_][..., v] - R5[m_][..., v])).sum() / (((red[m_][..., v] - R5[m_][..., v]) ** 2).sum() + 1e-12) for v in range(4)], 0, 1)
        mix[fid == k] = R5[fid == k] + al * (red[fid == k] - R5[fid == k])
    print(f"  gran escala 15 km {nom}: red {cvb(red, y5):.5f} · combinada con mixdp {cvb(mix, y5):.5f}", flush=True)

VAR = {"G": {}, "LH": {"tau": 60.0, "lam_h": 3000.0}}
p3, p5 = piezas("mixfisz", "b1fz"), piezas("mixfisb", "b1fb")
Q = {"bandas bm": (pieza_bandas("fisbm"), pieza_bandas("fiszm"))}
for nom, claves in (("bandas", ("a5", "b5")), ("terciles", ("t0", "t1", "t2")), ("laderas", ("l0", "l1", "l2", "l3"))):
    Q[f"{nom} bx"] = (pieza_bandas("fisbx", claves), pieza_bandas("fiszx", claves))
V = {}
for nom, (q5_, q3_) in Q.items():
    V[f"A'''G + {nom}"] = arma(p3["G"][0] + [q3_["LH"][0]], p3["G"][1] + [q3_["LH"][1]])
    V[f"A5LH+B' + {nom}"] = arma(p5["LH"][0] + [q5_["LH"][0]], p5["LH"][1] + [q5_["LH"][1]], True)
for n2 in (("bandas bx", "laderas bx"), ("bandas bx", "terciles bx"), ("bandas bm", "bandas bx")):
    V[f"A'''G + {n2[0]} y {n2[1]}"] = arma(p3["G"][0] + [Q[n2[0]][1]["LH"][0], Q[n2[1]][1]["LH"][0]], p3["G"][1] + [Q[n2[0]][1]["LH"][1], Q[n2[1]][1]["LH"][1]])
    V[f"A5LH+B' + {n2[0]} y {n2[1]}"] = arma(p5["LH"][0] + [Q[n2[0]][0]["LH"][0], Q[n2[1]][0]["LH"][0]], p5["LH"][1] + [Q[n2[0]][0]["LH"][1], Q[n2[1]][0]["LH"][1]], True)
prom = lambda a_, b_: tuple((V[a_][i].astype(np.float64) + V[b_][i].astype(np.float64)) / 2 for i in range(2))
P = {}
for nom in list(Q) + ["bandas bx y laderas bx", "bandas bx y terciles bx", "bandas bm y bandas bx"]:
    P[f"P1LHT + {nom}"] = prom(f"A'''G + {nom}", f"A5LH+B' + {nom}")
print("\nCV honesto (8 decimales):", flush=True)
for n_, (ho, _) in P.items():
    print(f"  {n_:38s} CV {score(ho, Y)[0]:.8f} · cortes {[round(score(ho[fid == k], Y[fid == k])[0], 6) for k in range(3)]}", flush=True)
print("", flush=True)
ref = P["P1LHT + bandas bm"][0]
for n_ in P:
    if n_ != "P1LHT + bandas bm":
        rep(f"{n_} contra P1LHTBM", P[n_][0], ref)
        csv(P[n_][1], "ens_bmx_" + n_.replace("'", "p").replace("+", "mas").replace(" ", "_") + ".csv")
print("\nlisto", flush=True)
