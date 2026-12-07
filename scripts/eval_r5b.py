"""28 nov · ronda 5, última tanda: sobre X2 (público 0.52518)
  SEM  U-Net con bandas con 12 semillas (b1fbn / b1fzn: 0-5 + 6-11) en lugar de 6
  TAS  pieza de bandas de la etapa 1 entrenada además contra el error a 3 km del B1 lineal de bandas congelado
       (bmt5 → fisbta + fisbtb; bmt3 → fiszta + fisztb), en lugar de la de fisbm / fiszm o además de ella
Uso: modal run scripts/modal_b1.py --script "eval_r5b.py [SEM] [TAS]"; arma _ultimo/ens_r5b_*.csv."""
import os
import sys

FLAGS = sys.argv[1:]
_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_estados_final.py")).read()
exec(_src.split('VAR = {"G": {}')[0])

VAR = {"G": {}, "LH": {"tau": 60.0, "lam_h": 3000.0}}
p3, p5 = piezas("mixfisz", "b1fz"), piezas("mixfisb", "b1fb")
n3, n5 = piezas("mixfiszm", "b1fzn"), piezas("mixfisbm", "b1fbn")
qx5, qx3 = pieza_bandas("fisbm"), pieza_bandas("fiszm")


def unet12(pr, cl):
    """U-Net r2 y r2_b7 con 12 semillas (4 tandas de 3)."""
    out = []
    for b_ in ("", "_b7"):
        ns = [f"{pr}_r2{b_}{s_}_{cl}" for s_ in ("", "_s345", "_s678", "_s91011")]
        out.append((media([(L(n_), 3) for n_ in ns]), media([(LT(n_), 3) for n_ in ns])))
    return out


V = {}
def mitades(nom, n3_, n5_, b3, b5):
    V[f"A''' {nom}"] = arma(p3["G"][0] + n3_[0] + b3[0], p3["G"][1] + n3_[1] + b3[1])
    V[f"A5 {nom}"] = arma(p5["LH"][0] + n5_[0] + b5[0], p5["LH"][1] + n5_[1] + b5[1], True)
    V[f"P {nom}"] = tuple((V[f"A''' {nom}"][i].astype(np.float64) + V[f"A5 {nom}"][i].astype(np.float64)) / 2 for i in range(2))


bq = lambda q: ([q["LH"][0]], [q["LH"][1]])
mitades("X2", (n3["G"][0], n3["G"][1]), (n5["LH"][0], n5["LH"][1]), bq(qx3), bq(qx5))
if "SEM" in FLAGS:
    u3, u5 = unet12("b1fzn", "mixfiszm"), unet12("b1fbn", "mixfisbm")
    sem3 = ([n3["G"][0][0], u3[0][0], u3[1][0], n3["G"][0][3]], [n3["G"][1][0], u3[0][1], u3[1][1], n3["G"][1][3]])
    sem5 = ([n5["LH"][0][0], u5[0][0], u5[1][0], n5["LH"][0][3]], [n5["LH"][1][0], u5[0][1], u5[1][1], n5["LH"][1][3]])
    mitades("X2 12 semillas", sem3, sem5, bq(qx3), bq(qx5))
if "TAS" in FLAGS:
    for nom, partes in (("fisbt", ("fisbta", "fisbtb")), ("fiszt", ("fiszta", "fisztb"))):
        zs = [np.load(os.path.join(FIN, f"etapa1_{p_}_bandas.npz")) for p_ in partes]
        np.savez(os.path.join(FIN, f"etapa1_{nom}_bandas.npz"), **{k: (zs[0][k].astype(np.float64) + zs[1][k].astype(np.float64)) / 2 for k in zs[0].files})
    qt5, qt3 = pieza_bandas("fisbt"), pieza_bandas("fiszt")
    mitades("X2 bandas TAS", (n3["G"][0], n3["G"][1]), (n5["LH"][0], n5["LH"][1]), bq(qt3), bq(qt5))
    mitades("X2 + bandas TAS", (n3["G"][0], n3["G"][1]), (n5["LH"][0], n5["LH"][1]),
            ([qx3["LH"][0], qt3["LH"][0]], [qx3["LH"][1], qt3["LH"][1]]), ([qx5["LH"][0], qt5["LH"][0]], [qx5["LH"][1], qt5["LH"][1]]))
print("\nCV honesto (8 decimales):", flush=True)
for n_, (ho, _) in V.items():
    if n_.startswith("P "):
        print(f"  {n_:28s} CV {score(ho, Y)[0]:.8f} · cortes {[round(score(ho[fid == k], Y[fid == k])[0], 6) for k in range(3)]}", flush=True)
print("", flush=True)
for n_ in V:
    if n_.startswith("P ") and n_ != "P X2":
        rep(f"{n_} contra X2", V[n_][0], V["P X2"][0])
        csv(V[n_][1], "ens_r5b_" + n_[2:].replace(" ", "_").replace("+", "mas") + ".csv")
print("\nlisto", flush=True)
