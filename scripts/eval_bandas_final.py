"""28 nov · ronda 5 (Fable B.1): pieza B1 lineal de bandas con las etapas 1 finales (etapa1_bandas_final.py) y su CSV.

  bandas = combinación convexa por variable de las bandas del ensamble liviano (de su campo de 3 km) y de la red con
           bandas (OOF honesto por corte; test con los pesos de los 3 cortes)
  pieza  = B1 lineal (ridge, oráculo con bandas verdaderas → 3 km): G (λ = 100) y LH (por hora + antigüedad)
Mezclas (con la pieza temporal, como P1LHT):
  A5LH+B' + bandas(fisbb)    A'''G + bandas(fiszb)    P1LHTB = promedio de las dos      (P1LHT: CV 0.52362, público 0.52415)
Corre en Modal (CPU): modal run scripts/modal_b1.py --script eval_bandas_final.py ; arma _ultimo/ens_bnd_*.csv
"""
import os
import sys

sys.argv = [sys.argv[0], "T"]
_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_b1lin.py")).read()
exec(_src.split("p3 = piezas(")[0])
from hackathon.ensemble import convex_weights
from etapa1_fisica import matriz_banda

ntr = d.n_tr; Cc = np.asarray(OFICIAL); FIN = os.path.join(MD, "_e1fis_final"); B1d = os.path.join(ARTIFACTS, "b1")
dem = d.dem.astype(np.float64); Pa, Pb = matriz_banda(dem, 5, True), matriz_banda(dem, 5, False)
banda = lambda Pm, A: np.einsum("cp,npv->ncv", Pm, A.reshape(len(A), -1, 4).astype(np.float64))
Yv = Y.astype(np.float64); ya, yb = banda(Pa, Yv), banda(Pb, Yv)
base_o = np.load(os.path.join(B1d, "base_liviano_enc_oof.npy")); base_t = np.load(os.path.join(B1d, "base_final_liviano_enc_test.npy"))
ens = {"a5": (banda(Pa, base_o), banda(Pa, base_t)), "b5": (banda(Pb, base_o), banda(Pb, base_t))}
Yall = d.Y.astype(np.float64)
CB = np.column_stack([banda(Pa, Yall).reshape(ntr, -1), banda(Pb, Yall).reshape(ntr, -1)])
cvb = lambda p, y: 1 - (np.sqrt(((p - y) ** 2).reshape(-1, 4).mean(0)) / Cc).mean()


def combina(eo, et, no, nt, y):
    oo = np.empty_like(no); W = np.stack([convex_weights([eo, no], y, v) for v in range(4)], 1)
    for k in range(3):
        Wk = np.stack([convex_weights([eo[fid != k], no[fid != k]], y[fid != k], v) for v in range(4)], 1)
        oo[fid == k] = Wk[0][None, None] * eo[fid == k] + Wk[1][None, None] * no[fid == k]
    tt = W[0][None, None] * et + W[1][None, None] * nt
    oo[..., 0] = np.clip(oo[..., 0], 0, 100); tt[..., 0] = np.clip(tt[..., 0], 0, 100)
    return oo, tt, W


def pieza_bandas(nombre):
    z = np.load(os.path.join(FIN, f"etapa1_{nombre}_bandas.npz"))
    bo, bt = {}, {}
    for k, yk in (("a5", ya), ("b5", yb)):
        no, nt = z[f"oof_{k}"].astype(np.float64).reshape(len(OOF), 98, 4), z[f"test_{k}"].astype(np.float64).reshape(len(TEST), 98, 4)
        bo[k], bt[k], W = combina(ens[k][0], ens[k][1], no, nt, yk)
        print(f"  {nombre} banda {k}: red {cvb(no, yk):.4f} · ensamble {cvb(ens[k][0], yk):.4f} · combinada {cvb(bo[k], yk):.4f} · "
              f"peso de la red {np.round(W[1], 2).tolist()}", flush=True)
    Fo = np.column_stack([bo["a5"].reshape(len(OOF), -1), bo["b5"].reshape(len(OOF), -1)])
    Ft = np.column_stack([bt["a5"].reshape(len(TEST), -1), bt["b5"].reshape(len(TEST), -1)])
    out = {}
    for v, kw in (("G", {}), ("LH", {"tau": 60.0, "lam_h": 3000.0})):
        out[v] = lineal(Fo, Ft, CB, 100.0, **kw)
        print(f"  {nombre} B1 lineal de bandas {v}: solo {score(out[v][0], Y)[0]:.5f}", flush=True)
    return out


VAR = {"G": {}, "LH": {"tau": 60.0, "lam_h": 3000.0}}
p3 = piezas("mixfisz", "b1fz"); p5 = piezas("mixfisb", "b1fb")
q5, q3 = pieza_bandas("fisbb"), pieza_bandas("fiszb")
V = {"A'''G": arma(*p3["G"]), "A5LH+B'": arma(*p5["LH"], True)}
for v in ("G", "LH"):
    V[f"A'''G + bandas {v}"] = arma(p3["G"][0] + [q3[v][0]], p3["G"][1] + [q3[v][1]])
    V[f"A5LH+B' + bandas {v}"] = arma(p5["LH"][0] + [q5[v][0]], p5["LH"][1] + [q5[v][1]], True)
prom = lambda a_, b_: tuple((V[a_][i].astype(np.float64) + V[b_][i].astype(np.float64)) / 2 for i in range(2))
V["P1LHT"] = prom("A'''G", "A5LH+B'")
for v in ("G", "LH"):
    V[f"P1LHTB {v}"] = prom(f"A'''G + bandas {v}", f"A5LH+B' + bandas {v}")
    V[f"P1LHT con bandas solo en A5 ({v})"] = prom("A'''G", f"A5LH+B' + bandas {v}")
print("\nCV honesto (8 decimales):", flush=True)
for n_, (ho, _) in V.items():
    print(f"  {n_:36s} CV {score(ho, Y)[0]:.8f} · cortes {[round(score(ho[fid == k], Y[fid == k])[0], 6) for k in range(3)]}", flush=True)
print("", flush=True)
for n_ in V:
    if n_.startswith("P1LHT") and n_ != "P1LHT":
        rep(f"{n_} contra P1LHT", V[n_][0], V["P1LHT"][0])
for v in ("G", "LH"):
    rep(f"A5LH+B' + bandas {v} contra A5LH+B'", V[f"A5LH+B' + bandas {v}"][0], V["A5LH+B'"][0])
for n_ in V:
    if "bandas" in n_ or n_.startswith("P1LHTB"):
        csv(V[n_][1], "ens_bnd_" + n_.replace("'", "p").replace("+", "mas").replace(" ", "_").replace("(", "").replace(")", "") + ".csv")
print("\nlisto", flush=True)
