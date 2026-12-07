"""Segunda final (26 nov): base 23 libre + B1 sobre la gran escala 23 libre + red de etapa 1 (mixdp23).

  final-1 = 23 libre + B1 lineal + r2×6 + r2_b7×6 + iteradas (CV 0.5105, público 0.51599)
  A'      = liviano + B1 lineal + r2×6 + r2_b7×6 sobre mixdp (CV 0.5179, público 0.51938)
  B'      = 23 libre + B1 lineal + r2×6 + r2_b7×6 sobre mixdp23     ← candidata a segunda final
Corre en Modal (CPU); arma _ultimo/ens_23dp.csv.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np

_src = open(os.path.join(os.path.dirname(__file__), "ultimo_intento.py")).read()
exec(_src.split("LT = lambda n:")[0])
LT = lambda n: np.load(os.path.join(MD, n, "test.npy"))


def lineal_sobre(eo, et):
    eo, et = eo.astype(np.float64).reshape(len(OOF), -1), et.astype(np.float64).reshape(len(TEST), -1)
    lo_ = np.empty((len(OOF), P, 4), np.float32)
    for k in range(3):
        tr, va = fold_masks(d, k); tr = np.where(tr[: d.n_tr])[0]; mva = np.isin(OOF, np.where(va)[0])
        lo_[mva] = rpred(rfit(CO, tr, 100), eo[mva], OOF[mva])
    return lo_, rpred(rfit(CO, np.arange(d.n_tr), 100), et, TEST)


def par(n1, n2, k1=3, k2=3):
    return media([(L(n1), k1), (L(n2), k2)]), media([(LT(n1), k1), (LT(n2), k2)])


def cortes(h):
    return f"CV {score(h, Y)[0]:.4f} · cortes {[round(score(h[fid == k], Y[fid == k])[0], 4) for k in range(3)]}"


B1 = os.path.join(ARTIFACTS, "b1")
# final-1 (23 libre, etapa 1 vieja)
b23o, b23t = np.load(os.path.join(B1, "base_23_libre_oof.npy")), np.load(os.path.join(B1, "base_23_libre_test.npy"))
l23o, l23t = lineales(b23o, b23t)[:2]
f1 = ([b23o, l23o] + [x for n in (("b1_gfs_r2_23_libre", "b1_gfs_r2_s345_23_libre"), ("b1_gfs_r2_b7_23_libre", "b1_gfs_r2_b7_s345_23_libre"))
                      for x in [par(*n)[0]]] + [L("b1_it_r2_iter_23_libre"), L("b1_it_r2_b7_iter_23_libre")],
      [b23t, l23t] + [par(*n)[1] for n in (("b1_gfs_r2_23_libre", "b1_gfs_r2_s345_23_libre"), ("b1_gfs_r2_b7_23_libre", "b1_gfs_r2_b7_s345_23_libre"))]
      + [LT("b1_it_r2_iter_23_libre"), LT("b1_it_r2_b7_iter_23_libre")])
# A' (subida)
blo, blt = np.load(os.path.join(B1, "base_liviano_enc_oof.npy")), np.load(os.path.join(B1, "base_final_liviano_enc_test.npy"))
E = np.load(os.path.join(B1, "etapa1_mixdp.npz")); lAo, lAt = lineal_sobre(E["oof"], E["test"])
rA, bA = par("b1_gfs_r2_mixdp", "b1_gfs_r2_s345_mixdp"), par("b1_gfs_r2_b7_mixdp", "b1_gfs_r2_b7_s345_mixdp")
Ap = ([blo, lAo, rA[0], bA[0]], [blt, lAt, rA[1], bA[1]])
# B' (23 libre + etapa 1 nueva)
E = np.load(os.path.join(B1, "etapa1_mixdp23.npz")); lBo, lBt = lineal_sobre(E["oof"], E["test"])
rB, bB = par("b1d23_r2_mixdp23", "b1d23_r2_s345_mixdp23"), par("b1d23_r2_b7_mixdp23", "b1d23_r2_b7_s345_mixdp23")
Bp = ([b23o, lBo, rB[0], bB[0]], [b23t, lBt, rB[1], bB[1]])
print(f"solas B': B1 lineal {score(lBo, Y)[0]:.4f} · r2×6 {score(rB[0], Y)[0]:.4f} · b7×6 {score(bB[0], Y)[0]:.4f}", flush=True)
res = {"final-1": mezcla(*f1), "A'": mezcla(*Ap), "B'": mezcla(*Bp), "A' + B'": mezcla(Ap[0] + Bp[0][1:], Ap[1] + Bp[1][1:])}
for n, r in res.items():
    print(f"  {n:10s} {cortes(r[0])}", flush=True)
rep("B' contra final-1 (misma base 23 libre)", res["B'"][0], res["final-1"][0])
rep("B' contra A'", res["B'"][0], res["A'"][0])
rep("A' + B' contra A'", res["A' + B'"][0], res["A'"][0])
corr = np.corrcoef((res["A'"][0] - Y).ravel()[::7], (res["B'"][0] - Y).ravel()[::7])[0, 1]
print(f"  correlación de errores A' vs B': {corr:.3f}", flush=True)
csv(res["B'"][1], "ens_23dp.csv")
csv(res["A' + B'"][1], "ens_AB.csv")
print("\nlisto", flush=True)
