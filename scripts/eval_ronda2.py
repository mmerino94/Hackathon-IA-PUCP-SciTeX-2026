"""Segunda ronda: evalúa B1 sobre la gran escala combinada mix2 contra la versión subida (A', público 0.51938).

  A'  = base + B1 lineal + r2×6 + r2_b7×6 sobre mixdp            (subida, CV 0.5179)
  A2  = lo mismo sobre mix2
  A3  = A2 + B1 iterado (r2 y r2_b7 sobre la gran escala de A2)  (solo si ya existen esas corridas)
Con argumento "iter": guarda la gran escala de A2 (OOF honesto y test) como _ronda2/etapa1_itm2{,_b7}.npz.
Corre en Modal (CPU).
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np

modo = sys.argv[1] if len(sys.argv) > 1 else "eval"
_src = open(os.path.join(os.path.dirname(__file__), "ultimo_intento.py")).read()
exec(_src.split("LT = lambda n:")[0])
LT = lambda n: np.load(os.path.join(MD, n, "test.npy"))
OUT = os.path.join(MD, "_ronda2"); os.makedirs(OUT, exist_ok=True)

bo = np.load(os.path.join(ARTIFACTS, "b1", "base_liviano_enc_oof.npy"))
bt = np.load(os.path.join(ARTIFACTS, "b1", "base_final_liviano_enc_test.npy"))


def lineal_sobre(etapa1):
    E = np.load(os.path.join(ARTIFACTS, "b1", f"etapa1_{etapa1}.npz"))
    eo, et = E["oof"].astype(np.float64).reshape(len(OOF), -1), E["test"].astype(np.float64).reshape(len(TEST), -1)
    lo_ = np.empty_like(bo)
    for k in range(3):
        tr, va = fold_masks(d, k); tr = np.where(tr[: d.n_tr])[0]; mva = np.isin(OOF, np.where(va)[0])
        lo_[mva] = rpred(rfit(CO, tr, 100), eo[mva], OOF[mva])
    return lo_, rpred(rfit(CO, np.arange(d.n_tr), 100), et, TEST)


def par(n1, n2):
    return media([(L(n1), 3), (L(n2), 3)]), media([(LT(n1), 3), (LT(n2), 3)])


def cv_cortes(h):
    return f"CV {score(h, Y)[0]:.4f} · cortes {[round(score(h[fid == k], Y[fid == k])[0], 4) for k in range(3)]}"


lA, lAt = lineal_sobre("mixdp")
rA, rAt = par("b1_gfs_r2_mixdp", "b1_gfs_r2_s345_mixdp"); bA, bAt = par("b1_gfs_r2_b7_mixdp", "b1_gfs_r2_b7_s345_mixdp")
l2, l2t = lineal_sobre("mix2")
r2, r2t = par("b1m2_r2_mix2", "b1m2_r2_s345_mix2"); b2, b2t = par("b1m2_r2_b7_mix2", "b1m2_r2_b7_s345_mix2")
print(f"solas: B1 lineal {score(lA, Y)[0]:.4f} → {score(l2, Y)[0]:.4f} · r2×6 {score(rA, Y)[0]:.4f} → {score(r2, Y)[0]:.4f} · "
      f"b7×6 {score(bA, Y)[0]:.4f} → {score(b2, Y)[0]:.4f}", flush=True)
MEZ = {"A'": ([bo, lA, rA, bA], [bt, lAt, rAt, bAt]), "A2": ([bo, l2, r2, b2], [bt, l2t, r2t, b2t]),
       "A2 + A'": ([bo, l2, r2, b2, lA, rA, bA], [bt, l2t, r2t, b2t, lAt, rAt, bAt])}
hay_iter = os.path.exists(os.path.join(MD, "b1itm2_r2_itm2", "oof.npy")) and os.path.exists(os.path.join(MD, "b1itm2_r2_b7_itm2", "oof.npy"))
if hay_iter:
    io_, it_ = L("b1itm2_r2_itm2"), LT("b1itm2_r2_itm2"); ibo, ibt = L("b1itm2_r2_b7_itm2"), LT("b1itm2_r2_b7_itm2")
    print(f"iteradas solas: r2 {score(io_, Y)[0]:.4f} · b7 {score(ibo, Y)[0]:.4f}", flush=True)
    MEZ["A3 (A2 + iteradas)"] = ([bo, l2, r2, b2, io_, ibo], [bt, l2t, r2t, b2t, it_, ibt])
res = {n: mezcla(po, pt) for n, (po, pt) in MEZ.items()}
ref = res["A'"][0]
print(f"  A' (subida, público 0.51938)   {cv_cortes(ref)}", flush=True)
for n in list(MEZ)[1:]:
    rep(n, res[n][0], ref)
    print(f"      {cv_cortes(res[n][0])}", flush=True)
if modo == "iter":   # gran escala de A2 → etapa 1 del B1 iterado
    hon, te = res["A2"][0], res["A2"][1]
    for b, suf in ((5, ""), (7, "_b7")):
        g = lambda A: A.astype(np.float64).reshape(len(A), 70 // b, b, 35 // b, b, 4).mean((2, 4)).astype(np.float32)
        np.savez(os.path.join(OUT, f"etapa1_itm2{suf}.npz"), oof=g(hon), test=g(te))
    print("ok _ronda2/etapa1_itm2{,_b7}.npz", flush=True)
for n in list(MEZ)[1:]:
    etiqueta = n.split(" ")[0].replace("'", "p")
    csv(res[n][1], f"ens_ronda2_{etiqueta}.csv")
json.dump({n: {"cv": round(score(r[0], Y)[0], 4), "pesos": r[2]} for n, r in res.items()},
          open(os.path.join(OUT, f"eval_{modo}.json"), "w"), indent=1)
print("\nlisto", flush=True)
