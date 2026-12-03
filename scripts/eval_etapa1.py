"""Evalúa la etapa 1 profunda (kernel de Kaggle del 26 nov) dentro de la mejor mezcla del producto (D del último intento).

Piezas nuevas (todas con pesos guardados → sirven para el producto):
  lin_mixdp   B1 lineal sobre la gran escala combinada (red de etapa 1 + etapa 1 del producto)
  r2m6, b7m6  B1 (ruido 2 + GFS) sobre esa gran escala, bloques 5 y 7, 6 semillas
Variantes: D (referencia) · E = D + nuevas · F = D con las B1 de la etapa 1 vieja reemplazadas por las nuevas ·
           A vs A' (misma estructura simple, etapa 1 vieja vs nueva: efecto limpio de la etapa 1).
Corre en Modal (CPU): las semillas 6-11 del último intento solo están en el volumen.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np

_src = open(os.path.join(os.path.dirname(__file__), "ultimo_intento.py")).read()
exec(_src.split("LT = lambda n:")[0])

LT = lambda n: np.load(os.path.join(MD, n, "test.npy"))
LF = lambda n: np.load(os.path.join(MD, n, "test_final.npy"))
base = "liviano_enc"
bo = np.load(os.path.join(ARTIFACTS, "b1", f"base_{base}_oof.npy"))
bt = np.load(os.path.join(ARTIFACTS, "b1", "base_final_liviano_enc_test.npy"))
lo, lt, lo3, lt3 = lineales(bo, bt)
r2o6 = media([(L(f"b1_gfs_r2_{base}"), 3), (L(f"b1_gfs_r2_s345_{base}"), 3)])
r2o12 = media([(r2o6, 6), (L(f"b1_gfs_r2_s678_{base}"), 3), (L(f"b1_gfs_r2_s91011_{base}"), 3)])
b7o6 = media([(L(f"b1_gfs_r2_b7_{base}"), 3), (L(f"b1_gfs_r2_b7_s345_{base}"), 3)])
b7o12 = media([(b7o6, 6), (L(f"b1_gfs_r2_b7_s678_{base}"), 3), (L(f"b1_gfs_r2_b7_s91011_{base}"), 3)])
ito9 = media([(L(f"b1_it_r2_iter_{base}"), 3), (L(f"b1_it_r2_s345_iter_{base}"), 3), (L(f"b1_it_r2_s678_iter_{base}"), 3)])
itbo9 = media([(L(f"b1_it_r2_b7_iter_{base}"), 3), (L(f"b1_it_r2_b7_s345_iter_{base}"), 3), (L(f"b1_it_r2_b7_s678_iter_{base}"), 3)])
r2t6 = LF("fin_r2_final_liviano_enc"); r2t12 = media([(r2t6, 6), (LF("fin_r2_s6_11_final_liviano_enc"), 6)])
b7t6 = LF("fin_r2_b7_final_liviano_enc"); b7t12 = media([(b7t6, 6), (LF("fin_r2_b7_s6_11_final_liviano_enc"), 6)])
itt9 = media([(LF("fin_it_r2_final_iter_liviano_enc"), 3), (LF("fin_it_r2_s3_8_final_iter_liviano_enc"), 6)])
itbt9 = media([(LF("fin_it_r2_b7_final_iter_liviano_enc"), 3), (LF("fin_it_r2_b7_s3_8_final_iter_liviano_enc"), 6)])
v5o, v5t = k_por_hora(f"b1_v5_gaussboot_niv_{base}", "fin_v5_niv_final_liviano_enc")

# ---- piezas nuevas
E = np.load(os.path.join(ARTIFACTS, "b1", "etapa1_mixdp.npz"))
eo, et = E["oof"].astype(np.float64).reshape(len(OOF), -1), E["test"].astype(np.float64).reshape(len(TEST), -1)
lmo = np.empty_like(bo)
for k in range(3):
    tr, va = fold_masks(d, k); tr = np.where(tr[: d.n_tr])[0]; mva = np.isin(OOF, np.where(va)[0])
    lmo[mva] = rpred(rfit(CO, tr, 100), eo[mva], OOF[mva])
lmt = rpred(rfit(CO, np.arange(d.n_tr), 100), et, TEST)
r2mo = media([(L("b1_gfs_r2_mixdp"), 3), (L("b1_gfs_r2_s345_mixdp"), 3)])
r2mt = media([(LT("b1_gfs_r2_mixdp"), 3), (LT("b1_gfs_r2_s345_mixdp"), 3)])
b7mo = media([(L("b1_gfs_r2_b7_mixdp"), 3), (L("b1_gfs_r2_b7_s345_mixdp"), 3)])
b7mt = media([(LT("b1_gfs_r2_b7_mixdp"), 3), (LT("b1_gfs_r2_b7_s345_mixdp"), 3)])
print(f"solas: B1 lineal vieja {score(lo, Y)[0]:.4f} → nueva {score(lmo, Y)[0]:.4f} · r2×6 vieja {score(r2o6, Y)[0]:.4f} → nueva "
      f"{score(r2mo, Y)[0]:.4f} · b7×6 vieja {score(b7o6, Y)[0]:.4f} → nueva {score(b7mo, Y)[0]:.4f}", flush=True)

D_ = ([bo, lo, lo3, r2o12, b7o12, ito9, itbo9, v5o], [bt, lt, lt3, r2t12, b7t12, itt9, itbt9, v5t])
MEZ = {"D (referencia, CV 0.5139)": D_,
       "E (D + B1 sobre la etapa 1 nueva)": (D_[0] + [lmo, r2mo, b7mo], D_[1] + [lmt, r2mt, b7mt]),
       "F (D con las B1 nuevas en lugar de las viejas)": ([bo, lo, lmo, lo3, r2mo, b7mo, ito9, itbo9, v5o],
                                                          [bt, lt, lmt, lt3, r2mt, b7mt, itt9, itbt9, v5t]),
       "A (simple, etapa 1 vieja)": ([bo, lo, r2o6, b7o6], [bt, lt, r2t6, b7t6]),
       "A' (simple, etapa 1 nueva)": ([bo, lmo, r2mo, b7mo], [bt, lmt, r2mt, b7mt])}
res = {n: mezcla(po, pt) for n, (po, pt) in MEZ.items()}
ref = res["D (referencia, CV 0.5139)"][0]
print(f"\n  D (referencia)            CV {score(ref, Y)[0]:.4f}", flush=True)
for n in ("E (D + B1 sobre la etapa 1 nueva)", "F (D con las B1 nuevas en lugar de las viejas)"):
    rep(n, res[n][0], ref)
rep("A' contra A (efecto limpio de la etapa 1)", res["A' (simple, etapa 1 nueva)"][0], res["A (simple, etapa 1 vieja)"][0])
mejor = max(("E (D + B1 sobre la etapa 1 nueva)", "F (D con las B1 nuevas en lugar de las viejas)"), key=lambda n: score(res[n][0], Y)[0])
print(f"  mejor: {mejor}", flush=True)
csv(res[mejor][1], "ens_etapa1dp.csv")
simple = res["A' (simple, etapa 1 nueva)"]
print(f"  A' (producto, 4 piezas): CV {score(simple[0], Y)[0]:.4f} · por corte "
      f"{[round(score(simple[0][fid == k], Y[fid == k])[0], 4) for k in range(3)]} · pesos {json.dumps(simple[2])}", flush=True)
csv(simple[1], "ens_etapa1dp_simple.csv")
json.dump({n: {"cv": round(score(r[0], Y)[0], 4), "pesos": r[2]} for n, r in res.items()},
          open(os.path.join(MD, "_ultimo", "etapa1dp.json"), "w"), indent=1)
print("\nlisto", flush=True)
