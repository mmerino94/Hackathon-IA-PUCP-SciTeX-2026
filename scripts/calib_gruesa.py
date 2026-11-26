"""Calibración posterior de la gran escala de la mezcla final (propuesta 5.3 del experto B; motivada por D2: pendiente
de V ≈ 0.72–0.80). Para cada hora y variable: anomalía gruesa a = ĉ − media por celda; se ajusta c − m = α + β·a con los
otros cortes (honesto) y se reemplaza la anomalía gruesa de la predicción. Solo inferencia, sin reentrenar."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np

exec(open(os.path.join(os.path.dirname(__file__), "diag_expertos.py")).read().split("for base in (\"liviano_enc\", \"23_libre\"):")[0])

for base in ("liviano_enc", "23_libre"):
    bo = np.load(os.path.join(ARTIFACTS, "b1", f"base_{base}_oof.npy")); lin = lineal(bo)
    r2x6 = (L(f"b1_gfs_r2_{base}") + L(f"b1_gfs_r2_s345_{base}")) / 2
    r2b7x6 = (L(f"b1_gfs_r2_b7_{base}") + L(f"b1_gfs_r2_b7_s345_{base}")) / 2
    ref = st([bo, lin, r2x6, r2b7x6, L(f"b1_it_r2_iter_{base}"), L(f"b1_it_r2_b7_iter_{base}")]).astype(np.float64)
    print(f"\n==================== base {base} · referencia: {score(ref, Y)[0]:.4f}", flush=True)
    cg, cv = gr(ref), gr(Y)
    for nombre, vars_ in (("solo V", [3]), ("U y V", [2, 3]), ("las 4 variables", [0, 1, 2, 3])):
        for shrink_b in (1.0, 0.5):   # 1 = pendiente estimada; 0.5 = mitad del camino hacia 1 (más conservador)
            nuevo = cg.copy()
            for k in range(3):
                tr, te = fid != k, fid == k
                for h in range(3, 24, 3):            # 00 UTC no se toca
                    mtr, mte = tr & (hr == h), te & (hr == h)
                    for v in vars_:
                        mcel = cg[mtr][..., v].mean(0)
                        a_tr = cg[mtr][..., v] - mcel; y_tr = cv[mtr][..., v] - mcel
                        b = (a_tr * y_tr).sum() / (a_tr * a_tr).sum(); al = (y_tr - b * a_tr).mean()
                        b = 1 + shrink_b * (b - 1); al = shrink_b * al
                        a_te = cg[mte][..., v] - mcel
                        nuevo[mte, ..., v] = mcel + al + b * a_te
            out = ref + up(nuevo - cg); out[..., 0] = np.clip(out[..., 0], 0, 100)
            rep(f"calibrar gran escala, {nombre}, encogido {shrink_b}", out, ref)
print("\nlisto", flush=True)
