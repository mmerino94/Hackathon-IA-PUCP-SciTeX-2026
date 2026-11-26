"""Evalúa la tanda 9 (corrección de B1 de los expertos) dentro de la mezcla subida (CV 0.5131 liviano / 0.5105 23 libre).

Para cada variante: sola, reemplazando a r2 (6 semillas) y agregada. En las variantes con nivel de ruido como entrada,
además elige k por hora y variable con los cortes 1-2 (anidado) usando las salidas oof_k*.npy.
"""
import glob
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np

from hackathon import registry
from hackathon.data import ARTIFACTS
from hackathon.metrics import score
exec(open(os.path.join(os.path.dirname(__file__), "diag_expertos.py")).read().split("for base in (\"liviano_enc\", \"23_libre\"):")[0])

VARIANTES = ["b1_v1_hora", "b1_v1_hora15", "b1_v2_berk1", "b1_v2_berk15", "b1_v3_berk_niv", "b1_v4_berkboot_niv",
             "b1_v5_gaussboot_niv", "b1_v3_berk_niv_b7"]
for base in ("liviano_enc", "23_libre"):
    bo = np.load(os.path.join(ARTIFACTS, "b1", f"base_{base}_oof.npy")); lin = lineal(bo)
    r2x6 = (L(f"b1_gfs_r2_{base}") + L(f"b1_gfs_r2_s345_{base}")) / 2
    r2b7x6 = (L(f"b1_gfs_r2_b7_{base}") + L(f"b1_gfs_r2_b7_s345_{base}")) / 2
    it, itb7 = L(f"b1_it_r2_iter_{base}"), L(f"b1_it_r2_b7_iter_{base}")
    ref = st([bo, lin, r2x6, r2b7x6, it, itb7])
    print(f"\n==================== base {base} · referencia: {score(ref, Y)[0]:.4f} · r2 sola (3 semillas): {score(L(f'b1_gfs_r2_{base}'), Y)[0]:.4f}", flush=True)
    for v in VARIANTES:
        try:
            p = L(f"{v}_{base}")
        except FileNotFoundError:
            print(f"  {v}: no está", flush=True); continue
        print(f"  {v}: sola {score(p, Y)[0]:.4f} · por corte {[round(score(p[fid == k], Y[fid == k])[0], 4) for k in range(3)]}", flush=True)
        rep(f"    {v} en lugar de r2", st([bo, lin, p, r2b7x6, it, itb7]), ref)
        rep(f"    + {v}", st([bo, lin, r2x6, r2b7x6, it, itb7, p]), ref)
        ks = sorted(glob.glob(os.path.join(ARTIFACTS, "models", f"{v}_{base}", "oof_k*.npy")))
        if ks:
            K = {float(os.path.basename(f)[5:-4]): np.load(f) for f in ks}
            print("    sola por nivel k: " + " · ".join(f"k={k_} {score(a_, Y)[0]:.4f}" for k_, a_ in sorted(K.items())), flush=True)
            el = np.empty_like(p); elec = {}
            for h in range(0, 24, 3):
                for vv in range(4):
                    m12 = (hr == h) & (fid < 2)
                    mse = {k_: ((a_[m12, :, vv] - Y[m12, :, vv]) ** 2).mean() for k_, a_ in K.items()}
                    kb = min(mse, key=mse.get); elec[h, vv] = kb; el[hr == h, :, vv] = K[kb][hr == h, :, vv]
            print("    k elegido por hora (cortes 1-2):", {h: [elec[h, vv] for vv in range(4)] for h in range(0, 24, 3)}, flush=True)
            rep(f"    {v} con k por hora, en lugar de r2", st([bo, lin, el, r2b7x6, it, itb7]), ref)
            rep(f"    + {v} con k por hora", st([bo, lin, r2x6, r2b7x6, it, itb7, el]), ref)
print("\nlisto", flush=True)
