"""Lote del 28 nov: U-Net de B1 con canales físicos del GFS (gfs_fis) sobre la gran escala de A', semillas 0-2.

Compara con las U-Net de A' con las mismas semillas (b1_gfs_r2_mixdp, b1_gfs_r2_b7_mixdp): solas, en la mezcla de A'
con 3 semillas (reemplazo) y como piezas extra de A' (6 semillas).
Corre en Modal (CPU): modal run scripts/modal_b1.py --script eval_b1fis.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np

_src = open(os.path.join(os.path.dirname(__file__), "eval_23dp.py")).read()
exec(_src.split("res = {")[0])

r3, b3 = L("b1_gfs_r2_mixdp"), L("b1_gfs_r2_b7_mixdp")
f3, fb3 = L("b1fis_r2_mixdp"), L("b1fis_r2_b7_mixdp")
print(f"solas (3 semillas): r2 {score(r3, Y)[0]:.4f} → con canales físicos {score(f3, Y)[0]:.4f} · "
      f"r2_b7 {score(b3, Y)[0]:.4f} → {score(fb3, Y)[0]:.4f}", flush=True)
ref3 = st([blo, lAo, r3, b3])
rep("A' de 3 semillas con las U-Net físicas en lugar de las actuales", st([blo, lAo, f3, fb3]), ref3)
hA = st(Ap[0])
rep("A' + U-Net físicas (6 piezas)", st(Ap[0] + [f3, fb3]), hA)
r6 = media([(rA[0], 6), (f3, 3)]); b6 = media([(bA[0], 6), (fb3, 3)])
rep("A' con las U-Net promediadas (6 actuales + 3 físicas)", st([blo, lAo, r6, b6]), hA)
print("\nlisto", flush=True)
