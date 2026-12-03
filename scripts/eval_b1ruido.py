"""Lote del 29 nov (Opus P2a): U-Net de B1 con ruido 1.5σ y 1.0σ sobre la gran escala de A''' (mixfisz), semillas 0-2,
contra las de 2σ con las mismas semillas. Solas, reemplazando en A''' de 3 semillas y como piezas extra de A'''.
Corre en Modal (CPU)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np

_src = open(os.path.join(os.path.dirname(__file__), "eval_23dp.py")).read()
exec(_src.split("res = {")[0])

E = np.load(os.path.join(B1, "etapa1_mixfisz.npz")); lZo, _ = lineal_sobre(E["oof"], E["test"])
r20, b20 = L("b1fz_r2_mixfisz"), L("b1fz_r2_b7_mixfisz")
rZ, bZ = par("b1fz_r2_mixfisz", "b1fz_r2_s345_mixfisz")[0], par("b1fz_r2_b7_mixfisz", "b1fz_r2_b7_s345_mixfisz")[0]
ref3 = st([blo, lZo, r20, b20]); ref6 = st([blo, lZo, rZ, bZ])
print(f"A''' (6 semillas) CV {score(ref6, Y)[0]:.4f} · A''' con U-Net de 3 semillas {score(ref3, Y)[0]:.4f}", flush=True)
print(f"solas 2σ: 15 km {score(r20, Y)[0]:.4f} · 21 km {score(b20, Y)[0]:.4f}", flush=True)
for r in ("15", "10"):
    rr, bb = L(f"b1fz{r}_r2_mixfisz"), L(f"b1fz{r}_r2_b7_mixfisz")
    print(f"\nruido {int(r) / 10:.1f}σ: solas 15 km {score(rr, Y)[0]:.4f} · 21 km {score(bb, Y)[0]:.4f}", flush=True)
    rep(f"A''' de 3 semillas con U-Net {int(r) / 10:.1f}σ en lugar de 2σ", st([blo, lZo, rr, bb]), ref3)
    rep(f"A''' + U-Net {int(r) / 10:.1f}σ (6 piezas)", st([blo, lZo, rZ, bZ, rr, bb]), ref6)
print("\nlisto", flush=True)
