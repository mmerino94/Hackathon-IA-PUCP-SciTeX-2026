"""Hipótesis 5.1 (27 nov): ¿el ruido de entrada de la etapa 1 (σ = 0.2 por celda, GFS estandarizado) es del orden de la
señal de los gradientes entre celdas vecinas? Mide, por variable, en unidades estandarizadas (media/desvío del train):
  - RMS total de la diferencia entre vecinas (x e y)
  - desvío temporal de esa diferencia (parte dinámica: sin la media de cada par de celdas, que es casi todo relieve)
y lo compara con el ruido que recibe una diferencia: σ·√2 = 0.283. Corre en Modal (CPU)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np

from hackathon.data import load

d = load(); X = d.X[: d.n_tr].astype(np.float64)
Z = (X - X.mean((0, 1, 2))) / X.std((0, 1, 2))
for v, n in enumerate(["RH", "T", "U", "V"]):
    out = []
    for ax, nom in ((1, "y"), (2, "x")):
        D = np.diff(Z[..., v], axis=ax)
        tot = np.sqrt((D ** 2).mean()); din = D.std(0).mean(); est = np.sqrt((D.mean(0) ** 2).mean())
        out.append(f"{nom}: RMS total {tot:.3f} · parte estática {est:.3f} · desvío temporal (dinámica) {din:.3f}")
    print(f"{n}: " + " | ".join(out), flush=True)
print("ruido sobre una diferencia: 0.2·√2 = 0.283", flush=True)
