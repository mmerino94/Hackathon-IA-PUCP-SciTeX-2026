"""27 nov: ¿se salen de rango en el test los canales físicos estandarizados por celda y hora (A4)? Compara, por canal,
la media, el desvío y la fracción |z| > 3 en validación (OOF, mayo–junio) y en el test (julio–agosto), para la
estandarización global (A''') y por celda y hora (A4). Corre en Modal (CPU)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np

from etapa1_fisica import canales_gfs, estd_celda_hora
from hackathon.data import load, oof_rows, test_rows

d = load(); X = d.X.astype(np.float64); ntr = d.n_tr; OOF, TEST = oof_rows(d), test_rows(d)
Fz = canales_gfs(X, d.glat, d.glon, ext=True)
NOM = ["∂T/∂x", "∂T/∂y", "div", "vort", "def1", "def2", "rapidez", "adv T", "DPV", "∂RH/∂x", "∂RH/∂y", "e", "adv e", "∇²T"]
G = (Fz - Fz[:ntr].mean((0, 2, 3), keepdims=True)) / (Fz[:ntr].std((0, 2, 3), keepdims=True) + 1e-9)
A = estd_celda_hora(Fz, d.times.hour.values, ntr)
print(f"{'canal':8s} | global: media val→test · desv val→test · |z|>3 val→test | por celda y hora: media · desv · |z|>3", flush=True)
for c, n in enumerate(NOM):
    def st_(Z):
        v, t = Z[OOF, c], Z[TEST, c]
        return (f"{v.mean():+.2f}→{t.mean():+.2f} · {v.std():.2f}→{t.std():.2f} · "
                f"{(np.abs(v) > 3).mean():.1%}→{(np.abs(t) > 3).mean():.1%}")
    print(f"{n:8s} | {st_(G)} | {st_(A)}", flush=True)
