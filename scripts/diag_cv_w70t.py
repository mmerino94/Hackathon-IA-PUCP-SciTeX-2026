"""29 nov (noche): CV de W70T comparable con el resto (cada corte se corrige con el sesgo de T por hora de los OTROS dos
cortes, igual que honest_stack elige los pesos). Usa _ultimo/w70_oof_test.npz."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np

from hackathon.data import ARTIFACTS
from hackathon.metrics import score

z = np.load(os.path.join(ARTIFACTS, "models", "_ultimo", "w70_oof_test.npz"))
Wo, Y, fid, hr = z["oof"].astype(np.float64), z["y"].astype(np.float64), z["fid"], z["hr"]
out = Wo.copy()
for k in range(3):
    otros = fid != k
    for h in range(0, 24, 3):
        b = (Wo[otros & (hr == h)][..., 1] - Y[otros & (hr == h)][..., 1]).mean()
        out[(fid == k) & (hr == h), :, 1] -= b
cv = lambda p: (score(p, Y)[0], [round(score(p[fid == k], Y[fid == k])[0], 5) for k in range(3)])
print("W70  CV %.5f · cortes %s" % cv(Wo))
print("W70T CV %.5f · cortes %s (sesgo de T de los otros dos cortes)" % cv(out))
