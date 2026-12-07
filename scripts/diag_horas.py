"""29 nov (noche): perfil del error de W70T por hora UTC (RMSE/c por variable y aporte al puntaje). Usa _ultimo/w70_oof_test.npz."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np

from hackathon.data import ARTIFACTS, OFICIAL

z = np.load(os.path.join(ARTIFACTS, "models", "_ultimo", "w70_oof_test.npz"))
Wo, Y, fid, hr = z["oof"].astype(np.float64), z["y"].astype(np.float64), z["fid"], z["hr"]
C = np.asarray(OFICIAL, np.float64)
b = np.zeros(24)
for h in range(0, 24, 3):
    b[h] = (Wo[hr == h][..., 1] - Y[hr == h][..., 1]).mean()
Wo[..., 1] -= b[hr][:, None]
mse_tot = ((Wo - Y) ** 2).reshape(-1, 4).mean(0)
print("RMSE/c total", np.round(np.sqrt(mse_tot) / C, 4).tolist(), "· score", round(1 - (np.sqrt(mse_tot) / C).mean(), 5))
print("hora  RMSE/c (RH, T, U, V)              parte del ECM total por variable")
for h in range(0, 24, 3):
    m = hr == h; mse = ((Wo[m] - Y[m]) ** 2).reshape(-1, 4).mean(0)
    print(f"  {h:02d}  {np.round(np.sqrt(mse) / C, 4).tolist()}   {np.round(mse * m.mean() / mse_tot, 3).tolist()}")
print("listo")
