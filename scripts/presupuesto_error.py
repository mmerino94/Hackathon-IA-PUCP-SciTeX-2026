"""28 nov: presupuesto del error de la mejor versión (P1LHT, público 0.52415) para los expertos.

  P1LHT = promedio de A''' (B1 lineal global + temporal) y A5 + B' (B1 lineal por hora y por antigüedad + temporal)
Reporta, con el OOF honesto (3 cortes, 351 horas):
  1. RMSE y RMSE/c por variable y parte de la pérdida
  2. RMSE/c por hora UTC
  3. error de gran escala (bloques 5×5 ≈ 15 km) contra detalle fino, por variable
  4. techos: score si la gran escala fuera perfecta (detalle fino actual) y si el detalle fino fuera perfecto
  5. R² de la gran escala por hora y variable (anomalías respecto de la media de cada celda y hora)
Corre en Modal (CPU): modal run scripts/modal_b1.py --script presupuesto_error.py
"""
import os
import sys

sys.argv = [sys.argv[0], "T"]
_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_b1lin.py")).read()
exec(_src.split("p3 = piezas(")[0])

VAR = {"G": {}, "LH": {"tau": 60.0, "lam_h": 3000.0}}
p3 = piezas("mixfisz", "b1fz"); p5 = piezas("mixfisb", "b1fb")
a3 = arma(*p3["G"]); a5 = arma(*p5["LH"], True)
ho = (a3[0].astype(np.float64) + a5[0].astype(np.float64)) / 2
print(f"\nP1LHT CV {score(ho, Y)[0]:.8f} · cortes {[round(score(ho[fid == k], Y[fid == k])[0], 6) for k in range(3)]}", flush=True)

Yd = Y.astype(np.float64); E = ho - Yd; Cc = np.asarray(OFICIAL); nv = ["RH", "T", "U", "V"]
r = np.sqrt((E ** 2).reshape(-1, 4).mean(0)); rc = r / Cc
print("\n1. Por variable: RMSE · RMSE/c · parte de la pérdida", flush=True)
for v in range(4):
    print(f"  {nv[v]:3s} {r[v]:.4f} · {rc[v]:.4f} · {rc[v] / rc.sum():.1%}", flush=True)
print("\n2. RMSE/c medio por hora UTC (RH, T, U, V · media)", flush=True)
for h in range(0, 24, 3):
    m = hr == h; rh_ = np.sqrt((E[m] ** 2).reshape(-1, 4).mean(0)) / Cc
    print(f"  {h:02d} {np.round(rh_, 4).tolist()} · {rh_.mean():.4f}", flush=True)


def bloques(A):
    G = A.reshape(len(A), 14, 5, 7, 5, 4).mean((2, 4))
    return np.repeat(np.repeat(G, 5, 1), 5, 2).reshape(len(A), P, 4)


Eg = bloques(E.reshape(-1, 70, 35, 4)); Ef = E - Eg
print("\n3. MSE de gran escala (15 km) y de detalle fino, por variable", flush=True)
for v in range(4):
    g_, f_ = (Eg[..., v] ** 2).mean(), (Ef[..., v] ** 2).mean()
    print(f"  {nv[v]:3s} gran escala {g_:.4f} · fino {f_:.4f} · fracción gran escala {g_ / (g_ + f_):.1%}", flush=True)
sc_ = lambda e: 1 - (np.sqrt((e ** 2).reshape(-1, 4).mean(0)) / Cc).mean()
print(f"\n4. Techos: actual {sc_(E):.4f} · con gran escala perfecta {sc_(Ef):.4f} · con detalle fino perfecto {sc_(Eg):.4f}", flush=True)
print("   (por variable, gran escala perfecta: " + ", ".join(f"{nv[v]} {np.sqrt((Ef[..., v] ** 2).mean()) / Cc[v]:.4f}" for v in range(4)) + ")", flush=True)

print("\n5. R² de la gran escala (anomalía por celda y hora; 15 km)", flush=True)
Gp = ho.reshape(-1, 70, 35, 4).reshape(len(ho), 14, 5, 7, 5, 4).mean((2, 4)); Gy = Yd.reshape(len(ho), 14, 5, 7, 5, 4).mean((2, 4))
for h in range(0, 24, 3):
    m = hr == h; ay = Gy[m] - Gy[m].mean(0); ap = Gp[m] - Gy[m].mean(0)
    r2 = 1 - ((ap - ay) ** 2).reshape(-1, 4).sum(0) / (ay ** 2).reshape(-1, 4).sum(0)
    print(f"  {h:02d} {np.round(r2, 2).tolist()}", flush=True)
print("\nlisto", flush=True)
