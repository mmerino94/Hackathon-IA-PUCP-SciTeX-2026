"""28 nov · ¿cuánto peso darle a cada mitad? X2V = promedio 50/50 de la mitad A''' (estandarización global) y la mitad
A5 (por celda y hora). En el público: mitad A5 sola 0.52286 (CV 0.5275), X2 0.52518, X2V 0.52529.
Aquí: las dos mitades de X2V, su correlación de errores y las mezclas w·A''' + (1 − w)·A5 (CV honesto y CSV).
También la mitad A''' con las piezas de la base 23 libre (B'). Corre en Modal (CPU); arma _ultimo/ens_w_*.csv."""
import os
import sys

sys.argv = [sys.argv[0], "fisbv", "fiszv", "v5"]
_s2 = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_secuencial.py")).read()
exec(_s2.split('\nVAR = {"G"')[0])

VAR = {"G": {}, "LH": {"tau": 60.0, "lam_h": 3000.0}}
p3, p5 = piezas("mixfisz", "b1fz"), piezas("mixfisb", "b1fb")
n3, n5 = piezas("mixfiszm", "b1fzn"), piezas("mixfisbm", "b1fbn")
qb5, qb3 = pieza_bandas(N5), pieza_bandas(N3)
junta = lambda *ps: ([x for p_ in ps for x in p_[0]], [x for p_ in ps for x in p_[1]])
bq = lambda q: ([q["LH"][0]], [q["LH"][1]])
s5, s3 = secuencial(N5, EXTRAS, 300.0), secuencial(N3, EXTRAS, 300.0)
po3, pt3 = junta(p3["G"], n3["G"], bq(qb3), ([s3[0]], [s3[1]]))
po5, pt5 = junta(p5["LH"], n5["LH"], bq(qb5), ([s5[0]], [s5[1]]))
A3 = arma(po3, pt3); A5 = arma(po5, pt5, True); A3B = arma(po3, pt3, True)
Yd = Y.astype(np.float64); Cc = np.asarray(OFICIAL)
e3, e5 = (A3[0] - Yd) / Cc, (A5[0] - Yd) / Cc
print(f"\nmitad A''' CV {score(A3[0], Y)[0]:.8f} · mitad A5 CV {score(A5[0], Y)[0]:.8f} · mitad A''' + B' CV {score(A3B[0], Y)[0]:.8f}", flush=True)
print("correlación de errores entre mitades (validación): por variable "
      f"{[round(float(np.corrcoef(e3[..., v].ravel(), e5[..., v].ravel())[0, 1]), 4) for v in range(4)]} · "
      f"sin 00 UTC {[round(float(np.corrcoef(e3[hr != 0][..., v].ravel(), e5[hr != 0][..., v].ravel())[0, 1]), 4) for v in range(4)]}", flush=True)
dt = (A3[1].astype(np.float64) - A5[1].astype(np.float64)); dv = (A3[0].astype(np.float64) - A5[0].astype(np.float64))
print(f"RMS de la diferencia entre mitades (RH, T, U, V): validación {np.round(np.sqrt((dv ** 2).reshape(-1, 4).mean(0)), 4).tolist()} · "
      f"test {np.round(np.sqrt((dt ** 2).reshape(-1, 4).mean(0)), 4).tolist()}", flush=True)
print("\nmezclas w·A''' + (1 − w)·A5 (CV honesto):", flush=True)
for w in (0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
    ho = w * A3[0].astype(np.float64) + (1 - w) * A5[0].astype(np.float64); te = w * A3[1].astype(np.float64) + (1 - w) * A5[1].astype(np.float64)
    print(f"  w = {w:.1f}  CV {score(ho, Y)[0]:.8f} · cortes {[round(score(ho[fid == k], Y[fid == k])[0], 5) for k in range(3)]}", flush=True)
    if w in (0.6, 0.7, 0.8, 0.9, 1.0):
        csv(te, f"ens_w_A3_{int(round(w * 100))}.csv")
csv(A3B[1], "ens_w_A3B.csv")
hb = 0.5 * A3B[0].astype(np.float64) + 0.5 * A5[0].astype(np.float64)
print(f"  promedio de A''' + B' y A5: CV {score(hb, Y)[0]:.8f}", flush=True)
csv(0.5 * A3B[1].astype(np.float64) + 0.5 * A5[1].astype(np.float64), "ens_w_A3B_A5_50.csv")
print("\nlisto", flush=True)
