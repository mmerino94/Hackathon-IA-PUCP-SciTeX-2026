"""28 nov · ronda 12: mitad A5 con climatología móvil de 21 días (etapa 1 bmw5 → fisbw; U-Net con bandas b1fwn) contra la
mitad A5 de X2V (climatología fija; público sola 0.52286) y la mitad A''' (global; público sola 0.52486).
  A5w        solo piezas de la familia móvil: B1 lineal por hora + temporal sobre mixfisbw, U-Net b1fwn, bandas de fisbw, + B'
  A5 + A5w   la mitad A5 de X2V con las piezas móviles agregadas a su mezcla
Mezclas con la mitad A''' (w = peso de A'''). Diagnóstico: RMS de la diferencia con la mitad A''' en el test / en validación.
Corre en Modal (CPU); arma _ultimo/ens_bmw_*.csv."""
import os
import sys

sys.argv = [sys.argv[0], "fisbv", "fiszv", "v5"]
_s2 = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_secuencial.py")).read()
exec(_s2.split('\nVAR = {"G"')[0])

VAR = {"G": {}, "LH": {"tau": 60.0, "lam_h": 3000.0}}
p3, p5 = piezas("mixfisz", "b1fz"), piezas("mixfisb", "b1fb")
n3, n5 = piezas("mixfiszm", "b1fzn"), piezas("mixfisbm", "b1fbn")
w5 = piezas("mixfisbw", "b1fwn")
qb5, qb3, qw5 = pieza_bandas("fisbv"), pieza_bandas("fiszv"), pieza_bandas("fisbw")
s5, s3 = secuencial("fisbv", ("v5",), 300.0), secuencial("fiszv", ("v5",), 300.0)
junta = lambda *ps: ([x for p_ in ps for x in p_[0]], [x for p_ in ps for x in p_[1]])
bq = lambda q: ([q["LH"][0]], [q["LH"][1]])
sq = lambda s_: ([s_[0]], [s_[1]])
M = {"A''' (X2V)": arma(*junta(p3["G"], n3["G"], bq(qb3), sq(s3))),
     "A5 (X2V)": arma(*junta(p5["LH"], n5["LH"], bq(qb5), sq(s5)), True),
     "A5w (solo móvil)": arma(*junta(w5["LH"], bq(qw5)), True),
     "A5 + A5w": arma(*junta(p5["LH"], n5["LH"], bq(qb5), sq(s5), w5["LH"], bq(qw5)), True)}
print(f"\n  B1 lineal de bandas solo: fisbv {score(qb5['LH'][0], Y)[0]:.5f} · fisbw {score(qw5['LH'][0], Y)[0]:.5f}", flush=True)
print("\nMitades (CV honesto, 8 decimales):", flush=True)
for n_, (ho, _) in M.items():
    print(f"  {n_:18s} CV {score(ho, Y)[0]:.8f} · cortes {[round(score(ho[fid == k], Y[fid == k])[0], 5) for k in range(3)]}", flush=True)
a3o, a3t = (M["A''' (X2V)"][i].astype(np.float64) for i in range(2))
print("\nRMS de la diferencia con la mitad A''' (RH, T, U, V) · cociente test/validación (> 1: se separa más en jul–ago)", flush=True)
for n_ in ("A5 (X2V)", "A5w (solo móvil)", "A5 + A5w"):
    dv = M[n_][0].astype(np.float64) - a3o; dt = M[n_][1].astype(np.float64) - a3t
    rv, rt = np.sqrt((dv ** 2).reshape(-1, 4).mean(0)), np.sqrt((dt ** 2).reshape(-1, 4).mean(0))
    print(f"  {n_:18s} validación {np.round(rv, 4).tolist()} · test {np.round(rt, 4).tolist()} · cociente {np.round(rt / rv, 3).tolist()}", flush=True)
print("\nMezclas w·A''' + (1 − w)·otra mitad:", flush=True)
for otra in ("A5 (X2V)", "A5w (solo móvil)", "A5 + A5w"):
    for w in (0.5, 0.7):
        ho = w * a3o + (1 - w) * M[otra][0].astype(np.float64); te = w * a3t + (1 - w) * M[otra][1].astype(np.float64)
        print(f"  {otra:18s} w = {w:.1f}  CV {score(ho, Y)[0]:.8f} · cortes {[round(score(ho[fid == k], Y[fid == k])[0], 5) for k in range(3)]}", flush=True)
        if otra != "A5 (X2V)":
            csv(te, f"ens_bmw_{'A5w' if otra.startswith('A5w') else 'A5mA5w'}_w{int(w * 100)}.csv")
csv(M["A5w (solo móvil)"][1], "ens_bmw_A5w_sola.csv"); csv(M["A5 + A5w"][1], "ens_bmw_A5mA5w_sola.csv")
print("\nlisto", flush=True)
