"""27 nov: promedios simples (sin pesos ajustados con la validación) de modelos buenos y distintos.
  P0  A''' y A5                           (subido: público 0.52322)
  P1  A''' y ensamble A5 + B'
  P2  A'', A''' y A5
  P3  A'', A''', A5 y ensamble A5 + B'
CV honesto con 8 decimales y CSV de P1-P3 (_ultimo/ens_P*.csv). Corre en Modal (CPU)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np

_src = open(os.path.join(os.path.dirname(__file__), "eval_23dp.py")).read()
exec(_src.split("res = {")[0])

def piezas(cl, pr):
    Ev = np.load(os.path.join(B1, f"etapa1_{cl}.npz")); lo, lt = lineal_sobre(Ev["oof"], Ev["test"])
    r_, b_ = par(f"{pr}_r2_{cl}", f"{pr}_r2_s345_{cl}"), par(f"{pr}_r2_b7_{cl}", f"{pr}_r2_b7_s345_{cl}")
    return [lo, r_[0], b_[0]], [lt, r_[1], b_[1]]
V = {}
for n_, cl, pr in (("A''", "mixfisx", "b1fx"), ("A'''", "mixfisz", "b1fz"), ("A5", "mixfisb", "b1fb")):
    po, pt = piezas(cl, pr); V[n_] = mezcla([blo] + po, [blt] + pt)[:2]
po5, pt5 = piezas("mixfisb", "b1fb")
V["A5+B'"] = mezcla([blo] + po5 + list(Bp[0]), [blt] + pt5 + list(Bp[1]))[:2]
def prom(noms):
    return tuple(sum(V[n_][i].astype(np.float64) for n_ in noms) / len(noms) for i in range(2))
P = {"P0 A''' y A5 (subido)": prom(["A'''", "A5"]), "P1 A''' y A5+B'": prom(["A'''", "A5+B'"]),
     "P2 A'', A''' y A5": prom(["A''", "A'''", "A5"]), "P3 A'', A''', A5 y A5+B'": prom(["A''", "A'''", "A5", "A5+B'"])}
for n_ in ("A''", "A'''", "A5", "A5+B'"):
    print(f"  {n_:28s} CV {score(V[n_][0], Y)[0]:.8f}", flush=True)
ref = P["P0 A''' y A5 (subido)"][0]
for n_, (ho, te) in P.items():
    cs = [score(ho[fid == k], Y[fid == k])[0] for k in range(3)]
    print(f"{n_:28s} CV {score(ho, Y)[0]:.8f} · Δ vs P0 {score(ho, Y)[0] - score(ref, Y)[0]:+.8f} · cortes "
          f"{[round(c, 6) for c in cs]}", flush=True)
    if not n_.startswith("P0"):
        rep(f"  {n_} contra P0", ho, ref)
csv(P["P1 A''' y A5+B'"][1], "ens_P1.csv"); csv(P["P2 A'', A''' y A5"][1], "ens_P2.csv"); csv(P["P3 A'', A''', A5 y A5+B'"][1], "ens_P3.csv")
print("listo", flush=True)
