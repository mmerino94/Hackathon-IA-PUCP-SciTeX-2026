"""27 nov: «todo junto». Mezcla convexa honesta (00 UTC aparte) con TODAS las piezas del proyecto, incluidas las de
otra base (B': 23 libre + B1 sobre mixdp23; final-1: 23 libre + B1 + U-Net iteradas), contra A5. Corre en Modal (CPU)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np

_src = open(os.path.join(os.path.dirname(__file__), "eval_23dp.py")).read()
exec(_src.split("res = {")[0])          # Ap, Bp, f1 (final-1), mezcla, lineal_sobre, par, rep, csv, ...

def piezas(cl, pr):
    Ev = np.load(os.path.join(B1, f"etapa1_{cl}.npz")); lo, lt = lineal_sobre(Ev["oof"], Ev["test"])
    r_, b_ = par(f"{pr}_r2_{cl}", f"{pr}_r2_s345_{cl}"), par(f"{pr}_r2_b7_{cl}", f"{pr}_r2_b7_s345_{cl}")
    return [lo, r_[0], b_[0]], [lt, r_[1], b_[1]]
V = {"A'": (Ap[0][1:], Ap[1][1:])}
for n_, cl, pr in (("A''", "mixfisx", "b1fx"), ("A'''", "mixfisz", "b1fz"), ("A4", "mixfisa", "b1fa"), ("A5", "mixfisb", "b1fb")):
    V[n_] = piezas(cl, pr)
V["B'"] = (Bp[0], Bp[1])                 # base 23 libre + B1 lineal + r2 + r2_b7 sobre mixdp23
V["final-1"] = (f1[0], f1[1])            # base 23 libre + B1 lineal + r2 + r2_b7 + iteradas (etapa 1 vieja)
def junta(noms, con_base=True):
    po, pt = ([blo], [blt]) if con_base else ([], [])
    for n_ in noms:
        po += list(V[n_][0]); pt += list(V[n_][1])
    return po, pt
R = {"A5": mezcla(*junta(["A5"]))[:2]}
for nom, noms in (("A5 + B'", ["A5", "B'"]), ("A5 + final-1", ["A5", "final-1"]), ("A5 + B' + final-1", ["A5", "B'", "final-1"]),
                  ("todas las versiones (A' a A5) + B' + final-1", ["A'", "A''", "A'''", "A4", "A5", "B'", "final-1"])):
    po, pt = junta(noms)
    R[nom] = mezcla(po, pt)[:2]
    print(f"{nom}: {len(po)} piezas", flush=True)
ref = R["A5"][0]
print(f"\nA5 (referencia) CV {score(ref, Y)[0]:.4f} · cortes {[round(score(ref[fid == k], Y[fid == k])[0], 4) for k in range(3)]}", flush=True)
for nom in list(R)[1:]:
    rep(nom, R[nom][0], ref)
mejor = max(list(R)[1:], key=lambda n_: score(R[n_][0], Y)[0])
csv(R[mejor][1], "ens_total.csv")
print(f"\nmejor combinación: {mejor} (CSV ens_total.csv)\nlisto", flush=True)
