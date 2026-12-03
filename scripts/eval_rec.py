"""28 nov (meta 0.53): peso por antigüedad (ronda 10) en el pipeline completo.

  A5         liviano + B1 lineal + r2×6 + r2_b7×6 sobre mixfisb                              (CV 0.5241, público 0.52246)
  A5·L       A5 con el B1 lineal ponderado por antigüedad (ridge con w = exp(−edad/τ_L))
  Ar         etapa 1 nueva (--final con rec_tau) + B1 nuevo (CL, PR de los argumentos)
  Ar·L       Ar con el B1 lineal ponderado
  Ar+B'      como A5 + B' (mezcla convexa con las piezas de la base 23 libre)
  P1r        promedio de A''' y Ar+B' (como P1, público 0.52340)
  P1r3       promedio de A'''r (si se pasa CL3 PR3) y Ar+B'
Uso: modal run scripts/modal_b1.py --script "eval_rec.py CL PR [TAU_L] [CL3 PR3]"; arma _ultimo/ens_rec_*.csv.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np

_src = open(os.path.join(os.path.dirname(__file__), "eval_23dp.py")).read()
exec(_src.split("res = {")[0])

arg = sys.argv[1:]
CL, PR = (arg[0], arg[1]) if len(arg) > 1 else ("mixfisb", "b1fb")
TAU_L = float(arg[2]) if len(arg) > 2 else 60.0
CL3, PR3 = (arg[3], arg[4]) if len(arg) > 4 else (None, None)
print(f"etapa 1 {CL} · U-Net {PR}_* · τ del B1 lineal {TAU_L} días · A'''r {CL3}/{PR3}", flush=True)


def rfit_w(F, filas, lam, tau):
    """rfit (ultimo_intento.py) con pesos por antigüedad respecto de la última fila de entrenamiento."""
    edad = ((d.times[filas].max() - d.times[filas]) / np.timedelta64(1, "h")).values / 24.0
    w = np.exp(-edad / tau); w = w / w.mean()
    mu, sd = F[filas].mean(0), F[filas].std(0) + 1e-9
    Z = np.column_stack([(F[filas] - mu) / sd, H[filas] * 3]); ym = (w[:, None] * Yf[filas]).sum(0) / w.sum()
    Zw = Z * w[:, None]
    return mu, sd, ym, np.linalg.solve(Z.T @ Zw + lam * np.eye(Z.shape[1]), Zw.T @ (Yf[filas] - ym))


def lineal_w(eo, et, tau):
    eo, et = eo.astype(np.float64).reshape(len(OOF), -1), et.astype(np.float64).reshape(len(TEST), -1)
    lo_ = np.empty((len(OOF), P, 4), np.float32)
    for k in range(3):
        tr, va = fold_masks(d, k); tr = np.where(tr[: d.n_tr])[0]; mva = np.isin(OOF, np.where(va)[0])
        lo_[mva] = rpred(rfit_w(CO, tr, 100, tau), eo[mva], OOF[mva])
    return lo_, rpred(rfit_w(CO, np.arange(d.n_tr), 100, tau), et, TEST)


def piezas(cl, pr, tau=None):
    Ev = np.load(os.path.join(B1, f"etapa1_{cl}.npz"))
    lo, lt = lineal_sobre(Ev["oof"], Ev["test"]) if tau is None else lineal_w(Ev["oof"], Ev["test"], tau)
    r_, b_ = par(f"{pr}_r2_{cl}", f"{pr}_r2_s345_{cl}"), par(f"{pr}_r2_b7_{cl}", f"{pr}_r2_b7_s345_{cl}")
    return [lo, r_[0], b_[0]], [lt, r_[1], b_[1]]


def arma(po, pt, con_b=False):
    return mezcla([blo] + po + (list(Bp[0]) if con_b else []), [blt] + pt + (list(Bp[1]) if con_b else []))[:2]


V = {}
p3 = piezas("mixfisz", "b1fz"); V["A'''"] = arma(*p3)
p5 = piezas("mixfisb", "b1fb"); V["A5"] = arma(*p5); V["A5+B'"] = arma(*p5, True)
p5w = piezas("mixfisb", "b1fb", TAU_L); V["A5·L"] = arma(*p5w); V["A5·L+B'"] = arma(*p5w, True)
p3w = piezas("mixfisz", "b1fz", TAU_L); V["A'''·L"] = arma(*p3w)
if CL != "mixfisb":
    pr_ = piezas(CL, PR); V["Ar"] = arma(*pr_); V["Ar+B'"] = arma(*pr_, True)
    prw = piezas(CL, PR, TAU_L); V["Ar·L"] = arma(*prw); V["Ar·L+B'"] = arma(*prw, True)
if CL3:
    q3 = piezas(CL3, PR3); V["A'''r"] = arma(*q3)
    q3w = piezas(CL3, PR3, TAU_L); V["A'''r·L"] = arma(*q3w)
prom = lambda a, b: tuple((V[a][i].astype(np.float64) + V[b][i].astype(np.float64)) / 2 for i in range(2))
V["P1 (A''' y A5+B')"] = prom("A'''", "A5+B'")
mejores = [n_ for n_ in ("Ar·L+B'", "Ar+B'", "A5·L+B'") if n_ in V]
for n_ in mejores:
    V[f"prom A''' y {n_}"] = prom("A'''", n_)
    for a3 in ("A'''·L", "A'''r", "A'''r·L"):
        if a3 in V:
            V[f"prom {a3} y {n_}"] = prom(a3, n_)
print("\nCV honesto (8 decimales):", flush=True)
for n_, (ho, _) in V.items():
    print(f"  {n_:28s} CV {score(ho, Y)[0]:.8f} · cortes {[round(score(ho[fid == k], Y[fid == k])[0], 6) for k in range(3)]}", flush=True)
print("", flush=True)
rep("A5·L contra A5", V["A5·L"][0], V["A5"][0])
rep("A'''·L contra A'''", V["A'''·L"][0], V["A'''"][0])
if "Ar" in V:
    rep("Ar contra A5", V["Ar"][0], V["A5"][0])
    rep("Ar·L contra A5", V["Ar·L"][0], V["A5"][0])
    rep("Ar·L+B' contra A5+B'", V["Ar·L+B'"][0], V["A5+B'"][0])
for n_ in V:
    if n_.startswith("prom"):
        rep(f"{n_} contra P1", V[n_][0], V["P1 (A''' y A5+B')"][0])
for n_ in V:
    if n_ not in ("A'''", "A5", "A5+B'", "P1 (A''' y A5+B')"):
        csv(V[n_][1], "ens_rec_" + n_.replace("'", "p").replace(" ", "_").replace("·", "w").replace("+", "mas") + ".csv")
print("\nlisto", flush=True)
