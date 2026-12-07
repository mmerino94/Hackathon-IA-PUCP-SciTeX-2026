"""27 nov: ranking con 8 decimales del CV honesto (3 cortes, 351 h) de todas las versiones y ensambles del día.
Corre en Modal (CPU)."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from scipy.optimize import nnls

_src = open(os.path.join(os.path.dirname(__file__), "eval_23dp.py")).read()
exec(_src.split("res = {")[0])
from hackathon.ensemble import blend, convex_weights

def piezas(cl, pr):
    Ev = np.load(os.path.join(B1, f"etapa1_{cl}.npz")); lo, lt = lineal_sobre(Ev["oof"], Ev["test"])
    r_, b_ = par(f"{pr}_r2_{cl}", f"{pr}_r2_s345_{cl}"), par(f"{pr}_r2_b7_{cl}", f"{pr}_r2_b7_s345_{cl}")
    return [lo, r_[0], b_[0]], [lt, r_[1], b_[1]]
V = {"A'": (Ap[0][1:], Ap[1][1:])}
for n_, cl, pr in (("A''", "mixfisx", "b1fx"), ("A'''", "mixfisz", "b1fz"), ("A4", "mixfisa", "b1fa"), ("A5", "mixfisb", "b1fb")):
    V[n_] = piezas(cl, pr)
V["B'"] = (Bp[0], Bp[1]); V["final-1"] = (f1[0], f1[1])
def junta(noms):
    po, pt = [blo], [blt]
    for n_ in noms:
        po += list(V[n_][0]); pt += list(V[n_][1])
    return po, pt
R = {}
for n_ in ("A'", "A''", "A'''", "A4", "A5"):
    R[n_] = mezcla(*junta([n_]))[0]
R["B' (segunda final anterior)"] = mezcla(*Bp)[0]
R["final-1 (23 libre, etapa 1 vieja)"] = mezcla(*f1)[0]
R["E todas A' a A5 (16 piezas)"] = mezcla(*junta(["A'", "A''", "A'''", "A4", "A5"]))[0]
R["E A''' + A4 + A5 (10 piezas)"] = mezcla(*junta(["A'''", "A4", "A5"]))[0]
R["E A''' + A5 (7 piezas)"] = mezcla(*junta(["A'''", "A5"]))[0]
R["P promedio simple A''' y A5"] = 0.5 * (R["A'''"].astype(np.float64) + R["A5"].astype(np.float64))
R["P promedio simple A''', A4 y A5"] = (R["A'''"].astype(np.float64) + R["A4"].astype(np.float64) + R["A5"].astype(np.float64)) / 3
R["E A5 + B' (8 piezas)"] = mezcla(*junta(["A5", "B'"]))[0]
R["E A5 + final-1 (10 piezas)"] = mezcla(*junta(["A5", "final-1"]))[0]
R["E A5 + B' + final-1 (14 piezas)"] = mezcla(*junta(["A5", "B'", "final-1"]))[0]
R["E todo el proyecto (26 piezas)"] = mezcla(*junta(["A'", "A''", "A'''", "A4", "A5", "B'", "final-1"]))[0]
# ponderada hacia días parecidos al test (misma receta que ensamble_final.py)
from scipy.optimize import minimize
from hackathon.data import FOLDS
X = d.X.astype(np.float64); rh, T, U, Vv = (X[..., i] for i in range(4))
es = 6.112 * np.exp(17.67 * (T - 273.15) / (T - 29.65)); e = np.clip(rh, 0, 100) / 100 * es; sp = np.hypot(U, Vv)
Fe = np.column_stack([a.mean((1, 2)) for a in (rh, T, U, Vv, e, es - e, sp)] + [a.std((1, 2)) for a in (rh, T, U, Vv, e)])
da = d.times.strftime("%Y-%m-%d").values; ud, inv = np.unique(da, return_inverse=True)
Fd = np.stack([Fe[inv == i].mean(0) for i in range(len(ud))])
et = np.array([((inv == i) & (np.arange(d.n) >= d.n_tr)).any() for i in range(len(ud))])
an = np.array([x < FOLDS[0][0] for x in ud]) & ~et
mu_, sd_ = Fd[an | et].mean(0), Fd[an | et].std(0) + 1e-9; Z = (Fd - mu_) / sd_; yy = np.where(et, 1.0, -1.0)
nll = lambda wb: np.logaddexp(0, -yy[an | et] * (Z[an | et] @ wb[:-1] + wb[-1])).sum() + wb[:-1] @ wb[:-1]
wb = minimize(nll, np.zeros(Z.shape[1] + 1), method="L-BFGS-B").x
pdia = dict(zip(ud, 1 / (1 + np.exp(-(Z @ wb[:-1] + wb[-1])))))
w_row = np.clip(np.array([pdia[x] / (1 - pdia[x] + 1e-6) for x in days]), 0.05, 20); w_row /= w_row.mean()
def cw_w(preds, y, v, w):
    sw = np.sqrt(w)[:, None]
    E_ = np.stack([((p[..., v].astype(np.float64) - y[..., v].astype(np.float64)) * sw).ravel() for p in preds], 1)
    G_ = E_.T @ E_ / len(E_); m = len(preds); G_ = G_ / (np.trace(G_) / m + 1e-12)
    ev, Vq = np.linalg.eigh(G_); R_ = (Vq * np.sqrt(np.clip(ev, 0, None))).T
    wg, _ = nnls(np.vstack([R_, 1e3 * np.ones((1, m))]), np.r_[np.zeros(m), 1e3], maxiter=50 * m)
    wg = np.clip(wg, 0, None); return wg / wg.sum()
po, _ = junta(["A'", "A''", "A'''", "A4", "A5"]); hon = np.empty_like(po[0], dtype=np.float64)
for horas in ([0], [3, 6, 9, 12, 15, 18, 21]):
    m = np.isin(hr, horas)
    for k in range(3):
        f_, a_ = m & (fid != k), m & (fid == k)
        W_ = np.stack([cw_w([p[f_] for p in po], Y[f_], v, w_row[f_]) for v in range(4)], 1)
        hon[a_] = blend([p[a_] for p in po], W_)
R["W todas, pesos hacia días parecidos al test"] = hon
# todas las redes de etapa 1 → B1 lineal, + 16 piezas
y15 = gr(Y.astype(np.float64))
redes = [(np.load(os.path.join(B1, f"etapa1_{n_}.npz"))["oof"].astype(np.float64), np.load(os.path.join(B1, f"etapa1_{n_}.npz"))["test"].astype(np.float64))
         for n_ in ("final_liviano_enc", "dp", "fisx", "fisz", "fisa", "fisb")]
LMo = np.empty_like(redes[0][0])
for k in range(3):
    Wk = np.stack([convex_weights([r_[0][fid != k] for r_ in redes], y15[fid != k], v) for v in range(4)], 1)
    LMo[fid == k] = sum(Wk[i][None, None, None, :] * r_[0][fid == k] for i, r_ in enumerate(redes))
Wt = np.stack([convex_weights([r_[0] for r_ in redes], y15, v) for v in range(4)], 1)
LMt = sum(Wt[i][None, None, None, :] * r_[1] for i, r_ in enumerate(redes))
LMo[..., 0] = np.clip(LMo[..., 0], 0, 100); LMt[..., 0] = np.clip(LMt[..., 0], 0, 100)
lMo, lMt = lineal_sobre(LMo, LMt); po, pt = junta(["A'", "A''", "A'''", "A4", "A5"])
R["E todas + B1 lineal sobre todas las redes de etapa 1"] = mezcla(po + [lMo], pt + [lMt])[0]

PUB = {"A'": 0.51938, "A''": 0.52147, "A'''": 0.52254, "A4": 0.52152, "A5": 0.52246, "B' (segunda final anterior)": 0.51937}
filas = []
for n_, h in R.items():
    tot = float(score(h, Y)[0]); cs = [float(score(h[fid == k], Y[fid == k])[0]) for k in range(3)]
    filas.append((tot, n_, cs))
filas.sort(key=lambda x: -x[0])
ref = dict((n_, t_) for t_, n_, _ in filas)["A5"]
print(f"{'#':>2s}  {'versión / ensamble':55s} {'CV':>11s} {'Δ vs A5':>12s} {'corte 1':>11s} {'corte 2':>11s} {'corte 3':>11s} {'público':>8s}")
for i, (t_, n_, cs) in enumerate(filas, 1):
    pb = f"{PUB[n_]:.5f}" if n_ in PUB else "   —   "
    print(f"{i:2d}  {n_:55s} {t_:.8f} {t_ - ref:+.8f} {cs[0]:.8f} {cs[1]:.8f} {cs[2]:.8f} {pb:>8s}", flush=True)
json.dump([{"rank": i, "nombre": n_, "cv": t_, "cortes": cs} for i, (t_, n_, cs) in enumerate(filas, 1)],
          open(os.path.join(MD, "_ultimo", "ranking_cv.json"), "w"), indent=1, ensure_ascii=False)
print("\nlisto", flush=True)
