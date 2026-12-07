"""28 nov · ronda 6 (CPU): diagnósticos del traslado al público y tabla de versiones livianas (Fable C.2, Terra C.2).

  T1  ruido: remuestreo de 10 días (bloques de 3) de la diferencia diaria X2 − P1LHTB; P(Δ ≤ +0.00039 observado)
  T2  tamaño del cambio: RMS(X2 − P1LHTB) en el test / RMS en validación, por variable
  V0  (Terra): fracción del MSE de X2 por tercil del índice de depresión del valle, contra el oráculo de bandas
  LIV versiones livianas (CV honesto; todas con la base liviana y las 00 UTC aparte):
      X2 · X2 sin B' · solo lineales (dos mitades) · solo lineales (mitad global) · lineales + U-Net con bandas (3 y 6
      semillas) · versión única A5 (mitad A5 de X2) · versión única A5 solo lineales
Corre en Modal (CPU); arma _ultimo/ens_r6_*.csv.
"""
import os
import sys

_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_estados_final.py")).read()
exec(_src.split('VAR = {"G": {}')[0])
from scipy.ndimage import gaussian_filter, uniform_filter

VAR = {"G": {}, "LH": {"tau": 60.0, "lam_h": 3000.0}}
p3, p5 = piezas("mixfisz", "b1fz"), piezas("mixfisb", "b1fb")           # [lineal, r2, b7, temporal]
n3, n5 = piezas("mixfiszm", "b1fzn"), piezas("mixfisbm", "b1fbn")
qx5, qx3 = pieza_bandas("fisbm"), pieza_bandas("fiszm")
qb5, qb3 = pieza_bandas("fisbb"), pieza_bandas("fiszb")
sel = lambda pz, idx: ([pz[0][i] for i in idx], [pz[1][i] for i in idx])
bq = lambda q: ([q["LH"][0]], [q["LH"][1]])
u3 = lambda pr, cl: ([L(f"{pr}_r2_{cl}"), L(f"{pr}_r2_b7_{cl}")], [LT(f"{pr}_r2_{cl}"), LT(f"{pr}_r2_b7_{cl}")])


def junta(*partes):
    return [x for p_ in partes for x in p_[0]], [x for p_ in partes for x in p_[1]]


def prom(a, b):
    return tuple((a[i].astype(np.float64) + b[i].astype(np.float64)) / 2 for i in range(2))


V = {}
A3_x2 = arma(*junta(p3["G"], n3["G"], bq(qx3))); A5_x2 = arma(*junta(p5["LH"], n5["LH"], bq(qx5)), True)
V["X2"] = prom(A3_x2, A5_x2)
V["P1LHTB"] = prom(arma(*junta(p3["G"], bq(qb3))), arma(*junta(p5["LH"], bq(qb5)), True))
V["X2 sin B'"] = prom(A3_x2, arma(*junta(p5["LH"], n5["LH"], bq(qx5))))
lin3 = junta(sel(p3["G"], [0, 3]), sel(n3["G"], [0, 3]), bq(qx3)); lin5 = junta(sel(p5["LH"], [0, 3]), sel(n5["LH"], [0, 3]), bq(qx5))
A3_lin, A5_lin = arma(*lin3), arma(*lin5)
V["solo lineales (dos mitades)"] = prom(A3_lin, A5_lin)
V["solo lineales (mitad global A''')"] = A3_lin
V["solo lineales (mitad A5)"] = A5_lin
V["lineales + U-Net con bandas 3 sem."] = prom(arma(*junta(lin3, u3("b1fzn", "mixfiszm"))), arma(*junta(lin5, u3("b1fbn", "mixfisbm"))))
V["lineales + U-Net con bandas 6 sem."] = prom(arma(*junta(lin3, sel(n3["G"], [1, 2]))), arma(*junta(lin5, sel(n5["LH"], [1, 2]))))
V["versión única A5 (mitad A5 de X2)"] = A5_x2
print("\nLIV · versiones (CV honesto, 8 decimales; Δ contra X2)", flush=True)
x2 = V["X2"][0]
for n_, (ho, _) in V.items():
    print(f"  {n_:38s} CV {score(ho, Y)[0]:.8f} · Δ {score(ho, Y)[0] - score(x2, Y)[0]:+.5f} · cortes "
          f"{[round(score(ho[fid == k], Y[fid == k])[0], 5) for k in range(3)]}", flush=True)

# ------------------------------------------------ T1 y T2
Yd = Y.astype(np.float64); days = d.times[OOF].strftime("%Y-%m-%d").values; ud = np.unique(days)
def sse_dia(ho):
    e2 = ((ho - Yd) ** 2).sum(1)                                       # (filas, 4)
    return np.stack([e2[days == u].sum(0) for u in ud]), np.array([(days == u).sum() * P for u in ud], np.float64)
Sa, N = sse_dia(V["X2"][0]); Sb, _ = sse_dia(V["P1LHTB"][0])
scs = lambda S, n: 1 - (np.sqrt(S.sum(0) / n.sum()) / np.asarray(OFICIAL)).mean()
rng = np.random.default_rng(0); R = 20000; out = np.empty(R); nd = len(ud)
for i in range(R):
    ini = rng.integers(0, nd, size=4); j = ((ini[:, None] + np.arange(3)[None]).ravel()[:10]) % nd
    out[i] = scs(Sa[j], N[j]) - scs(Sb[j], N[j])
print(f"\nT1 · X2 − P1LHTB en 10 días (bloques de 3): media {out.mean():+.5f} · desvío {out.std():.5f} · "
      f"P(Δ ≤ +0.00039, lo observado en el público) = {(out <= 0.00039).mean():.3f}", flush=True)
dv = (V["X2"][0] - V["P1LHTB"][0]); dt = (V["X2"][1] - V["P1LHTB"][1])
rv = np.sqrt((dv ** 2).reshape(-1, 4).mean(0)); rt = np.sqrt((dt ** 2).reshape(-1, 4).mean(0))
print(f"T2 · RMS de X2 − P1LHTB (RH, T, U, V): validación {np.round(rv, 4).tolist()} · test {np.round(rt, 4).tolist()} · "
      f"cociente test/validación {np.round(rt / rv, 2).tolist()}", flush=True)

# ------------------------------------------------ V0: error por índice de depresión
dem_ = d.dem.astype(np.float64)
dep = gaussian_filter(dem_, 2.0, mode="reflect") - dem_
esc = np.sqrt(np.maximum(uniform_filter(dem_ ** 2, 9, mode="reflect") - uniform_filter(dem_, 9, mode="reflect") ** 2, 0))
vv = (dep / (esc + 50.0)).ravel(); qv = np.quantile(vv, [1 / 3, 2 / 3]); terc = np.digitize(vv, qv)   # 0 = cresta … 2 = depresión
CBt = np.column_stack([CS["a5"], CS["b5"]])
orc = lineal(np.column_stack([YS["a5"].reshape(len(OOF), -1), YS["b5"].reshape(len(OOF), -1)]),
             np.zeros((len(TEST), CBt.shape[1])), CBt, 100.0)[0].astype(np.float64)
print("\nV0 · fracción del MSE por tercil del índice de depresión (cresta, intermedio, valle)", flush=True)
for nom, P_ in (("X2", V["X2"][0]), ("oráculo de bandas", orc)):
    E = P_ - Yd
    fr = [[(E[:, terc == t, v_] ** 2).sum() / (E[..., v_] ** 2).sum() for t in range(3)] for v_ in range(4)]
    print(f"  {nom:18s} " + " · ".join(f"{n_} {np.round(fr[i], 3).tolist()}" for i, n_ in enumerate(["RH", "T", "U", "V"])), flush=True)
print(f"  score del oráculo de bandas {score(orc, Y)[0]:.4f}", flush=True)
for n_ in ("solo lineales (dos mitades)", "lineales + U-Net con bandas 3 sem.", "lineales + U-Net con bandas 6 sem.", "versión única A5 (mitad A5 de X2)", "X2 sin B'"):
    csv(V[n_][1], "ens_r6_" + n_.replace(" ", "_").replace("(", "").replace(")", "").replace("'", "p").replace(".", "") + ".csv")
print("\nlisto", flush=True)
