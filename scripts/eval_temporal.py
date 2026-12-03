"""28 nov (meta 0.53): B1 lineal TEMPORAL (gran escala en t−3, t y t+3 → 3 km; ridge λ = 300) como pieza extra.
Se probó el 26 nov sobre la versión anterior (+0.0005) pero nunca entró en A', A'', A''' ni A5 (4 piezas).

  A'''T, A5T, A5T+B'   cada versión con la pieza temporal sumada a la mezcla convexa honesta (00 UTC aparte)
  P1T                  promedio de A'''T y A5T+B' (como P1, público 0.52340)
Corre en Modal (CPU); arma _ultimo/ens_tmp_*.csv.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np

_src = open(os.path.join(os.path.dirname(__file__), "eval_23dp.py")).read()
exec(_src.split("res = {")[0])

F3 = np.column_stack([CO, CO[lag[-3]], CO[lag[3]]])


def lineal3_sobre(eo, et):
    eo, et = eo.astype(np.float64).reshape(len(OOF), -1), et.astype(np.float64).reshape(len(TEST), -1)
    Fo3 = np.column_stack([eo, eo[VO[-3]], eo[VO[3]]]); Ft3 = np.column_stack([et, et[VT[-3]], et[VT[3]]])
    lo3 = np.empty((len(OOF), P, 4), np.float32)
    for k in range(3):
        tr, va = fold_masks(d, k); tr = np.where(tr[: d.n_tr])[0]; mva = np.isin(OOF, np.where(va)[0])
        lo3[mva] = rpred(rfit(F3, tr, 300), Fo3[mva], OOF[mva])
    return lo3, rpred(rfit(F3, np.arange(d.n_tr), 300), Ft3, TEST)


HORA = d.times.hour.values


def rfit_hora(F, filas, lam_h=3000.0):
    """B1 lineal por hora UTC (filas de h ± 1), contraído hacia el mapa global de rfit (scripts/diag_b1hora.py)."""
    mu, sd, ym, W = rfit(F, filas, 100)
    Z = np.column_stack([(F[filas] - mu) / sd, H[filas] * 3]); hf = HORA[filas]; Bh = {}
    for e in range(0, 24, 3):
        m = np.isin(hf, [(e - 1) % 24, e, (e + 1) % 24]); Zh = Z[m]
        Bh[e] = W + np.linalg.solve(Zh.T @ Zh + lam_h * np.eye(Z.shape[1]), Zh.T @ (Yf[filas][m] - ym - Zh @ W))
    return mu, sd, ym, Bh


def rpred_hora(fit, F, filas_h):
    mu, sd, ym, Bh = fit
    Z = np.column_stack([(F - mu) / sd, H[filas_h] * 3]); hh = HORA[filas_h]; out = np.empty((len(F), Yf.shape[1]))
    for e, B_ in Bh.items():
        m = hh == e
        out[m] = Z[m] @ B_ + ym
    p = out.reshape(-1, P, 4); p[..., 0] = np.clip(p[..., 0], 0, 100)
    return p.astype(np.float32)


def lineal_hora_sobre(eo, et):
    eo, et = eo.astype(np.float64).reshape(len(OOF), -1), et.astype(np.float64).reshape(len(TEST), -1)
    lo_ = np.empty((len(OOF), P, 4), np.float32)
    for k in range(3):
        tr, va = fold_masks(d, k); tr = np.where(tr[: d.n_tr])[0]; mva = np.isin(OOF, np.where(va)[0])
        lo_[mva] = rpred_hora(rfit_hora(CO, tr), eo[mva], OOF[mva])
    return lo_, rpred_hora(rfit_hora(CO, np.arange(d.n_tr)), et, TEST)


def piezas(cl, pr, temporal, hora=False):
    Ev = np.load(os.path.join(B1, f"etapa1_{cl}.npz"))
    lo, lt = lineal_hora_sobre(Ev["oof"], Ev["test"]) if hora else lineal_sobre(Ev["oof"], Ev["test"])
    r_, b_ = par(f"{pr}_r2_{cl}", f"{pr}_r2_s345_{cl}"), par(f"{pr}_r2_b7_{cl}", f"{pr}_r2_b7_s345_{cl}")
    po, pt = [lo, r_[0], b_[0]], [lt, r_[1], b_[1]]
    if temporal:
        l3o, l3t = lineal3_sobre(Ev["oof"], Ev["test"])
        print(f"  {cl}: B1 lineal {score(lo, Y)[0]:.4f} · temporal {score(l3o, Y)[0]:.4f}", flush=True)
        po, pt = po + [l3o], pt + [l3t]
    return po, pt


def arma(po, pt, con_b=False):
    return mezcla([blo] + po + (list(Bp[0]) if con_b else []), [blt] + pt + (list(Bp[1]) if con_b else []))[:2]


V = {}
for nom, cl, pr in (("A'''", "mixfisz", "b1fz"), ("A5", "mixfisb", "b1fb")):
    p0 = piezas(cl, pr, False); pT = piezas(cl, pr, True); pH = piezas(cl, pr, False, True); pHT = piezas(cl, pr, True, True)
    print(f"  {cl}: B1 lineal por hora solo {score(pH[0][0], Y)[0]:.4f} (global {score(p0[0][0], Y)[0]:.4f})", flush=True)
    V[nom] = arma(*p0); V[nom + "T"] = arma(*pT); V[nom + "H"] = arma(*pH); V[nom + "HT"] = arma(*pHT)
    if nom == "A5":
        for suf, pz in (("", p0), ("T", pT), ("H", pH), ("HT", pHT)):
            V[f"A5{suf}+B'"] = arma(*pz, True)
prom = lambda a, b: tuple((V[a][i].astype(np.float64) + V[b][i].astype(np.float64)) / 2 for i in range(2))
for suf in ("", "T", "H", "HT"):
    V[f"P1{suf}"] = prom(f"A'''{suf}", f"A5{suf}+B'")
print("\nCV honesto (8 decimales):", flush=True)
for n_, (ho, _) in V.items():
    print(f"  {n_:10s} CV {score(ho, Y)[0]:.8f} · cortes {[round(score(ho[fid == k], Y[fid == k])[0], 6) for k in range(3)]}", flush=True)
print("", flush=True)
for suf in ("T", "H", "HT"):
    for a_, b_ in ((f"A'''{suf}", "A'''"), (f"A5{suf}", "A5"), (f"A5{suf}+B'", "A5+B'"), (f"P1{suf}", "P1")):
        rep(f"{a_} contra {b_}", V[a_][0], V[b_][0])
for n_ in [f"{a}{suf}{c}" for suf in ("T", "H", "HT") for a, c in (("A'''", ""), ("A5", ""), ("A5", "+B'"), ("P1", ""))]:
    csv(V[n_][1], "ens_tmp_" + n_.replace("'", "p").replace("+", "mas") + ".csv")
print("\nlisto", flush=True)
