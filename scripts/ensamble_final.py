"""27 nov (tarde): validación parecida al test y ensambles de todo lo bueno del día.

1. Días de validación parecidos al test (julio–agosto), sin etiquetas: regresión logística sobre resúmenes diarios del
   GFS (medias y desvíos del dominio de RH, T, U, V, e, déficit de presión de vapor, rapidez), entrenada con los días
   de train ANTERIORES a los cortes (clase 0) contra los días del test (clase 1), y aplicada a los 44 días de validación.
   Se informa: score en el tercio de días más parecidos al test y score ponderado por p / (1 − p).
2. Versiones: A' (mixdp), A'' (mixfisx), A''' (mixfisz), A4 (mixfisa), A5 (mixfisb), cada una base + B1 lineal + U-Net
   15 y 21 km ×6, mezcla convexa honesta (00 UTC aparte).
3. Ensambles:
   - todas las piezas de las 5 versiones (16), y solo las de A''', A4 y A5 (10), y las de A''' y A5 (7)
   - promedios simples de las finales: A''' + A5, y A''' + A4 + A5
   - mezcla de todas las piezas con pesos ajustados dando más peso a los días parecidos al test
   - gran escala de TODAS las redes de etapa 1 combinadas (ensamble, dp, fisx, fisz, fisa, fisb) → B1 lineal nuevo,
     sumado a las 16 piezas
Arma _ultimo/ens_E_*.csv. Corre en Modal (CPU).
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from scipy.optimize import minimize
from scipy.optimize import nnls

_src = open(os.path.join(os.path.dirname(__file__), "eval_23dp.py")).read()
exec(_src.split("res = {")[0])          # Ap, mezcla, lineal_sobre, par, st, rep, csv, d, OOF, TEST, Y, fid, hr, hr_te, days, ...
from hackathon.ensemble import blend, convex_weights
from hackathon.data import FOLDS

C4 = np.asarray(OFICIAL); Y64 = Y.astype(np.float64)

# ---------------------------------------------------------------- 1. días parecidos al test
X = d.X.astype(np.float64); rh, T, U, V = (X[..., i] for i in range(4))
es = 6.112 * np.exp(17.67 * (T - 273.15) / (T - 29.65)); e = np.clip(rh, 0, 100) / 100 * es; sp = np.hypot(U, V)
F = np.column_stack([a.mean((1, 2)) for a in (rh, T, U, V, e, es - e, sp)] + [a.std((1, 2)) for a in (rh, T, U, V, e)])
dia_all = d.times.strftime("%Y-%m-%d").values
udias, inv = np.unique(dia_all, return_inverse=True)
Fd = np.stack([F[inv == i].mean(0) for i in range(len(udias))])
es_test = np.array([((inv == i) & (np.arange(d.n) >= d.n_tr)).any() for i in range(len(udias))])
antes = np.array([dd < FOLDS[0][0] for dd in udias]) & ~es_test
dias_oof = np.unique(days)
en_oof = np.isin(udias, dias_oof)
mu, sd = Fd[antes | es_test].mean(0), Fd[antes | es_test].std(0) + 1e-9
Z = (Fd - mu) / sd
yy = np.where(es_test, 1.0, -1.0)
def nll(wb, m):
    w, b = wb[:-1], wb[-1]; z = yy[m] * (Z[m] @ w + b)
    return np.logaddexp(0, -z).sum() + 1.0 * (w @ w)
m_fit = antes | es_test
r = minimize(nll, np.zeros(Z.shape[1] + 1), args=(m_fit,), method="L-BFGS-B")
pd_ = 1 / (1 + np.exp(-(Z @ r.x[:-1] + r.x[-1])))
p_oof = {dd: pd_[i] for i, dd in enumerate(udias) if en_oof[i]}
orden = sorted(p_oof, key=lambda k: -p_oof[k])
top = orden[: len(orden) // 3]
print(f"clasificador: {antes.sum()} días de train anteriores vs {es_test.sum()} días de test · "
      f"p media en train {pd_[antes].mean():.2f}, en test {pd_[es_test].mean():.2f}", flush=True)
cort = {dd: int(fid[days == dd][0]) + 1 for dd in dias_oof}
print(f"tercio de días de validación más parecidos al test ({len(top)}): " +
      ", ".join(f"{dd[5:]}(c{cort[dd]}, {p_oof[dd]:.2f})" for dd in top), flush=True)
print("cuántos de cada corte en ese tercio: " + str({k: sum(cort[dd] == k for dd in top) for k in (1, 2, 3)}), flush=True)
m_top = np.isin(days, top)
w_row = np.array([p_oof[dd] / (1 - p_oof[dd] + 1e-6) for dd in days]); w_row = np.clip(w_row, 0.05, 20); w_row /= w_row.mean()

udays = np.unique(days); idx_dia = {dd: np.where(days == dd)[0] for dd in udays}
def sse_dia(h):
    return np.stack([((h[idx_dia[dd]].astype(np.float64) - Y64[idx_dia[dd]]) ** 2).sum((0, 1)) for dd in udays])   # (días, 4)
n_dia = np.array([len(idx_dia[dd]) * P for dd in udays], np.float64)
def sc_(S, N):
    return 1 - (np.sqrt(S.sum(0) / N.sum()) / C4).mean()
w_dia = np.array([w_row[idx_dia[dd][0]] for dd in udays]); en_top = np.isin(udays, top)
def resumen(h):
    S = sse_dia(h)
    pond = 1 - (np.sqrt((S * w_dia[:, None]).sum(0) / (n_dia * w_dia).sum()) / C4).mean()
    return {"cv": sc_(S, n_dia), "cortes": [round(score(h[fid == k], Y[fid == k])[0], 4) for k in range(3)],
            "parecidos": sc_(S[en_top], n_dia[en_top]), "ponderado": pond}
def boot(hn, hr_, sub=None, B=2000, seed=0):
    Sn, Sr = sse_dia(hn), sse_dia(hr_); idx = np.arange(len(udays)) if sub is None else np.where(sub)[0]
    rng = np.random.default_rng(seed); dif = []
    for _ in range(B):
        j = rng.choice(idx, len(idx)); dif.append(sc_(Sn[j], n_dia[j]) - sc_(Sr[j], n_dia[j]))
    dif = np.array(dif); base = sc_(Sn[idx], n_dia[idx]) - sc_(Sr[idx], n_dia[idx])
    return base, np.quantile(dif, [0.05, 0.95])

# ---------------------------------------------------------------- 2. versiones
def piezas(cl, pr):
    Ev = np.load(os.path.join(B1, f"etapa1_{cl}.npz")); lo, lt = lineal_sobre(Ev["oof"], Ev["test"])
    r_, b_ = par(f"{pr}_r2_{cl}", f"{pr}_r2_s345_{cl}"), par(f"{pr}_r2_b7_{cl}", f"{pr}_r2_b7_s345_{cl}")
    return [lo, r_[0], b_[0]], [lt, r_[1], b_[1]]
VER = {"A'": ([lAo, rA[0], bA[0]], [lAt, rA[1], bA[1]])}
for nom, cl, pr in (("A''", "mixfisx", "b1fx"), ("A'''", "mixfisz", "b1fz"), ("A4", "mixfisa", "b1fa"), ("A5", "mixfisb", "b1fb")):
    VER[nom] = piezas(cl, pr)
RES = {}
for nom, (po, pt) in VER.items():
    RES[nom] = mezcla([blo] + po, [blt] + pt)[:2]

# ---------------------------------------------------------------- 3. ensambles
def junta(noms):
    po, pt = [blo], [blt]
    for n_ in noms:
        po += VER[n_][0]; pt += VER[n_][1]
    return po, pt
RES["E todas (16 piezas)"] = mezcla(*junta(VER))[:2]
RES["E A''' + A4 + A5 (10 piezas)"] = mezcla(*junta(["A'''", "A4", "A5"]))[:2]
RES["E A''' + A5 (7 piezas)"] = mezcla(*junta(["A'''", "A5"]))[:2]
RES["P promedio A''' y A5"] = tuple(0.5 * (RES["A'''"][i].astype(np.float64) + RES["A5"][i].astype(np.float64)) for i in range(2))
RES["P promedio A''', A4 y A5"] = tuple(sum(RES[n_][i].astype(np.float64) for n_ in ("A'''", "A4", "A5")) / 3 for i in range(2))

def cw_w(preds, y, v, w):
    sw = np.sqrt(w)[:, None]
    E_ = np.stack([((p[..., v].astype(np.float64) - y[..., v].astype(np.float64)) * sw).ravel() for p in preds], 1)
    G_ = E_.T @ E_ / len(E_); m = len(preds); G_ = G_ / (np.trace(G_) / m + 1e-12)
    ev, Vv = np.linalg.eigh(G_); R_ = (Vv * np.sqrt(np.clip(ev, 0, None))).T
    wg, _ = nnls(np.vstack([R_, 1e3 * np.ones((1, m))]), np.r_[np.zeros(m), 1e3], maxiter=50 * m)
    wg = np.clip(wg, 0, None); return wg / wg.sum()
def mezcla_w(po, pt, w):
    hon = np.empty_like(po[0], dtype=np.float64); te = np.empty((len(TEST), P, 4))
    for horas in ([0], [3, 6, 9, 12, 15, 18, 21]):
        m, mt = np.isin(hr, horas), np.isin(hr_te, horas)
        for k in range(3):
            f_, a_ = m & (fid != k), m & (fid == k)
            W_ = np.stack([cw_w([p[f_] for p in po], Y[f_], v, w[f_]) for v in range(4)], 1)
            hon[a_] = blend([p[a_] for p in po], W_)
        W_ = np.stack([cw_w([p[m] for p in po], Y[m], v, w[m]) for v in range(4)], 1)
        te[mt] = blend([p[mt] for p in pt], W_)
    return hon, te
RES["W todas, pesos por parecido al test"] = mezcla_w(*junta(VER), w_row)

# gran escala de todas las redes de etapa 1 → B1 lineal nuevo
y15 = gr(Y64)
def l1(n_):
    z = np.load(os.path.join(B1, f"etapa1_{n_}.npz")); return z["oof"].astype(np.float64), z["test"].astype(np.float64)
redes = [l1(n_) for n_ in ("final_liviano_enc", "dp", "fisx", "fisz", "fisa", "fisb")]
LMo = np.empty_like(redes[0][0])
for k in range(3):
    Wk = np.stack([convex_weights([r_[0][fid != k] for r_ in redes], y15[fid != k], v) for v in range(4)], 1)
    LMo[fid == k] = sum(Wk[i][None, None, None, :] * r_[0][fid == k] for i, r_ in enumerate(redes))
Wt = np.stack([convex_weights([r_[0] for r_ in redes], y15, v) for v in range(4)], 1)
LMt = sum(Wt[i][None, None, None, :] * r_[1] for i, r_ in enumerate(redes))
for A_ in (LMo, LMt):
    A_[..., 0] = np.clip(A_[..., 0], 0, 100)
sc15 = lambda p: 1 - (np.sqrt(((p - y15) ** 2).reshape(-1, 4).mean(0)) / C4).mean()
print(f"gran escala 15 km: mixdp {sc15(np.load(os.path.join(B1, 'etapa1_mixdp.npz'))['oof'].astype(np.float64)):.4f} · "
      f"mixfisb {sc15(np.load(os.path.join(B1, 'etapa1_mixfisb.npz'))['oof'].astype(np.float64)):.4f} · "
      f"todas las redes {sc15(LMo):.4f} · pesos (ens, dp, fisx, fisz, fisa, fisb) por variable {np.round(Wt, 2).T.tolist()}", flush=True)
lMo, lMt = lineal_sobre(LMo, LMt)
po, pt = junta(VER)
RES["E todas + B1 lineal sobre todas las redes"] = mezcla(po + [lMo], pt + [lMt])[:2]

# ---------------------------------------------------------------- resultados
print(f"\n{'versión / ensamble':45s} {'CV':>7s} {'cortes':>26s} {'parecidos':>10s} {'ponderado':>10s}", flush=True)
tabla = {}
for nom, (ho, _) in RES.items():
    rs = resumen(ho); tabla[nom] = rs
    print(f"{nom:45s} {rs['cv']:.4f} {str(rs['cortes']):>26s} {rs['parecidos']:10.4f} {rs['ponderado']:10.4f}", flush=True)
print("\nDiferencias pareadas (bootstrap por días, IC90): todos los días | tercio parecido al test", flush=True)
for nom in RES:
    if nom in ("A'", "A'''"):
        continue
    for ref in ("A'''", "A5"):
        if nom == ref:
            continue
        b_all, ic_all = boot(RES[nom][0], RES[ref][0]); b_top, ic_top = boot(RES[nom][0], RES[ref][0], en_top)
        print(f"  {nom:45s} vs {ref:5s}: {b_all:+.4f} {np.round(ic_all, 4)} | {b_top:+.4f} {np.round(ic_top, 4)}", flush=True)
for nom, arch in (("E todas (16 piezas)", "ens_E_todas.csv"), ("P promedio A''' y A5", "ens_E_prom_A3A5.csv"),
                  ("W todas, pesos por parecido al test", "ens_E_ponderado.csv"),
                  ("E todas + B1 lineal sobre todas las redes", "ens_E_todas_L.csv"), ("E A''' + A5 (7 piezas)", "ens_E_A3A5.csv")):
    csv(RES[nom][1], arch)
json.dump({k: {kk: (vv if not isinstance(vv, float) else round(vv, 5)) for kk, vv in v.items()} for k, v in tabla.items()},
          open(os.path.join(MD, "_ultimo", "ensamble_final.json"), "w"), indent=1)
print("\nlisto", flush=True)
