"""Fase 0 (27 nov): diagnósticos gratis en CPU, tras las respuestas de los expertos (Terra, Hydrogen, Opus).

  1. Segunda final: valor de elegir A' + X (X = B', final-1, final-2) por bootstrap de bloques de días sobre el OOF
     (23 días ≈ privado), recalculando el RMSE global en cada réplica. E[max(S_A, S_X)] − E[S_A].
  2. Memoria (compuerta M de Opus / D4 de B): autocorrelación día a día del error de gran escala de A' y sonda ridge
     con historia de varios días del GFS (EMA de días previos), fuera de muestra por cortes → proyección al score.
     Más la correlación del error entre horas del mismo día (señal para la trayectoria diaria).
  3. α por grupo de horas en la gran escala combinada (Hydrogen 1.1 / Opus 6.1), honesto, con el proxy de Opus
     (mezcla honesta base + B1 lineal) calibrado contra el salto de A' (+0.0048 en la final).
Corre en Modal: modal run scripts/modal_b1.py --script diag_fase0.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import pandas as pd

_src = open(os.path.join(os.path.dirname(__file__), "eval_23dp.py")).read()
exec(_src.split("res = {")[0])          # f1, Ap, Bp, mezcla, lineal_sobre, d, OOF, TEST, Y, fid, hr, ...
from hackathon.data import NC, NR, OFICIAL
from hackathon.metrics import score

C = np.asarray(OFICIAL)
dias = pd.DatetimeIndex(d.times[OOF]).normalize()
P_ = NR * NC

print("\n==================== 0. OOF honestos", flush=True)
hon = {"A'": mezcla(*Ap)[0], "B'": mezcla(*Bp)[0], "final-1": mezcla(*f1)[0],
       "final-2": np.load(os.path.join(ARTIFACTS, "b1", "oof_honesto_final_liviano.npy")).astype(np.float64)}
ref = np.load(os.path.join(ARTIFACTS, "b1", "oof_honesto_final_dp.npy")).astype(np.float64)
dif_a = np.abs(hon["A'"] - ref).max()
print(f"  A' recalculado vs guardado: dif. máx {dif_a:.2e}", flush=True)
for n, p in hon.items():
    print(f"  {n:8s} CV {score(p, Y)[0]:.4f} · cortes {[round(score(p[fid == k], Y[fid == k])[0], 4) for k in range(3)]}", flush=True)

# ---------------------------------------------------------------- 1. segunda final
print("\n==================== 1. Valor de la segunda final (bootstrap de bloques de días, 23 días)", flush=True)
ud = np.unique(dias.values)
di = np.searchsorted(ud, dias.values)
nd = len(ud)


def sse_dia(p):
    e2 = ((p - Y) ** 2).sum(1)                                     # (filas, 4)
    s = np.zeros((nd, 4)); np.add.at(s, di, e2)
    c = np.bincount(di, minlength=nd) * P_
    return s, c


SS = {n: sse_dia(p) for n, p in hon.items()}
rng = np.random.default_rng(0)
PUB = {"A'": 0.51938, "B'": 0.51937, "final-1": 0.51599, "final-2": 0.51542}


def sc_dias(s, c, idx):
    return 1 - (np.sqrt(s[idx].sum(0) / c[idx].sum()) / C).mean()


for blq in (1, 3, 5):
    reps = []
    for _ in range(4000):
        idx = []
        while len(idx) < 23:
            i0 = rng.integers(0, nd); idx += [(i0 + j) % nd for j in range(blq)]
        reps.append(np.array(idx[:23]))
    SA = np.array([sc_dias(*SS["A'"], ix) for ix in reps])
    for x in ("B'", "final-1", "final-2"):
        SX = np.array([sc_dias(*SS[x], ix) for ix in reps]); dlt = SX - SA
        adj = dlt - dlt.mean() + (PUB[x] - PUB["A'"])               # misma dispersión, media del público
        print(f"  bloque {blq} d · A' + {x:8s}: dif. media {dlt.mean():+.4f} · desvío {dlt.std():.4f} · P({x} > A') {(dlt > 0).mean():.2f} · "
              f"valor de la 2.ª final {np.maximum(dlt, 0).mean():+.5f} (centrado en el público: {np.maximum(adj, 0).mean():+.5f})", flush=True)

# ---------------------------------------------------------------- 2. memoria y correlación dentro del día
print("\n==================== 2. Memoria de varios días (error de gran escala 15 km de A')", flush=True)
g5 = lambda A: A.reshape(len(A), NR // 5, 5, NC // 5, 5, 4).mean((2, 4))
E = g5((hon["A'"] - Y).reshape(len(OOF), NR, NC, 4))               # (351, 14, 7, 4)
Ef = E.reshape(len(OOF), -1, 4)
# error diario (sin 00 UTC), sin la media de cada corte
m_ = hr != 0
Rd = np.zeros((nd, Ef.shape[1], 4)); cnt = np.zeros(nd)
np.add.at(Rd, di[m_], Ef[m_]); np.add.at(cnt, di[m_], 1); Rd /= np.maximum(cnt, 1)[:, None, None]
fd = np.array([fid[di == j][0] for j in range(nd)])
for k in range(3):
    Rd[fd == k] -= Rd[fd == k].mean(0)
consec = [(j, j + 1) for j in range(nd - 1) if fd[j] == fd[j + 1] and (ud[j + 1] - ud[j]) == np.timedelta64(1, "D")]
consec2 = [(j, j + 2) for j in range(nd - 2) if fd[j] == fd[j + 2] and (ud[j + 2] - ud[j]) == np.timedelta64(2, "D")]


def ac(serie, pares, k=None):
    pp = [(a, b) for a, b in pares if k is None or fd[a] == k]
    if len(pp) < 4:
        return np.nan
    a = np.array([serie[i] for i, _ in pp]); b = np.array([serie[j] for _, j in pp])
    return float(np.corrcoef(a, b)[0, 1])


for v, nv in enumerate(VARS):
    dom = Rd[:, :, v].mean(1)
    U_, S_, Vt = np.linalg.svd(Rd[:, :, v] - Rd[:, :, v].mean(0), full_matrices=False)
    pcs = U_[:, :3] * S_[:3]; ev = (S_[:3] ** 2 / (S_ ** 2).sum()).round(2)
    print(f"  {nv}: media del dominio · rezago 1 por corte {[round(ac(dom, consec, k), 2) for k in range(3)]} · todos {ac(dom, consec):+.2f} "
          f"({len(consec)} pares) · rezago 2 {ac(dom, consec2):+.2f} · EOF1-3 (var {ev.tolist()}) rezago 1 "
          f"{[round(ac(pcs[:, i], consec), 2) for i in range(3)]}", flush=True)

# sonda ridge: historia del GFS de días previos (EMA, vidas medias 1, 3 y 7 días) → error de gran escala, fuera de muestra
X = d.X.astype(np.float64)                                          # (n, 17, 13, 4): RH, T, U, V
xm = X.mean((1, 2))
dd = pd.DatetimeIndex(d.times).normalize()
df = pd.DataFrame(xm, columns=VARS); df["dia"] = dd
agg = df.groupby("dia").agg(T_media=("T", "mean"), T_amp=("T", lambda s: s.max() - s.min()), RH_media=("RH", "mean"),
                            RH_min=("RH", "min"), U_media=("U", "mean"), V_media=("V", "mean"))
Tc = df.groupby("dia")["T"].mean() - 273.15 if df["T"].mean() > 200 else df.groupby("dia")["T"].mean()
agg["e"] = agg["RH_media"] / 100 * 6.112 * np.exp(17.67 * Tc / (Tc + 243.5))
cal = pd.date_range(agg.index.min(), agg.index.max(), freq="D")
A_ = agg.reindex(cal).ffill().values                                # días faltantes: se arrastra el último
feats = []
for hl in (1, 3, 7):
    a = 1 - 0.5 ** (1 / hl); ema = np.zeros_like(A_); ema[0] = A_[0]
    for j in range(1, len(A_)):
        ema[j] = a * A_[j - 1] + (1 - a) * ema[j - 1]               # solo días ANTERIORES
    feats.append(ema)
F_dia = pd.DataFrame(np.concatenate(feats, 1), index=cal)
Fo = F_dia.reindex(dias).values                                     # (351, 21)
Hh = np.eye(24)[hr][:, ::3]                                         # 8 horas evaluadas
coef = (np.array([0.3278, 0.3762, 0.5644, 0.6598]) * np.array([0.703, 0.552, 0.493, 0.506]) / 8)   # Opus: ΔS por fracción de MSE grueso
for lam in (10.0, 100.0, 1000.0):
    pred = np.zeros_like(Ef)
    for k in range(3):
        tr, te = fid != k, fid == k
        mu, sd = Fo[tr].mean(0), Fo[tr].std(0) + 1e-9
        Z = np.column_stack([(Fo - mu) / sd, Hh])
        ym = Ef[tr].reshape(tr.sum(), -1).mean(0)
        W = np.linalg.solve(Z[tr].T @ Z[tr] + lam * np.eye(Z.shape[1]), Z[tr].T @ (Ef[tr].reshape(tr.sum(), -1) - ym))
        pred[te] = (Z[te] @ W + ym).reshape(te.sum(), -1, 4)
    e_k = 1 - ((Ef - pred) ** 2).sum((0, 1)) / (Ef ** 2).sum((0, 1))
    # control: solo la hora (sin memoria) — cuánto explica la media por hora fuera de muestra
    pc = np.zeros_like(Ef)
    for k in range(3):
        tr, te = fid != k, fid == k
        for h in range(0, 24, 3):
            pc[te & (hr == h)] = Ef[tr & (hr == h)].mean(0)
    e0 = 1 - ((Ef - pc) ** 2).sum((0, 1)) / (Ef ** 2).sum((0, 1))
    print(f"  sonda ridge λ={lam:g}: fracción del MSE grueso explicada fuera de muestra (RH,T,U,V) {np.round(e_k, 3).tolist()} "
          f"→ proyección ΔS {float(coef @ np.clip(e_k, 0, None)):+.4f} · control solo hora {np.round(e0, 3).tolist()}", flush=True)

print("\n  correlación del error de gran escala entre horas del mismo día (media de celdas; sin la media por celda y hora):", flush=True)
HS = [3, 6, 9, 12, 15, 18, 21]
for v, nv in enumerate(VARS):
    M = {}
    for h in HS:
        s = pd.DataFrame(Ef[hr == h, :, v], index=dias[hr == h]); M[h] = s - s.mean()
    mat = np.full((len(HS), len(HS)), np.nan)
    for i, h1 in enumerate(HS):
        for j, h2 in enumerate(HS):
            com = M[h1].index.intersection(M[h2].index)
            a, b = M[h1].loc[com].values.ravel(), M[h2].loc[com].values.ravel()
            mat[i, j] = np.corrcoef(a, b)[0, 1]
    print(f"    {nv}: 03→06 {mat[0, 1]:.2f} · 12→15 {mat[3, 4]:.2f} · 15→18 {mat[4, 5]:.2f} · 18→21 {mat[5, 6]:.2f} · 12→21 {mat[3, 6]:.2f} · "
          f"03→21 {mat[0, 6]:.2f}", flush=True)

# ---------------------------------------------------------------- 3. α por grupo de horas en la gran escala combinada
print("\n==================== 3. α por grupo de horas (red de etapa 1 vs ensamble), honesto", flush=True)
B1d = os.path.join(ARTIFACTS, "b1")
gr_ = lambda A, b: A.astype(np.float64).reshape(len(A), NR // b, b, NC // b, b, 4).mean((2, 4))
cv = {b: gr_(d.Y, b)[OOF] for b in (5, 7)}
ens = {5: np.load(os.path.join(B1d, "etapa1_final_liviano_enc.npz")), 7: np.load(os.path.join(B1d, "etapa1_final_liviano_enc_b7.npz"))}
red = {5: np.load(os.path.join(B1d, "etapa1_dp.npz")), 7: np.load(os.path.join(B1d, "etapa1_dp_b7.npz"))}
hr_t = d.times[TEST].hour.values
sc = lambda p, y: 1 - (np.sqrt(((p - y) ** 2).reshape(-1, 4).mean(0)) / C).mean()


def alfa(r_, n_, y_):
    return np.clip([((y_[..., v] - r_[..., v]) * (n_[..., v] - r_[..., v])).sum() / (((n_[..., v] - r_[..., v]) ** 2).sum() + 1e-12)
                    for v in range(4)], 0, 1)


GRUPOS = {"global": [list(range(0, 24, 3))], "3 grupos": [[0], [3, 6, 9], [12, 15, 18, 21]], "por hora": [[h] for h in range(0, 24, 3)]}
mixes = {}
for nombre, grupos in GRUPOS.items():
    out = {}
    for b in (5, 7):
        ro, no, y = ens[b]["oof"].astype(np.float64), red[b]["oof"].astype(np.float64), cv[b]
        rt, nt = ens[b]["test"].astype(np.float64), red[b]["test"].astype(np.float64)
        mo, mt = np.empty_like(ro), np.empty_like(rt)
        for g in grupos:
            mg, mgt = np.isin(hr, g), np.isin(hr_t, g)
            for k in range(3):
                a = alfa(ro[mg & (fid != k)], no[mg & (fid != k)], y[mg & (fid != k)])
                sel = mg & (fid == k); mo[sel] = ro[sel] + a * (no[sel] - ro[sel])
            a = alfa(ro[mg], no[mg], y[mg]); mt[mgt] = rt[mgt] + a * (nt[mgt] - rt[mgt])
        mo[..., 0] = np.clip(mo[..., 0], 0, 100); mt[..., 0] = np.clip(mt[..., 0], 0, 100)
        out[b] = (mo, mt)
    mixes[nombre] = out
    print(f"  {nombre:9s}: gran escala 15 km {sc(out[5][0], cv[5]):.4f} (cortes {[round(sc(out[5][0][fid == k], cv[5][fid == k]), 4) for k in range(3)]}) · "
          f"21 km {sc(out[7][0], cv[7]):.4f}", flush=True)

bo, bt = np.load(os.path.join(B1d, "base_liviano_enc_oof.npy")), np.load(os.path.join(B1d, "base_final_liviano_enc_test.npy"))


def proxy(mo, mt):
    lo, lt = lineal_sobre(mo, mt)
    return mezcla([bo, lo], [bt, lt])[0]


pv = proxy(ens[5]["oof"], ens[5]["test"])
pn = {n: proxy(*mixes[n][5]) for n in mixes}
s0 = score(pv, Y)[0]
print(f"  proxy (base + B1 lineal, mezcla honesta): etapa 1 vieja {s0:.4f}", flush=True)
for n, p in pn.items():
    print(f"    {n:9s}: {score(p, Y)[0]:.4f} · vs vieja {score(p, Y)[0] - s0:+.4f} · vs global {score(p, Y)[0] - score(pn['global'], Y)[0]:+.4f} · "
          f"por corte vs global {[round(score(p[fid == k], Y[fid == k])[0] - score(pn['global'][fid == k], Y[fid == k])[0], 4) for k in range(3)]}",
          flush=True)
print("  (calibración: el salto vieja → global del proxy corresponde a +0.0048 en la final de A')", flush=True)
print("\nlisto", flush=True)
