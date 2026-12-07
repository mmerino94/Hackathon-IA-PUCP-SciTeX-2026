"""28 nov (meta 0.53): variantes del B1 lineal (gran escala 15 km → 3 km) dentro de P1 = promedio de A''' y A5 + B'.

  G    global (lo actual, ridge λ = 100)
  L    ponderado por antigüedad, w = exp(−edad/60 días)                 (P1L: público 0.52362)
  H    un mapa por hora UTC (filas h ± 1) contraído hacia el global, λ_h = 3000   (scripts/diag_b1hora.py)
  LH   las dos cosas
  +T   además la pieza temporal (gran escala en t−3, t, t+3; λ = 300), si se pide con el argumento T
Corre en Modal (CPU): modal run scripts/modal_b1.py --script "eval_b1lin.py [T]"; arma _ultimo/ens_lin_*.csv.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np

_src = open(os.path.join(os.path.dirname(__file__), "eval_23dp.py")).read()
exec(_src.split("res = {")[0])

CON_T = "T" in sys.argv[1:]
UW = "UW" in sys.argv[1:]          # U-Net de B1 con peso por antigüedad (tanda rw: b1fbw_* sobre mixfisb y mixfisz)
SOLO = next((x.split("=")[1].split(",") for x in sys.argv[1:] if x.startswith("VAR=")), None)
UNX = next((x.split("=")[1] for x in sys.argv[1:] if x.startswith("UNX=")), None)   # U-Net extra (prefijo)
HORA = d.times.hour.values
F3 = np.column_stack([CO, CO[lag[-3]], CO[lag[3]]])


def ajusta(F, filas, lam, tau=None, lam_h=None):
    """Ridge como rfit (ultimo_intento.py); con tau, pesos exp(−edad/tau); con lam_h, un mapa por hora contraído."""
    w = np.ones(len(filas))
    if tau:
        edad = ((d.times[filas].max() - d.times[filas]) / np.timedelta64(1, "h")).values / 24.0
        w = np.exp(-edad / tau); w = w / w.mean()
    mu, sd = F[filas].mean(0), F[filas].std(0) + 1e-9
    Z = np.column_stack([(F[filas] - mu) / sd, H[filas] * 3]); Yt = Yf[filas]
    ym = (w[:, None] * Yt).sum(0) / w.sum(); Zw = Z * w[:, None]
    W = np.linalg.solve(Z.T @ Zw + lam * np.eye(Z.shape[1]), Zw.T @ (Yt - ym))
    if not lam_h:
        return mu, sd, ym, {e: W for e in range(0, 24, 3)}
    Bh = {}; hf = HORA[filas]
    for e in range(0, 24, 3):
        m = np.isin(hf, [(e - 1) % 24, e, (e + 1) % 24])
        Bh[e] = W + np.linalg.solve(Z[m].T @ Zw[m] + lam_h * np.eye(Z.shape[1]), Zw[m].T @ (Yt[m] - ym - Z[m] @ W))
    return mu, sd, ym, Bh


def predice(fit, F, filas_h):
    mu, sd, ym, Bh = fit
    Z = np.column_stack([(F - mu) / sd, H[filas_h] * 3]); hh = HORA[filas_h]; out = np.empty((len(F), Yf.shape[1]))
    for e, B_ in Bh.items():
        m = hh == e
        out[m] = Z[m] @ B_ + ym
    p = out.reshape(-1, P, 4); p[..., 0] = np.clip(p[..., 0], 0, 100)
    return p.astype(np.float32)


def lineal(Fo, Ft, Ftr, lam, **kw):
    lo_ = np.empty((len(OOF), P, 4), np.float32)
    for k in range(3):
        tr, va = fold_masks(d, k); tr = np.where(tr[: d.n_tr])[0]; mva = np.isin(OOF, np.where(va)[0])
        lo_[mva] = predice(ajusta(Ftr, tr, lam, **kw), Fo[mva], OOF[mva])
    return lo_, predice(ajusta(Ftr, np.arange(d.n_tr), lam, **kw), Ft, TEST)


VAR = {"G": {}, "L": {"tau": 60.0}, "H": {"lam_h": 3000.0}, "LH": {"tau": 60.0, "lam_h": 3000.0}}
if SOLO:
    VAR = {k: v for k, v in VAR.items() if k in SOLO or k == "G"}


def piezas(cl, pr):
    Ev = np.load(os.path.join(B1, f"etapa1_{cl}.npz"))
    eo, et = Ev["oof"].astype(np.float64).reshape(len(OOF), -1), Ev["test"].astype(np.float64).reshape(len(TEST), -1)
    r_, b_ = par(f"{pr}_r2_{cl}", f"{pr}_r2_s345_{cl}"), par(f"{pr}_r2_b7_{cl}", f"{pr}_r2_b7_s345_{cl}")
    out = {}
    for v, kw in VAR.items():
        lo, lt = lineal(eo, et, CO, 100, **kw)
        po, pt = [lo, r_[0], b_[0]], [lt, r_[1], b_[1]]
        if CON_T:
            Fo3 = np.column_stack([eo, eo[VO[-3]], eo[VO[3]]]); Ft3 = np.column_stack([et, et[VT[-3]], et[VT[3]]])
            l3o, l3t = lineal(Fo3, Ft3, F3, 300, **kw)
            po, pt = po + [l3o], pt + [l3t]
        if UNX:   # U-Net de otra tanda como piezas extra (mismas grandes escalas)
            rx, bx = par(f"{UNX}_r2_{cl}", f"{UNX}_r2_s345_{cl}"), par(f"{UNX}_r2_b7_{cl}", f"{UNX}_r2_b7_s345_{cl}")
            po, pt = po + [rx[0], bx[0]], pt + [rx[1], bx[1]]
        print(f"  {cl} {v}: B1 lineal solo {score(lo, Y)[0]:.4f}", flush=True)
        out[v] = (po, pt)
    return out


def arma(po, pt, con_b=False):
    return mezcla([blo] + po + (list(Bp[0]) if con_b else []), [blt] + pt + (list(Bp[1]) if con_b else []))[:2]


p3 = piezas("mixfisz", "b1fbw" if UW else "b1fz"); p5 = piezas("mixfisb", "b1fbw" if UW else "b1fb")
V = {}
for v in VAR:
    V[f"A'''{v}"] = arma(*p3[v]); V[f"A5{v}+B'"] = arma(*p5[v], True)
    V[f"P1{v}"] = tuple((V[f"A'''{v}"][i].astype(np.float64) + V[f"A5{v}+B'"][i].astype(np.float64)) / 2 for i in range(2))
# mezclas cruzadas: A''' con el lineal global y A5 + B' con cada variante
for v in [x for x in ("L", "H", "LH") if x in VAR]:
    V[f"P1 A'''G y A5{v}+B'"] = tuple((V["A'''G"][i].astype(np.float64) + V[f"A5{v}+B'"][i].astype(np.float64)) / 2 for i in range(2))
print(f"\nCV honesto (8 decimales){' · con la pieza temporal' if CON_T else ''}:", flush=True)
for n_, (ho, _) in V.items():
    print(f"  {n_:22s} CV {score(ho, Y)[0]:.8f} · cortes {[round(score(ho[fid == k], Y[fid == k])[0], 6) for k in range(3)]}", flush=True)
print("", flush=True)
for n_ in V:
    if n_.startswith("P1") and n_ != "P1G":
        rep(f"{n_} contra P1G", V[n_][0], V["P1G"][0])
for v in [x for x in ("H", "LH") if x in VAR]:
    rep(f"A'''{v} contra A'''G", V[f"A'''{v}"][0], V["A'''G"][0]); rep(f"A5{v}+B' contra A5G+B'", V[f"A5{v}+B'"][0], V["A5G+B'"][0])
suf = ("_T" if CON_T else "") + ("_UW" if UW else "") + (f"_{UNX}" if UNX else "")
for n_ in V:
    if n_.startswith("P1"):
        csv(V[n_][1], "ens_lin_" + n_.replace("'", "p").replace("+", "mas").replace(" ", "_") + suf + ".csv")
print("\nlisto", flush=True)
