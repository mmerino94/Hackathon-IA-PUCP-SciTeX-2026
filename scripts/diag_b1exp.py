"""28 nov · ronda 5, Fable B.2 y C.1 #1: B1 lineal más expresivo con la misma contracción (CPU).

Base: B1 lineal por hora (contracción λ_h = 3000 hacia el global λ = 100). Correcciones ajustadas sobre su residuo:
  a  asimetría: |puntaje| de los 12 primeros modos de la gran escala de cada variable (48 rasgos), ridge λ_a
  b  mapa por grupo discreto contraído hacia el mapa por hora: sector del viento medio del dominio (4) o día/noche × sector (8)
Además, pieza temporal sola: gran escala en t−3, t, t+3 contra t−6 … t+6 (ridge λ = 300).
Oráculo (gran escala verdadera) y con la gran escala de A5 (etapa1_mixfisb.npz). Compuerta de Fable: oráculo ≥ +0.0010 en
los 3 cortes y con A5 ≥ +0.0005.
Corre en Modal (CPU): modal run scripts/modal_b1.py --script diag_b1exp.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
import pandas as pd

from hackathon.data import ARTIFACTS, EVAL_HOURS, OFICIAL, fold_masks, load, oof_rows, shift_idx

d = load(); ntr = d.n_tr; HR = d.times.hour.values; C = np.asarray(OFICIAL)
OOF = oof_rows(d); pos = {r: i for i, r in enumerate(OOF)}
Yf = d.Y.astype(np.float64).reshape(ntr, -1)
CO = d.Y.astype(np.float64).reshape(ntr, 14, 5, 7, 5, 4).mean((2, 4)).reshape(ntr, -1)
E5 = np.load(os.path.join(ARTIFACTS, "b1", "etapa1_mixfisb.npz"))["oof"].astype(np.float64).reshape(len(OOF), -1)
H = np.eye(24)[HR]
sc = lambda p, y: 1 - (np.sqrt(((p - y) ** 2).reshape(-1, 4).mean(0)) / C).mean()
DIA = np.isin(HR, [12, 15, 18, 21])                     # 07–16 h local (UTC−5)


def sector(F):
    G = F.reshape(len(F), 14, 7, 4); u, v = G[..., 2].mean((1, 2)), G[..., 3].mean((1, 2))
    return (np.floor((np.arctan2(v, u) + np.pi) / (2 * np.pi) * 4).astype(int) % 4)


def ajuste_hora(F, fl):
    mu, sd = F[fl].mean(0), F[fl].std(0) + 1e-9
    Z = np.column_stack([(F[fl] - mu) / sd, H[fl] * 3]); ym = Yf[fl].mean(0)
    W = np.linalg.solve(Z.T @ Z + 100 * np.eye(Z.shape[1]), Z.T @ (Yf[fl] - ym)); Bh = {}
    for e in EVAL_HOURS:
        m = np.isin(HR[fl], [(e - 1) % 24, e, (e + 1) % 24]); Zh = Z[m]
        Bh[e] = W + np.linalg.solve(Zh.T @ Zh + 3000 * np.eye(Z.shape[1]), Zh.T @ (Yf[fl][m] - ym - Zh @ W))
    return mu, sd, ym, Bh


def pred_hora(fit, F, filas, horas):
    mu, sd, ym, Bh = fit; Z = np.column_stack([(F - mu) / sd, H[filas] * 3]); out = np.empty((len(F), Yf.shape[1]))
    for e in EVAL_HOURS:
        m = horas == e
        if m.any():
            out[m] = Z[m] @ Bh[e] + ym
    return out, Z


def ridge(Z, R, lam):
    return np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ R)


res = {}
def anota(clave, k, valor):
    res.setdefault(clave, [None] * 3)[k] = valor


for k in range(3):
    tr, va = fold_masks(d, k); fl = np.where(tr[:ntr])[0]
    ev = np.where(va[:ntr] & np.isin(HR[:ntr], EVAL_HOURS))[0]; e5 = E5[[pos[r] for r in ev]]
    fl8 = fl[np.isin(HR[fl], EVAL_HOURS)]                                      # filas de train en las 8 horas
    fit = ajuste_hora(CO, fl)
    btr, Ztr = pred_hora(fit, CO[fl8], fl8, HR[fl8]); Rtr = Yf[fl8] - btr
    for nom, Fev in (("oráculo", CO[ev]), ("A5", e5)):
        bev, Zev = pred_hora(fit, Fev, ev, HR[ev]); anota(f"{nom} · por hora (base)", k, sc(bev, Yf[ev]))
        # a: asimetría
        mu_m, comps = [], []
        for v in range(4):
            A = CO[fl8].reshape(len(fl8), 98, 4)[..., v]; m_ = A.mean(0); _, _, vt = np.linalg.svd(A - m_, full_matrices=False)
            mu_m.append(m_); comps.append(vt[:12])
        def rasgos(F):
            G = F.reshape(len(F), 98, 4)
            return np.column_stack([np.abs((G[..., v] - mu_m[v]) @ comps[v].T) for v in range(4)])
        Atr = rasgos(CO[fl8]); am, asd = Atr.mean(0), Atr.std(0) + 1e-9; Atr = (Atr - am) / asd
        Aev = (rasgos(Fev) - am) / asd; rm = Rtr.mean(0)
        for lam in (1000.0, 3000.0, 10000.0):
            Ba = ridge(Atr, Rtr - rm, lam); anota(f"{nom} · a asimetría λ={lam:g}", k, sc(bev + Aev @ Ba + rm, Yf[ev]))
        # b: grupos discretos contraídos hacia el mapa por hora
        gtr, gev = sector(CO[fl8]), sector(Fev)
        for gnom, Gtr, Gev in (("sector", gtr, gev), ("día/noche × sector", gtr + 4 * DIA[fl8], gev + 4 * DIA[ev])):
            for lam in (3000.0, 10000.0):
                corr = np.zeros_like(bev)
                for g in np.unique(Gev):
                    a, b = Gtr == g, Gev == g
                    if a.sum() >= 30:
                        corr[b] = Zev[b] @ ridge(Ztr[a], Rtr[a], lam)
                anota(f"{nom} · b {gnom} λ={lam:g}", k, sc(bev + corr, Yf[ev]))
    # pieza temporal sola: ±3 contra ±6
    times_ev = d.times[ev]; s_oof = pd.Series(np.arange(len(OOF)), index=d.times[OOF])
    for lags, nomt in (((-3, 3), "t±3"), ((-6, -3, 3, 6), "t±6")):
        Ftr = np.column_stack([CO] + [CO[shift_idx(d.times, h, ntr)[:ntr]] for h in lags])
        mu, sd = Ftr[fl].mean(0), Ftr[fl].std(0) + 1e-9; ym = Yf[fl].mean(0)
        Z = np.column_stack([(Ftr[fl] - mu) / sd, H[fl] * 3]); B = np.linalg.solve(Z.T @ Z + 300 * np.eye(Z.shape[1]), Z.T @ (Yf[fl] - ym))
        for nom, base_ev in (("oráculo", None), ("A5", e5)):
            if base_ev is None:
                Fe = Ftr[ev]
            else:
                cols = [e5]
                for h in lags:
                    vi = s_oof.reindex(times_ev + pd.Timedelta(hours=h)).values
                    cols.append(np.where(np.isnan(vi)[:, None], e5, E5[np.nan_to_num(vi).astype(int)]))
                Fe = np.column_stack(cols)
            p = np.column_stack([(Fe - mu) / sd, H[ev] * 3]) @ B + ym
            anota(f"{nom} · temporal {nomt}", k, sc(p, Yf[ev]))
    print(f"corte {k} listo", flush=True)

for nom in ("oráculo", "A5"):
    print(f"\n{nom}:", flush=True)
    g = np.array(res[f"{nom} · por hora (base)"])
    for clave, v in res.items():
        if clave.startswith(nom):
            v = np.array(v); txt = f"Δ {np.round(v - g, 4).tolist()} (media {(v - g).mean():+.4f})" if "temporal" not in clave else ""
            print(f"  {clave[len(nom) + 3:]:34s} cortes {np.round(v, 4).tolist()} · media {v.mean():.4f} {txt}", flush=True)
    t3, t6 = np.array(res[f"{nom} · temporal t±3"]), np.array(res[f"{nom} · temporal t±6"])
    print(f"  temporal t±6 − t±3: {np.round(t6 - t3, 4).tolist()} (media {(t6 - t3).mean():+.4f})", flush=True)
print("\nlisto", flush=True)
