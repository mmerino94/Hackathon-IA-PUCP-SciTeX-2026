"""29 nov (noche), ronda 7: ¿cuánto corregir la RH en julio–agosto usando solo la data oficial?

  A. Fable P2 · relación lenta GFS → WRF. Con bloques de 15 días del pasado (horas 03–21; medias del dominio de G = GFS
     interpolado a 3 km y W = WRF), se ajusta W − G = a + b·(G − Ḡ). Nivel esperado del WRF en un periodo:
     G_P + a + b·(G_P − Ḡ); sesgo del modelo = su media − ese nivel. Compuerta de Fable: signo correcto y error < 1 %RH en
     ≥ 3 de 4 casos (cortes 0, 1 y 2 con su pasado; test con todo el train contra el ≈ −1.7 que implica el público).
  B. Variantes con los residuos OOF, validación secuencial (corte 1 ← 0, corte 2 ← 0–1): Hydrogen P1 (ridge por hora sobre
     RH, VPD, ΔT desde 12 UTC, U y V del GFS; corrección acotada a [−0.5, 2.2]), DeepSeek P2 (ridge por hora sobre T y RH),
     Astra P2 (residuo medio ponderado por parecido de días con regresión logística; ESS y soporte).
  C. Fable P1 · σ de (sesgo medio de los días privados − el de los públicos) con la serie diaria OOF; pareja de finales.
Convención: sesgo = predicción − verdad; corrección = lo que se SUMA a la RH predicha.
Usa _ultimo/w70_oof_test.npz. Corre en Modal (CPU): modal run scripts/modal_b1.py --script diag_sesgo_rh_r7.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import pandas as pd

from hackathon.data import ARTIFACTS, load, oof_rows, test_rows
from hackathon.features import build_context
from hackathon.metrics import score

d = load(); ctx = build_context(d)
OOF, TEST = oof_rows(d), test_rows(d); ntr = d.n_tr; times = d.times; hora = times.hour.values
dia = ((times.normalize() - times[0].normalize()) / np.timedelta64(1, "D")).values.astype(int)
z = np.load(os.path.join(ARTIFACTS, "models", "_ultimo", "w70_oof_test.npz"))
Wo, Wt, Y = (z[k].astype(np.float64) for k in ("oof", "test", "y"))
fid, hr, hr_te = z["fid"], z["hr"], z["hr_te"]
assert (hora[OOF] == hr).all() and (hora[TEST] == hr_te).all()
Gm = ctx.I.mean(1, dtype=np.float64)                                   # (n, 4) medias del dominio del GFS interpolado
Wm = d.Y.reshape(ntr, -1, 4).mean(1, dtype=np.float64)                  # (ntr, 4) medias del dominio del WRF
es = lambda T: 6.112 * np.exp(17.67 * (T - 273.15) / (T - 273.15 + 243.5))
HSET = [3, 6, 9, 12, 15, 18, 21]; NV = ["RH", "T", "U", "V"]
RES = Y - Wo                                                            # verdad − predicción en el OOF
PER = {f"corte {k}": dict(rows=OOF[fid == k], loc=np.where(fid == k)[0], pred=Wo, ini=times[OOF[fid == k]].min()) for k in range(3)}
PER["test"] = dict(rows=TEST, loc=np.arange(len(TEST)), pred=Wt, ini=times[TEST].min())
SESGO_PUB = -1.7          # predicción − verdad de la RH en los días públicos, implícito en el envío de +1.2 (aproximado)
FACT = 1 / (2 * 8.17 * 25.36 * 4)                                       # score por %RH² de MSE de RH (Fable, anexo A)


# ------------------------------------------------------------------ A. relación lenta GFS → WRF (Fable P2)
def relacion(v, ini, horas, bloque=15, min_dias=5):
    idx = np.where((np.arange(len(times)) < ntr) & (times < ini) & np.isin(hora, horas))[0]
    blo = dia[idx] // bloque; G, W = [], []
    for u in np.unique(blo):
        s = idx[blo == u]
        if len(np.unique(dia[s])) >= min_dias:
            G.append(Gm[s, v].mean()); W.append(Wm[s, v].mean())
    G, W = np.array(G), np.array(W); g0 = G.mean()
    A = np.c_[np.ones_like(G), G - g0]; coef = np.linalg.lstsq(A, W - G, rcond=None)[0]
    res = (W - G) - A @ coef
    return dict(a=coef[0], b=coef[1], g0=g0, s=np.sqrt((res ** 2).sum() / max(len(G) - 2, 1)), n=len(G), G=G)


def estima(v, nombre, horas):
    P_ = PER[nombre]; rel = relacion(v, P_["ini"], horas); sel = np.isin(hora[P_["rows"]], horas)
    G_P = Gm[P_["rows"][sel], v].mean(); M_P = P_["pred"][P_["loc"][sel], :, v].mean()
    esperado = G_P + rel["a"] + rel["b"] * (G_P - rel["g0"]); sesgo = M_P - esperado
    ee = rel["s"] * np.sqrt(1 + 1 / rel["n"] + (G_P - rel["g0"]) ** 2 / max(((rel["G"] - rel["g0"]) ** 2).sum(), 1e-9))
    real = -RES[P_["loc"][sel], :, v].mean() if nombre != "test" else (SESGO_PUB if v == 0 else np.nan)
    return dict(sesgo=sesgo, ee=ee, real=real, rel=rel, G_P=G_P, M_P=M_P)


encoger = lambda s, ee: s * s ** 2 / (s ** 2 + ee ** 2)
print("A · relación lenta GFS → WRF (horas 03–21, bloques de 15 días del pasado)", flush=True)
EST = {}
for v in range(4):
    print(f"  {NV[v]}:", flush=True)
    ok = 0
    for nombre in PER:
        e = estima(v, nombre, HSET); EST[(v, nombre)] = e; r = e["rel"]
        bien = (np.sign(e["sesgo"]) == np.sign(e["real"])) and abs(e["sesgo"] - e["real"]) < (1.0 if v == 0 else 0.1)
        ok += bool(bien) if not np.isnan(e["real"]) else 0
        print(f"    {nombre:8s} bloques {r['n']:2d} · b {r['b']:+.3f} · GFS del periodo {e['G_P']:.2f} · sesgo estimado {e['sesgo']:+.3f} ± {e['ee']:.3f}"
              f" · real {e['real']:+.3f}{' ✓' if bien else ''}", flush=True)
    if v == 0:
        print(f"    compuerta de Fable (signo y error < 1 %RH en ≥ 3 de 4): {ok} de 4 → {'PASA' if ok >= 3 else 'no pasa'}", flush=True)

print("\n  RH por hora (una relación por hora): sesgo estimado y real por caso", flush=True)
EST_H = {}
for nombre in PER:
    eh = {h: estima(0, nombre, [h]) for h in HSET}; EST_H[nombre] = eh
    print(f"    {nombre:8s} estimado {[round(eh[h]['sesgo'], 2) for h in HSET]} · real {[round(eh[h]['real'], 2) for h in HSET] if nombre != 'test' else '—'}", flush=True)


def aplica(base, horas_filas, corr):
    out = base.copy()
    if isinstance(corr, dict):
        for h, c in corr.items():
            out[horas_filas == h, :, 0] += c
    elif np.ndim(corr) == 1:
        out[..., 0] += corr[:, None]
    else:
        out[..., 0] += corr
    out[..., 0] = np.clip(out[..., 0], 0, 100)
    return out


def dsc(k, corr):
    m = fid == k
    return score(aplica(Wo[m], hr[m], corr), Y[m])[0] - score(Wo[m], Y[m])[0]


nk = np.array([(fid == k).sum() for k in range(3)])
print("\n  Δ score de RH por corte con la corrección de cada periodo estimada SOLO con su pasado (cortes 0, 1, 2 · media):", flush=True)
VAR_A = {"relación lenta, entera, todas las horas": lambda k: -EST[(0, f"corte {k}")]["sesgo"],
         "relación lenta, entera, sin 00 UTC": lambda k: {h: -EST[(0, f"corte {k}")]["sesgo"] for h in HSET},
         "relación lenta, encogida": lambda k: -encoger(EST[(0, f"corte {k}")]["sesgo"], EST[(0, f"corte {k}")]["ee"]),
         "relación lenta por hora, sin 00 UTC": lambda k: {h: -EST_H[f"corte {k}"][h]["sesgo"] for h in HSET},
         "referencia +1.2 fijo": lambda k: 1.2,
         "oráculo: el sesgo real del corte": lambda k: -EST[(0, f"corte {k}")]["real"]}
for n_, f in VAR_A.items():
    r = [dsc(k, f(k)) for k in range(3)]
    print(f"    {n_:42s} {r[0]:+.5f} · {r[1]:+.5f} · {r[2]:+.5f} · media {np.dot(r, nk) / nk.sum():+.5f}", flush=True)
et = EST[(0, "test")]
print(f"\n  test (todo el train): sesgo estimado {et['sesgo']:+.2f} ± {et['ee']:.2f} → corrección {-et['sesgo']:+.2f} "
      f"(encogida {-encoger(et['sesgo'], et['ee']):+.2f}); el público implica ≈ {-SESGO_PUB:+.1f}", flush=True)

# ------------------------------------------------------------------ B. variantes con residuos OOF (secuencial)
pos = pd.Series(np.arange(len(times)), index=times)


def rasgos(rows):
    Ii = ctx.I[rows].astype(np.float64)
    rh, T, U, V = (Ii[..., k].mean(1) for k in range(4))
    vpd = (es(Ii[..., 1]) * (1 - np.clip(Ii[..., 0], 0, 100) / 100)).mean(1)
    r12 = pos.reindex(times[rows].normalize() + pd.Timedelta(hours=12)).values
    T12 = np.where(np.isnan(r12), T, Gm[np.nan_to_num(r12).astype(int), 1])
    return dict(RH=rh, T=T, U=U, V=V, VPD=vpd, dT=T - T12)


F_OOF, F_TE = rasgos(OOF), rasgos(TEST)
e_row = RES[..., 0].mean(1)                                             # residuo de RH (verdad − predicción) por fila


def ridge_hora(cols, lam, fit_loc, tgt_F, tgt_hr, clip=None):
    out = np.zeros(len(tgt_hr))
    for h in range(0, 24, 3):
        mf = fit_loc[hr[fit_loc] == h]; mt = tgt_hr == h
        if not mt.any() or len(mf) < 3:
            continue
        Xf = np.column_stack([F_OOF[c][mf] for c in cols]); Xt = np.column_stack([tgt_F[c][mt] for c in cols])
        mu, sd = Xf.mean(0), Xf.std(0) + 1e-9; Zf = (Xf - mu) / sd; ym = e_row[mf].mean()
        beta = np.linalg.solve(Zf.T @ Zf + lam * np.eye(Zf.shape[1]), Zf.T @ (e_row[mf] - ym))
        out[mt] = ym + ((Xt - mu) / sd) @ beta
    return np.clip(out, *clip) if clip else out


def resumen(F, rows):
    df = pd.DataFrame({"d": times[rows].normalize(), "RH": F["RH"], "T": F["T"], "U": F["U"], "V": F["V"]})
    g = df.groupby("d")
    return pd.DataFrame({"RH": g.RH.mean(), "amp": g["T"].max() - g["T"].min(), "U": g.U.mean(), "V": g.V.mean()})


def logistica(X, y, w, lam=1.0, it=50):
    Xb = np.c_[np.ones(len(X)), X]; beta = np.zeros(Xb.shape[1])
    for _ in range(it):
        p = 1 / (1 + np.exp(-Xb @ beta)); g = Xb.T @ (w * (p - y)) + lam * np.r_[0, beta[1:]]
        Hs = (Xb * (w * p * (1 - p))[:, None]).T @ Xb + lam * np.diag(np.r_[0, np.ones(len(beta) - 1)])
        beta -= np.linalg.solve(Hs, g)
    return beta


def astra(fit_loc, tgt_F, tgt_rows):
    S_s = resumen({c: F_OOF[c][fit_loc] for c in F_OOF}, OOF[fit_loc]); S_t = resumen(tgt_F, tgt_rows)
    mu, sd = S_s.values.mean(0), S_s.values.std(0) + 1e-9
    Xs, Xt = (S_s.values - mu) / sd, (S_t.values - mu) / sd
    X = np.r_[Xs, Xt]; yb = np.r_[np.zeros(len(Xs)), np.ones(len(Xt))]
    wb = np.r_[np.full(len(Xs), 0.5 / len(Xs)), np.full(len(Xt), 0.5 / len(Xt))] * len(X)
    beta = logistica(X, yb, wb); p = 1 / (1 + np.exp(-np.c_[np.ones(len(Xs)), Xs] @ beta))
    w = np.clip(p / (1 - p), 0.25, 4.0)
    dias = times[OOF[fit_loc]].normalize(); sr = pd.Series(e_row[fit_loc]).groupby(dias.values).agg(["sum", "count"])
    sr = sr.reindex(S_s.index)
    delta = float(np.clip((w * sr["sum"].values).sum() / (w * sr["count"].values).sum(), -2.4, 2.4))
    ess = w.sum() ** 2 / (w ** 2).sum()
    dss = np.sqrt(((Xs[:, None] - Xs[None]) ** 2).sum(-1)); np.fill_diagonal(dss, np.inf)
    p95 = np.percentile(dss.min(1), 95); dts = np.sqrt(((Xt[:, None] - Xs[None]) ** 2).sum(-1)).min(1)
    return delta, ess, float((dts <= p95).mean()), len(Xs)


print("\nB · variantes con residuos OOF (corte 1 ← corte 0 · corte 2 ← cortes 0–1 · media) y lo que darían en el test", flush=True)
VAR_B = {"media de los cortes anteriores": None,
         "Hydrogen: ridge por hora (RH, VPD, ΔT, U, V), λ = 50": (["RH", "VPD", "dT", "U", "V"], 50.0, (-0.5, 2.2)),
         "Hydrogen: ridge por hora, λ = 200": (["RH", "VPD", "dT", "U", "V"], 200.0, (-0.5, 2.2)),
         "DeepSeek: ridge por hora (T, RH), λ = 50": (["T", "RH"], 50.0, None),
         "Astra: residuo ponderado por parecido de días": "astra"}
for n_, cfg in VAR_B.items():
    r, txt = [], ""
    for k, past in ((1, [0]), (2, [0, 1])):
        fit_loc = np.where(np.isin(fid, past))[0]; m = fid == k
        if cfg is None:
            c = e_row[fit_loc].mean()
        elif cfg == "astra":
            c, ess, sop, ns = astra(fit_loc, {cc: F_OOF[cc][m] for cc in F_OOF}, OOF[m]); txt += f" [δ {c:+.2f}, ESS {ess:.1f}/{ns}, soporte {sop:.0%}]"
        else:
            c = ridge_hora(cfg[0], cfg[1], fit_loc, {cc: F_OOF[cc][m] for cc in F_OOF}, hr[m], cfg[2])
        r.append(dsc(k, c))
    fit_all = np.arange(len(OOF))
    if cfg is None:
        ct = e_row.mean(); xt = ""
    elif cfg == "astra":
        ct, ess, sop, ns = astra(fit_all, F_TE, TEST); xt = f" (ESS {ess:.1f}/{ns}, soporte {sop:.0%})"
    else:
        ct = float(ridge_hora(cfg[0], cfg[1], fit_all, F_TE, hr_te, cfg[2]).mean()); xt = ""
    print(f"    {n_:52s} {r[0]:+.5f} · {r[1]:+.5f} · media {np.dot(r, nk[1:]) / nk[1:].sum():+.5f} · test {ct:+.2f}{xt}{txt}", flush=True)

# ------------------------------------------------------------------ C. σ y pareja de finales (Fable P1)
dias_oof = times[OOF].normalize()
sd_dia = pd.Series(-e_row).groupby(dias_oof.values).mean()               # sesgo diario (predicción − verdad)
x = sd_dia.values; rng = np.random.default_rng(0); n = 33
difs, difs_fijo = [], []
for ini in range(0, len(x) - n + 1):
    v_ = x[ini:ini + n]; difs_fijo.append(v_[10:].mean() - v_[:10].mean())
    for _ in range(3000):
        p_ = rng.permutation(n); difs.append(v_[p_[10:]].mean() - v_[p_[:10]].mean())
sig_azar, sig_fijo = float(np.std(difs)), float(np.sqrt(np.mean(np.square(difs_fijo))))
print(f"\nC · serie diaria del sesgo de RH en el OOF: {len(x)} días, media {x.mean():+.2f}, desvío diario {x.std():.2f}, "
      f"autocorrelación (1 día) {np.corrcoef(x[:-1], x[1:])[0, 1]:.2f}", flush=True)
print(f"    σ (privado − público), días públicos al azar: {sig_azar:.2f} · si el público fueran los primeros 10 días: {sig_fijo:.2f}", flush=True)


def costo(c1, c2, mu, sig, n_=40001):
    b = mu + sig * np.linspace(-6, 6, n_); w = np.exp(-0.5 * ((b - mu) / sig) ** 2); w /= w.sum()
    return float((w * np.minimum((b + c1) ** 2, (b + c2) ** 2)).sum())


centros = {"público (−1.7)": SESGO_PUB, "relación lenta": et["sesgo"], "promedio de ambos": (SESGO_PUB + et["sesgo"]) / 2}
for sig in sorted({round(sig_azar, 2), round(sig_fijo, 2)}):
    for nom_c, mu in centros.items():
        c1, c2 = -mu - 0.798 * sig, -mu + 0.798 * sig
        k_act, k_opt = costo(0.0, 1.2, mu, sig), costo(c1, c2, mu, sig)
        print(f"    σ {sig:.2f} · centro {nom_c:18s} ({mu:+.2f}): pareja óptima ({c1:+.2f}, {c2:+.2f}) · error extra esperado "
              f"actual (0, +1.2) {k_act:.2f} vs óptima {k_opt:.2f} → {(k_act - k_opt) * FACT:+.5f} de score esperado", flush=True)
print("\nlisto", flush=True)
