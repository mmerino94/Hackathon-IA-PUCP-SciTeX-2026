"""29 nov (noche): ¿el sesgo de temporada de la RH tiene FORMA? Hoy se suma lo mismo a todos los píxeles y horas (+1.2 o +2.4).

Hipótesis: sesgo(píxel, hora, periodo) ≈ nivel(periodo) × forma(píxel, hora, RH predicha), con forma estable. Indicio: en
`diag_patron.py` el patrón espacial del sesgo de un corte resultó ANTI-correlacionado con el del siguiente cuando el nivel
cambió de signo. La forma se estima como la sensibilidad de cada celda al error medio del dominio (regresión por el origen
del residuo sobre el residuo medio del instante):
  píxel   a_p = Σ_t m_t·res_{p,t} / Σ_t m_t²            (media 1 por construcción)
  hora    b_h = Σ_d m_{d,h}·M_d / Σ_d M_d²              (M_d = nivel medio del día)
  decil   por decil de la RH predicha (cerca de la saturación el sesgo tiene que ser menor)
Validación: para cada corte k, forma estimada SIN ese corte (y también solo con su pasado), nivel L_k verdadero del corte
(en el test el nivel viene de la cobertura +1.2 / +2.4). Se compara «+L_k × forma» contra «+L_k parejo».
También: cuánto ruido tendría ajustar con el público el nivel de T, U y V (σ de privado − público con la serie diaria OOF).
Usa _ultimo/w70_oof_test.npz; arma _ultimo/ens_W70T_RHforma_<variante>_<nivel>.csv si alguna forma pasa.
Corre en Modal (CPU): modal run scripts/modal_b1.py --script diag_forma_rh.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import pandas as pd

from hackathon.data import ARTIFACTS, OFICIAL, VARS, load, oof_rows, test_rows
from hackathon.metrics import score

d = load(); OOF, TEST = oof_rows(d), test_rows(d)
MD = os.path.join(ARTIFACTS, "models")
z = np.load(os.path.join(MD, "_ultimo", "w70_oof_test.npz"))
Wo, Wt, Y = (z[k].astype(np.float64) for k in ("oof", "test", "y"))
fid, hr, hr_te = z["fid"], z["hr"], z["hr_te"]
P = Wo.shape[1]; HORAS = list(range(0, 24, 3)); NV = ["RH", "T", "U", "V"]; C = np.asarray(OFICIAL, np.float64)
res = Y[..., 0] - Wo[..., 0]                              # verdad − predicción de RH (351, P)
m = res.mean(1)                                           # residuo medio del dominio por instante
dia = pd.factorize(d.times[OOF].normalize())[0]
M = pd.Series(m).groupby(dia).transform("mean").values    # nivel medio del día, repetido por fila
rmse = np.sqrt(((Wo - Y) ** 2).reshape(-1, 4).mean(0)); FACT = 1 / (2 * rmse * C * 4)   # score por unidad² de ECM
print(f"W70 CV {score(Wo, Y)[0]:.5f} · nivel de RH por corte (verdad − predicción): "
      f"{[round(float(res[fid == k].mean()), 2) for k in range(3)]}", flush=True)


def formas(fit):
    a = (m[fit, None] * res[fit]).sum(0) / (m[fit] ** 2).sum()
    b = np.ones(24)
    for h in HORAS:
        s = fit & (hr == h); b[h] = (m[s] * M[s]).sum() / (M[s] ** 2).sum()
    p = Wo[fit][..., 0]; edges = np.quantile(p, np.linspace(0, 1, 11)[1:-1]); idx = np.digitize(p, edges).ravel()
    mm = np.broadcast_to(m[fit, None], p.shape).ravel()
    dec = np.bincount(idx, weights=mm * res[fit].ravel(), minlength=10) / np.bincount(idx, weights=mm ** 2, minlength=10)
    return dict(a=a, b=b, edges=edges, dec=dec)


def beta(F, variante, pred_rh, horas_filas, kappa=1.0):
    out = np.ones_like(pred_rh)
    if "píxel" in variante:
        out = out * F["a"][None, :]
    if "hora" in variante:
        out = out * F["b"][horas_filas][:, None]
    if "decil" in variante:
        out = out * F["dec"][np.digitize(pred_rh, F["edges"])]
    out = out / out.mean()
    return 1 + kappa * (out - 1)


def delta(k, fit, variante, kappa, mult=1.0):
    mk = fid == k; L = mult * res[mk].mean(); F = formas(fit)
    B = beta(F, variante, Wo[mk][..., 0], hr[mk], kappa)
    u, s = Wo[mk].copy(), Wo[mk].copy()
    u[..., 0] = np.clip(u[..., 0] + L, 0, 100); s[..., 0] = np.clip(s[..., 0] + L * B, 0, 100)
    return score(s, Y[mk])[0] - score(u, Y[mk])[0]


VARIANTES = ["píxel", "hora", "decil", "píxel × hora", "decil × hora", "píxel × decil", "píxel × hora × decil"]
print("\n1 · «nivel × forma» contra «nivel parejo», con el nivel verdadero de cada corte (Δ score)", flush=True)
print("    forma sin el corte evaluado: cortes 0 · 1 · 2   |   forma solo con el pasado: corte 1 ← 0 · corte 2 ← 0–1", flush=True)
RESU = {}
for v in VARIANTES:
    for kappa in (0.5, 1.0):
        loco = [delta(k, fid != k, v, kappa) for k in range(3)]
        seq = [delta(1, fid == 0, v, kappa), delta(2, fid < 2, v, kappa)]
        RESU[(v, kappa)] = (loco, seq)
        print(f"  {v:22s} × {kappa:.1f}: {loco[0]:+.5f} · {loco[1]:+.5f} · {loco[2]:+.5f}   |   {seq[0]:+.5f} · {seq[1]:+.5f}", flush=True)
print("\n    con la mitad del nivel (como +1.2 frente a un sesgo de −2.4), forma sin el corte: cortes 0 · 1 · 2", flush=True)
for v in ("píxel", "decil", "píxel × hora × decil"):
    r = [delta(k, fid != k, v, 1.0, 0.5) for k in range(3)]
    print(f"  {v:22s} × 1.0: {r[0]:+.5f} · {r[1]:+.5f} · {r[2]:+.5f}", flush=True)

Fa = formas(np.ones(len(fid), bool))
print(f"\n2 · forma con los 3 cortes: por hora {dict((h, round(float(Fa['b'][h]), 2)) for h in HORAS)}", flush=True)
print(f"    por decil de RH predicha (de seco a húmedo) {np.round(Fa['dec'], 2).tolist()} · cortes de decil {np.round(Fa['edges'], 0).tolist()}", flush=True)
print(f"    por píxel: mín {Fa['a'].min():.2f} · p10 {np.quantile(Fa['a'], 0.1):.2f} · mediana {np.median(Fa['a']):.2f} · p90 {np.quantile(Fa['a'], 0.9):.2f}"
      f" · máx {Fa['a'].max():.2f} · desvío {Fa['a'].std():.2f}", flush=True)
dem = np.asarray(d.dem, np.float64).ravel()
print(f"    correlación de la forma por píxel con la altitud: {np.corrcoef(Fa['a'], dem)[0, 1]:+.2f}", flush=True)
for v in VARIANTES:
    Bt = beta(Fa, v, Wt[..., 0], hr_te)
    print(f"    {v:22s} en el test: desvío de la forma {Bt.std():.3f} → si la forma fuera exacta, con nivel 1.7 valdría "
          f"{1.7 ** 2 * Bt.var() * FACT[0]:+.5f} sobre la corrección pareja", flush=True)

print("\n3 · ¿sirve ajustar con el público el NIVEL de las otras variables? Serie diaria del residuo medio del dominio (OOF)", flush=True)
rng = np.random.default_rng(0)
bT = np.zeros(24)
for h in HORAS:
    bT[h] = (Wo[hr == h][..., 1] - Y[hr == h][..., 1]).mean()
for v in range(4):
    r = (Y[..., v] - Wo[..., v]).mean(1) + (bT[hr] if v == 1 else 0.0)
    x = pd.Series(r).groupby(dia).mean().values; difs = []
    for ini in range(0, len(x) - 33 + 1):
        w = x[ini:ini + 33]
        for _ in range(2000):
            p_ = rng.permutation(33); difs.append(w[p_[10:]].mean() - w[p_[:10]].mean())
    sig = float(np.std(difs)); niv = [round(float(x[np.unique(dia[fid == k])].mean()), 3) for k in range(3)]
    print(f"  {NV[v]:2s} desvío diario {x.std():.3f} · σ (privado − público) {sig:.3f} · nivel por corte {niv} · "
          f"ajustar un nivel de tamaño σ que solo es ruido cuesta {sig ** 2 * FACT[v]:.5f} en el privado", flush=True)

# CSV de la mejor forma, si mejora los cortes 0 y 2 (los de nivel grande) sin el corte y el corte 2 solo con el pasado
ok = {c: r for c, r in RESU.items() if r[0][0] > 0 and r[0][2] > 0 and r[1][1] > 0}
print(f"\n4 · variantes que pasan (cortes 0 y 2 sin el corte, y corte 2 con el pasado, todos > 0): "
      f"{[(c[0], c[1]) for c in ok]}", flush=True)
if ok:
    mejor = max(ok, key=lambda c: ok[c][0][0] + ok[c][0][2] + ok[c][1][1]); v, kappa = mejor
    print(f"    elegida: {v} × {kappa}", flush=True)
    ss = pd.read_csv(os.path.join(os.path.dirname(ARTIFACTS), "data", "sample_submission.csv"), usecols=["id"])
    parts = ss["id"].str.split("_", expand=True); tt = d.times[TEST]
    tkey = pd.Series(np.arange(len(TEST)), index=tt.strftime("%Y%m%d%H"))
    ti = tkey.reindex(parts[0]).values.astype(int); px = parts[1].astype(int).values * 35 + parts[2].astype(int).values
    Bt = beta(Fa, v, Wt[..., 0], hr_te, kappa)
    base = Wt.copy(); base[..., 1] -= bT[hr_te][:, None]
    for niv in (1.198, 2.4):
        te = base.copy(); te[..., 0] = np.clip(te[..., 0] + niv * Bt, 0, 100)
        out = pd.DataFrame({"id": ss["id"]})
        for k_, vv in enumerate(VARS):
            out[vv] = te[ti, px, k_].round(3)
        assert out[VARS].notna().all().all()
        nom = f"ens_W70T_RHforma_{int(round(niv * 100))}.csv"; out.to_csv(os.path.join(MD, "_ultimo", nom), index=False)
        print(f"  → {nom} · corrección media {(niv * Bt).mean():+.3f} · mín {(niv * Bt).min():+.2f} · máx {(niv * Bt).max():+.2f}", flush=True)
print("\nlisto", flush=True)
