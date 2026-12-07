"""1 dic, ronda 8 · Astra: emulador de la evolución horaria del WRF (piloto en CPU).

Estado regional por hora: en cada bloque de 15 km (98) y cada banda de altura (2), la desviación r = bandas(WRF) − bandas(GFS
interpolado) de RH, T, U y V, dividida por las constantes de la métrica: 8 valores por bloque.
  transición  ridge común a todos los bloques, días y horas (λ = 0.1 n, columnas estandarizadas): r(h + 1) del bloque a partir
              de su r(h), la media de r(h) en los bloques vecinos, el GFS de h y de h + 1 en sus bandas, su cambio, la fase
              del día (2 armónicos), el relieve del bloque y las interacciones fase × estado. Se ajusta con pares de horas
              seguidas del WRF del train (sin cruzar las 00 UTC), solo con el pasado de cada corte.
  evolución   cada día parte de r(00) = 0 (el WRF arranca del GFS) y avanza hora a hora con SUS PROPIAS predicciones hasta las 21.
  control A   predicción directa de r(h) con el prefijo del GFS del día (rezagos 0, 1, 2, 3, 6, 9 … 21 h con máscara), la fase
              y el relieve: misma información, sin transiciones.
  control B   la transición alimentada con el WRF VERDADERO de la hora anterior (solo diagnóstico: en julio no existe).
  salida      a cada píxel de W70 se le suma α × (viento de su banda según el emulador − según W70). α único: 0.5 en el primer
              corte; después, el que minimiza el RMSE normalizado de U y V en los cortes anteriores.
Compuerta de Astra para pasar a GPU: Δ global ≥ +0.004, IC 90 % > 0 (bootstrap pareado por bloques de 3 días), ≥ 2 de 3 cortes
positivos, último corte positivo y ventaja sobre el control A.
Usa _ultimo/w70_oof_test.npz. Corre en Modal (CPU): modal run scripts/modal_b1.py --script eval_trayectoria_wrf.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd

from hackathon.data import ARTIFACTS, FOLDS, OFICIAL, P, interp_gfs, load, oof_rows
from hackathon.metrics import score
from etapa1_fisica import matriz_banda

t0 = time.time()
d = load(); OOF = oof_rows(d); ntr = d.n_tr; C = np.asarray(OFICIAL, np.float64)
z = np.load(os.path.join(ARTIFACTS, "models", "_ultimo", "w70_oof_test.npz"))
Wo, Y, fid, hr = z["oof"].astype(np.float64), z["y"].astype(np.float64), z["fid"], z["hr"]
dem = d.dem.astype(np.float64)
PM = np.concatenate([matriz_banda(dem, 5, True), matriz_banda(dem, 5, False)])       # (196, P): 98 bandas altas, 98 bajas
E = (PM > 0).T.astype(np.float64)                                                    # (P, 196): cada píxel está en una banda
assert np.allclose(E.sum(1), 1) and np.allclose(PM @ E, np.eye(196))
a_bloques = lambda A: A.reshape(len(A), 2, 98, 4).transpose(0, 2, 1, 3).reshape(len(A), 98, 8)   # (n,196,4) → (n,98,8)
Gi = interp_gfs(d)
GB = np.einsum("bp,npv->nbv", PM, Gi.astype(np.float64)); del Gi
WB = np.einsum("bp,npv->nbv", PM, d.Y.reshape(ntr, P, 4).astype(np.float64))
g = a_bloques(GB / C); r = a_bloques((WB - GB[:ntr]) / C)                              # (n, 98, 8) y (n_tr, 98, 8)
dias, _ = pd.factorize(d.times.normalize()); H = d.times.hour.values
tab = -np.ones((dias.max() + 1, 24), int); tab[dias, H] = np.arange(d.n)
zb = dem.reshape(14, 5, 7, 5).mean((1, 3)).ravel(); alt = (PM @ dem.ravel()); dz = alt[:98] - alt[98:]
REL = np.column_stack([(zb - zb.mean()) / zb.std(), (dz - dz.mean()) / dz.std()])    # (98, 2)
print(f"estados listos: {ntr} horas de train · {tab.shape[0]} días · {time.time() - t0:.0f} s", flush=True)


def vecinos(R):
    A = R.reshape(len(R), 14, 7, 8); s = np.zeros_like(A); c = np.zeros((14, 7))
    s[:, 1:] += A[:, :-1]; c[1:] += 1; s[:, :-1] += A[:, 1:]; c[:-1] += 1
    s[:, :, 1:] += A[:, :, :-1]; c[:, 1:] += 1; s[:, :, :-1] += A[:, :, 1:]; c[:, :-1] += 1
    return (s / c[None, :, :, None]).reshape(len(R), 98, 8)


def fase(h):
    w = 2 * np.pi * np.asarray(h, np.float64) / 24
    return np.column_stack([np.sin(w), np.cos(w), np.sin(2 * w), np.cos(2 * w)])


def f_trans(R, G0, G1, h1):
    m = len(R); f = fase(h1)[:, None, :] * np.ones((1, 98, 1))
    return np.concatenate([R, vecinos(R), G0, G1, G1 - G0, f, np.broadcast_to(REL[None], (m, 98, 2)),
                           f[..., :1] * R, f[..., 1:2] * R], 2).reshape(m * 98, -1)


LAGS = [0, 1, 2, 3, 6, 9, 12, 15, 18, 21]


def f_directo(filas):
    """Control A: prefijo del GFS del mismo día (rezagos con máscara), fase y relieve."""
    m = len(filas); dd, hh = dias[filas], H[filas]; cols = []
    for l in LAGS:
        j = np.where(hh - l >= 0, tab[dd, np.maximum(hh - l, 0)], -1); ok = j >= 0
        cols += [np.where(ok[:, None, None], g[np.maximum(j, 0)], 0.0), np.broadcast_to(ok[:, None, None].astype(np.float64), (m, 98, 1))]
    f = fase(hh)[:, None, :] * np.ones((1, 98, 1))
    return np.concatenate(cols + [f, np.broadcast_to(REL[None], (m, 98, 2)), f[..., :1] * g[filas], f[..., 1:2] * g[filas]], 2).reshape(m * 98, -1)


def ridge(X, Yt, lam_f=0.1):
    mu, sd = X.mean(0), X.std(0); sd = np.where(sd > 1e-9, sd, 1.0); ym = Yt.mean(0); Z = (X - mu) / sd
    B = np.linalg.solve(Z.T @ Z + lam_f * len(Z) * np.eye(Z.shape[1]), Z.T @ (Yt - ym))
    return lambda Xn: ((Xn - mu) / sd) @ B + ym


EVH = [3, 6, 9, 12, 15, 18, 21]
RL, RA, RB = (np.full((len(OOF), 98, 8), np.nan) for _ in range(3))                    # evolución libre, control A, control B
for k in range(3):
    ini = pd.Timestamp(FOLDS[k][0]); ok_dia = np.array([d.times[tab[i][tab[i] >= 0][0]] < ini if (tab[i] >= 0).any() else False for i in range(len(tab))])
    T0, T1 = tab[:, :-1], tab[:, 1:]; val = (T0 >= 0) & (T1 >= 0) & ok_dia[:, None] & (T1 < ntr)
    a, b = T0[val], T1[val]
    mt = ridge(f_trans(r[a], g[a], g[b], H[b]), r[b].reshape(-1, 8))
    fa = np.where((d.times[:ntr] < ini) & (H[:ntr] >= 1))[0]
    ma = ridge(f_directo(fa), r[fa].reshape(-1, 8))
    m = fid == k; filas = OOF[m]; ed = np.unique(dias[filas])
    # evolución libre de cada día evaluado
    R = np.zeros((len(ed), 98, 8)); vivo = tab[ed, 0] >= 0; libre = {}
    for h in range(21):
        t_, t1_ = tab[ed, h], tab[ed, h + 1]; vivo &= (t_ >= 0) & (t1_ >= 0)
        R = mt(f_trans(R, g[np.maximum(t_, 0)], g[np.maximum(t1_, 0)], np.full(len(ed), h + 1))).reshape(len(ed), 98, 8)
        if h + 1 in EVH:
            libre[h + 1] = (R.copy(), vivo.copy())
    pos = {dd: i for i, dd in enumerate(ed)}
    for j in np.where(m)[0]:
        h = int(hr[j]); t1_ = OOF[j]
        if h == 0:
            continue
        Rh, vv = libre[h]; i = pos[dias[t1_]]
        if vv[i]:
            RL[j] = Rh[i]
        tp = tab[dias[t1_], h - 1]
        if tp >= 0:
            RB[j] = mt(f_trans(r[[tp]], g[[tp]], g[[t1_]], [h])).reshape(98, 8)
    ev = np.where(m & (hr > 0))[0]
    RA[ev] = ma(f_directo(OOF[ev])).reshape(len(ev), 98, 8)
    print(f"corte {k}: {int(val.sum())} pares de horas · {len(a) * 98} filas de transición · días evaluados {len(ed)} · "
          f"horas con evolución libre {int(np.isfinite(RL[ev, 0, 0]).sum())} de {len(ev)} · {time.time() - t0:.0f} s", flush=True)

# ------------------------------------------------------------------ diagnóstico en las bandas
rt = r[OOF]; gt = g[OOF]
w70b = a_bloques((np.einsum("bp,npv->nbv", PM, Wo) - GB[OOF]) / C)
print("\nRMSE / c de las bandas de viento por hora (U alta, V alta, U baja, V baja promediados); menos es mejor", flush=True)
VI = [2, 3, 6, 7]
for h in EVH:
    s = (hr == h) & np.isfinite(RL[:, 0, 0]) & np.isfinite(RB[:, 0, 0])
    e = lambda Rp: float(np.sqrt(((Rp[s][..., VI] - rt[s][..., VI]) ** 2).mean()))
    print(f"  {h:02d} UTC: GFS interpolado {e(np.zeros_like(rt)):.3f} · control A {e(RA):.3f} · evolución libre {e(RL):.3f} · "
          f"con WRF verdadero de h − 1 (B) {e(RB):.3f} · W70 {e(w70b):.3f}", flush=True)
s = (hr > 0) & np.isfinite(RL[:, 0, 0]) & np.isfinite(RB[:, 0, 0])
e = lambda Rp: float(np.sqrt(((Rp[s][..., VI] - rt[s][..., VI]) ** 2).mean()))
print(f"  todas: GFS interpolado {e(np.zeros_like(rt)):.3f} · control A {e(RA):.3f} · evolución libre {e(RL):.3f} · B {e(RB):.3f} · W70 {e(w70b):.3f}", flush=True)
for nom, Rp in (("evolución libre", RL), ("control A", RA), ("control B", RB)):
    ea = (Rp[s][..., VI] - rt[s][..., VI]).ravel(); eb = (w70b[s][..., VI] - rt[s][..., VI]).ravel()
    print(f"  correlación de errores de {nom} con W70 en las bandas de viento: {np.corrcoef(ea, eb)[0, 1]:.3f}", flush=True)

# ------------------------------------------------------------------ mezcla a 3 km con un solo peso
dia_o = pd.factorize(d.times[OOF].normalize())[0]; nd = dia_o.max() + 1; S0 = score(Wo, Y)[0]


def mezcla(Rp, alfa, filas):
    out = Wo[filas].copy(); ok = np.isfinite(Rp[filas][:, 0, 0]) & (hr[filas] > 0)
    for v, (ca, cb) in ((2, (2, 6)), (3, (3, 7))):
        emu = (np.concatenate([Rp[filas][ok][:, :, ca], Rp[filas][ok][:, :, cb]], 1) + GB[OOF[filas][ok]][:, :, v] / C[v]) * C[v]
        b = Wo[filas][ok][..., v]
        out[ok, :, v] = b + alfa * (emu - b @ PM.T) @ E.T
    return out


def alfa_opt(Rp, filas):
    cand = np.arange(0, 1.0001, 0.05); val = []
    for a_ in cand:
        o = mezcla(Rp, a_, filas); val.append(sum(np.sqrt(((o[..., v] - Y[filas][..., v]) ** 2).mean()) / C[v] for v in (2, 3)))
    return float(cand[int(np.argmin(val))])


rng = np.random.default_rng(0); blo = dia_o // 3; nb = blo.max() + 1; BOOT = rng.integers(0, nb, (2000, nb))
sse0 = ((Wo - Y) ** 2).sum(1); cnt = np.bincount(blo, minlength=nb).astype(np.float64)


def ic90(out):
    sse1 = ((out - Y) ** 2).sum(1)
    a0 = np.stack([np.bincount(blo, weights=sse0[:, v], minlength=nb) for v in range(4)], 1)
    a1 = np.stack([np.bincount(blo, weights=sse1[:, v], minlength=nb) for v in range(4)], 1)
    n = cnt[BOOT].sum(1)[:, None] * P
    return np.quantile((1 - (np.sqrt(a1[BOOT].sum(1) / n) / C).mean(1)) - (1 - (np.sqrt(a0[BOOT].sum(1) / n) / C).mean(1)), [0.05, 0.95])


rh_dia = pd.Series(d.X[..., 0].reshape(d.n, -1).mean(1)).groupby(dias).mean().values       # RH media diaria del GFS
print("\nmezcla a 3 km (Δ score total frente a W70; α = 0.5 en el corte 0, luego el óptimo de los cortes anteriores)", flush=True)
RES = {}
for nom, Rp in (("evolución libre", RL), ("control A (prefijo del GFS)", RA), ("control B (WRF verdadero de h − 1; solo diagnóstico)", RB)):
    out = Wo.copy(); alfas = []
    for k in range(3):
        a_ = 0.5 if k == 0 else alfa_opt(Rp, np.where(fid < k)[0]); alfas.append(a_)
        fk = np.where(fid == k)[0]; out[fk] = mezcla(Rp, a_, fk)
    ds = score(out, Y)[0] - S0; ck = [score(out[fid == k], Y[fid == k])[0] - score(Wo[fid == k], Y[fid == k])[0] for k in range(3)]
    lo, hi = ic90(out); t21 = np.isin(hr, [18, 21])
    seco = np.zeros(len(OOF), bool)
    for k in range(3):
        past = np.unique(dias[:ntr][d.times[:ntr] < pd.Timestamp(FOLDS[k][0])]); q25 = np.quantile(rh_dia[past], 0.25)
        seco |= (fid == k) & (rh_dia[dias[OOF]] < q25)
    RES[nom] = (ds, ck, lo)
    print(f"  {nom}: {ds:+.5f} · cortes {ck[0]:+.5f} {ck[1]:+.5f} {ck[2]:+.5f} · IC 90 % [{lo:+.5f}, {hi:+.5f}] · α {alfas} · "
          f"a las 18 y 21 UTC {score(out[t21], Y[t21])[0] - score(Wo[t21], Y[t21])[0]:+.5f} · "
          f"días secos ({len(np.unique(dia_o[seco]))}) {(score(out[seco], Y[seco])[0] - score(Wo[seco], Y[seco])[0]) if seco.any() else float('nan'):+.5f}"
          f" · α óptimo a posteriori {alfa_opt(Rp, np.arange(len(OOF)))}", flush=True)
ds, ck, lo = RES["evolución libre"]; da = RES["control A (prefijo del GFS)"][0]
pasa = ds >= 0.004 and lo > 0 and sum(c > 0 for c in ck) >= 2 and ck[2] > 0 and ds > da
print(f"\ncompuerta de Astra (Δ ≥ +0.004, IC 90 % > 0, ≥ 2 de 3 cortes, último corte > 0 y mejor que el control A): {'PASA' if pasa else 'NO PASA'}", flush=True)
print(f"listo · {time.time() - t0:.0f} s", flush=True)
