"""1 dic, ronda 8: viento de ladera de la tarde (propuesta de Astra, ronda 7, §3), con sus tres controles.

Estado por bloque de 15 km y componente (U, V): bandas de altura (2 columnas ortonormales) y, en la variante principal,
el contraste de pendiente dentro de cada banda (∂z/∂x para U, ∂z/∂y para V, DEM suavizado 3 × 3). Q = base ortonormal.
Para cada hora objetivo (15, 18 y 21 UTC), una fila por día:
  salida   coordenadas de U y V en Q de (WRF − GFS interpolado), divididas por la constante de la métrica
  entrada  17 × 13 en 3 × 3 regiones: T, RH, U y V medios a la hora objetivo (36); cambio de T y de RH desde las 12 UTC
           (18); U y V medios entre las 06 UTC y la hora objetivo, cada 3 h (18) → 72 predictores
  modelo   ridge multisalida de rango reducido (rango 4, λ = n_días / 4), salidas centradas y entradas estandarizadas
           solo con el pasado del corte
  uso      b_nuevo = b + 0.25 · Q (a − Qᵀ b), con b = viento de W70 (OOF) y a = coordenadas predichas
Controles con el mismo peso 0.25: (1) bandas con el GFS instantáneo (36 predictores); (2) bandas con la historia de la
mañana (72); (3) bandas + pendiente con la historia (72), la principal. Rango, λ y peso están fijados de antemano; la
tabla de sensibilidad es solo informativa.
Compuerta de Astra: Δ OOF ≥ +0.0015, mejora en ≥ 2 de 3 cortes, mejora en el corte más reciente e IC 90 % > 0.
Usa _ultimo/w70_oof_test.npz. Corre en Modal (CPU): modal run scripts/modal_b1.py --script diag_viento_r8.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import pandas as pd

from hackathon.data import ARTIFACTS, FOLDS, OFICIAL, P, interp_gfs, load, oof_rows
from hackathon.metrics import score

t0 = time.time()
d = load(); OOF = oof_rows(d); ntr = d.n_tr; C = np.asarray(OFICIAL, np.float64)
z = np.load(os.path.join(ARTIFACTS, "models", "_ultimo", "w70_oof_test.npz"))
Wo, Y, fid, hr = z["oof"].astype(np.float64), z["y"].astype(np.float64), z["fid"], z["hr"]
Yall = d.Y.astype(np.float64).reshape(ntr, P, 4)
assert np.allclose(Yall[OOF], Y, atol=1e-3)
G = interp_gfs(d).astype(np.float64)                      # (n, P, 4) GFS interpolado a 3 km
dem = d.dem.astype(np.float64); idx = np.arange(P).reshape(70, 35); demv = dem.ravel()
HOBJ = [15, 18, 21]; S0 = score(Wo, Y)[0]


def suaviza3(f):
    p = np.pad(f, 1, mode="edge")
    return sum(p[i:i + f.shape[0], j:j + f.shape[1]] for i in range(3) for j in range(3)) / 9.0


gy, gx = np.gradient(suaviza3(dem))


def base_Q(campo):
    cols = []
    for j in range(14):
        for i in range(7):
            px = idx[j * 5:(j + 1) * 5, i * 5:(i + 1) * 5].ravel(); zb = demv[px]; alta = zb >= np.median(zb)
            for sel in (alta, ~alta):
                v = np.zeros(P); v[px[sel]] = 1.0 / np.sqrt(sel.sum()); cols.append(v)
            if campo is not None:
                g = campo.ravel()[px].copy()
                for sel in (alta, ~alta):
                    g[sel] -= g[sel].mean()
                nrm = np.linalg.norm(g)
                if nrm > 1e-9:
                    v = np.zeros(P); v[px] = g / nrm; cols.append(v)
    return np.array(cols).T


Qb, QU, QV = base_Q(None), base_Q(gx), base_Q(gy)
assert np.allclose(QU.T @ QU, np.eye(QU.shape[1]), atol=1e-8) and np.allclose(QV.T @ QV, np.eye(QV.shape[1]), atol=1e-8)

# ------------------------------------------------------------------ predictores: 3 × 3 regiones del GFS
fr, fc = np.array_split(np.arange(17), 3), np.array_split(np.arange(13), 3)
X = d.X.astype(np.float64)
R = np.stack([X[:, a][:, :, b].mean((1, 2)) for a in fr for b in fc], 1)          # (n, 9, 4): RH, T, U, V
pos = pd.Series(np.arange(d.n), index=d.times)


FALTAS = [0, 0]


def fila(i, h):
    """72 predictores para la fila i (hora objetivo h). Si falta una hora del GFS se usa la más cercana (±2 h); la media
    de la mañana se hace con las horas que haya (la propia fila siempre está)."""
    dia = d.times[i].normalize()
    js = pos.index.get_indexer([dia + pd.Timedelta(hours=q) for q in range(6, h, 3)], method="nearest", tolerance=pd.Timedelta(hours=2))
    j12 = pos.index.get_indexer([dia + pd.Timedelta(hours=12)], method="nearest", tolerance=pd.Timedelta(hours=2))[0]
    FALTAS[0] += int((js < 0).sum()); FALTAS[1] += int(j12 < 0)
    js = np.r_[js[js >= 0], i].astype(int); j12 = i if j12 < 0 else int(j12)
    return np.concatenate([R[i].ravel(), R[i, :, 1] - R[j12, :, 1], R[i, :, 0] - R[j12, :, 0],
                           R[js][:, :, 2].mean(0), R[js][:, :, 3].mean(0)])


assert d.times[:ntr].is_monotonic_increasing and d.times.is_unique
FEAT = {i: fila(i, int(d.times[i].hour)) for i in np.where(np.isin(d.times.hour.values, HOBJ))[0]}
print(f"horas del GFS que faltaron: {FALTAS[0]} de la mañana · {FALTAS[1]} de las 12 UTC (sin cambio en ese caso)", flush=True)
print(f"W70 CV {S0:.5f} · filas con predictores {len(FEAT)} · Q bandas {Qb.shape[1]} columnas · con pendiente U {QU.shape[1]} / V {QV.shape[1]}"
      f" · {time.time() - t0:.0f} s", flush=True)


def rrr(Xs, Ys, lam, rango):
    """Ridge de rango reducido: min ‖Y − XB‖² + λ‖B‖² con rango(B) ≤ r (entradas y salidas ya centradas)."""
    L = np.linalg.cholesky(Xs.T @ Xs + lam * np.eye(Xs.shape[1]))
    M = np.linalg.solve(L, Xs.T @ Ys)
    if rango and rango < min(M.shape):
        U_, s_, Vt = np.linalg.svd(M, full_matrices=False)
        M = (U_[:, :rango] * s_[:rango]) @ Vt[:rango]
    return np.linalg.solve(L.T, M)


def predice(k, h, QUx, QVx, cols, lam_f=0.25, rango=4):
    """Coordenadas predichas (unidades físicas) de U y V para las filas OOF del corte k a la hora h."""
    ini = pd.Timestamp(FOLDS[k][0])
    tr = np.array([i for i in FEAT if i < ntr and d.times[i] < ini and d.times[i].hour == h])
    va_o = np.where((fid == k) & (hr == h))[0]; va = OOF[va_o]
    ok = np.array([i in FEAT for i in va]); assert ok.all(), "faltan predictores en validación"
    Xtr = np.array([FEAT[i][cols] for i in tr]); Xva = np.array([FEAT[i][cols] for i in va])
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    Ytr = np.column_stack([(Yall[tr, :, 2] - G[tr, :, 2]) @ QUx / C[2], (Yall[tr, :, 3] - G[tr, :, 3]) @ QVx / C[3]])
    ym = Ytr.mean(0); B = rrr((Xtr - mu) / sd, Ytr - ym, lam_f * len(tr), rango)
    pr = ((Xva - mu) / sd) @ B + ym; nu = QUx.shape[1]
    aU = G[va, :, 2] @ QUx + C[2] * pr[:, :nu]; aV = G[va, :, 3] @ QVx + C[3] * pr[:, nu:]
    return va_o, aU, aV, len(tr)


dia = pd.factorize(d.times[OOF].normalize())[0]; nd = dia.max() + 1
sse0 = ((Wo - Y) ** 2).sum(1)                                                     # (351, 4)
cnt = np.bincount(dia, minlength=nd).astype(np.float64)
rng = np.random.default_rng(0); BOOT = rng.integers(0, nd, (2000, nd))


def ic90(sse1):
    a0 = np.stack([np.bincount(dia, weights=sse0[:, v], minlength=nd) for v in range(4)], 1)
    a1 = np.stack([np.bincount(dia, weights=sse1[:, v], minlength=nd) for v in range(4)], 1)
    n = cnt[BOOT].sum(1)[:, None] * P
    s0 = 1 - (np.sqrt(a0[BOOT].sum(1) / n) / C).mean(1); s1 = 1 - (np.sqrt(a1[BOOT].sum(1) / n) / C).mean(1)
    return np.quantile(s1 - s0, [0.05, 0.95])


def evalua(QUx, QVx, cols, peso=0.25, lam_f=0.25, rango=4, oraculo=False, detalle=False):
    out = Wo.copy(); filas = []; diag = {2: [], 3: []}
    for k in range(3):
        for h in HOBJ:
            va_o, aU, aV, ntr_ = predice(k, h, QUx, QVx, cols, lam_f, rango); filas.append(ntr_)
            for v, Q, a in ((2, QUx, aU), (3, QVx, aV)):
                b = Wo[va_o][..., v]; cb = b @ Q; cy = Y[va_o][..., v] @ Q
                if oraculo:
                    a = cy
                out[va_o, :, v] = b + peso * (a - cb) @ Q.T
                diag[v].append((a - cy, cb - cy))
    ds = score(out, Y)[0] - S0
    cortes = [score(out[fid == k], Y[fid == k])[0] - score(Wo[fid == k], Y[fid == k])[0] for k in range(3)]
    lo, hi = ic90(((out - Y) ** 2).sum(1))
    txt = f"{ds:+.5f} · cortes {cortes[0]:+.5f} {cortes[1]:+.5f} {cortes[2]:+.5f} · IC 90 % [{lo:+.5f}, {hi:+.5f}]"
    if detalle:
        for v, nm in ((2, "U"), (3, "V")):
            ea = np.concatenate([x[0].ravel() for x in diag[v]]); eb = np.concatenate([x[1].ravel() for x in diag[v]])
            txt += (f"\n      {nm}: RMSE de las coordenadas, predictor {np.sqrt((ea ** 2).mean()):.3f} · W70 {np.sqrt((eb ** 2).mean()):.3f}"
                    f" · correlación de errores {np.corrcoef(ea, eb)[0, 1]:.3f} · días de entrenamiento {min(filas)}–{max(filas)}")
    return ds, cortes, (lo, hi), txt


C36, C72 = np.arange(36), np.arange(72)
print("\ncomprobación (coordenadas verdaderas, peso 1): debe dar el techo de la ronda 7 (+0.04302 y +0.04960)", flush=True)
print(f"  bandas             {evalua(Qb, Qb, C72, 1.0, oraculo=True)[3]}", flush=True)
print(f"  bandas + pendiente {evalua(QU, QV, C72, 1.0, oraculo=True)[3]}", flush=True)

print("\nvariantes fijadas de antemano (rango 4, λ = n/4, peso 0.25): Δ score total frente a W70", flush=True)
RES = {}
for nom, (qu, qv, cols) in {"1 · bandas, GFS instantáneo (36)": (Qb, Qb, C36), "2 · bandas, historia de la mañana (72)": (Qb, Qb, C72),
                            "3 · bandas + pendiente, historia (72) [principal]": (QU, QV, C72)}.items():
    RES[nom] = evalua(qu, qv, cols, detalle=True)
    print(f"  {nom}\n      {RES[nom][3]}", flush=True)
p = RES["3 · bandas + pendiente, historia (72) [principal]"]
pasa = p[0] >= 0.0015 and sum(c > 0 for c in p[1]) >= 2 and p[1][2] > 0 and p[2][0] > 0
print(f"\ncompuerta de Astra (Δ ≥ +0.0015, ≥ 2 de 3 cortes, último corte > 0, IC 90 % > 0): {'PASA' if pasa else 'NO PASA'}", flush=True)
print(f"  aporte de la historia (2 − 1): {RES['2 · bandas, historia de la mañana (72)'][0] - RES['1 · bandas, GFS instantáneo (36)'][0]:+.5f}"
      f" · aporte de la pendiente (3 − 2): {p[0] - RES['2 · bandas, historia de la mañana (72)'][0]:+.5f}", flush=True)

print("\nsensibilidad (solo informativa; variante principal): Δ score total", flush=True)
for peso in (0.1, 0.25, 0.5, 1.0):
    print(f"  peso {peso:<4}: {evalua(QU, QV, C72, peso)[0]:+.5f}", flush=True)
for rango in (1, 2, 4, 8, 0):
    for lam_f in (0.25, 1.0, 4.0):
        print(f"  rango {rango or 'completo'} · λ = {lam_f} n: {evalua(QU, QV, C72, 0.25, lam_f, rango)[0]:+.5f}", flush=True)
print(f"\nlisto · {time.time() - t0:.0f} s", flush=True)
