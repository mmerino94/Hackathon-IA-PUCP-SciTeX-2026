"""Prueba 1 de la ronda del 30 nov (CPU, sin envíos): ¿el empate de A5 y A''' en el público es ruido o estación?

  B  probabilidad de observar A5 − A''' ≤ −0.00008 en el público si la ganancia real fuera la del CV: remuestreo de
     10 días (al azar y en bloques de 3 contiguos) y de 30 % de las horas (si el público se reparte por filas)
  C  desacuerdo |A5 − A'''| (RMSE/c) por día en validación y en el test, y su tendencia de julio a agosto
  D  ganancia diaria A5 − A''' contra el día dentro del corte y la RH media del GFS, con efecto fijo por corte
  V  veto por desplazamiento de las entradas (Opus): A''' (global) y A5 (6 canales por celda y hora)
Corre en Modal (CPU).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np

_src = open(os.path.join(os.path.dirname(__file__), "eval_23dp.py")).read()
exec(_src.split("res = {")[0])
from etapa1_fisica import canales_gfs, estd_celda_hora

C4 = np.asarray(OFICIAL); Y64 = Y.astype(np.float64); OBS = 0.52246 - 0.52254
def piezas(cl, pr):
    Ev = np.load(os.path.join(B1, f"etapa1_{cl}.npz")); lo, lt = lineal_sobre(Ev["oof"], Ev["test"])
    r_, b_ = par(f"{pr}_r2_{cl}", f"{pr}_r2_s345_{cl}"), par(f"{pr}_r2_b7_{cl}", f"{pr}_r2_b7_s345_{cl}")
    return [blo, lo, r_[0], b_[0]], [blt, lt, r_[1], b_[1]]
h3, t3 = mezcla(*piezas("mixfisz", "b1fz"))[:2]
h5, t5 = mezcla(*piezas("mixfisb", "b1fb"))[:2]
print(f"A''' CV {score(h3, Y)[0]:.4f} · A5 CV {score(h5, Y)[0]:.4f} · diferencia {score(h5, Y)[0] - score(h3, Y)[0]:+.4f} · "
      f"público observado {OBS:+.5f}", flush=True)

# ------------------------------------------------ B
udays = np.unique(days); idx = {dd: np.where(days == dd)[0] for dd in udays}
def sse(h, filas):
    return ((h[filas].astype(np.float64) - Y64[filas]) ** 2).sum((0, 1))
S3 = np.stack([sse(h3, idx[dd]) for dd in udays]); S5 = np.stack([sse(h5, idx[dd]) for dd in udays])
N = np.array([len(idx[dd]) * P for dd in udays], np.float64)
sc = lambda S, n: 1 - (np.sqrt(S.sum(0) / n.sum()) / C4).mean()
rng = np.random.default_rng(0); R = 20000
def sim_dias(bloque):
    out = np.empty(R); nd = len(udays)
    for i in range(R):
        ini = rng.integers(0, nd, size=int(np.ceil(10 / bloque)))
        j = ((ini[:, None] + np.arange(bloque)[None]).ravel()[:10]) % nd
        out[i] = sc(S5[j], N[j]) - sc(S3[j], N[j])
    return out
H3 = np.stack([sse(h3, [r]) for r in range(len(OOF))]); H5 = np.stack([sse(h5, [r]) for r in range(len(OOF))])
def sim_filas():
    out = np.empty(R); nr = len(OOF); k = int(0.3 * nr); nn = np.full(nr, P, np.float64)
    for i in range(R):
        j = rng.choice(nr, k, replace=False); out[i] = sc(H5[j], nn[j]) - sc(H3[j], nn[j])
    return out
print("\nB · P(A5 − A''' ≤ observado) si la ganancia real fuera la del CV", flush=True)
for nom, sims in (("10 días al azar", sim_dias(1)), ("10 días en bloques de 3", sim_dias(3)), ("30 % de las horas", sim_filas())):
    print(f"  {nom:24s} media {sims.mean():+.4f} · desvío {sims.std():.4f} · P(≤ {OBS:+.5f}) = {(sims <= OBS).mean():.3f}", flush=True)

# ------------------------------------------------ C
def desac(a, b):
    return np.sqrt(((a.astype(np.float64) - b.astype(np.float64)) ** 2).reshape(len(a), -1, 4).mean(1)) / C4   # (filas, 4)
dv = desac(h5, h3); dt = desac(t5, t3)
dias_te = d.times[TEST].strftime("%Y-%m-%d").values; ud_te = np.unique(dias_te)
pv = np.array([dv[idx[dd]].mean() for dd in udays]); pt = np.array([dt[dias_te == dd].mean() for dd in ud_te])
print("\nC · desacuerdo |A5 − A'''| (RMSE/c medio por día; las 4 variables)", flush=True)
print(f"  validación: media {pv.mean():.4f} (p10 {np.quantile(pv, .1):.4f}, p90 {np.quantile(pv, .9):.4f}) · por corte "
      f"{[round(pv[[fid[idx[dd][0]] == k for dd in udays]].mean(), 4) for k in range(3)]}", flush=True)
x_ = np.arange(len(pt)); b_ = np.polyfit(x_, pt, 1)[0]
print(f"  test:       media {pt.mean():.4f} (p10 {np.quantile(pt, .1):.4f}, p90 {np.quantile(pt, .9):.4f}) · primera mitad "
      f"{pt[: len(pt) // 2].mean():.4f} · segunda mitad {pt[len(pt) // 2:].mean():.4f} · pendiente {b_ * 10:+.4f} por 10 días", flush=True)
print(f"  por variable (RH, T, U, V): validación {np.round(dv.mean(0), 4).tolist()} · test {np.round(dt.mean(0), 4).tolist()}", flush=True)

# ------------------------------------------------ D
g = np.array([sc(S5[i:i + 1], N[i:i + 1]) - sc(S3[i:i + 1], N[i:i + 1]) for i in range(len(udays))])
rh_dia = np.array([d.X[OOF[idx[dd]]][..., 0].mean() for dd in udays])
cortes = np.array([fid[idx[dd][0]] for dd in udays])
dia_en_corte = np.array([(np.datetime64(dd) - np.datetime64(FOLDS[c][0])).astype(int) + 1 for dd, c in zip(udays, cortes)])
Xd = np.column_stack([np.eye(3)[cortes], dia_en_corte, rh_dia])
beta, *_ = np.linalg.lstsq(Xd, g, rcond=None); res_ = g - Xd @ beta
s2 = res_ @ res_ / (len(g) - Xd.shape[1]); se = np.sqrt(np.diag(s2 * np.linalg.inv(Xd.T @ Xd)))
rh_test = d.X[TEST][..., 0].mean()
print("\nD · ganancia diaria A5 − A''' (score de cada día) ~ corte + día dentro del corte + RH media del GFS", flush=True)
print(f"  pendiente por día dentro del corte {beta[3]:+.5f} (EE {se[3]:.5f}) · por punto de RH {beta[4]:+.5f} (EE {se[4]:.5f})", flush=True)
print(f"  RH media del GFS: validación {rh_dia.mean():.1f} % (rango {rh_dia.min():.1f}–{rh_dia.max():.1f}) · test {rh_test:.1f} %", flush=True)
print(f"  extrapolación lineal al RH del test (promedio de cortes, día medio): "
      f"{beta[:3].mean() + beta[3] * dia_en_corte.mean() + beta[4] * rh_test:+.4f} (muy incierta fuera de rango)", flush=True)

# ------------------------------------------------ V
X = d.X.astype(np.float64); ntr = d.n_tr
Fz = canales_gfs(X, d.glat, d.glon, ext=True)
Zg = (Fz - Fz[:ntr].mean((0, 2, 3), keepdims=True)) / (Fz[:ntr].std((0, 2, 3), keepdims=True) + 1e-9)
Za = estd_celda_hora(Fz, d.times.hour.values, ntr); Z5 = Zg.copy(); Z5[:, :6] = Za[:, :6]
NOM = ["∂T/∂x", "∂T/∂y", "div", "vort", "def1", "def2", "rapidez", "adv T", "DPV", "∂RH/∂x", "∂RH/∂y", "e", "adv e", "∇²T"]
print("\nV · veto por desplazamiento (vetado si |Δmedia| > 0.25, fuera de ±3 > 2 % o desvío test/val > 1.2)", flush=True)
for nom, Zx in (("A'''", Zg), ("A5", Z5)):
    veto = []
    for c, n in enumerate(NOM):
        v, t_ = Zx[OOF, c], Zx[TEST, c]
        dm, fu, ra = abs(t_.mean() - v.mean()), (np.abs(t_) > 3).mean(), t_.std() / (v.std() + 1e-12)
        if dm > 0.25 or fu > 0.02 or ra > 1.2:
            veto.append(f"{n} (Δ {dm:.2f}, fuera {fu:.1%}, razón {ra:.2f})")
    print(f"  {nom}: {'ningún canal vetado' if not veto else 'vetados: ' + '; '.join(veto)}", flush=True)
print("\nlisto", flush=True)
