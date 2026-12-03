"""29 nov (tarde): dos pruebas baratas sobre W70 = 0.7·A''' + 0.3·A5 de X2V (público 0.52543). CV honesto, 3 cortes.

  1. Pesos de la mezcla por grupo. Hoy cada mitad usa un peso convexo por pieza y variable, con 00 UTC aparte. Aquí los
     pesos se ajustan por grupo de horas (8 horas; día/noche) y de píxeles (mitades y tercios de altitud del dominio; banda
     alta/baja dentro de cada bloque de 15 km), siempre con los otros dos cortes (honest_stack). Mismo 0.7/0.3 entre mitades.
  2. Sesgo de temporada: media de (predicción − verdad) por corte, variable y hora. ¿Corregir el corte k con el sesgo del
     corte k − 1 (o de los anteriores) mejora? Es la única forma honesta de estimar una corrección para jul–ago.
Corre en Modal (CPU): modal run scripts/modal_b1.py --script eval_grupos.py; arma _ultimo/ens_grp_*.csv si algo mejora.
"""
import os
import sys
import time

t0 = time.time()
_s = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_pesos_mitades.py")).read()
exec(_s.split("\nA3 = arma(")[0])
from hackathon.ensemble import blend, fit_weights, honest_stack

print(f"\npiezas listas · {time.time() - t0:.0f} s", flush=True)
O3, T3 = [blo] + po3, [blt] + pt3                                   # mitad A''' (sin B')
O5, T5 = [blo] + po5 + list(Bp[0]), [blt] + pt5 + list(Bp[1])       # mitad A5 + B'
Yd = Y.astype(np.float64)
dem = np.asarray(d.dem, np.float64).reshape(-1)
assert len(dem) == P, (dem.shape, P)
TODO = np.ones(P, bool)
d2 = dem.reshape(14, 5, 7, 5); alta_b = (d2 > np.median(d2, axis=(1, 3), keepdims=True)).reshape(-1)
q1, q2 = np.quantile(dem, [1 / 3, 2 / 3]); med = np.median(dem)
H00 = [[0], [3, 6, 9, 12, 15, 18, 21]]
H8 = [[h] for h in range(0, 24, 3)]
DN = [[0], [3, 6, 9], [12, 15, 18, 21]]          # 00 UTC (reinicio) · noche (22, 01, 04 h local) · día (07–16 h local)
Z1 = [TODO]
Z2 = [dem > med, dem <= med]
Z3 = [dem <= q1, (dem > q1) & (dem <= q2), dem > q2]
ZB = [alta_b, ~alta_b]


def mezcla_g(po, pt, gh, gp):
    hon = np.empty(po[0].shape, np.float64); te = np.empty(pt[0].shape, np.float64)
    for horas in gh:
        mi, mti = np.where(np.isin(hr, horas))[0], np.where(np.isin(hr_te, horas))[0]
        for g in gp:
            gi = np.where(g)[0]
            so = [p[np.ix_(mi, gi)] for p in po]; st = [p[np.ix_(mti, gi)] for p in pt]; yo = Y[np.ix_(mi, gi)]
            hon[np.ix_(mi, gi)] = honest_stack(so, yo, fid[mi])
            te[np.ix_(mti, gi)] = blend(st, fit_weights(so, yo))
    hon[..., 0] = np.clip(hon[..., 0], 0, 100); te[..., 0] = np.clip(te[..., 0], 0, 100)
    return hon, te


cortes = lambda h: [round(score(h[fid == k], Y[fid == k])[0], 5) for k in range(3)]
VARI = {"actual (00 UTC aparte)": (H00, Z1), "8 horas": (H8, Z1), "00 / noche / día": (DN, Z1),
        "altitud en 2": (H00, Z2), "altitud en 3": (H00, Z3), "banda alta/baja del bloque": (H00, ZB),
        "00 / noche / día × altitud en 2": (DN, Z2), "8 horas × altitud en 2": (H8, Z2), "8 horas × banda": (H8, ZB)}
R = {}
print("\n1 · pesos por grupo (W70 = 0.7·A''' + 0.3·A5; CV honesto)", flush=True)
for n_, (gh, gp) in VARI.items():
    a3, a5 = mezcla_g(O3, T3, gh, gp), mezcla_g(O5, T5, gh, gp)
    w = (0.7 * a3[0] + 0.3 * a5[0], 0.7 * a3[1] + 0.3 * a5[1]); R[n_] = w
    print(f"  {n_:32s} W70 CV {score(w[0], Y)[0]:.8f} · cortes {cortes(w[0])} · A''' {score(a3[0], Y)[0]:.5f} · A5 {score(a5[0], Y)[0]:.5f}"
          f" · {time.time() - t0:.0f} s", flush=True)
ref = R["actual (00 UTC aparte)"]
print("", flush=True)
for n_ in VARI:
    if n_ != "actual (00 UTC aparte)":
        rep(f"  {n_} contra actual", R[n_][0], ref[0])
        if score(R[n_][0], Y)[0] - score(ref[0], Y)[0] >= 0.0002:
            csv(R[n_][1], "ens_grp_" + "".join(c if c.isalnum() else "_" for c in n_) + ".csv")

print("\n2 · sesgo de W70 (predicción − verdad) por corte", flush=True)
Wo = ref[0]; E = Wo - Yd
NV = ["RH", "T", "U", "V"]
for k in range(3):
    m = fid == k; b = E[m].reshape(-1, 4).mean(0); mse = (E[m] ** 2).reshape(-1, 4).mean(0)
    print(f"  corte {k}: sesgo {np.round(b, 3).tolist()} · sesgo²/MSE {np.round(b ** 2 / mse, 3).tolist()} · score {score(Wo[m], Y[m])[0]:.5f}", flush=True)
print("  sesgo por hora UTC (filas) y corte (RH, T, U, V):", flush=True)
for h in range(0, 24, 3):
    txt = []
    for k in range(3):
        m = (fid == k) & (hr == h)
        txt.append(str(np.round(E[m].reshape(-1, 4).mean(0), 2).tolist()))
    print(f"    {h:02d}  " + " | ".join(txt), flush=True)


def corrige(k, fuente, por_hora, enc):
    """Resta al corte k el sesgo medido en los cortes `fuente` (por variable, o por variable y hora), por `enc`."""
    out = Wo[fid == k].copy(); hk = hr[fid == k]
    if por_hora:
        for h in range(0, 24, 3):
            mf = np.isin(fid, fuente) & (hr == h)
            out[hk == h] -= enc * E[mf].reshape(-1, 4).mean(0)
    else:
        out -= enc * E[np.isin(fid, fuente)].reshape(-1, 4).mean(0)
    out[..., 0] = np.clip(out[..., 0], 0, 100)
    return score(out, Y[fid == k])[0] - score(Wo[fid == k], Y[fid == k])[0]


print("\n  corrección secuencial honesta (Δ score del corte; positivo = mejora)", flush=True)
for por_hora in (False, True):
    for enc in (0.5, 1.0):
        d1 = corrige(1, [0], por_hora, enc); d2a = corrige(2, [1], por_hora, enc); d2b = corrige(2, [0, 1], por_hora, enc)
        print(f"    {'por variable y hora' if por_hora else 'por variable':20s} × {enc:.1f}: corte 1 ← corte 0 {d1:+.5f} · "
              f"corte 2 ← corte 1 {d2a:+.5f} · corte 2 ← cortes 0–1 {d2b:+.5f}", flush=True)
b2 = E[fid == 2].reshape(-1, 4).mean(0)
print(f"\n  lo que se restaría en el test con el sesgo del último corte: {np.round(b2, 3).tolist()}", flush=True)
print(f"\nlisto · {time.time() - t0:.0f} s", flush=True)
