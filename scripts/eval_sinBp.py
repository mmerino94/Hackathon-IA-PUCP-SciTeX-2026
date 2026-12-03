"""2 dic · W70T sin B' (versión con pesos guardados para la app).

W70 = 0.7 · A''' + 0.3 · A5, y la mitad A5 lleva las piezas B' (base 23 libre + B1 lineal sobre mixdp23 + U-Net b1d23),
que no tienen pesos guardados. Aquí la mitad A5 se arma sin B' (todo lo demás tiene pesos) y se compara con el original:
CV honesto de W70, W70T (sesgo de T por hora con los otros dos cortes) y W70T + 0.6 / + 2.8 %RH; diferencia en el test.
Para el test, igual que las finales: sesgo de T por hora con los 3 cortes y nivel de RH sumado con recorte a [0, 100].
Guarda _ultimo/ens_W70T_sinBp_RH060.csv, _RH280.csv y _RH168.csv (centro recalculado como referencia).
Corre en Modal (CPU): modal run scripts/modal_b1.py --script eval_sinBp.py
"""
import os
import sys
import time

t0 = time.time()
_s = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_pesos_mitades.py")).read()
exec(_s.split("\nA3 = arma(")[0])
from hackathon.metrics import bootstrap_diff

A3 = arma(po3, pt3); A5c = arma(po5, pt5, True); A5s = arma(po5, pt5, False)
W = {n_: tuple(0.7 * A3[i].astype(np.float64) + 0.3 * a5[i].astype(np.float64) for i in range(2)) for n_, a5 in (("con B'", A5c), ("sin B'", A5s))}
Yd = Y.astype(np.float64)
ct = lambda p: [round(score(p[fid == k], Y[fid == k])[0], 5) for k in range(3)]
print(f"\nmitad A5: con B' {score(A5c[0], Y)[0]:.5f} · sin B' {score(A5s[0], Y)[0]:.5f} · {time.time() - t0:.0f} s", flush=True)


def corr_t(Wo, Wt):
    """OOF: sesgo de T por hora con los otros dos cortes; test: con los 3 cortes (como las finales)."""
    o, t = Wo.copy(), Wt.copy(); sz = {}
    for h in range(0, 24, 3):
        for k in range(3):
            o[(fid == k) & (hr == h), :, 1] -= (Wo[(fid != k) & (hr == h)][..., 1] - Yd[(fid != k) & (hr == h)][..., 1]).mean()
        sz[h] = (Wo[hr == h][..., 1] - Yd[hr == h][..., 1]).mean(); t[hr_te == h, :, 1] -= sz[h]
    return o, t, sz


rh = lambda A, c: np.concatenate([np.clip(A[..., :1] + c, 0, 100), A[..., 1:]], -1)
F = {}
for n_, (wo, wt) in W.items():
    o, t, sz = corr_t(wo, wt); F[n_] = (wo, wt, o, t)
    print(f"  {n_}: W70 CV {score(wo, Y)[0]:.8f} · cortes {ct(wo)} · W70T {score(o, Y)[0]:.5f} · + 0.6 {score(rh(o, 0.6), Y)[0]:.5f} "
          f"(cortes {ct(rh(o, 0.6))}) · + 2.8 {score(rh(o, 2.8), Y)[0]:.5f} · sesgo de T por hora {[round(float(x), 3) for x in sz.values()]}", flush=True)
for q, c in (("W70", None), ("W70T + 0.6", 0.6), ("W70T + 2.8", 2.8)):
    a = F["sin B'"][0] if c is None else rh(F["sin B'"][2], c); b = F["con B'"][0] if c is None else rh(F["con B'"][2], c)
    bd = bootstrap_diff(a.astype(np.float32), b.astype(np.float32), Y, days, n_boot=2000)
    print(f"  sin B' − con B', {q}: {bd['diff']:+.5f} · IC90 [{bd['ic90'][0]:+.5f}, {bd['ic90'][1]:+.5f}] · por corte "
          f"{[round(score(a[fid == k], Y[fid == k])[0] - score(b[fid == k], Y[fid == k])[0], 5) for k in range(3)]}", flush=True)
dt = F["sin B'"][3] - F["con B'"][3]
print(f"\ntest, W70T sin B' − con B': media (RH, T, U, V) {np.round(dt.reshape(-1, 4).mean(0), 4).tolist()} · RMS "
      f"{np.round(np.sqrt((dt ** 2).reshape(-1, 4).mean(0)), 4).tolist()}", flush=True)
c_ = 1.68 - float(dt[..., 0].mean())
print(f"centro de RH recalculado para la versión sin B' (1.68 − media de la diferencia de RH): {c_:+.2f}", flush=True)
for c in (0.6, 2.8, round(c_, 2)):
    csv(rh(F["sin B'"][3], c), f"ens_W70T_sinBp_RH{int(round(c * 100)):03d}.csv")
print(f"\nlisto · {time.time() - t0:.0f} s", flush=True)
