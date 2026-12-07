"""29 nov (noche): sesgo de temporada de W70 por variable y hora, con validación secuencial honesta, y CSV con correcciones.

En `eval_grupos.py` el sesgo de W70 (predicción − verdad) resultó: RH +1.28, −0.48, −2.40 %RH (cambia de signo entre cortes);
T +0.09, +0.03, +0.14 K (positivo en los 3), y a las 12 UTC +0.26, +0.27, +0.27 K. Aquí, por variable:
  · regla «sesgo de los cortes anteriores»: corte 1 ← corte 0 y corte 2 ← cortes 0–1 (honesta: solo usa el pasado);
  · regla «sesgo del corte anterior»: corte 1 ← corte 0 y corte 2 ← corte 1;
  global o por hora, al 50 % o al 100 %.
El test se corrige con la misma regla aplicada a los 3 cortes. Guarda W70 (OOF y test) en _ultimo/w70_oof_test.npz.
Corre en Modal (CPU): modal run scripts/modal_b1.py --script eval_sesgo.py
"""
import os
import sys
import time

t0 = time.time()
_s = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_pesos_mitades.py")).read()
exec(_s.split("\nA3 = arma(")[0])
A3 = arma(po3, pt3); A5 = arma(po5, pt5, True)
Wo = 0.7 * A3[0].astype(np.float64) + 0.3 * A5[0].astype(np.float64)
Wt = 0.7 * A3[1].astype(np.float64) + 0.3 * A5[1].astype(np.float64)
print(f"\nW70 CV {score(Wo, Y)[0]:.8f} · {time.time() - t0:.0f} s", flush=True)
np.savez_compressed(os.path.join(MD, "_ultimo", "w70_oof_test.npz"), oof=Wo.astype(np.float32), test=Wt.astype(np.float32),
                    y=Y.astype(np.float32), fid=fid, hr=hr, hr_te=hr_te)
ER = Wo - Y.astype(np.float64)
HORAS = list(range(0, 24, 3))
NV = ["RH", "T", "U", "V"]


def sesgo(cortes_, v, por_hora):
    m = np.isin(fid, cortes_)
    if por_hora:
        return {h: float(ER[m & (hr == h)][..., v].mean()) for h in HORAS}
    return float(ER[m][..., v].mean())


def aplica(pred, horas, v, s, enc):
    out = pred.copy()
    if isinstance(s, dict):
        for h in HORAS:
            out[horas == h, :, v] -= enc * s[h]
    else:
        out[..., v] -= enc * s
    out[..., 0] = np.clip(out[..., 0], 0, 100)
    return out


def dscore(k, cortes_, v, por_hora, enc):
    m = fid == k
    p = aplica(Wo[m], hr[m], v, sesgo(cortes_, v, por_hora), enc)
    return score(p, Y[m])[0] - score(Wo[m], Y[m])[0]


n1, n2 = (fid == 1).sum(), (fid == 2).sum()
print("\nΔ score por corte al corregir UNA variable (positivo = mejora). «Anteriores»: 1 ← 0 y 2 ← 0–1; «previo»: 1 ← 0 y 2 ← 1",
      flush=True)
for v in range(4):
    print(f"  {NV[v]}: sesgo por corte {[round(sesgo([k], v, False), 3) for k in range(3)]}", flush=True)
    for por_hora in (False, True):
        for enc in (0.5, 1.0):
            a1 = dscore(1, [0], v, por_hora, enc); a2 = dscore(2, [0, 1], v, por_hora, enc); p2 = dscore(2, [1], v, por_hora, enc)
            print(f"    {'por hora' if por_hora else 'global  '} × {enc:.1f}: corte 1 ← 0 {a1:+.5f} · corte 2 ← 0–1 {a2:+.5f} "
                  f"(media anteriores {(a1 * n1 + a2 * n2) / (n1 + n2):+.5f}) · corte 2 ← 1 {p2:+.5f}", flush=True)

print("\nsesgo de T por hora y corte (K):", flush=True)
for h in HORAS:
    print(f"  {h:02d} UTC  {[round(float(ER[(fid == k) & (hr == h)][..., 1].mean()), 3) for k in range(3)]}", flush=True)

# candidatas para el test: la regla aplicada con los 3 cortes
CAND = {"T_hora_100": [(1, True, 1.0, [0, 1, 2])], "T_hora_50": [(1, True, 0.5, [0, 1, 2])],
        "T_global_100": [(1, False, 1.0, [0, 1, 2])], "RH_T_ultimo_50": [(0, False, 0.5, [2]), (1, False, 0.5, [2])]}
print("\ncandidatas (lo que se resta en el test):", flush=True)
for nom, reglas in CAND.items():
    te = Wt.copy(); txt = []
    for v, por_hora, enc, cs in reglas:
        s = sesgo(cs, v, por_hora); te = aplica(te, hr_te, v, s, enc)
        txt.append(f"{NV[v]} {enc:.1f} × " + (str({h: round(x, 3) for h, x in s.items()}) if por_hora else f"{s:+.3f}"))
    print(f"  {nom}: " + " · ".join(txt), flush=True)
    csv(te, f"ens_W70_sesgo_{nom}.csv")
print(f"\nlisto · {time.time() - t0:.0f} s", flush=True)
