"""1 dic · ronda 8 (Fable 1.5): curva de aprendizaje de la etapa 1 (familia global, bmv3, semillas 10–14, 3 cortes).

Variantes de scripts/etapa1_fisica.py: lc50a / lc50b (50 % de los días de entrenamiento, dos sorteos de bloques de 5 días),
lc75a / lc75b (75 %) y bmve_ref (100 %). Mismo número de pasos de entrenamiento en todas.
Para cada una, con la red SOLA (sin combinar con el ensamble, que vio todos los días): gran escala de 15 y 21 km, bandas y
el paso a 3 km con el B1 lineal de bandas. Ajusta error(n) = a + b·n^(−α) y extrapola a datos infinitos.
Lectura de Fable (ganancia de gran escala del 75 % al 100 %): < 0.003 → techo medido · 0.003–0.006 → limitado por datos ·
> 0.006 → el techo estaba mal estimado.
Uso: modal run scripts/modal_b1.py --script eval_curva_r8.py"""
import os
import sys

sys.argv = [sys.argv[0], "bmve_ref"]
_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_r11.py")).read()
exec(_src.split("\nR = {}")[0])

FR = {"lc50a": 0.5, "lc50b": 0.5, "lc75a": 0.75, "lc75b": 0.75, "bmve_ref": 1.0}
T = {}
for n, f in FR.items():
    g5, g7 = LB(n, 5), LB(n, 7); ba, bb = LB(n, "a5"), LB(n, "b5")
    pl = lineal_b(np.column_stack([ba.reshape(len(OOF), -1), bb.reshape(len(OOF), -1)]))
    T[n] = dict(f=f, g5=cv(g5, yb[5]), g5k=[cv(g5[fid == k], yb[5][fid == k]) for k in range(3)], g7=cv(g7, yb[7]),
                bandas=(cv(ba, ya) + cv(bb, ybj)) / 2, km3=score(pl, Y)[0], km3k=[score(pl[fid == k], Y[fid == k])[0] for k in range(3)])
    print(f"{n:9s} ({int(f * 100):3d} % de los días): 15 km {T[n]['g5']:.5f} {[round(x, 4) for x in T[n]['g5k']]} · 21 km {T[n]['g7']:.5f} · "
          f"bandas {T[n]['bandas']:.5f} · a 3 km (B1 lineal de bandas) {T[n]['km3']:.5f} {[round(x, 4) for x in T[n]['km3k']]}", flush=True)

print("\ncurva (media de los dos sorteos) y lectura", flush=True)
for clave, nom in (("g5", "gran escala de 15 km"), ("g7", "gran escala de 21 km"), ("bandas", "bandas de altura"), ("km3", "a 3 km (B1 lineal de bandas)")):
    s50 = np.mean([T["lc50a"][clave], T["lc50b"][clave]]); s75 = np.mean([T["lc75a"][clave], T["lc75b"][clave]]); s100 = T["bmve_ref"][clave]
    d1, d2 = s75 - s50, s100 - s75
    txt = (f"  {nom}: 50 % {s50:.5f} · 75 % {s75:.5f} · 100 % {s100:.5f} · ganancia 50→75 {d1:+.5f} · 75→100 {d2:+.5f} · "
           f"entre sorteos: 50 % ±{abs(T['lc50a'][clave] - T['lc50b'][clave]) / 2:.5f} · 75 % ±{abs(T['lc75a'][clave] - T['lc75b'][clave]) / 2:.5f}")
    if d1 > 0 and d2 > 0:
        ro = d1 / d2; al = np.linspace(0.05, 4, 4000); g = (0.5 ** -al - 0.75 ** -al) / (0.75 ** -al - 1)
        a_ = float(al[int(np.argmin(np.abs(g - ro)))]); falta = d2 / (0.75 ** -a_ - 1)
        txt += f" · exponente ajustado α = {a_:.2f} → con datos infinitos faltaría {falta:+.5f}"
    txt += f" · con α = 1 faltaría {3.0 * d2:+.5f}; con α = 0.5, {6.46 * d2:+.5f}"
    print(txt, flush=True)
print("\nlisto", flush=True)
