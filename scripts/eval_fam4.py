"""1 dic · ronda 8 (Hydrogen P3): familia «por escena» (etapa 1 con los 14 canales físicos estandarizados dentro de cada
instante: bmve14 → fisev). Misma receta que eval_fam3.py para la familia por hora.

Mitad AE = base + B1 lineal sobre mixfisev + U-Net con bandas b1fen (6 semillas, bloques 5 y 7) + B1 lineal de bandas (LH)
+ pieza secuencial (fisev, contraste de valle). Imprime AE sola, la correlación de errores con las otras mitades y mezclas
w3·A3 + w4·AE + w5·A5 (CV honesto). Guarda las mitades en _ultimo/fam4_mitades.npz y arma CSV:
  ens_fam4_AEsola.csv           AE sola, sin correcciones (comparable con A3U 0.52486, A4 0.52388 y A5U 0.52286)
  ens_fam4_<w3>_<w4>_<w5>.csv   mezclas con la corrección de T por hora (sesgo OOF de esa mezcla) y +1.198 %RH
                                (comparables con W70T + RH, público 0.52810)
Corre en Modal (CPU): modal run scripts/modal_b1.py --script eval_fam4.py
"""
import os
import sys
import time

t0 = time.time()
_s = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_pesos_mitades.py")).read()
exec(_s.split("\nA3 = arma(")[0])

N4 = "fisev"
print(f"\npiezas de las mitades actuales listas · {time.time() - t0:.0f} s; ahora la tercera familia ({N4})", flush=True)
p4 = piezas("mixfisev", "b1fen"); qb4 = pieza_bandas(N4); s4 = secuencial(N4, EXTRAS, 300.0)
A3 = arma(po3, pt3); A5 = arma(po5, pt5, True)
cortes = lambda h: [round(score(h[fid == k], Y[fid == k])[0], 5) for k in range(3)]
A4 = {}
for v in ("G", "LH"):
    po4, pt4 = junta(p4[v], bq(qb4), ([s4[0]], [s4[1]]))
    A4[v] = arma(po4, pt4)
    print(f"  AE ({v}) CV {score(A4[v][0], Y)[0]:.5f} · cortes {cortes(A4[v][0])}", flush=True)
v4 = max(A4, key=lambda v: score(A4[v][0], Y)[0]); A4 = A4[v4]
Yd = Y.astype(np.float64); Cc = np.asarray(OFICIAL)
e = {n_: (h[0].astype(np.float64) - Yd) / Cc for n_, h in (("A'''", A3), ("AE", A4), ("A5", A5))}
print(f"\nmitades (CV): A''' {score(A3[0], Y)[0]:.5f} · AE ({v4}) {score(A4[0], Y)[0]:.5f} · A5 {score(A5[0], Y)[0]:.5f}", flush=True)
for a, b in (("A'''", "AE"), ("AE", "A5"), ("A'''", "A5")):
    print(f"  correlación de errores {a}–{b}: {np.corrcoef(e[a].ravel(), e[b].ravel())[0, 1]:.4f}", flush=True)
np.savez_compressed(os.path.join(MD, "_ultimo", "fam4_mitades.npz"),
                    **{f"{n_}_{p}": h[i].astype(np.float32) for n_, h in (("A3", A3), ("AE", A4), ("A5", A5)) for i, p in ((0, "oof"), (1, "test"))},
                    y=Y.astype(np.float32), fid=fid, hr=hr, hr_te=hr_te)

mix = lambda w3, w4, w5: tuple(w3 * A3[i].astype(np.float64) + w4 * A4[i].astype(np.float64) + w5 * A5[i].astype(np.float64) for i in range(2))
GRID = [(0.7, 0.0, 0.3), (0.6, 0.1, 0.3), (0.5, 0.2, 0.3), (0.35, 0.35, 0.3), (0.2, 0.5, 0.3), (0.0, 0.7, 0.3),
        (0.55, 0.3, 0.15), (0.7, 0.3, 0.0), (0.5, 0.5, 0.0), (0.0, 1.0, 0.0)]
print("\nmezclas w3·A''' + w4·AE + w5·A5 (CV honesto):", flush=True)
R = {}
for w in GRID:
    R[w] = mix(*w)
    print(f"  {w}  CV {score(R[w][0], Y)[0]:.5f} · cortes {cortes(R[w][0])}", flush=True)
rep("  (0.35, 0.35, 0.3) contra W70", R[(0.35, 0.35, 0.3)][0], R[(0.7, 0.0, 0.3)][0])
rep("  (0.7, 0.3, 0.0) contra W70", R[(0.7, 0.3, 0.0)][0], R[(0.7, 0.0, 0.3)][0])


def con_TRH(Wo, Wt):
    out = Wt.copy(); b = np.zeros(24)
    for h in range(0, 24, 3):
        b[h] = (Wo[hr == h][..., 1] - Yd[hr == h][..., 1]).mean()
    out[..., 1] -= b[hr_te][:, None]
    out[..., 0] = np.clip(out[..., 0] + 1.198, 0, 100)
    return out


csv(A4[1].astype(np.float64), "ens_fam4_AEsola.csv")
for w in [(0.7, 0.0, 0.3), (0.5, 0.2, 0.3), (0.35, 0.35, 0.3), (0.55, 0.3, 0.15), (0.7, 0.3, 0.0)]:
    csv(con_TRH(*R[w]), "ens_fam4_" + "_".join(str(int(round(x * 100))) for x in w) + ".csv")
print(f"\nlisto · {time.time() - t0:.0f} s", flush=True)
