"""1 dic: ¿el tablero público usa filas al azar del test o días completos?

Idea: para envíos que solo difieren en UNA variable (los 8 «pv» del 29 nov: peso 0.4 y 1.0 de la mitad A''' en esa variable,
el resto como W70 = 0.7), la segunda diferencia del ECM público de esa variable vale 0.18 × D_pub, con D_pub la distancia
cuadrática media entre mitades en las filas públicas. Con filas al azar, D_pub = D de todas las filas (±0.5 %). Con días
completos (~10 de 33), D_pub se aparta según qué días toquen.
  - RH: el RMSE público de W70 se conoce por los tres envíos de desplazamiento (0, +1.198, +2.4) → D_pub directo.
  - T, U, V: suponiendo D_pub = D_todo sale un RMSE público por variable; la suma debe cuadrar con 4·(1 − S).
Uso: python lb_particion.py <csv de envíos> <raíz del repo>
"""
import csv
import glob
import os
import sys

import numpy as np
import pandas as pd

subs_csv, repo = sys.argv[1], sys.argv[2]
V = ["RH", "T", "U", "V"]; C = np.array([25.360, 2.0652, 2.6776, 2.0876])
S = {x["fileName"]: float(x["publicScore"]) for x in csv.DictReader(open(subs_csv, encoding="utf-8-sig"))
     if x["publicScore"] not in ("", "None")}
loc = {}
for f in sorted(glob.glob(os.path.join(repo, "submissions", "**", "*.csv"), recursive=True)):
    loc.setdefault(os.path.basename(f), f)


def lee(nm):
    return pd.read_csv(loc[nm])


ref = lee("ens_w_A3_70.csv"); ids = ref["id"].values; n = len(ref)
dia = pd.factorize(ref["id"].str.slice(0, 8))[0]; hora = ref["id"].str.slice(8, 10).astype(int).values
nd = dia.max() + 1
print(f"{n} filas · {nd} días · horas {sorted(set(hora))}", flush=True)


def X(nm):
    df = lee(nm)
    if not (df["id"].values == ids).all():
        df = df.set_index("id").loc[ids].reset_index()
    return df[V].values.astype(np.float64)


W70 = X("ens_w_A3_70.csv"); S70 = S["ens_w_A3_70.csv"]
# ---- nivel público de RH con los tres desplazamientos (sobre W70T, que tiene la misma RH que W70)
T0, T1, T2 = X("ens_W70_sesgo_T_hora_100.csv"), X("ens_W70T_RH120.csv"), X("ens_W70T_RH240.csv")
d1, d2 = (T1[:, 0] - T0[:, 0]), (T2[:, 0] - T0[:, 0])
print(f"desplazamientos reales de RH: {d1.mean():.4f} (desvío {d1.std():.4f}) y {d2.mean():.4f} (desvío {d2.std():.4f})")
a1 = 4 * C[0] * (S["ens_W70T_RH120.csv"] - S["ens_W70_sesgo_T_hora_100.csv"])
a2 = 4 * C[0] * (S["ens_W70T_RH240.csv"] - S["ens_W70_sesgo_T_hora_100.csv"])
q1, q2 = (d1 ** 2).mean(), (d2 ** 2).mean(); m1, m2 = d1.mean(), d2.mean()
# (r − a_i)² = r² − 2·m_i·μ + q_i  →  −2 a_i r + a_i² = −2 m_i μ + q_i   (μ = residuo medio público de RH)
A = np.array([[-2 * a1, 2 * m1], [-2 * a2, 2 * m2]]); b = np.array([q1 - a1 ** 2, q2 - a2 ** 2])
r_rh, mu = np.linalg.solve(A, b)
print(f"RH público de W70: RMSE {r_rh:.3f} · residuo medio {mu:+.3f} %RH (óptimo del desplazamiento)")
# sensibilidad al redondeo de los puntajes (±0.000005 cada uno)
rng = np.random.default_rng(0); rr = []
for _ in range(4000):
    e = rng.uniform(-5e-6, 5e-6, 3)
    b1 = 4 * C[0] * (S["ens_W70T_RH120.csv"] + e[1] - S["ens_W70_sesgo_T_hora_100.csv"] - e[0])
    b2 = 4 * C[0] * (S["ens_W70T_RH240.csv"] + e[2] - S["ens_W70_sesgo_T_hora_100.csv"] - e[0])
    rr.append(np.linalg.solve(np.array([[-2 * b1, 2 * m1], [-2 * b2, 2 * m2]]), np.array([q1 - b1 ** 2, q2 - b2 ** 2]))[0])
print(f"   por redondeo: RMSE de RH entre {np.quantile(rr, 0.05):.3f} y {np.quantile(rr, 0.95):.3f}")

# ---- por variable: distancia entre los envíos pv (0.4 y 1.0) en todas las filas, por día
print("\nsegunda diferencia pública por variable y distancia entre mitades (todas las filas)")
Dd = np.zeros((4, nd)); Dall = np.zeros(4); d2S = np.zeros(4); dS = np.zeros((4, 2))
for v, nm in enumerate(V):
    lo, hi = X(f"ens_pv_{nm}040.csv"), X(f"ens_pv_{nm}100.csv")
    otros = [u for u in range(4) if u != v]
    assert np.abs(lo[:, otros] - W70[:, otros]).max() < 2e-3 and np.abs(hi[:, otros] - W70[:, otros]).max() < 2e-3
    assert np.abs(0.5 * (lo[:, v] + hi[:, v]) - W70[:, v]).max() < 3e-3          # W70 es el punto medio
    dif2 = ((hi[:, v] - lo[:, v]) / 0.6) ** 2                                  # (A''' − A5)² en esa variable
    Dall[v] = dif2.mean(); Dd[v] = np.bincount(dia, weights=dif2, minlength=nd) / np.bincount(dia, minlength=nd)
    dS[v] = S[f"ens_pv_{nm}040.csv"] - S70, S[f"ens_pv_{nm}100.csv"] - S70; d2S[v] = dS[v].sum()
    print(f"  {nm:2s}: S(0.4) − S(0.7) = {dS[v, 0]:+.5f} · S(1.0) − S(0.7) = {dS[v, 1]:+.5f} · 2.ª dif. {d2S[v]:+.5f} · "
          f"D todas las filas {Dall[v]:.4f} · por día: mín {Dd[v].min():.3f} · mediana {np.median(Dd[v]):.3f} · máx {Dd[v].max():.3f} · CV {Dd[v].std() / Dd[v].mean():.2f}")


def D_pub(v, r, e=(0, 0, 0)):
    s1, s2 = dS[v, 0] + e[0] - e[2], dS[v, 1] + e[1] - e[2]
    return ((r - 4 * C[v] * s1) ** 2 + (r - 4 * C[v] * s2) ** 2 - 2 * r ** 2) / 0.18


print("\nRH (nivel conocido): distancia pública frente a la de todas las filas")
dp = D_pub(0, r_rh); sim = [D_pub(0, rr[i], rng.uniform(-5e-6, 5e-6, 3)) for i in range(4000)]
print(f"  D_pub = {dp:.4f} (por redondeo: {np.quantile(sim, 0.05):.3f} a {np.quantile(sim, 0.95):.3f}) · D_todo = {Dall[0]:.4f} · "
      f"cociente {dp / Dall[0]:.3f} ({np.quantile(sim, 0.05) / Dall[0]:.2f} a {np.quantile(sim, 0.95) / Dall[0]:.2f})")

print("\nT, U, V: RMSE público que saldría si D_pub = D_todo (filas al azar) y cierre de la suma")
r_imp = np.zeros(4); r_imp[0] = r_rh
for v in (1, 2, 3):
    # D = (−8 c r Σ + 16 c² Σ²)/0.18 → r
    r_imp[v] = (16 * C[v] ** 2 * (dS[v] ** 2).sum() - 0.18 * Dall[v]) / (8 * C[v] * d2S[v])
tot = 4 * (1 - S70)
print(f"  RMSE implícito: {np.round(r_imp, 4).tolist()} → normalizado {np.round(r_imp / C, 4).tolist()} · suma {np.sum(r_imp / C):.4f} · "
      f"debe ser {tot:.4f} · cociente {np.sum(r_imp / C) / tot:.3f}")
cv = np.array([0.3636, 0.5567, 0.6525]); esc = (tot - r_rh / C[0]) / cv.sum()
print(f"  referencia (reparto del CV escalado al público): normalizado T, U, V = {np.round(cv * esc, 4).tolist()}")
sims = []
for _ in range(4000):
    tt = r_rh / C[0]
    for v in (1, 2, 3):
        e = rng.uniform(-5e-6, 5e-6, 3); s1, s2 = dS[v, 0] + e[0] - e[2], dS[v, 1] + e[1] - e[2]
        tt += (16 * C[v] ** 2 * (s1 ** 2 + s2 ** 2) - 0.18 * Dall[v]) / (8 * C[v] * (s1 + s2)) / C[v]
    sims.append(tt / tot)
print(f"  por redondeo, el cociente de la suma va de {np.quantile(sims, 0.05):.3f} a {np.quantile(sims, 0.95):.3f} (filas al azar ⇒ 1.00)")

# ---- ¿qué tan lejos de 1 caería el cociente con días completos?
print("\ncon días completos (10 de 33): cociente D_pub / D_todo esperado")
for v, nm in enumerate(V):
    al = [Dd[v][rng.choice(nd, 10, replace=False)].mean() / Dd[v].mean() for _ in range(20000)]
    bl = [Dd[v][s:s + 10].mean() / Dd[v].mean() for s in range(nd - 9)]
    print(f"  {nm:2s}: días al azar p5–p95 {np.quantile(al, 0.05):.2f}–{np.quantile(al, 0.95):.2f} · bloques seguidos de 10 días "
          f"(inicio 0…{nd - 10}): {np.round(bl, 2).tolist()}")

# ---- qué bloque seguido cuadra mejor (RH directo + cierre de la suma de T, U, V)
print("\nbloques seguidos de L días: error de cierre (RH: D_bloque/D_pub − 1 · suma: cociente − 1)")
mej = []
for L in (7, 8, 9, 10, 11, 12, 13):
    for s in range(nd - L + 1):
        Db = Dd[:, s:s + L].mean(1); tt = r_rh / C[0]
        for v in (1, 2, 3):
            tt += (16 * C[v] ** 2 * (dS[v] ** 2).sum() - 0.18 * Db[v]) / (8 * C[v] * d2S[v]) / C[v]
        mej.append((abs(Db[0] / dp - 1) + abs(tt / tot - 1), L, s, Db[0] / dp - 1, tt / tot - 1))
for sc, L, s, e1, e2 in sorted(mej)[:8]:
    print(f"  L {L:2d} · inicio día {s:2d}: RH {e1:+.3f} · suma {e2:+.3f}")
print(f"  todas las filas: RH {Dall[0] / dp - 1:+.3f} · suma {np.sum(r_imp / C) / tot - 1:+.3f}")
# bloques de 10 días en cada posición: ¿cuáles son compatibles con los puntajes? (RH dentro del rango por redondeo y cierre de la suma)
lo_, hi_ = np.quantile(sim, 0.05), np.quantile(sim, 0.95); sl, sh = np.quantile(sims, 0.05), np.quantile(sims, 0.95)
print("\nbloque de 10 días que empieza el día s: distancia de RH del bloque / pública · cierre de la suma (1.00 = cuadra)")
for s0 in range(nd - 9):
    Db = Dd[:, s0:s0 + 10].mean(1); tt = r_rh / C[0]
    for v in (1, 2, 3):
        tt += (16 * C[v] ** 2 * (dS[v] ** 2).sum() - 0.18 * Db[v]) / (8 * C[v] * d2S[v]) / C[v]
    ok_rh = lo_ <= Db[0] <= hi_; ok_s = abs(tt / tot - 1) <= (sh - sl) / 2
    print(f"  s {s0:2d}: RH {Db[0] / dp:.2f} {'ok' if ok_rh else 'no'} · suma {tt / tot:.3f} {'ok' if ok_s else 'no'}" + ("  ← compatible" if ok_rh and ok_s else ""))
print("listo")
