"""1 dic, ronda 8 · Hydrogen P2 (paso A) y Fable 3.3.

A. Alinear la media temporal de la mitad A5 con la de la mitad A''' (por píxel, hora y variable, sobre una ventana SIN
   etiquetas): A5_al(t) = A5(t) − media_ventana(A5) + media_ventana(A'''). Hipótesis de Hydrogen: A5 falla en julio por una
   deriva de NIVEL por celda y conserva buenas anomalías. Se mide:
     1. cuánto de la distancia entre mitades es media temporal y cuánto anomalía, en los cortes del CV y en el test
        (ventanas del mismo largo); si en el test no hay más «parte media» que en el CV, no hay deriva que alinear;
     2. en cada corte (ventana = el propio corte, sin usar sus etiquetas para alinear): A5, A5 alineada, A''' y las mezclas
        0.7·A''' + 0.3·A5 (W70) con y sin alinear. Compuerta de Hydrogen: A5 sola mejora ≥ +0.0010 en el corte 2.
   Arma _ultimo/ens_W70al_TRH120.csv (W70 con la A5 alineada en los 33 días del test, T por hora y +1.198 %RH).
B. σ del sesgo de RH privado − público según cómo se repartan los días (serie diaria OOF de W70): días al azar, bloque
   seguido de 10 días en cada posición de una ventana de 33. Y el valor de cada pareja de finales con esas σ.
Usa _ultimo/fam3_mitades.npz y _ultimo/w70_oof_test.npz. Corre en Modal (CPU): modal run scripts/modal_b1.py --script diag_alinea_r8.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import pandas as pd

from hackathon.data import ARTIFACTS, OFICIAL, VARS, load, oof_rows, test_rows
from hackathon.metrics import score

d = load(); OOF, TEST = oof_rows(d), test_rows(d); C = np.asarray(OFICIAL, np.float64)
MD = os.path.join(ARTIFACTS, "models")
z = np.load(os.path.join(MD, "_ultimo", "fam3_mitades.npz"))
A3o, A3t, A5o, A5t = (z[k].astype(np.float64) for k in ("A3_oof", "A3_test", "A5_oof", "A5_test"))
Y, fid, hr, hr_te = z["y"].astype(np.float64), z["fid"], z["hr"], z["hr_te"]
HORAS = list(range(0, 24, 3)); NV = ["RH", "T", "U", "V"]
dia_o = pd.factorize(d.times[OOF].normalize())[0]; dia_t = pd.factorize(d.times[TEST].normalize())[0]
print(f"mitades (CV): A''' {score(A3o, Y)[0]:.5f} · A5 {score(A5o, Y)[0]:.5f} · W70 {score(0.7 * A3o + 0.3 * A5o, Y)[0]:.5f}", flush=True)


def medias(A, h):
    return {q: A[h == q].mean(0) for q in HORAS}                     # por hora: (P, 4)


def alinea(A5, A3, h, s=1.0):
    m5, m3 = medias(A5, h), medias(A3, h); out = A5.copy()
    for q in HORAS:
        out[h == q] -= s * (m5[q] - m3[q])
    return out


def partes(A5, A3, h):
    """Distancia² entre mitades, por variable: total, parte media (por píxel y hora) y fracción."""
    m5, m3 = medias(A5, h), medias(A3, h)
    tot = ((A5 - A3) ** 2).mean((0, 1)); med = np.mean([((m5[q] - m3[q]) ** 2).mean(0) for q in HORAS], 0)
    return tot, med, med / tot


print("\nA.1 · distancia² entre A5 y A''' (por variable RH, T, U, V): total · fracción que es media temporal por píxel y hora", flush=True)
for k in range(3):
    m = fid == k; tot, med, fr = partes(A5o[m], A3o[m], hr[m])
    print(f"  corte {k} ({len(np.unique(dia_o[m]))} días): total {np.round(tot, 4).tolist()} · fracción media {np.round(fr, 3).tolist()}", flush=True)
for nom, m in (("test, días 1–15", dia_t < 15), ("test, días 16–30", (dia_t >= 15) & (dia_t < 30)), ("test, días 9–18 (posible bloque público)", (dia_t >= 8) & (dia_t < 18)),
               ("test, los 33 días", np.ones(len(dia_t), bool))):
    tot, med, fr = partes(A5t[m], A3t[m], hr_te[m])
    print(f"  {nom} ({len(np.unique(dia_t[m]))} días): total {np.round(tot, 4).tolist()} · fracción media {np.round(fr, 3).tolist()}", flush=True)

print("\nA.2 · en cada corte, alineando con la ventana del propio corte (sin etiquetas): score y Δ", flush=True)
A5al = np.empty_like(A5o)
for k in range(3):
    m = fid == k; A5al[m] = alinea(A5o[m], A3o[m], hr[m])
sc = lambda p, m: score(p[m], Y[m])[0]
for k in range(3):
    m = fid == k
    print(f"  corte {k}: A''' {sc(A3o, m):.5f} · A5 {sc(A5o, m):.5f} · A5 alineada {sc(A5al, m):.5f} ({sc(A5al, m) - sc(A5o, m):+.5f}) · "
          f"W70 {sc(0.7 * A3o + 0.3 * A5o, m):.5f} · W70 con A5 alineada {sc(0.7 * A3o + 0.3 * A5al, m):.5f} "
          f"({sc(0.7 * A3o + 0.3 * A5al, m) - sc(0.7 * A3o + 0.3 * A5o, m):+.5f})", flush=True)
T = np.ones(len(fid), bool)
print(f"  total:   A5 alineada {sc(A5al, T) - sc(A5o, T):+.5f} · W70 con A5 alineada {sc(0.7 * A3o + 0.3 * A5al, T) - sc(0.7 * A3o + 0.3 * A5o, T):+.5f}", flush=True)
print("  peso de la A5 alineada en la mezcla (CV): " + " · ".join(
    f"{w:.1f} → {sc((1 - w) * A3o + w * A5al, T):.5f}" for w in (0.0, 0.3, 0.5, 0.7, 1.0)), flush=True)
print("  peso de la A5 sin alinear (CV):           " + " · ".join(
    f"{w:.1f} → {sc((1 - w) * A3o + w * A5o, T):.5f}" for w in (0.0, 0.3, 0.5, 0.7, 1.0)), flush=True)
d2 = sc(A5al, fid == 2) - sc(A5o, fid == 2)
print(f"  compuerta de Hydrogen (A5 sola en el corte 2 ≥ +0.0010): {d2:+.5f} → {'PASA' if d2 >= 0.0010 else 'NO PASA'}", flush=True)

# CSV: W70 con la A5 alineada en el test (ventana = los 33 días), T por hora (sesgo OOF de la mezcla alineada) y +1.198 %RH
Wo = 0.7 * A3o + 0.3 * A5al; Wt = 0.7 * A3t + 0.3 * alinea(A5t, A3t, hr_te); W0t = 0.7 * A3t + 0.3 * A5t
b = np.zeros(24)
for q in HORAS:
    b[q] = (Wo[hr == q][..., 1] - Y[hr == q][..., 1]).mean()
b0 = np.zeros(24)
for q in HORAS:
    b0[q] = ((0.7 * A3o + 0.3 * A5o)[hr == q][..., 1] - Y[hr == q][..., 1]).mean()
out = Wt.copy(); out[..., 1] -= b[hr_te][:, None]; out[..., 0] = np.clip(out[..., 0] + 1.198, 0, 100)
ref = W0t.copy(); ref[..., 1] -= b0[hr_te][:, None]; ref[..., 0] = np.clip(ref[..., 0] + 1.198, 0, 100)
print(f"\n  en el test, la versión alineada cambia frente a W70T + 1.2 (RMS por variable): {np.sqrt(((out - ref) ** 2).mean((0, 1))).round(4).tolist()}", flush=True)
ss = pd.read_csv(os.path.join(os.path.dirname(ARTIFACTS), "data", "sample_submission.csv"), usecols=["id"])
parts = ss["id"].str.split("_", expand=True); tkey = pd.Series(np.arange(len(TEST)), index=d.times[TEST].strftime("%Y%m%d%H"))
ti = tkey.reindex(parts[0]).values.astype(int); px = parts[1].astype(int).values * 35 + parts[2].astype(int).values
df = pd.DataFrame({"id": ss["id"]})
for k_, vv in enumerate(VARS):
    df[vv] = out[ti, px, k_].round(3)
assert df[VARS].notna().all().all()
df.to_csv(os.path.join(MD, "_ultimo", "ens_W70al_TRH120.csv"), index=False)
print("  → _ultimo/ens_W70al_TRH120.csv", flush=True)

# ------------------------------------------------------------------ B. σ del sesgo de RH según el reparto de días
w = np.load(os.path.join(MD, "_ultimo", "w70_oof_test.npz")); res = (w["y"].astype(np.float64) - w["oof"].astype(np.float64))[..., 0].mean(1)
x = pd.Series(res).groupby(dia_o).mean().values; n = len(x); rng = np.random.default_rng(0)
print(f"\nB · serie diaria del residuo de RH (OOF de W70): {n} días · desvío {x.std():.2f} · autocorrelación {np.corrcoef(x[:-1], x[1:])[0, 1]:.2f}", flush=True)
az = []
for ini in range(n - 33 + 1):
    v = x[ini:ini + 33]
    for _ in range(3000):
        p_ = rng.permutation(33); az.append(v[p_[10:]].mean() - v[p_[:10]].mean())
print(f"  días públicos al azar: σ (privado − público) = {np.std(az):.2f}", flush=True)
SIG = {}
for s in range(0, 24):
    dif = [np.r_[x[ini:ini + s], x[ini + s + 10:ini + 33]].mean() - x[ini + s:ini + s + 10].mean() for ini in range(n - 33 + 1)]
    SIG[s] = float(np.sqrt(np.mean(np.square(dif))))
print("  bloque seguido de 10 días que empieza el día s de 33 (raíz del cuadrado medio): " + " · ".join(f"{s}: {v:.2f}" for s, v in SIG.items()), flush=True)
print(f"  primeros 10 días {SIG[0]:.2f} · bloque central (inicio 8–10) {np.mean([SIG[8], SIG[9], SIG[10]]):.2f} · últimos 10 días {SIG[23]:.2f}", flush=True)


def costo(c1, c2, sesgo, sigma, m=200001):
    bb = sesgo + sigma * np.linspace(-7, 7, m); ww = np.exp(-0.5 * ((bb - sesgo) / sigma) ** 2); ww /= ww.sum()
    return float((ww * np.minimum((bb + c1) ** 2, (bb + c2) ** 2)).sum())


K = 1 / (2 * 7.51 * 25.36 * 4); sc_ = float(np.mean([SIG[8], SIG[9], SIG[10]]))
print(f"\n  Δ score esperado en el privado frente a la pareja actual (+1.2, +2.4), con sesgo público −1.68:", flush=True)
for par in ((0.8, 2.6), (0.6, 2.8), (0.3, 3.1), (0.0, 3.4)):
    print(f"    {par}: días al azar (σ {np.std(az):.2f}) {(costo(1.2, 2.4, -1.68, np.std(az)) - costo(*par, -1.68, np.std(az))) * K:+.5f} · "
          f"bloque central (σ {sc_:.2f}) {(costo(1.2, 2.4, -1.68, sc_) - costo(*par, -1.68, sc_)) * K:+.5f} · "
          f"primeros 10 (σ {SIG[0]:.2f}) {(costo(1.2, 2.4, -1.68, SIG[0]) - costo(*par, -1.68, SIG[0])) * K:+.5f}", flush=True)
print("\nlisto", flush=True)
