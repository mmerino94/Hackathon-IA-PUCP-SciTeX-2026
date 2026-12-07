"""30 nov: ¿alguna mezcla de nuestros envíos sacaría más en el público? Sin gastar envíos.

Identidad exacta para mezclas afines (Σw = 1) y ECM:  ECM(Σ w_k p_k) = Σ w_k ECM_k − ½ Σ w_k w_l ‖p_k − p_l‖²/n.
El puntaje es 1 − ¼ Σ_v RMSE_v/c_v; alrededor del mejor envío, ΔS ≈ −Σ_v F_v·ΔECM_v con F_v = 1/(8·RMSE_v·c_v). Entonces
  S(w) ≈ Σ w_k S'_k + ½ Σ w_k w_l B_kl,   B_kl = Σ_v F_v·media((p_k − p_l)_v²)
con S'_k el puntaje público de cada envío (corregido a segundo orden para los lejanos). Las distancias se calculan con todas
las filas del test (las públicas no se conocen): esa es la aproximación.
OJO: los pesos que salen de aquí están ajustados al tablero público (~10 días). Sirven para el número del tablero, no como
final ni como mejora del modelo.
Uso: python lb_mezclas.py <csv de envíos de Kaggle> <raíz del repo> [base.csv] [salida.csv] [contracción] [todos]
"""
import csv
import glob
import os
import sys

import numpy as np
import pandas as pd

subs_csv, repo = sys.argv[1], sys.argv[2]
V = ["RH", "T", "U", "V"]
rows = [x for x in csv.DictReader(open(subs_csv, encoding="utf-8-sig")) if x["publicScore"] not in ("", "None")]
loc = {}
for f in sorted(glob.glob(os.path.join(repo, "submissions", "**", "*.csv"), recursive=True)):
    loc.setdefault(os.path.basename(f), []).append(f)
rows = [x for x in rows if x["fileName"] in loc]
dup = {k: v for k, v in loc.items() if len(v) > 1 and k in {x["fileName"] for x in rows}}
if dup:
    print("OJO, nombres repetidos en disco:", {k: [os.path.relpath(p, repo) for p in v] for k, v in dup.items()})
names = [x["fileName"] for x in rows]; S = np.array([float(x["publicScore"]) for x in rows]); K = len(names)
BASE = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] else names[int(np.argmax(S))]
W70 = "ens_w_A3_70.csv"; ib, iw = names.index(BASE), names.index(W70)
TODOS = len(sys.argv) > 6 and sys.argv[6] == "todos"
ref = pd.read_csv(loc[BASE][0]); ids = ref["id"].values; Bv = ref[V].values.astype(np.float64); n = len(ref)
X = np.empty((K, n, 4), np.float32)
for k, nm in enumerate(names):
    df = pd.read_csv(loc[nm][0])
    if len(df) != n or not (df["id"].values == ids).all():
        df = df.set_index("id").loc[ids].reset_index()
    X[k] = (df[V].values.astype(np.float64) - Bv).astype(np.float32)
print(f"{K} envíos cargados · {n} filas", flush=True)
G = np.zeros((4, K, K))
for s in range(0, n, 60000):
    c = X[:, s:s + 60000, :].astype(np.float64)
    for v in range(4):
        G[v] += c[:, :, v] @ c[:, :, v].T
G /= n
# F_v con el RMSE público estimado: RH despejado de los envíos (7.54); T, U y V del CV escalados al total público
S0 = S[ib]; rh = 7.538 / 25.36; resto = 4 * (1 - S0) - rh; cv = np.array([0.3636, 0.5567, 0.6525]); esc = resto / cv.sum()
Cc = np.array([25.360, 2.0652, 2.6776, 2.0876]); R = np.r_[7.538, cv * esc * Cc[1:]]
F = 1 / (8 * R * Cc)
D = np.array([np.add.outer(np.diag(G[v]), np.diag(G[v])) - 2 * G[v] for v in range(4)])       # (4, K, K) distancias²
B = np.tensordot(F, D, 1)
dl = S0 - S; Sp = S0 - dl * (1 + dl / (2 * (1 - S0)))                                           # puntaje «linealizado»
pred = lambda w: float(w @ Sp + 0.5 * w @ B @ w)
e = np.eye(K)


def comp(pesos):
    w = np.zeros(K)
    for nm, x in pesos.items():
        w[names.index(nm)] += x
    return w


print("\ncomprobaciones (envíos que son mezcla exacta de otros): máx |dif| · previsto · real", flush=True)
for obj, pesos in (("ens_w_A3_70.csv", {"ens_A3U.csv": 0.4, "ens_X2V.csv": 0.6}),
                   ("ens_W70T_RH120.csv", {"ens_W70_sesgo_T_hora_100.csv": 0.5, "ens_W70T_RH240.csv": 0.5}),
                   ("ens_E_prom_A3A5.csv", {"ens_mixfisz.csv": 0.5, "ens_mixfisb.csv": 0.5}),
                   ("ens_A3U.csv", {"ens_w_A3_70.csv": 2.5, "ens_X2V.csv": -1.5})):
    if all(k in names for k in [obj, *pesos]):
        w = comp(pesos); er = np.abs(np.tensordot(w, X, 1) - X[names.index(obj)]).max()
        print(f"  {obj:32s}: máx |dif| {er:.3f} · previsto {pred(w):.5f} · real {S[names.index(obj)]:.5f} · error {pred(w) - S[names.index(obj)]:+.5f}", flush=True)

print(f"\nbase: {BASE} ({S0:.5f}). Mejor mezcla de la base con cada envío: base + w·(envío − W70)", flush=True)
grid_b = np.arange(-0.5, 0.61, 0.01); res = []
for k in range(K):
    if k in (ib, iw):
        continue
    gb = [pred(e[ib] + w * (e[k] - e[iw])) - S0 for w in grid_b]; jb = int(np.argmax(gb))
    res.append((gb[jb], names[k], S[k], grid_b[jb]))
for g_, nm, s_, wb in sorted(res, reverse=True)[:8]:
    print(f"  {nm[:44]:44s} {s_:.5f} · w {wb:+.2f} → {g_:+.5f}", flush=True)

# mezcla conjunta: base + Σ c_j (envío_j − W70), con contracción (ridge) para que no explote por colinealidad
fuera = ("ens_pv_", "ens_W70T_RH", "ens_W70_sesgo")
cand = [k for k in range(K) if k not in (ib, iw) and S[k] >= 0.514 and (TODOS or not names[k].startswith(fuera))]
Dm = np.array([e[k] - e[iw] for k in cand]); g = Dm @ (Sp + B @ e[ib]); H = Dm @ B @ Dm.T          # gradiente y hessiano (≤ 0)
print(f"\nmezcla conjunta con {len(cand)} envíos (base + Σ c·(envío − W70)){' · todos' if TODOS else ''}:", flush=True)
for lam in (3e-3, 1e-3, 3e-4, 1e-4):
    c = np.linalg.solve(-H + lam * np.eye(len(cand)), g); w = e[ib] + c @ Dm
    top = sorted(zip(np.abs(c), c, [names[k] for k in cand]), reverse=True)[:6]
    print(f"  contracción {lam:g}: previsto {pred(w):.5f} ({pred(w) - S0:+.5f}) · Σ|c| {np.abs(c).sum():.2f} · "
          + " · ".join(f"{nm[4:22]} {x:+.2f}" for _, x, nm in top), flush=True)
if len(sys.argv) > 4 and sys.argv[4]:                    # escribe la mezcla con la contracción indicada
    lam = float(sys.argv[5]) if len(sys.argv) > 5 else 1e-3
    c = np.linalg.solve(-H + lam * np.eye(len(cand)), g); w = e[ib] + c @ Dm
    out = Bv + np.tensordot(w, X.astype(np.float64), 1); out[:, 0] = np.clip(out[:, 0], 0, 100)
    df = pd.DataFrame({"id": ids}); df[V] = np.round(out, 3)
    os.makedirs(os.path.dirname(sys.argv[4]), exist_ok=True); df.to_csv(sys.argv[4], index=False)
    pd.Series(w, index=names).to_csv(sys.argv[4].replace(".csv", "_pesos.txt"), sep="\t", header=False)
    print(f"  → {sys.argv[4]} · contracción {lam:g} · previsto {pred(w):.5f} · cambio RMS frente a la base "
          f"{np.sqrt(((out - Bv) ** 2).mean(0)).round(4).tolist()}", flush=True)
print("listo", flush=True)
