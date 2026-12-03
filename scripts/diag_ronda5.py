"""28 nov · compuertas de la ronda 5 (CPU, sin envíos). CV con origen móvil, filas evaluadas de los 3 cortes.

  O   oráculos del paso a 3 km (B1 lineal conjunto, ridge λ = 100 como rfit, estado verdadero del WRF):
        15 km (14×7, referencia ~0.7128) · 21 km (10×5; ¿es el 0.675 del 26 nov?) ·
        21 km × 2 bandas de altura y 15 km × 2 bandas (Fable B.1: media sobre y bajo la mediana del DEM de cada bloque) ·
        cota con K = 98 y 196 componentes principales por variable (Fable 1a: lo mejor de cualquier estado lineal de K números)
      compuertas de Fable: 1a cota98 ≥ oráculo 15 km + 0.02; 1b 21 km×2 ≥ +0.008 o 15 km×2 ≥ +0.015 en los 3 cortes
  M   momentos del viento dentro de cada bloque de 5×5 (Terra B2, MWR): score de P1LHT corrigiendo exactamente el error en
      ese subespacio (K = 2: contrastes este-oeste y norte-sur; K = 4: + interacción y curvatura); compuerta K=2 ≥ +0.004
  E   fracción del MSE de P1LHT por tercil de altura (Fable C.3 #20) y del oráculo de 15 km
  V   oráculo de 15 km por variable y hora (Fable C.3 #19)
  G   saltos del GFS hora a hora (Fable C.3 #21): |ΔX| medio del dominio por hora UTC
Corre en Modal (CPU): modal run scripts/modal_b1.py --script diag_ronda5.py
"""
import os
import sys

sys.argv = [sys.argv[0], "T"]
_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_b1lin.py")).read()
exec(_src.split("p3 = piezas(")[0])          # d, OOF, Y, fid, hr, H, Yf, CO, piezas, arma, score, ...

from hackathon.data import EVAL_HOURS
ntr = d.n_tr; HR = d.times.hour.values; Cc = np.asarray(OFICIAL); nv = ["RH", "T", "U", "V"]
dem = d.dem.astype(np.float64)                     # (70, 35), fila 0 = sur, como el WRF
Y4 = d.Y.astype(np.float64)                        # (ntr, 70, 35, 4)
sc4 = lambda p, y: 1 - (np.sqrt(((p - y) ** 2).reshape(-1, 4).mean(0)) / Cc).mean()


def bloques(b):
    return Y4.reshape(ntr, 70 // b, b, 35 // b, b, 4).mean((2, 4)).reshape(ntr, -1)


def bandas(b):
    """Media de los píxeles sobre y bajo la mediana de altura de cada bloque b×b → (ntr, 2·nb·4)."""
    nb_r, nb_c = 70 // b, 35 // b; out = []
    for j in range(nb_r):
        for i in range(nb_c):
            z = dem[j * b:(j + 1) * b, i * b:(i + 1) * b]; Yb = Y4[:, j * b:(j + 1) * b, i * b:(i + 1) * b]
            alta = z >= np.median(z)
            out += [Yb[:, alta].mean(1), Yb[:, ~alta].mean(1)]
    return np.concatenate(out, 1)


def oraculo(S, lam=100.0):
    """B1 lineal conjunto (como rfit) con el estado S verdadero; score por corte sobre las filas evaluadas."""
    res = []
    for k in range(3):
        tr, va = fold_masks(d, k); fl = np.where(tr[:ntr])[0]; ev = np.where(va[:ntr] & np.isin(HR[:ntr], EVAL_HOURS))[0]
        mu, sd = S[fl].mean(0), S[fl].std(0) + 1e-9
        Z = np.column_stack([(S[fl] - mu) / sd, H[fl] * 3]); ym = Yf[fl].mean(0)
        B = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (Yf[fl] - ym))
        p = np.column_stack([(S[ev] - mu) / sd, H[ev] * 3]) @ B + ym
        res.append((sc4(p, Yf[ev]), p, ev))
    return res


def cota_pca(K):
    res = []
    for k in range(3):
        tr, va = fold_masks(d, k); fl = np.where(tr[:ntr])[0]; ev = np.where(va[:ntr] & np.isin(HR[:ntr], EVAL_HOURS))[0]
        rec = np.empty((len(ev), 2450, 4))
        for v in range(4):
            A = Y4[fl][..., v].reshape(len(fl), -1); m = A.mean(0)
            _, _, vt = np.linalg.svd(A - m, full_matrices=False)
            Bv = Y4[ev][..., v].reshape(len(ev), -1) - m
            rec[..., v] = Bv @ vt[:K].T @ vt[:K] + m
        res.append(sc4(rec.reshape(len(ev), -1), Yf[ev]))
    return res


print("O · oráculos del paso a 3 km (score por corte · media)", flush=True)
O = {}
for nom, S in (("15 km (14×7)", bloques(5)), ("21 km (10×5)", bloques(7)), ("21 km × 2 bandas", bandas(7)),
               ("15 km × 2 bandas", bandas(5))):
    r = oraculo(S); O[nom] = r
    print(f"  {nom:18s} {S.shape[1]:4d} rasgos · cortes {[round(x[0], 4) for x in r]} · media {np.mean([x[0] for x in r]):.4f}", flush=True)
r300 = oraculo(bandas(5), 300.0)
print(f"  15 km × 2 bandas λ=300 · cortes {[round(x[0], 4) for x in r300]} · media {np.mean([x[0] for x in r300]):.4f}", flush=True)
for K in (98, 196):
    c = cota_pca(K)
    print(f"  cota PCA K={K:3d} por variable · cortes {[round(x, 4) for x in c]} · media {np.mean(c):.4f}", flush=True)
ref = np.array([x[0] for x in O["15 km (14×7)"]])
print(f"  compuerta 1b: 21 km×2 − 15 km = {np.round(np.array([x[0] for x in O['21 km × 2 bandas']]) - ref, 4).tolist()} (pide ≥ +0.008) · "
      f"15 km×2 − 15 km = {np.round(np.array([x[0] for x in O['15 km × 2 bandas']]) - ref, 4).tolist()} (pide ≥ +0.015)", flush=True)

# ------------------------------------------------ V: oráculo de 15 km por variable y hora
print("\nV · oráculo de 15 km: RMSE/c por variable y hora (los 3 cortes juntos)", flush=True)
P15 = np.concatenate([x[1] for x in O["15 km (14×7)"]]); EV = np.concatenate([x[2] for x in O["15 km (14×7)"]])
Eo = (P15 - Yf[EV]).reshape(len(EV), 70, 35, 4)
print(f"  por variable {np.round(np.sqrt((Eo ** 2).reshape(-1, 4).mean(0)) / Cc, 4).tolist()}", flush=True)
for h in range(0, 24, 3):
    m = HR[EV] == h
    print(f"  {h:02d} {np.round(np.sqrt((Eo[m] ** 2).reshape(-1, 4).mean(0)) / Cc, 4).tolist()}", flush=True)

# ------------------------------------------------ P1LHT
VAR = {"G": {}, "LH": {"tau": 60.0, "lam_h": 3000.0}}
p3 = piezas("mixfisz", "b1fz"); p5 = piezas("mixfisb", "b1fb")
ho = (arma(*p3["G"])[0].astype(np.float64) + arma(*p5["LH"], True)[0].astype(np.float64)) / 2
E = (ho - Y.astype(np.float64)).reshape(len(ho), 70, 35, 4)
print(f"\nP1LHT CV {score(ho, Y)[0]:.5f}", flush=True)

# ------------------------------------------------ M: momentos dentro de los bloques de 5×5
ii, jj = np.meshgrid(np.arange(5) - 2.0, np.arange(5) - 2.0, indexing="ij")     # i: fila (norte), j: columna (este)
cols = [np.ones(25), jj.ravel(), ii.ravel(), (ii * jj).ravel(), (ii ** 2 + jj ** 2).ravel()]
Qb, _ = np.linalg.qr(np.stack(cols, 1))                                        # base ortonormal; col 0 = media
def corrige(E, K, vars_):
    Eb = E.reshape(len(E), 14, 5, 7, 5, 4).transpose(0, 1, 3, 2, 4, 5).reshape(len(E), 14, 7, 25, 4)
    B = Qb[:, 1:1 + K]                                                          # (25, K)
    EM = np.einsum("nrcpv,pk,qk->nrcqv", Eb, B, B)
    out = Eb.copy(); out[..., vars_] -= EM[..., vars_]
    return out.reshape(len(E), 14, 7, 5, 5, 4).transpose(0, 1, 3, 2, 4, 5).reshape(len(E), 70, 35, 4)
sE = lambda e: 1 - (np.sqrt((e ** 2).reshape(-1, 4).mean(0)) / Cc).mean()
base = sE(E)
print("\nM · oráculo de momentos (score de P1LHT corrigiendo exactamente ese subespacio; Δ sobre", f"{base:.5f})", flush=True)
for K in (2, 4):
    for nom, vs in (("U, V", [2, 3]), ("las 4", [0, 1, 2, 3])):
        e2 = corrige(E, K, vs)
        cortes = [round(sE(e2[fid == k]) - sE(E[fid == k]), 4) for k in range(3)]
        print(f"  K={K} {nom:5s} Δ {sE(e2) - base:+.4f} · cortes {cortes}", flush=True)

# ------------------------------------------------ E: MSE por tercil de altura
q = np.quantile(dem, [0, 1 / 3, 2 / 3, 1]); banda = np.clip(np.searchsorted(q, dem, side="right") - 1, 0, 2)
print("\nE · fracción del MSE por tercil de altura (bajo, medio, alto); cada tercil tiene 1/3 de los píxeles", flush=True)
for nom, Ex in (("P1LHT", E), ("oráculo 15 km", Eo)):
    fr = [[(Ex[:, banda == t, v] ** 2).sum() / (Ex[..., v] ** 2).sum() for t in range(3)] for v in range(4)]
    print(f"  {nom:14s} " + " · ".join(f"{nv[v]} {np.round(fr[v], 3).tolist()}" for v in range(4)), flush=True)
print(f"  alturas de corte de los terciles: {np.round(q, 0).tolist()} m", flush=True)

# ------------------------------------------------ G: saltos del GFS
X = d.X.astype(np.float64); t = d.times
prev = np.r_[-1, np.arange(len(t) - 1)]; ok = np.r_[False, (t[1:] - t[:-1]) == np.timedelta64(1, "h")]
dX = np.abs(X - X[prev]).mean((1, 2))                                           # (n, 4)
print("\nG · |ΔX| medio del dominio entre horas consecutivas, por hora UTC de llegada (RH, T, U, V)", flush=True)
for h in range(24):
    m = ok & (t.hour.values == h)
    print(f"  {h:02d} {np.round(dX[m].mean(0), 3).tolist()} (n={m.sum()})", flush=True)
print("\nlisto", flush=True)
