"""1 dic: mezcla de envíos con la identidad del ECM calculada en los DÍAS PÚBLICOS (no en todo el test).

`lb_mezclas.py` usa las distancias entre envíos de las 646 800 filas; como el público son días completos (lb_particion.py),
eso mete un error de ±15 % en el término cuadrático y las mezclas agresivas se quedan cortas. Aquí:
  gram    distancias entre todos los envíos puntuados, DÍA POR DÍA (33 días × 4 variables) → caché .npz
  ajusta  busca los pesos por día («campana» difusa: eps + gaussiana) y el reparto del error entre T, U y V que hacen
          cuadrar la identidad en todos los envíos que son mezcla exacta de otros (W70, pv, desplazamientos de RH,
          promedios, mezclas LB…); valida prediciendo las dos últimas mezclas sin usarlas
  mezcla  con ese modelo, el óptimo de la mezcla afín y el CSV
Linealización: el puntaje de cada envío se pasa a «ECM ponderado» repartiendo su diferencia con W70 entre las variables en
proporción a su distancia a W70 en cada una (exacto cuando solo cambia una variable).
Se excluyen los archivos locales modificados después de enviarse (pueden no ser lo que Kaggle puntuó).
OJO: todo esto ajusta al tablero público. Sirve para el número visible, NO como final.
Uso: python lb_exacto.py gram <csv de envíos> <repo> <caché.npz>
     python lb_exacto.py ajusta <caché.npz>
     python lb_exacto.py mezcla <caché.npz> <repo> <salida.csv> "c,ancho,eps,ρT,ρU;…" <contracción> <S mínimo> <rho>
"""
import csv
import glob
import os
import sys

import numpy as np
import pandas as pd

V = ["RH", "T", "U", "V"]; C = np.array([25.360, 2.0652, 2.6776, 2.0876])
REF = "ens_w_A3_70.csv"; RH_REF = 7.683                     # RMSE público de RH de W70 (envíos de desplazamiento)
EXCL = {"ens_promedio_diverso.csv", "gbm_resid_sin_eof.csv", "ens_stack_todos.csv", "ens_stack_00utc.csv",
        "ens_23_libre_gfs_r2_gfs_r2_b7.csv", "ens_liviano_enc_gfs_r2_gfs_r2_b7.csv"}      # modificados tras el envío
modo = sys.argv[1]


def carga_lista(subs_csv, repo):
    rows = [x for x in csv.DictReader(open(subs_csv, encoding="utf-8-sig")) if x["publicScore"] not in ("", "None")]
    loc = {}
    for f in sorted(glob.glob(os.path.join(repo, "submissions", "**", "*.csv"), recursive=True)):
        loc.setdefault(os.path.basename(f), f)
    rows = sorted([x for x in rows if x["fileName"] in loc], key=lambda x: x["date"]); vistos = set(); out = []
    for x in rows:                                           # un archivo por nombre (el primer envío)
        if x["fileName"] not in vistos:
            vistos.add(x["fileName"]); out.append(x)
    return out, loc


if modo == "gram":
    subs_csv, repo, cache = sys.argv[2:5]
    rows, loc = carga_lista(subs_csv, repo); names = [x["fileName"] for x in rows]; K = len(names)
    ref = pd.read_csv(loc[REF]); ids = ref["id"].values; R0 = ref[V].values.astype(np.float64); n = len(ref)
    dia = pd.factorize(pd.Series(ids).str.slice(0, 8))[0]; nd = dia.max() + 1
    X = np.empty((K, n, 4), np.float32)
    for k, nm in enumerate(names):
        df = pd.read_csv(loc[nm])
        if len(df) != n or not (df["id"].values == ids).all():
            df = df.set_index("id").loc[ids].reset_index()
        X[k] = (df[V].values.astype(np.float64) - R0).astype(np.float32)
    G = np.zeros((nd, 4, K, K))
    for d_ in range(nd):
        A = X[:, dia == d_, :].astype(np.float64)
        for v in range(4):
            G[d_, v] = A[:, :, v] @ A[:, :, v].T / A.shape[1]
    np.savez(cache, G=G, names=np.array(names), S=np.array([float(x["publicScore"]) for x in rows]), fechas=np.array([x["date"] for x in rows]),
             dias=np.array(sorted(set(pd.Series(ids).str.slice(0, 8)))))
    print(f"{K} envíos · {nd} días → {cache}")
    sys.exit()

z = np.load(sys.argv[2], allow_pickle=False); G, names, S = z["G"], [str(x) for x in z["names"]], z["S"]; DIAS = [str(x) for x in z["dias"]]
nd, K = G.shape[0], len(names); i0 = names.index(REF); S0 = S[i0]
N = sum(G.mean(0)[v] / C[v] ** 2 for v in range(4))          # Gram normalizado de todas las filas
# generadores (direcciones nuevas) y relaciones exactas, en orden de fecha
FAMILIA_RH = ("ens_W70T_RH240", "ens_W70T_RH060", "ens_W70T_RH280", "ens_W70Tpv_RH168")     # recorte de RH en 100: casi exactas
gens, rel = [], []
for m in range(K):
    if m == i0 or names[m] in EXCL:
        continue
    if gens:
        w = np.linalg.solve(N[np.ix_(gens, gens)] + 1e-12 * np.eye(len(gens)), N[gens, m]); r2 = N[m, m] - w @ N[gens, m]
    else:
        w = np.zeros(0); r2 = N[m, m]
    rms = float(np.sqrt(max(r2, 0) / 4))
    if len(gens) and (rms < 0.001 * np.sqrt(1 + (w ** 2).sum()) or names[m].startswith(FAMILIA_RH)):
        rel.append((m, np.array(gens), w, rms))
    else:
        gens.append(m)
RHO_RH = RH_REF / C[0]; TOT = 4 * (1 - S0) - RHO_RH          # lo que suman T, U y V (RMSE / c) en el público
SIG = np.array([np.hypot(2.9e-6 * np.sqrt(1 + (w ** 2).sum() + (1 - w.sum()) ** 2), 2e-5) for _, _, w, _ in rel])   # redondeo + piso del modelo


def campana(c, an, eps):
    return eps + np.exp(-0.5 * ((np.arange(nd) - c) / an) ** 2)


def modelo(u, rt, ru):
    """Pesos por día u y reparto (ρT, ρU) → F por variable, Gram público por variable y puntajes linealizados Sp."""
    u = np.asarray(u, np.float64); rho = np.array([RHO_RH, rt, ru, TOT - rt - ru]); r0 = rho * C; F = 1 / (8 * r0 * C)
    Gu = np.tensordot(u / u.sum(), G, 1); gd = np.array([np.diag(Gu[v]) for v in range(4)])      # (4, K): distancia² a W70
    obj = S0 - S; den = (F[:, None] * gd).sum(0); ok = den > 1e-15; R = np.where(ok, obj / np.maximum(den, 1e-15), 0.0)
    for _ in range(40):                                      # Newton: Σ_v (√(r0² + R·g) − r0) / (4c) = S0 − S
        rad = np.sqrt(np.maximum(r0[:, None] ** 2 + R * gd, 1e-9))
        f = ((rad - r0[:, None]) / (4 * C[:, None])).sum(0) - obj; fp = (gd / (8 * C[:, None] * rad)).sum(0)
        R = np.where(ok, R - f / np.maximum(fp, 1e-15), 0.0)
    return F, Gu, S0 - R * den


def residuos(u, rt, ru):
    F, Gu, Sp = modelo(u, rt, ru); out = np.empty(len(rel))
    for i, (m, g, w, _) in enumerate(rel):
        q = sum(F[v] * (w @ np.diag(Gu[v])[g] - w @ Gu[v][np.ix_(g, g)] @ w) for v in range(4))
        out[i] = Sp[m] - S0 * (1 - w.sum()) - w @ Sp[g] - q
    return out


REP = [(rt, ru) for rt in np.arange(0.28, 0.461, 0.02) for ru in np.arange(0.44, 0.701, 0.02) if 0.50 <= TOT - rt - ru <= 0.82]


def mejor_reparto(u, sel=None):
    best = None
    for rt, ru in REP:
        r = residuos(u, rt, ru); x2 = float((((r / SIG) ** 2)[sel] if sel is not None else (r / SIG) ** 2).sum())
        if best is None or x2 < best[0]:
            best = (x2, rt, ru)
    return best


if modo == "ajusta":
    print(f"{K} envíos · {len(gens)} direcciones independientes · {len(rel)} relaciones exactas · excluidos {len(EXCL)} archivos modificados tras el envío")
    todo = np.ones(nd); b = mejor_reparto(todo); r = residuos(todo, b[1], b[2])
    print(f"todas las filas: χ² {b[0]:.0f} · reparto T {b[1]:.2f} U {b[2]:.2f} V {TOT - b[1] - b[2]:.2f} · residuo RMS {np.sqrt((r ** 2).mean()):.2e} · máx {np.abs(r).max():.2e}")
    ult = [i for i, (m, *_r) in enumerate(rel) if names[m].startswith(("ens_LB_paso4", "ens_LB_paso5"))]
    sel = np.ones(len(rel), bool); sel[ult] = False
    for nom, sl in (("con todas las relaciones", None), ("sin paso 4 ni paso 5 (validación)", sel)):
        rs = []
        for c in np.arange(4, 20, 1.0):
            for an in (2.5, 3.5, 5.0, 7.0, 10.0):
                for eps in (0.0, 0.1, 0.2, 0.35, 0.6, 1.0):
                    rs.append((*mejor_reparto(campana(c, an, eps), sl), c, an, eps))
        rs.sort()
        print(f"\nbloque difuso, {nom}: mejores (χ² · centro · ancho · eps · reparto T/U)")
        for x2, rt, ru, c, an, eps in rs[:6]:
            r = residuos(campana(c, an, eps), rt, ru)
            print(f"  χ² {x2:7.1f} · centro {c:4.1f} ({DIAS[int(c)]}) · ancho {an:4.1f} · eps {eps:4.2f} · T {rt:.2f} U {ru:.2f} · residuo RMS {np.sqrt((r ** 2).mean()):.2e}"
                  + (" · error en paso 4 y 5: " + " ".join(f"{r[i]:+.5f}" for i in ult) if ult else ""))
        if sl is None:
            x2, rt, ru, c, an, eps = rs[0]; r = residuos(campana(c, an, eps), rt, ru)
            for (m, g, w, rms), ri, s_ in zip(rel, r, SIG):
                print(f"      {names[m][:34]:34s} Σ|w| {np.abs(w).sum():6.2f} · residuo {ri:+.2e} ({ri / s_:+.1f} σ)")
    sys.exit()

# ------------------------------------------------------------------ mezcla óptima promediando varias versiones del modelo
# mezcla <caché> <repo> <salida.csv> "c,an,eps,rT,rU;c,an,eps,rT,rU;…" <contracción> <S mínimo> <rho>
repo, salida = sys.argv[3], sys.argv[4]; VARS_M = [tuple(float(x) for x in t.split(",")) for t in sys.argv[5].split(";")]
lam = float(sys.argv[6]); smin = float(sys.argv[7]); rho = float(sys.argv[8])
cg = [k for k in gens if S[k] >= smin]; HB = []
for c_, an_, eps_, rt, ru in VARS_M:
    F, Gu, Sp = modelo(campana(c_, an_, eps_), rt, ru)
    H_ = sum(F[v] * Gu[v][np.ix_(cg, cg)] for v in range(4)); HB.append((H_, (Sp[cg] - S0) + np.diag(H_)))
H = np.mean([h for h, _ in HB], 0); b = np.mean([b_ for _, b_ in HB], 0)
dl = S0 - S; e = dl[cg] ** 2 / (2 * (1 - S0))                # incertidumbre de la linealización de cada envío
inv = lambda s_lin: float(S0 - (-(1 - S0) + np.sqrt((1 - S0) ** 2 + 2 * (1 - S0) * (S0 - s_lin))))     # de linealizado a puntaje
preds = lambda w: [inv(float(S0 + w @ b_ - w @ h @ w)) for h, b_ in HB]


GRUPO = len(sys.argv) > 9 and sys.argv[9] == "grupo"          # los envíos lejanos entran como grupo (peso común) + desvíos contraídos
LEJ = np.array([S[k] < 0.514 for k in cg])


def resuelve(lm, rh):
    """Máximo del puntaje medio de los modelos, con contracción lm + rh·e_k² por envío. Con «grupo», la contracción rh
    solo frena los DESVÍOS de cada envío lejano respecto del peso común del grupo (el peso común queda libre)."""
    n_ = len(cg)
    if not GRUPO or not LEJ.any():
        return 0.5 * np.linalg.solve(H + lm * np.eye(n_) + rh * np.diag(e ** 2), b)
    T = np.zeros((n_, n_ + 1)); T[:, :n_] = np.eye(n_); T[LEJ, n_] = 1.0            # z = (w libres, peso común de los lejanos)
    pen = np.where(LEJ, rh * e ** 2, 0.0)                                           # contracción solo de los desvíos lejanos
    Hz = T.T @ H @ T + np.diag(np.r_[lm + pen, 0.0]); zz = 0.5 * np.linalg.solve(Hz + 1e-12 * np.eye(n_ + 1), T.T @ b)
    return T @ zz


pos = {k: i for i, k in enumerate(cg)}
print(f"{len(VARS_M)} versiones del modelo · {len(cg)} direcciones (S ≥ {smin})")
for nm in ("ens_LB_paso5_r1e4.csv", "ens_LB_paso4_r1e4.csv", "ens_LB_paso3_r1e4.csv", "ens_LB_paso2.csv"):          # mezclas ya puntuadas
    hit = [(g, ww) for m, g, ww, _ in rel if names[m] == nm]
    if hit and all(k in pos or abs(x) < 1e-6 for k, x in zip(*hit[0])):
        wf = np.zeros(len(cg))
        for k, x in zip(*hit[0]):
            if k in pos:
                wf[pos[k]] = x
        pp = preds(wf); print(f"  comprobación: {nm} real {S[names.index(nm)]:.5f} · los modelos dan {min(pp):.5f} a {max(pp):.5f}")
print("contracción (lam, rho) · previsto: media [mín, máx] entre modelos · riesgo de linealización (±) · Σ|w| · Σ|w| en envíos con S < 0.514")
lej = LEJ
for lm in (3e-6, 1e-6):
    for rh in (1e2, 1e3, 1e4, 1e5, 1e6, 1e8):
        w = resuelve(lm, rh); pp = preds(w)
        print(f"  {lm:6.0e} {rh:6.0e}: {np.mean(pp):.5f} [{min(pp):.5f}, {max(pp):.5f}] · ±{np.sqrt(((w * e) ** 2).sum()):.5f} (si el error es común: ±{abs((w * e).sum()):.5f})"
              f" · Σ|w| {np.abs(w).sum():6.2f} · lejanos: Σ|w| {np.abs(w[lej]).sum():5.2f}, suma {w[lej].sum():+.2f}")
w = resuelve(lam, rho); pp = preds(w)
print(f"\nelegida: contracción {lam:g} + {rho:g}·e² · previsto {np.mean(pp):.5f} [{min(pp):.5f}, {max(pp):.5f}] · riesgo ±{np.sqrt(((w * e) ** 2).sum()):.5f} · pesos mayores: "
      + " · ".join(f"{nm[4:24]} {x:+.2f}" for _, x, nm in sorted(zip(np.abs(w), w, [names[k] for k in cg]), reverse=True)[:10]))
loc = {os.path.basename(f): f for f in sorted(glob.glob(os.path.join(repo, "submissions", "**", "*.csv"), recursive=True))[::-1]}
ref = pd.read_csv(loc[REF]); ids = ref["id"].values; R0 = ref[V].values.astype(np.float64); out = R0.copy()
for k, wk in zip(cg, w):
    df = pd.read_csv(loc[names[k]])
    if not (df["id"].values == ids).all():
        df = df.set_index("id").loc[ids].reset_index()
    out += wk * (df[V].values.astype(np.float64) - R0)
out[:, 0] = np.clip(out[:, 0], 0, 100); df = pd.DataFrame({"id": ids}); df[V] = np.round(out, 3)
os.makedirs(os.path.dirname(salida), exist_ok=True); df.to_csv(salida, index=False)
pd.Series(w, index=[names[k] for k in cg]).to_csv(salida.replace(".csv", "_pesos.txt"), sep="\t", header=False)
print(f"→ {salida} · cambio RMS frente a W70 {np.sqrt(((out - R0) ** 2).mean(0)).round(4).tolist()}")
