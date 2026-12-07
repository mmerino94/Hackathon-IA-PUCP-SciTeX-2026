"""28 nov · ronda 11 (CPU): dos ideas para las piezas lineales (gran escala / bandas → 3 km). CV con origen móvil.

  F  mapa por hora «suave»: en vez de un mapa por hora ajustado con las filas de h ± 1 (λ_h = 3000), coeficientes que
     varían con la hora como armónicos, ajustados con TODAS las horas sobre el residuo del mapa global:
       y = W·z + Σ_j [cos(2πjh/24)·Cj + sin(2πjh/24)·Sj]·x      (j = 1, 2; ridge λ_f sobre C y S)
     y la variante no periódica (coseno en [1, 23], sin la hora 0 del reinicio). Con y sin peso por antigüedad (τ = 60).
  R  humedad por presión de vapor: el mapa lineal predice e = RH/100·es(T) (o ln e) a 3 km y la RH sale de
     100·ê/es(T̂), en vez de predecir la RH directamente. Con y sin la presión de vapor de las bandas como entrada.
Estados: bandas de altura (verdaderas = oráculo; predichas = etapa 1 fisbm combinada con el ensamble) y bloques de 15 km
(predichos = etapa1_mixfisbm.npz). Corre en Modal (CPU): modal run scripts/modal_b1.py --script diag_r11_lineal.py
"""
import os
import sys

_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_estados_final.py")).read()
exec(_src.split('VAR = {"G": {}')[0])
from etapa1_fisica import es_hpa

ntr = d.n_tr
# ------------------------------------------------ estados: verdad en train, verdad y predicho en las filas OOF
zb = np.load(os.path.join(FIN, "etapa1_fisbm_bandas.npz")); bo = {}
for k in ("a5", "b5"):
    no, nt = zb[f"oof_{k}"].astype(np.float64).reshape(len(OOF), 98, 4), zb[f"test_{k}"].astype(np.float64).reshape(len(TEST), 98, 4)
    bo[k] = combina(ens[k][0], ens[k][1], no, nt, YS[k])[0]
EST = {"bandas": (np.column_stack([CS["a5"], CS["b5"]]), np.column_stack([bo["a5"].reshape(len(OOF), -1), bo["b5"].reshape(len(OOF), -1)])),
       "15 km": (CO, np.load(os.path.join(B1, "etapa1_mixfisbm.npz"))["oof"].astype(np.float64).reshape(len(OOF), -1))}
Yo = Yf[OOF]                                                        # verdad a 3 km en las filas OOF (351, 9800)
sc4 = lambda p: score(p.reshape(-1, P, 4), Y)[0]
cortes = lambda p: [round(score(p.reshape(-1, P, 4)[fid == k], Y[fid == k])[0], 5) for k in range(3)]


def pesos(filas, tau):
    if not tau:
        return np.ones(len(filas))
    edad = ((d.times[filas].max() - d.times[filas]) / np.timedelta64(1, "h")).values / 24.0
    w = np.exp(-edad / tau); return w / w.mean()


def base_arm(h, modo, nh):
    """Funciones de la hora: periódicas (24 h y armónicos) o coseno en [1, 23] (la hora 0 queda fuera)."""
    h = np.asarray(h, float)
    if modo == "per":
        return [f(2 * np.pi * j * h / 24) for j in range(1, nh + 1) for f in (np.cos, np.sin)]
    return [np.where(h >= 1, np.cos(np.pi * j * (h - 1) / 22), 0.0) for j in range(1, nh + 1)]


def ajusta_f(F, filas, tau, lam_f, modo, nh):
    w = pesos(filas, tau); mu, sd = F[filas].mean(0), F[filas].std(0) + 1e-9
    X = (F[filas] - mu) / sd; Z = np.column_stack([X, H[filas] * 3]); Yt = Yf[filas]
    ym = (w[:, None] * Yt).sum(0) / w.sum(); Zw = Z * w[:, None]
    W = np.linalg.solve(Z.T @ Zw + 100.0 * np.eye(Z.shape[1]), Zw.T @ (Yt - ym))
    Phi = np.column_stack([X * b[:, None] for b in base_arm(HORA[filas], modo, nh)])
    Pw = Phi * w[:, None]
    D_ = np.linalg.solve(Phi.T @ Pw + lam_f * np.eye(Phi.shape[1]), Pw.T @ (Yt - ym - Z @ W))
    return mu, sd, ym, W, D_


def predice_f(fit, F, filas_h, modo, nh):
    mu, sd, ym, W, D_ = fit; X = (F - mu) / sd
    Phi = np.column_stack([X * b[:, None] for b in base_arm(HORA[filas_h], modo, nh)])
    return np.column_stack([X, H[filas_h] * 3]) @ W + ym + Phi @ D_


def oof(Ftr, Fos, fn_fit, fn_pred):
    """Ajusta una vez por corte y predice para cada juego de entradas de Fos (oráculo y predicho)."""
    outs = {n_: np.empty((len(OOF), Yf.shape[1])) for n_ in Fos}
    for k in range(3):
        tr, va = fold_masks(d, k); tr = np.where(tr[:ntr])[0]; m = fid == k
        fit = fn_fit(Ftr, tr)
        for n_, Fo in Fos.items():
            outs[n_][m] = fn_pred(fit, Fo[m], OOF[m])
    for n_ in outs:
        o = outs[n_].reshape(-1, P, 4); o[..., 0] = np.clip(o[..., 0], 0, 100); outs[n_] = o.reshape(len(OOF), -1)
    return outs


print("F · mapa por hora: por hora (actual, λ_h = 3000) contra armónicos sobre todas las horas", flush=True)
for nom, (Ftr, Fpred) in EST.items():
    Fos = {"oráculo": Ftr[OOF], "predicho": Fpred}; res = {}
    res["global"] = oof(Ftr, Fos, lambda F, tr: ajusta(F, tr, 100.0), lambda f, X_, r: predice(f, X_, r).reshape(len(r), -1))
    res["por hora + antigüedad (actual)"] = oof(Ftr, Fos, lambda F, tr: ajusta(F, tr, 100.0, tau=60.0, lam_h=3000.0),
                                                lambda f, X_, r: predice(f, X_, r).reshape(len(r), -1))
    for modo, nh, lam_f in (("per", 1, 3000.0), ("per", 2, 1000.0), ("per", 2, 3000.0), ("per", 2, 10000.0), ("cos", 3, 3000.0), ("cos", 4, 3000.0)):
        res[f"armónicos {modo} n={nh} λ_f={lam_f:g} + antigüedad"] = oof(
            Ftr, Fos, lambda F, tr: ajusta_f(F, tr, 60.0, lam_f, modo, nh), lambda f, X_, r: predice_f(f, X_, r, modo, nh))
        print(f"    ({nom}: listo {modo} n={nh} λ_f={lam_f:g})", flush=True)
    for etiqueta in Fos:
        ref = sc4(res["por hora + antigüedad (actual)"][etiqueta])
        print(f"  {nom} · {etiqueta}", flush=True)
        for n_, pr_ in res.items():
            p = pr_[etiqueta]
            print(f"    {n_:44s} {sc4(p):.5f} · Δ vs actual {sc4(p) - ref:+.5f} · cortes {cortes(p)}", flush=True)

# ------------------------------------------------ R: humedad por presión de vapor (estado de bandas, mapa global)
print("\nR · RH directa contra RH desde la presión de vapor (RMSE/c de RH; estado de bandas, mapa global λ = 100)", flush=True)
Y4 = d.Y.astype(np.float64).reshape(ntr, P, 4); E_f = Y4[..., 0] / 100.0 * es_hpa(Y4[..., 1])            # (ntr, 2450) hPa
LE_f = np.log(np.maximum(E_f, 1e-3)); T_f = Y4[..., 1]; RH_f = Y4[..., 0]
cRH = float(np.asarray(OFICIAL)[0])


def e_bandas(S):
    """Presión de vapor de cada banda (alta y baja) a partir de su RH y su T medias: (n, 196)."""
    G = S.reshape(len(S), 2, 98, 4); return (np.clip(G[..., 0], 0, 100) / 100.0 * es_hpa(G[..., 1])).reshape(len(S), -1)


def ridge_oof(Ftr, Fo, Ytr, lam=100.0):
    out = np.empty((len(OOF), Ytr.shape[1]))
    for k in range(3):
        tr, va = fold_masks(d, k); tr = np.where(tr[:ntr])[0]; m = fid == k
        mu, sd = Ftr[tr].mean(0), Ftr[tr].std(0) + 1e-9; Z = np.column_stack([(Ftr[tr] - mu) / sd, H[tr] * 3]); ym = Ytr[tr].mean(0)
        B_ = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (Ytr[tr] - ym))
        out[m] = np.column_stack([(Fo[m] - mu) / sd, H[OOF[m]] * 3]) @ B_ + ym
    return out


rmse = lambda p: np.sqrt(((np.clip(p, 0, 100) - RH_f[OOF]) ** 2).mean()) / cRH
rk = lambda p: [round(float(np.sqrt(((np.clip(p, 0, 100)[fid == k] - RH_f[OOF][fid == k]) ** 2).mean()) / cRH), 4) for k in range(3)]
Ftr, Fpred = EST["bandas"]
for etiqueta, Fo in (("oráculo", Ftr[OOF]), ("predicho", Fpred)):
    Ftr2, Fo2 = np.column_stack([Ftr, e_bandas(Ftr)]), np.column_stack([Fo, e_bandas(Fo)])
    Ftr3, Fo3 = np.column_stack([Ftr, np.log(np.maximum(e_bandas(Ftr), 1e-3))]), np.column_stack([Fo, np.log(np.maximum(e_bandas(Fo), 1e-3))])
    That = ridge_oof(Ftr, Fo, T_f); es_hat = es_hpa(That)
    R = {"RH directa (actual)": ridge_oof(Ftr, Fo, RH_f),
         "RH directa + e de las bandas como entrada": ridge_oof(Ftr2, Fo2, RH_f),
         "e → RH (mismas entradas)": 100.0 * ridge_oof(Ftr, Fo, E_f) / es_hat,
         "e → RH (+ e de las bandas)": 100.0 * ridge_oof(Ftr2, Fo2, E_f) / es_hat,
         "ln e → RH (+ ln e de las bandas)": 100.0 * np.exp(ridge_oof(Ftr3, Fo3, LE_f)) / es_hat}
    R["promedio de directa y e → RH (+ e)"] = (np.clip(R["RH directa (actual)"], 0, 100) + np.clip(R["e → RH (+ e de las bandas)"], 0, 100)) / 2
    ref = rmse(R["RH directa (actual)"])
    print(f"  {etiqueta}", flush=True)
    for n_, p in R.items():
        print(f"    {n_:44s} RMSE/c {rmse(p):.5f} · Δ {rmse(p) - ref:+.5f} · cortes {rk(p)}", flush=True)
print("\nlisto", flush=True)
