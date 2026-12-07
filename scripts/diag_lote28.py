"""Lote del 28 nov, parte en CPU (propuestas de Opus, Hydrogen y Terra sobre la predicción final de A').

  D1  (Opus D.1) score de gran escala (bloques de 15 km) de cada pieza de A' sola y de la etapa 1 (L̂), por variable
      y grupo de horas (03–09, 12–21 UTC)
  D2  (Opus D.2) correlación de los errores de gran escala entre piezas, por variable
  D3  (Opus D.3) pendiente honesta por modo: EOF de la anomalía verdadera de gran escala (train de cada corte),
      pendiente de z sobre ẑ de la final ajustada con los otros dos cortes; fracción de varianza en modos con
      pendiente fuera de [0.9, 1.1]
  O1  (Opus 3.1) B1 lineal truncado por modos (K = 4, 8, 16, 32) y B1 lineal con entrada de 21 km, como piezas nuevas
  O2  (Opus 3.2) filtro de Wiener por modo sobre la gran escala de la final (encogido 0.5 hacia 1; réplica o bilineal)
  O3  (Opus 3.3) pesos de la mezcla por grupo de horas (00 · 03–09 · 12–21) y zona de relieve (terciles del DEM)
  LOTE         O1 + O3 + O2 juntos
  H1  (Hydrogen 2.3) reconciliación de la gran escala de la final hacia L̂ con γ por variable (honesto)
  T1  (Terra 5.2.1) auditoría de los pesos convexos: KKT y solución exacta por enumeración de soportes
Corre en Modal (CPU): modal run scripts/modal_b1.py --script diag_lote28.py
"""
import itertools
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from scipy.ndimage import zoom

_src = open(os.path.join(os.path.dirname(__file__), "eval_23dp.py")).read()
exec(_src.split("res = {")[0])          # Ap, rfit, rpred, rep, st, gr, up, d, OOF, Y, fid, hr, CO, P, ...
from hackathon.ensemble import convex_weights, fit_weights, honest_stack

C4 = np.asarray(OFICIAL); Y64 = Y.astype(np.float64)
B1d = os.path.join(ARTIFACTS, "b1")
base_o, lin_o, r2_o, b7_o = Ap[0]
hA = st(Ap[0])
print(f"A' (referencia) CV {score(hA, Y)[0]:.4f} · cortes {[round(score(hA[fid == k], Y[fid == k])[0], 4) for k in range(3)]}\n", flush=True)
E5 = np.load(os.path.join(B1d, "etapa1_mixdp.npz"))["oof"].astype(np.float64)
E7 = np.load(os.path.join(B1d, "etapa1_mixdp_b7.npz"))["oof"].astype(np.float64)
yc5 = gr(Y64)
GH = {"03-09": np.isin(hr, [3, 6, 9]), "12-21": np.isin(hr, [12, 15, 18, 21]), "sin 00": hr != 0}
VN = ["RH", "T", "U", "V"]


def rc(p, y, m):
    r = np.sqrt(((p[m] - y[m]) ** 2).reshape(-1, 4).mean(0)) / C4
    return r, 1 - r.mean()


# ---------------- D1 y D2
PZ = {"base": gr(base_o), "B1 lineal": gr(lin_o), "U-Net 15 km": gr(r2_o), "U-Net 21 km": gr(b7_o), "A' final": gr(hA), "L̂ (etapa 1)": E5}
print("D1 · gran escala (15 km): RMSE/c por variable y score", flush=True)
for g, m in GH.items():
    print(f"  {g}:", flush=True)
    for n, p in PZ.items():
        r, s_ = rc(p, yc5, m)
        print(f"    {n:13s} " + " · ".join(f"{VN[i]} {r[i]:.4f}" for i in range(4)) + f" · score {s_:.4f}", flush=True)
print("\nD2 · correlación de los errores de gran escala (sin 00 UTC)", flush=True)
nm = list(PZ)[:5]
for v in range(4):
    Er = np.stack([(PZ[n][GH["sin 00"]][..., v] - yc5[GH["sin 00"]][..., v]).ravel() for n in nm])
    Cm = np.corrcoef(Er)
    print(f"  {VN[v]}: " + " · ".join(f"{nm[i][:6]}~{nm[j][:6]} {Cm[i, j]:.2f}" for i in range(5) for j in range(i + 1, 5)), flush=True)

# ---------------- D3 y O2: EOF por corte, pendiente honesta por modo, filtro de Wiener
co_tr = gr(d.Y.astype(np.float64)); htr = d.times[: d.n_tr].hour.values
CLIM, VT = {}, {}
for k in range(3):
    tr, _ = fold_masks(d, k); tr = np.where(tr[: d.n_tr])[0]
    cl = np.zeros((24, 14, 7, 4))
    for h in range(0, 24, 3):
        cl[h] = co_tr[tr[htr[tr] == h]].mean(0)
    CLIM[k] = cl
    a_tr = co_tr[tr] - cl[htr[tr]]
    VT[k] = [np.linalg.svd(a_tr[..., v].reshape(len(tr), -1), full_matrices=False)[2] for v in range(4)]
GW = {"03-09": GH["03-09"], "12-21": GH["12-21"]}


def wiener(pred, encoger=0.5, modo="replica", informar=False):
    """Corrige la gran escala de `pred` (n, P, 4) por modo; las 00 UTC no cambian."""
    out = pred.astype(np.float64).copy(); pc = gr(pred); B = {}
    for k in range(3):
        an = {"y": yc5 - CLIM[k][hr], "p": pc - CLIM[k][hr]}
        for g, mg in GW.items():
            fit, apl = mg & (fid != k), mg & (fid == k)
            delta = np.zeros((apl.sum(), 14, 7, 4))
            for v in range(4):
                vt = VT[k][v]
                zh = an["p"][..., v].reshape(len(OOF), -1) @ vt.T; z = an["y"][..., v].reshape(len(OOF), -1) @ vt.T
                b = (zh[fit] * z[fit]).sum(0) / np.maximum((zh[fit] ** 2).sum(0), 1e-12)
                B.setdefault((g, v), []).append(b)
                b = np.r_[np.clip(b[:20], 0, 1.2), np.clip(b[20:], 0, 1.0)]
                b = encoger * b + (1 - encoger)
                delta[..., v] = ((zh[apl] * b) @ vt - zh[apl] @ vt).reshape(-1, 14, 7)
            if modo == "replica":
                dd = up(delta)
            else:
                dd = zoom(delta, (1, 5, 5, 1), order=1, mode="nearest", grid_mode=True).reshape(-1, P, 4)
            out[apl] += dd
    out[..., 0] = np.clip(out[..., 0], 0, 100)
    if informar:
        print("\nD3 · pendiente honesta por modo de la final (promedio de los 3 cortes; primeros 12 modos) y fracción de la "
              "varianza de la anomalía verdadera en modos con pendiente fuera de [0.9, 1.1]", flush=True)
        for (g, v), bs in B.items():
            b = np.mean(bs, 0)
            k = 0; vt = VT[k][v]; z = (yc5 - CLIM[k][hr])[..., v].reshape(len(OOF), -1)[GW[g]] @ vt.T
            var = (z ** 2).sum(0); frac = var[(b < 0.9) | (b > 1.1)].sum() / var.sum()
            print(f"  {g} {VN[v]}: {np.round(b[:12], 2).tolist()} · fuera de [0.9, 1.1]: {frac:.1%} de la varianza", flush=True)
    return out


wiener(hA, informar=True)
print("\nO2 · filtro de Wiener por modo sobre A'", flush=True)
for enc, modo in ((0.5, "replica"), (0.5, "bilineal"), (1.0, "replica")):
    rep(f"Wiener encogido {enc} ({modo})", wiener(hA, enc, modo), hA)

# ---------------- O1: B1 lineal truncado por modos y B1 lineal de 21 km
Ef5 = E5.reshape(len(OOF), 98, 4); CO3 = CO.reshape(d.n_tr, 98, 4)
CO7 = d.Y.astype(np.float64).reshape(d.n_tr, 10, 7, 5, 7, 4).mean((2, 4)).reshape(d.n_tr, -1)


def lineal_trunc(K):
    out = np.empty((len(OOF), P, 4), np.float32)
    for k in range(3):
        tr, _ = fold_masks(d, k); tr = np.where(tr[: d.n_tr])[0]; mva = fid == k
        F = np.zeros((d.n_tr, 4 * K)); Fv = np.zeros((mva.sum(), 4 * K))
        for v in range(4):
            mu = CO3[tr, :, v].mean(0); vt = np.linalg.svd(CO3[tr, :, v] - mu, full_matrices=False)[2][:K]
            F[tr, v * K:(v + 1) * K] = (CO3[tr, :, v] - mu) @ vt.T
            Fv[:, v * K:(v + 1) * K] = (Ef5[mva, :, v] - mu) @ vt.T
        out[mva] = rpred(rfit(F, tr, 100), Fv, OOF[mva])
    return out


def lineal21():
    out = np.empty((len(OOF), P, 4), np.float32); ef = E7.reshape(len(OOF), -1)
    for k in range(3):
        tr, _ = fold_masks(d, k); tr = np.where(tr[: d.n_tr])[0]; mva = fid == k
        out[mva] = rpred(rfit(CO7, tr, 100), ef[mva], OOF[mva])
    return out


print("\nO1 · B1 lineal truncado por modos (pieza nueva en la mezcla de A')", flush=True)
nuevas = {}
for K in (4, 8, 16, 32):
    nuevas[f"K{K}"] = lineal_trunc(K)
nuevas["21 km"] = lineal21()
for n, p in nuevas.items():
    print(f"  {n}: sola {score(p, Y)[0]:.4f} · gran escala {rc(gr(p), yc5, GH['sin 00'])[1]:.4f}", flush=True)
    rep(f"A' + B1 lineal {n}", st(Ap[0] + [p]), hA)
todas = st(Ap[0] + list(nuevas.values()))
rep("A' + las 5 piezas nuevas", todas, hA)

# ---------------- O3: pesos por grupo de horas y zona de relieve
zona = np.digitize(d.dem.ravel(), np.quantile(d.dem.ravel(), [1 / 3, 2 / 3]))
G3 = [[0], [3, 6, 9], [12, 15, 18, 21]]


def zst(pz, zonas=True):
    out = np.empty_like(pz[0], dtype=np.float64)
    for g in G3:
        m = np.isin(hr, g); tmp = out[m]
        for z in (range(3) if zonas else [None]):
            pm = np.ones(P, bool) if z is None else zona == z
            tmp[:, pm] = honest_stack([p[m][:, pm] for p in pz], Y[m][:, pm], fid[m])
        out[m] = tmp
    return out


print("\nO3 · pesos de la mezcla por grupo de horas y zona de relieve", flush=True)
rep("pesos por 3 grupos de horas (sin zonas)", zst(Ap[0], False), hA)
rep("pesos por 3 grupos de horas × 3 zonas", zst(Ap[0]), hA)

print("\nLOTE · O1 + O3 + O2", flush=True)
lote = zst(Ap[0] + list(nuevas.values()))
rep("A' + 5 piezas nuevas, pesos por hora × zona", lote, hA)
rep("  + Wiener 0.5 (réplica)", wiener(lote, 0.5, "replica"), hA)

# ---------------- H1: reconciliación hacia L̂
print("\nH1 · reconciliación de la gran escala de la final hacia L̂ (Hydrogen 2.3)", flush=True)
u = zoom(E5 - gr(hA), (1, 5, 5, 1), order=1, mode="nearest", grid_mode=True).reshape(len(OOF), P, 4)
rec = hA.astype(np.float64).copy(); gam = []
for k in range(3):
    fit, apl = (fid != k) & (hr != 0), (fid == k) & (hr != 0)
    g_ = np.clip([((Y64[fit][..., v] - hA[fit][..., v]) * u[fit][..., v]).sum() / ((u[fit][..., v] ** 2).sum() + 1e-12)
                  for v in range(4)], -0.5, 1.0)
    gam.append(np.round(g_, 3).tolist())
    rec[apl] += u[apl] * g_[None, None, :]
rec[..., 0] = np.clip(rec[..., 0], 0, 100)
print(f"  γ por corte (RH, T, U, V): {gam}", flush=True)
rep("A' reconciliada hacia L̂", rec, hA)

# ---------------- T1: auditoría de los pesos convexos
print("\nT1 · auditoría de los pesos convexos de A' (NNLS contra solución exacta por soportes; KKT)", flush=True)


def exacta(G):
    m = len(G); mejor = (np.inf, None)
    for r in range(1, m + 1):
        for S in itertools.combinations(range(m), r):
            Gs = G[np.ix_(S, S)]
            try:
                x = np.linalg.solve(Gs, np.ones(r))
            except np.linalg.LinAlgError:
                continue
            w_ = x / x.sum()
            if (w_ < -1e-12).any():
                continue
            w = np.zeros(m); w[list(S)] = w_
            f = w @ G @ w
            if f < mejor[0]:
                mejor = (f, w)
    return mejor


peor_obj, peor_kkt = 0.0, 0.0
for g in ([0], [3, 6, 9, 12, 15, 18, 21]):
    for k in (None, 0, 1, 2):
        m = np.isin(hr, g) & ((fid != k) if k is not None else True)
        for v in range(4):
            Er = np.stack([(p[m][..., v].astype(np.float64) - Y64[m][..., v]).ravel() for p in Ap[0]], 1)
            G = Er.T @ Er / len(Er)
            w = convex_weights([p[m] for p in Ap[0]], Y[m], v)
            f_ex, w_ex = exacta(G)
            rel = (w @ G @ w - f_ex) / f_ex
            gr_ = 2 * G @ w; act = w > 1e-6
            kkt = max(np.ptp(gr_[act]) / abs(gr_[act].mean()), max(0.0, (gr_[act].mean() - gr_[~act]).max() / abs(gr_[act].mean())) if (~act).any() else 0.0)
            peor_obj, peor_kkt = max(peor_obj, rel), max(peor_kkt, kkt)
            if k is None:
                print(f"  {'00' if g == [0] else 'resto'} {VN[v]}: pesos NNLS {np.round(w, 4).tolist()} · exacta {np.round(w_ex, 4).tolist()} · "
                      f"exceso de MSE {rel:.2e} · KKT {kkt:.2e}", flush=True)
print(f"  peor caso (24 problemas: 2 grupos × 4 ajustes × 4 variables): exceso relativo de MSE {peor_obj:.2e} · KKT {peor_kkt:.2e}", flush=True)
print("\nlisto", flush=True)
