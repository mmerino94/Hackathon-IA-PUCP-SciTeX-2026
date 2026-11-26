"""Búsqueda del mejor ensamble posible con TODAS las piezas que tenemos (pedido del usuario, 26 nov 2026: maximizar la
métrica sin restricción por la maldición del ganador; se reportan igual las cifras honestas y la prueba anidada).

Piezas: todo artifacts/models con oof.npy y test.npy (registro, descartados, redes B1 de las tandas 1–9), cada salida
oof_k*.npy de las redes con nivel de ruido, y las dos bases (liviano, 23 libre) con su B1 lineal.
Criterio: CV honesto (pesos convexos por variable con los otros cortes; 00 UTC aparte). Selección voraz hasta 30 piezas
y luego intercambios. Arma la submission con pesos ajustados con los 3 cortes. Corre en Modal (CPU).
"""
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import pandas as pd
from scipy.optimize import nnls

from hackathon.data import ARTIFACTS, FOLDS, OFICIAL, P, VARS, fold_masks, load, oof_rows, test_rows
from hackathon.ensemble import blend
from hackathon.metrics import score

t0 = time.time()
d = load(); OOF, TEST = oof_rows(d), test_rows(d)
Y = d.Y.reshape(d.n_tr, P, 4)[OOF].astype(np.float64); t = d.times[OOF]; hr, hr_te = t.hour.values, d.times[TEST].hour.values
fid = np.zeros(len(OOF), int)
for k, (x, y) in enumerate(FOLDS):
    fid[(t >= x) & (t < y)] = k
C = np.array(OFICIAL)

# ---------------- piezas
Yf = d.Y.astype(np.float64).reshape(d.n_tr, -1); Hh = np.eye(24)[d.times.hour.values]
gr = lambda A: A.astype(np.float64).reshape(len(A), 14, 5, 7, 5, 4).mean((2, 4)).reshape(len(A), -1)
co = gr(d.Y)


def ridge(tr, Fx, filas):
    mu, sd = co[tr].mean(0), co[tr].std(0) + 1e-9
    Z = np.column_stack([(co[tr] - mu) / sd, Hh[tr] * 3]); ym = Yf[tr].mean(0)
    W = np.linalg.solve(Z.T @ Z + 100 * np.eye(Z.shape[1]), Z.T @ (Yf[tr] - ym))
    p = (np.column_stack([(Fx - mu) / sd, Hh[filas] * 3]) @ W + ym).reshape(-1, P, 4); p[..., 0] = np.clip(p[..., 0], 0, 100)
    return p.astype(np.float32)


OO, TT = {}, {}
for base in ("liviano_enc", "23_libre"):
    bo = np.load(os.path.join(ARTIFACTS, "b1", f"base_{base}_oof.npy")); bt = np.load(os.path.join(ARTIFACTS, "b1", f"base_{base}_test.npy"))
    lo = np.empty_like(bo)
    for k in range(3):
        tr, va = fold_masks(d, k); tr = np.where(tr[: d.n_tr])[0]; mva = np.isin(OOF, np.where(va)[0])
        lo[mva] = ridge(tr, gr(bo[mva]), OOF[mva])
    OO[f"base_{base}"], TT[f"base_{base}"] = bo, bt
    OO[f"lin_{base}"], TT[f"lin_{base}"] = lo, ridge(np.arange(d.n_tr), gr(bt), TEST)
MD = os.path.join(ARTIFACTS, "models")
for dd in sorted(os.listdir(MD)):
    if dd.startswith(("fin_", "b1_smoke")):
        continue
    po, pt = os.path.join(MD, dd, "oof.npy"), os.path.join(MD, dd, "test.npy")
    if os.path.exists(po) and os.path.exists(pt):
        OO[dd], TT[dd] = np.load(po, mmap_mode="r"), np.load(pt, mmap_mode="r")
    for fk in glob.glob(os.path.join(MD, dd, "oof_k*.npy")):
        kk = os.path.basename(fk)[5:-4]; ft = os.path.join(MD, dd, f"test_k{kk}.npy")
        if os.path.exists(ft):
            OO[f"{dd}@k{kk}"], TT[f"{dd}@k{kk}"] = np.load(fk, mmap_mode="r"), np.load(ft, mmap_mode="r")
names = [n for n in OO if OO[n].shape == (len(OOF), P, 4) and TT[n].shape == (len(TEST), P, 4)]
M = len(names); ix = {n: i for i, n in enumerate(names)}
print(f"{M} piezas ({time.time() - t0:.0f}s)", flush=True)

# ---------------- Gram por (grupo de hora, corte, variable)
GF = np.zeros((3, 2, 4, M, M)); NF = np.zeros((3, 2))
for f in range(3):
    for g in range(2):
        r = np.where((fid == f) & ((hr == 0) if g == 0 else (hr != 0)))[0]; NF[f, g] = len(r) * P
        for k in range(4):
            E = np.stack([(np.asarray(OO[n][r][..., k], np.float64) - Y[r][..., k]).ravel() for n in names])
            GF[f, g, k] = E @ E.T
    print(f"  Gram corte {f} listo ({time.time() - t0:.0f}s)", flush=True)


def qp(H):
    m = len(H); Hs = H / (np.trace(H) / m + 1e-12)
    ev, V = np.linalg.eigh(Hs); R = (V * np.sqrt(np.clip(ev, 0, None))).T
    w, _ = nnls(np.vstack([R, 1e3 * np.ones((1, m))]), np.r_[np.zeros(m), 1e3], maxiter=50 * m)
    return w / w.sum()


def cv(sub, anidado=False):
    sub = list(sub); sse = np.zeros((3, 4)); s12 = np.zeros(4)
    for g in range(2):
        for k in range(4):
            Gs = GF[:, g, k][:, sub][:, :, sub]
            for f in range(3):
                w = qp(Gs[[x for x in range(3) if x != f]].sum(0)); sse[f, k] += w @ Gs[f] @ w
            if anidado:
                for f, o in ((0, 1), (1, 0)):
                    w = qp(Gs[o]); s12[k] += w @ Gs[f] @ w
    n = NF.sum(1); tot = 1 - (np.sqrt(sse.sum(0) / n.sum()) / C).mean()
    pf = [1 - (np.sqrt(sse[f] / n[f]) / C).mean() for f in range(3)]
    return (tot, pf, 1 - (np.sqrt(s12 / n[:2].sum()) / C).mean()) if anidado else (tot, pf)


def en_muestra(sub):
    sse = np.zeros(4)
    for g in range(2):
        for k in range(4):
            Gs = GF[:, g, k][:, list(sub)][:, :, list(sub)].sum(0); w = qp(Gs); sse[k] += w @ Gs @ w
    return 1 - (np.sqrt(sse / NF.sum()) / C).mean()


resultados = {}
for base in ("liviano_enc", "23_libre"):
    # referencia: lo subido (6 piezas)
    REF = [f"base_{base}", f"lin_{base}", f"b1_gfs_r2_{base}", f"b1_gfs_r2_s345_{base}", f"b1_gfs_r2_b7_{base}",
           f"b1_gfs_r2_b7_s345_{base}", f"b1_it_r2_iter_{base}", f"b1_it_r2_b7_iter_{base}"]
    ref = cv([ix[n] for n in REF if n in ix])
    print(f"\n==================== punto de partida {base}: CV {ref[0]:.4f} · cortes {np.round(ref[1], 4)}", flush=True)
    # voraz desde la referencia, con todas las piezas disponibles (ambas bases y todo el registro)
    sel = [ix[n] for n in REF if n in ix]; mejor = ref[0]
    for paso in range(22):
        cand = [(cv(sel + [j])[0], j) for j in range(M) if j not in sel]
        val, j = max(cand)
        if val <= mejor + 1e-5:
            break
        sel.append(j); mejor = val
        print(f"  + {names[j]:40s} CV {val:.4f}", flush=True)
    # intercambios y retiros
    for vuelta in range(2):
        cambio = False
        for pos in range(len(sel)):
            base_sel = sel[:pos] + sel[pos + 1:]
            v0 = cv(base_sel)[0]
            if v0 > mejor + 1e-5:
                print(f"  − {names[sel[pos]]:40s} CV {v0:.4f}", flush=True); sel = base_sel; mejor = v0; cambio = True; break
            mejores = max((cv(base_sel + [j])[0], j) for j in range(M) if j not in sel)
            if mejores[0] > mejor + 1e-5:
                print(f"  ↔ {names[sel[pos]]} → {names[mejores[1]]}: CV {mejores[0]:.4f}", flush=True)
                sel = base_sel + [mejores[1]]; mejor = mejores[0]; cambio = True; break
        if not cambio:
            break
    fin = cv(sel, anidado=True)
    print(f"  FINAL {base}: {len(sel)} piezas · CV honesto {fin[0]:.4f} · cortes {np.round(fin[1], 4)} · en muestra {en_muestra(sel):.4f}"
          f" · (referencia {ref[0]:.4f}, cortes {np.round(ref[1], 4)})", flush=True)
    resultados[base] = [names[j] for j in sel]
    # submission con pesos de los 3 cortes
    te = np.zeros((len(TEST), P, 4)); pesos = {}
    for g, horas in ((0, [0]), (1, [3, 6, 9, 12, 15, 18, 21])):
        mt = np.isin(hr_te, horas); pesos[g] = {}
        for k in range(4):
            w = qp(GF[:, g, k][:, sel][:, :, sel].sum(0))
            for wi, j in zip(w, sel):
                if wi > 0:
                    te[mt, :, k] += wi * np.asarray(TT[names[j]][mt][..., k], np.float64)
                    pesos[g].setdefault(names[j], [0, 0, 0, 0])[k] = round(float(wi), 4)
    te[..., 0] = np.clip(te[..., 0], 0, 100)
    ss = pd.read_csv(os.path.join(os.path.dirname(ARTIFACTS), "data", "sample_submission.csv"), usecols=["id"])
    parts = ss["id"].str.split("_", expand=True)
    tkey = pd.Series(np.arange(len(TEST)), index=d.times[TEST].strftime("%Y%m%d%H"))
    ti = tkey.reindex(parts[0]).values.astype(int); px = parts[1].astype(int).values * 35 + parts[2].astype(int).values
    out = pd.DataFrame({"id": ss["id"]})
    for k, v in enumerate(VARS):
        out[v] = te[ti, px, k].round(3)
    assert out[VARS].notna().all().all()
    dest = os.path.join(MD, "_mega", f"ens_mega_{base}.csv"); os.makedirs(os.path.dirname(dest), exist_ok=True)
    out.to_csv(dest, index=False)
    json.dump({"piezas": resultados[base], "pesos": pesos, "cv_honesto": round(fin[0], 4), "cortes": [round(x, 4) for x in fin[1]]},
              open(os.path.join(MD, "_mega", f"ens_mega_{base}.json"), "w"), indent=1)
    print(f"  submission: {dest}", flush=True)
print(f"\nlisto en {(time.time() - t0) / 60:.1f} min", flush=True)
