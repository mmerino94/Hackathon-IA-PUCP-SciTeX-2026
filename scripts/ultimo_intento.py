"""Último intento (26 nov): mezcla armada a mano, sin búsquedas, con lo único que sumó de forma consistente.

  A: final actual del producto (base + B1 lineal + r2×6 + r2_b7×6 + iteradas×3)            ← referencia (0.5131)
  B: A con más semillas (r2×12, r2_b7×12, iteradas×9)
  C: B + B1 lineal temporal (gran escala en t−3, t y t+3; λ = 300)
  D: C + red con nivel de ruido como entrada (k por hora, elegido con los cortes 1-2)

Evalúa con CV honesto (00 UTC aparte) en ambas bases y arma:
  ens_ultimo_liviano.csv  → con los PESOS GUARDADOS del reentreno final (sirve para el producto)
  ens_ultimo_23libre.csv  → con las predicciones de test de las corridas de validación (como final-1)
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import pandas as pd

exec(open(os.path.join(os.path.dirname(__file__), "diag_expertos.py")).read().split("for base in (\"liviano_enc\", \"23_libre\"):")[0])
from hackathon.data import VARS, shift_idx
from hackathon.ensemble import blend, fit_weights

MD = os.path.join(ARTIFACTS, "models")
grt = lambda A: A.astype(np.float64).reshape(len(A), 14, 5, 7, 5, 4).mean((2, 4)).reshape(len(A), -1)
CO = grt(d.Y)
lag = {h: shift_idx(d.times, h, d.n_tr)[: d.n_tr] for h in (-3, 3)}
tt = d.times[TEST]


def vecinos(times, h):
    pos = pd.Series(np.arange(len(times)), index=times)
    v = pos.reindex(times + pd.Timedelta(hours=h)).values
    return np.where(np.isnan(v), np.arange(len(times)), v).astype(int)


VO = {h: vecinos(t, h) for h in (-3, 3)}; VT = {h: vecinos(tt, h) for h in (-3, 3)}


def rfit(F, filas, lam):
    mu, sd = F[filas].mean(0), F[filas].std(0) + 1e-9
    Z = np.column_stack([(F[filas] - mu) / sd, H[filas] * 3]); ym = Yf[filas].mean(0)
    return mu, sd, ym, np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (Yf[filas] - ym))


def rpred(fit, F, filas_h):
    mu, sd, ym, W = fit
    p = (np.column_stack([(F - mu) / sd, H[filas_h] * 3]) @ W + ym).reshape(-1, P, 4); p[..., 0] = np.clip(p[..., 0], 0, 100)
    return p.astype(np.float32)


def lineales(bo, bt):
    """B1 lineal (t) y temporal (t−3, t, t+3): OOF honesto y test (ajuste con todo train)."""
    eo, et = grt(bo), grt(bt)
    Fo3 = np.column_stack([eo, eo[VO[-3]], eo[VO[3]]]); Ft3 = np.column_stack([et, et[VT[-3]], et[VT[3]]])
    F3 = np.column_stack([CO, CO[lag[-3]], CO[lag[3]]])
    lo, lo3 = np.empty_like(bo), np.empty_like(bo)
    for k in range(3):
        tr, va = fold_masks(d, k); tr = np.where(tr[: d.n_tr])[0]; mva = np.isin(OOF, np.where(va)[0])
        lo[mva] = rpred(rfit(CO, tr, 100), eo[mva], OOF[mva]); lo3[mva] = rpred(rfit(F3, tr, 300), Fo3[mva], OOF[mva])
    todo = np.arange(d.n_tr)
    return lo, rpred(rfit(CO, todo, 100), et, TEST), lo3, rpred(rfit(F3, todo, 300), Ft3, TEST)


def media(lista_pesos):
    tot = sum(w for _, w in lista_pesos)
    return sum(a.astype(np.float64) * w for a, w in lista_pesos) / tot


def k_por_hora(dn_oof, dn_test):
    KS = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
    Ko = {k: np.load(os.path.join(MD, dn_oof, f"oof_k{k}.npy")) for k in KS}
    Kt = {k: np.load(os.path.join(MD, dn_test, f"test_k{k}.npy")) for k in KS}
    eo, et = np.empty_like(Ko[1.0]), np.empty_like(Kt[1.0])
    for h in range(0, 24, 3):
        for v in range(4):
            m12 = (hr == h) & (fid < 2)
            kb = min(KS, key=lambda k_: ((Ko[k_][m12, :, v] - Y[m12, :, v]) ** 2).mean())
            eo[hr == h, :, v] = Ko[kb][hr == h, :, v]; et[hr_te == h, :, v] = Kt[kb][hr_te == h, :, v]
    return eo, et


def mezcla(po, pt):
    hon = np.empty_like(po[0], dtype=np.float64); te = np.empty((len(TEST), P, 4)); pesos = {}
    for g, horas in (("00utc", [0]), ("resto", [3, 6, 9, 12, 15, 18, 21])):
        m, mt = np.isin(hr, horas), np.isin(hr_te, horas)
        hon[m] = honest_stack([p[m] for p in po], Y[m], fid[m]); W = fit_weights([p[m] for p in po], Y[m])
        te[mt] = blend([p[mt] for p in pt], W); pesos[g] = W.round(4).tolist()
    return hon, te, pesos


def csv(te, nombre):
    ss = pd.read_csv(os.path.join(os.path.dirname(ARTIFACTS), "data", "sample_submission.csv"), usecols=["id"])
    parts = ss["id"].str.split("_", expand=True)
    tkey = pd.Series(np.arange(len(TEST)), index=tt.strftime("%Y%m%d%H"))
    ti = tkey.reindex(parts[0]).values.astype(int); px = parts[1].astype(int).values * 35 + parts[2].astype(int).values
    out = pd.DataFrame({"id": ss["id"]})
    for k, v in enumerate(VARS):
        out[v] = np.clip(te[ti, px, k], 0, 100).round(3) if k == 0 else te[ti, px, k].round(3)
    assert out[VARS].notna().all().all()
    dest = os.path.join(MD, "_ultimo", nombre); os.makedirs(os.path.dirname(dest), exist_ok=True); out.to_csv(dest, index=False)
    print(f"  → {dest}", flush=True)


LT = lambda n: np.load(os.path.join(MD, n, "test.npy"))
LF = lambda n: np.load(os.path.join(MD, n, "test_final.npy"))
for base in ("liviano_enc", "23_libre"):
    bo = np.load(os.path.join(ARTIFACTS, "b1", f"base_{base}_oof.npy"))
    bt_val = np.load(os.path.join(ARTIFACTS, "b1", f"base_{base}_test.npy"))
    bt = np.load(os.path.join(ARTIFACTS, "b1", "base_final_liviano_enc_test.npy")) if base == "liviano_enc" else bt_val
    lo, lt, lo3, lt3 = lineales(bo, bt)
    # OOF (validación) y test: liviano → pesos guardados del reentreno final; 23 libre → test de las corridas de validación
    r2o6 = media([(L(f"b1_gfs_r2_{base}"), 3), (L(f"b1_gfs_r2_s345_{base}"), 3)])
    r2o12 = media([(r2o6, 6), (L(f"b1_gfs_r2_s678_{base}"), 3), (L(f"b1_gfs_r2_s91011_{base}"), 3)])
    b7o6 = media([(L(f"b1_gfs_r2_b7_{base}"), 3), (L(f"b1_gfs_r2_b7_s345_{base}"), 3)])
    b7o12 = media([(b7o6, 6), (L(f"b1_gfs_r2_b7_s678_{base}"), 3), (L(f"b1_gfs_r2_b7_s91011_{base}"), 3)])
    ito3, itbo3 = L(f"b1_it_r2_iter_{base}"), L(f"b1_it_r2_b7_iter_{base}")
    ito9 = media([(ito3, 3), (L(f"b1_it_r2_s345_iter_{base}"), 3), (L(f"b1_it_r2_s678_iter_{base}"), 3)])
    itbo9 = media([(itbo3, 3), (L(f"b1_it_r2_b7_s345_iter_{base}"), 3), (L(f"b1_it_r2_b7_s678_iter_{base}"), 3)])
    if base == "liviano_enc":
        r2t6 = LF("fin_r2_final_liviano_enc"); r2t12 = media([(r2t6, 6), (LF("fin_r2_s6_11_final_liviano_enc"), 6)])
        b7t6 = LF("fin_r2_b7_final_liviano_enc"); b7t12 = media([(b7t6, 6), (LF("fin_r2_b7_s6_11_final_liviano_enc"), 6)])
        itt3, itbt3 = LF("fin_it_r2_final_iter_liviano_enc"), LF("fin_it_r2_b7_final_iter_liviano_enc")
        itt9 = media([(itt3, 3), (LF("fin_it_r2_s3_8_final_iter_liviano_enc"), 6)])
        itbt9 = media([(itbt3, 3), (LF("fin_it_r2_b7_s3_8_final_iter_liviano_enc"), 6)])
        v5o, v5t = k_por_hora(f"b1_v5_gaussboot_niv_{base}", "fin_v5_niv_final_liviano_enc")
    else:
        r2t6 = media([(LT(f"b1_gfs_r2_{base}"), 3), (LT(f"b1_gfs_r2_s345_{base}"), 3)])
        r2t12 = media([(r2t6, 6), (LT(f"b1_gfs_r2_s678_{base}"), 3), (LT(f"b1_gfs_r2_s91011_{base}"), 3)])
        b7t6 = media([(LT(f"b1_gfs_r2_b7_{base}"), 3), (LT(f"b1_gfs_r2_b7_s345_{base}"), 3)])
        b7t12 = media([(b7t6, 6), (LT(f"b1_gfs_r2_b7_s678_{base}"), 3), (LT(f"b1_gfs_r2_b7_s91011_{base}"), 3)])
        itt3, itbt3 = LT(f"b1_it_r2_iter_{base}"), LT(f"b1_it_r2_b7_iter_{base}")
        itt9 = media([(itt3, 3), (LT(f"b1_it_r2_s345_iter_{base}"), 3), (LT(f"b1_it_r2_s678_iter_{base}"), 3)])
        itbt9 = media([(itbt3, 3), (LT(f"b1_it_r2_b7_s345_iter_{base}"), 3), (LT(f"b1_it_r2_b7_s678_iter_{base}"), 3)])
        v5o, v5t = k_por_hora(f"b1_v5_gaussboot_niv_{base}", f"b1_v5_gaussboot_niv_{base}")
    MEZ = {"A (actual)": ([bo, lo, r2o6, b7o6, ito3, itbo3], [bt, lt, r2t6, b7t6, itt3, itbt3]),
           "B (+semillas)": ([bo, lo, r2o12, b7o12, ito9, itbo9], [bt, lt, r2t12, b7t12, itt9, itbt9]),
           "C (B + lineal temporal)": ([bo, lo, lo3, r2o12, b7o12, ito9, itbo9], [bt, lt, lt3, r2t12, b7t12, itt9, itbt9]),
           "D (C + red con nivel)": ([bo, lo, lo3, r2o12, b7o12, ito9, itbo9, v5o], [bt, lt, lt3, r2t12, b7t12, itt9, itbt9, v5t])}
    print(f"\n==================== base {base}", flush=True)
    res = {}
    for nom, (po, pt) in MEZ.items():
        res[nom] = mezcla(po, pt)
    ref = res["A (actual)"][0]
    print(f"  A (actual)                CV {score(ref, Y)[0]:.4f}", flush=True)
    for nom in list(MEZ)[1:]:
        rep(nom, res[nom][0], ref)
    mejor = max(list(MEZ)[1:], key=lambda n: score(res[n][0], Y)[0])
    print(f"  mejor: {mejor}", flush=True)
    for nom in ("D (C + red con nivel)", mejor):
        etiqueta = "D" if nom.startswith("D") else "mejor"
        csv(res[nom][1], f"ens_ultimo_{base}_{etiqueta}.csv")
    json.dump({n: {"cv": round(score(r[0], Y)[0], 4), "pesos": r[2]} for n, r in res.items()},
              open(os.path.join(MD, "_ultimo", f"ultimo_{base}.json"), "w"), indent=1)
print("\nlisto", flush=True)
