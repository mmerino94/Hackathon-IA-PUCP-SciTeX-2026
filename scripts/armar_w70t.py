"""Ensamblado final del modelo W70T sin B' + 0.6 %RH (submission final ens_W70T_sinBp_RH060.csv, público 0.52739).

Versión limpia de la cadena de evaluación (eval_sinBp.py → eval_pesos_mitades.py → eval_secuencial.py →
eval_estados_final.py → eval_b1lin.py → eval_23dp.py → ultimo_intento.py): usa solo las piezas de este modelo.
Entradas (las deja el entrenamiento, ver train/submission_notebook.ipynb):
  artifacts/b1/base_liviano_enc_oof.npy, base_final_liviano_enc_test.npy      base liviano (OOF honesto y test del motor)
  artifacts/b1/etapa1_mixfis{z,zm,b,bm}{,_b7}.npz                              grandes escalas con canales físicos
  artifacts/models/_e1fis_final/etapa1_fis{zv,bv}{a,b}_bandas.npz              redes de bandas (dos tandas de 4 semillas)
  registro: b1f{z,zn,b,bn}_r2{,_b7}{,_s345}_mixfis{z,zm,b,bm}                  U-Net de B1 (OOF y test)
Cada mitad es una mezcla convexa por variable (00 UTC aparte) de 11 piezas:
  base · B1 lineal · U-Net bloque 5 · U-Net bloque 7 · B1 temporal (para cada una de sus dos grandes escalas)
  · B1 lineal de bandas · B1 secuencial (bandas + contraste de valle)
W70 = 0.7·A''' + 0.3·A5 → menos el sesgo de T por hora → RH + 0.6 recortada a [0, 100].
OOF honesto: todo lo que se ajusta (ridge, pesos de bandas, mezclas, sesgo de T) se ajusta para cada corte con los demás.

  python scripts/armar_w70t.py [--salida submission.csv] [--parametros w70t_parametros.json] [--referencia CSV]
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
import pandas as pd

from etapa1_fisica import matriz_banda, matriz_valle
from hackathon import registry
from hackathon.data import ARTIFACTS, FOLDS, OFICIAL, P, REPO, VARS, find, fold_masks, load, oof_rows, shift_idx, test_rows
from hackathon.ensemble import blend, convex_weights, fit_weights, honest_stack
from hackathon.metrics import score

ap = argparse.ArgumentParser()
ap.add_argument("--salida", default=os.path.join(REPO, "submission.csv"))
ap.add_argument("--parametros", default="", help="si se da, guarda los parámetros que dependen del OOF (para el producto)")
ap.add_argument("--oof", default="", help="si se da, guarda el OOF honesto del modelo final (para calibrar la helada)")
ap.add_argument("--referencia", default="", help="CSV con el que comparar la submission (opcional)")
a = ap.parse_args()
t0 = time.time()
B1 = os.path.join(ARTIFACTS, "b1"); MD = os.path.join(ARTIFACTS, "models"); FIN = os.path.join(MD, "_e1fis_final")

# ------------------------------------------------------------------ datos, cortes y filas
d = load(); OOF, TEST = oof_rows(d), test_rows(d); ntr = d.n_tr
Y = d.Y.reshape(ntr, P, 4)[OOF]; t = d.times[OOF]; tt = d.times[TEST]; hr, hr_te = t.hour.values, tt.hour.values
fid = np.zeros(len(OOF), int)
for k, (x, y) in enumerate(FOLDS):
    fid[(t >= x) & (t < y)] = k
Yf = d.Y.astype(np.float64).reshape(ntr, -1); H = np.eye(24)[d.times.hour.values]; HORA = d.times.hour.values
grt = lambda A: A.astype(np.float64).reshape(len(A), 14, 5, 7, 5, 4).mean((2, 4)).reshape(len(A), -1)
CO = grt(d.Y)
lag = {h: shift_idx(d.times, h, ntr)[:ntr] for h in (-3, 3)}
F3 = np.column_stack([CO, CO[lag[-3]], CO[lag[3]]])


def vecinos(times, h):
    pos = pd.Series(np.arange(len(times)), index=times)
    v = pos.reindex(times + pd.Timedelta(hours=h)).values
    return np.where(np.isnan(v), np.arange(len(times)), v).astype(int)


VO = {h: vecinos(t, h) for h in (-3, 3)}; VT = {h: vecinos(tt, h) for h in (-3, 3)}
CORTES = []
for k in range(3):
    tr, va = fold_masks(d, k)
    CORTES.append((np.where(tr[:ntr])[0], np.isin(OOF, np.where(va)[0])))
TODO = np.arange(ntr)
VAR = {"G": {}, "LH": {"tau": 60.0, "lam_h": 3000.0}}


# ------------------------------------------------------------------ B1 lineal (ridge gran escala verdadera → 3 km)
def ajusta(F, filas, lam, tau=None, lam_h=None):
    w = np.ones(len(filas))
    if tau:
        edad = ((d.times[filas].max() - d.times[filas]) / np.timedelta64(1, "h")).values / 24.0
        w = np.exp(-edad / tau); w = w / w.mean()
    mu, sd = F[filas].mean(0), F[filas].std(0) + 1e-9
    Z = np.column_stack([(F[filas] - mu) / sd, H[filas] * 3]); Yt = Yf[filas]
    ym = (w[:, None] * Yt).sum(0) / w.sum(); Zw = Z * w[:, None]
    W = np.linalg.solve(Z.T @ Zw + lam * np.eye(Z.shape[1]), Zw.T @ (Yt - ym))
    if not lam_h:
        return mu, sd, ym, {e: W for e in range(0, 24, 3)}
    Bh = {}; hf = HORA[filas]
    for e in range(0, 24, 3):
        m = np.isin(hf, [(e - 1) % 24, e, (e + 1) % 24])
        Bh[e] = W + np.linalg.solve(Z[m].T @ Zw[m] + lam_h * np.eye(Z.shape[1]), Zw[m].T @ (Yt[m] - ym - Z[m] @ W))
    return mu, sd, ym, Bh


def predice(fit, F, filas_h):
    mu, sd, ym, Bh = fit
    Z = np.column_stack([(F - mu) / sd, H[filas_h] * 3]); hh = HORA[filas_h]; out = np.empty((len(F), Yf.shape[1]))
    for e, B_ in Bh.items():
        m = hh == e
        out[m] = Z[m] @ B_ + ym
    p = out.reshape(-1, P, 4); p[..., 0] = np.clip(p[..., 0], 0, 100)
    return p.astype(np.float32)


def lineal(Fo, Ft, Ftr, lam, **kw):
    lo = np.empty((len(OOF), P, 4), np.float32)
    for tr, mva in CORTES:
        lo[mva] = predice(ajusta(Ftr, tr, lam, **kw), Fo[mva], OOF[mva])
    return lo, predice(ajusta(Ftr, TODO, lam, **kw), Ft, TEST)


# ------------------------------------------------------------------ piezas sobre cada gran escala
def media(lista):
    tot = sum(w for _, w in lista)
    return sum(x.astype(np.float64) * w for x, w in lista) / tot


def par(n1, n2):
    A, B = registry.load_model(n1), registry.load_model(n2)
    return media([(A[0], 3), (B[0], 3)]), media([(A[1], 3), (B[1], 3)])


def piezas(cl, pr, v):
    Ev = np.load(os.path.join(B1, f"etapa1_{cl}.npz"))
    eo, et = Ev["oof"].astype(np.float64).reshape(len(OOF), -1), Ev["test"].astype(np.float64).reshape(len(TEST), -1)
    r_, b_ = par(f"{pr}_r2_{cl}", f"{pr}_r2_s345_{cl}"), par(f"{pr}_r2_b7_{cl}", f"{pr}_r2_b7_s345_{cl}")
    lo, lt = lineal(eo, et, CO, 100, **VAR[v])
    Fo3 = np.column_stack([eo, eo[VO[-3]], eo[VO[3]]]); Ft3 = np.column_stack([et, et[VT[-3]], et[VT[3]]])
    l3o, l3t = lineal(Fo3, Ft3, F3, 300, **VAR[v])
    print(f"  {cl} ({v}): B1 lineal {score(lo, Y)[0]:.4f} · U-Net 15 km {score(r_[0], Y)[0]:.4f} · U-Net 21 km "
          f"{score(b_[0], Y)[0]:.4f} · temporal {score(l3o, Y)[0]:.4f}", flush=True)
    return [lo, r_[0], b_[0], l3o], [lt, r_[1], b_[1], l3t]


# ------------------------------------------------------------------ bandas de altura y contraste de valle
dem = d.dem.astype(np.float64)
PM = {"a5": matriz_banda(dem, 5, True), "b5": matriz_banda(dem, 5, False), "v5": matriz_valle(dem, 5)}
banda = lambda Pm, A: np.einsum("cp,npv->ncv", Pm, A.reshape(len(A), -1, 4).astype(np.float64))
blo = np.load(os.path.join(B1, "base_liviano_enc_oof.npy")); blt = np.load(os.path.join(B1, "base_final_liviano_enc_test.npy"))
YS = {k: banda(P_, Y.astype(np.float64)) for k, P_ in PM.items()}
ens = {k: (banda(P_, blo), banda(P_, blt)) for k, P_ in PM.items()}
CS = {k: banda(P_, d.Y.astype(np.float64)).reshape(ntr, -1) for k, P_ in PM.items()}
PARAM = {"bandas": {}}


def combina(eo, et, no, nt, y):
    """Mezcla convexa por variable de las bandas de la base y de la red: honesta por corte (OOF), global (test)."""
    oo = np.empty_like(no); W = np.stack([convex_weights([eo, no], y, v) for v in range(4)], 1)
    for k in range(3):
        Wk = np.stack([convex_weights([eo[fid != k], no[fid != k]], y[fid != k], v) for v in range(4)], 1)
        oo[fid == k] = Wk[0][None, None] * eo[fid == k] + Wk[1][None, None] * no[fid == k]
    tt_ = W[0][None, None] * et + W[1][None, None] * nt
    oo[..., 0] = np.clip(oo[..., 0], 0, 100); tt_[..., 0] = np.clip(tt_[..., 0], 0, 100)
    return oo, tt_, W


def bandas_red(nombre):
    """Red de bandas con dos tandas de semillas (a: 0-3, b: 4-7): promedio (como eval_secuencial.py)."""
    zs = [np.load(os.path.join(FIN, f"etapa1_{nombre}{s}_bandas.npz")) for s in ("a", "b")]
    return {k: (zs[0][k].astype(np.float64) + zs[1][k].astype(np.float64)) / 2 for k in zs[0].files}


def estados(nombre, claves):
    z = bandas_red(nombre); bo, bt = {}, {}; PARAM["bandas"].setdefault(nombre, {})
    for k in claves:
        no, nt = z[f"oof_{k}"].reshape(len(OOF), 98, 4), z[f"test_{k}"].reshape(len(TEST), 98, 4)
        bo[k], bt[k], W = combina(ens[k][0], ens[k][1], no, nt, YS[k]); PARAM["bandas"][nombre][k] = W.tolist()
    return (np.column_stack([bo[k].reshape(len(OOF), -1) for k in claves]), np.column_stack([bt[k].reshape(len(TEST), -1) for k in claves]),
            np.column_stack([CS[k] for k in claves]))


def pieza_bandas(nombre):
    Fo, Ft, CB = estados(nombre, ("a5", "b5"))
    out = lineal(Fo, Ft, CB, 100.0, **VAR["LH"])
    print(f"  {nombre}: B1 lineal de bandas {score(out[0], Y)[0]:.4f}", flush=True)
    return out


def secuencial(nombre, lam_x=300.0):
    Bo, Bt, CBb = estados(nombre, ("a5", "b5")); Xo, Xt, CBx = estados(nombre, ("v5",)); out_o = np.empty((len(OOF), P, 4), np.float32)

    def uno(tr, Fb, Fx, filas):
        fit = ajusta(CBb, tr, 100.0, **VAR["LH"])
        t8 = tr[np.isin(HORA[tr], np.arange(0, 24, 3))]
        res = Yf[t8] - predice(fit, CBb[t8], t8).reshape(len(t8), -1).astype(np.float64)
        mu, sd = CBx[t8].mean(0), CBx[t8].std(0) + 1e-9; Z = (CBx[t8] - mu) / sd; rm = res.mean(0)
        Bx = np.linalg.solve(Z.T @ Z + lam_x * np.eye(Z.shape[1]), Z.T @ (res - rm))
        p = predice(fit, Fb, filas).reshape(len(filas), -1).astype(np.float64) + ((Fx - mu) / sd) @ Bx + rm
        p = p.reshape(-1, P, 4); p[..., 0] = np.clip(p[..., 0], 0, 100)
        return p.astype(np.float32)
    for k, (tr, _) in enumerate(CORTES):
        m = fid == k
        out_o[m] = uno(tr, Bo[m], Xo[m], OOF[m])
    out_t = uno(TODO, Bt, Xt, TEST)
    print(f"  {nombre}: B1 secuencial {score(out_o, Y)[0]:.4f}", flush=True)
    return out_o, out_t


# ------------------------------------------------------------------ mitades y mezcla final
NOMBRES = ["base", "lineal", "unet5", "unet7", "temporal", "lineal_m", "unet5_m", "unet7_m", "temporal_m", "bandas", "secuencial"]
GRUPOS = (("00utc", [0]), ("resto", [3, 6, 9, 12, 15, 18, 21]))


def mezcla(po, pt):
    hon = np.empty_like(po[0], dtype=np.float64); te = np.empty((len(TEST), P, 4)); W_ = {}
    for g, horas in GRUPOS:
        m, mt = np.isin(hr, horas), np.isin(hr_te, horas)
        hon[m] = honest_stack([p[m] for p in po], Y[m], fid[m]); W = fit_weights([p[m] for p in po], Y[m])
        te[mt] = blend([p[mt] for p in pt], W); W_[g] = W.tolist()
    return hon, te, W_


MITAD = {"A3": ("mixfisz", "b1fz", "mixfiszm", "b1fzn", "fiszv", "G"), "A5": ("mixfisb", "b1fb", "mixfisbm", "b1fbn", "fisbv", "LH")}
R = {}
for mitad, (c1, p1, c2, p2, nb, v) in MITAD.items():
    print(f"mitad {mitad}:", flush=True)
    o1, t1 = piezas(c1, p1, v); o2, t2 = piezas(c2, p2, v)
    qo, qt = pieza_bandas(nb); so, st = secuencial(nb)
    hon, te, W_ = mezcla([blo] + o1 + o2 + [qo, so], [blt] + t1 + t2 + [qt, st])
    R[mitad] = (hon, te); PARAM.setdefault("mezcla", {})[mitad] = {"piezas": NOMBRES, **W_}
    print(f"  mitad {mitad}: CV honesto {score(hon, Y)[0]:.5f} · {time.time() - t0:.0f} s", flush=True)

Yd = Y.astype(np.float64)
Wo = 0.7 * R["A3"][0].astype(np.float64) + 0.3 * R["A5"][0].astype(np.float64)
Wt = 0.7 * R["A3"][1].astype(np.float64) + 0.3 * R["A5"][1].astype(np.float64)
o, te = Wo.copy(), Wt.copy(); sz = {}
for h in range(0, 24, 3):
    for k in range(3):   # OOF: sesgo de T de cada hora estimado con los otros dos cortes
        o[(fid == k) & (hr == h), :, 1] -= (Wo[(fid != k) & (hr == h)][..., 1] - Yd[(fid != k) & (hr == h)][..., 1]).mean()
    sz[h] = (Wo[hr == h][..., 1] - Yd[hr == h][..., 1]).mean(); te[hr_te == h, :, 1] -= sz[h]
rh = lambda A, c: np.concatenate([np.clip(A[..., :1] + c, 0, 100), A[..., 1:]], -1)
fo, ft = rh(o, 0.6), rh(te, 0.6)
ct = lambda p: [round(score(p[fid == k], Y[fid == k])[0], 5) for k in range(3)]
print(f"\nW70 CV {score(Wo, Y)[0]:.5f} · W70T {score(o, Y)[0]:.5f} · W70T + 0.6 %RH (final) CV honesto {score(fo, Y)[0]:.5f} "
      f"· cortes {ct(fo)} · sesgo de T por hora {[round(float(x), 3) for x in sz.values()]}", flush=True)

# ------------------------------------------------------------------ submission
ss = pd.read_csv(find("sample_submission.csv"), usecols=["id"])
parts = ss["id"].str.split("_", expand=True)
tkey = pd.Series(np.arange(len(TEST)), index=tt.strftime("%Y%m%d%H"))
ti = tkey.reindex(parts[0]).values.astype(int); px = parts[1].astype(int).values * 35 + parts[2].astype(int).values
out = pd.DataFrame({"id": ss["id"]})
for k, v in enumerate(VARS):
    out[v] = np.clip(ft[ti, px, k], 0, 100).round(3) if k == 0 else ft[ti, px, k].round(3)
assert len(out) == 646800 and out[VARS].notna().all().all()
os.makedirs(os.path.dirname(os.path.abspath(a.salida)), exist_ok=True); out.to_csv(a.salida, index=False)
print(f"→ {a.salida} ({len(out):,} filas)", flush=True)
if a.referencia and os.path.exists(a.referencia):
    ref = pd.read_csv(a.referencia)
    assert (ref["id"] == out["id"]).all()
    print("diferencia con la referencia (máx |dif| · media):",
          {v: (round(float((out[v] - ref[v]).abs().max()), 4), round(float((out[v] - ref[v]).abs().mean()), 5)) for v in VARS}, flush=True)
if a.parametros:
    PARAM.update({"peso_A3": 0.7, "rh_nivel": 0.6, "sesgo_T": {str(h): float(x) for h, x in sz.items()},
                  "cv_honesto": round(score(fo, Y)[0], 5)})
    json.dump(PARAM, open(a.parametros, "w"), indent=1); print(f"→ {a.parametros}", flush=True)
if a.oof:
    np.save(a.oof, fo.astype(np.float32)); print(f"→ {a.oof}", flush=True)
print(f"listo · {time.time() - t0:.0f} s", flush=True)
