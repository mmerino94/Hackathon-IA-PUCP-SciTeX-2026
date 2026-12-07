"""Evaluación del lote del 28 nov, fase 1 (scripts/etapa1_fisica.py): compuertas de Opus antes de reentrenar B1.

Para cada variante (3 semillas, 3 cortes), en validación honesta:
  gran escala (15 y 21 km): ensamble + variante contra ensamble + f_base (3 semillas cada una, mismas semillas) y
                            ensamble + red de A' (5 semillas) + variante contra ensamble + red de A'; también sin 00 UTC
  proxy de la final:        A' con su B1 lineal recalculado sobre la gran escala nueva (U-Net de B1 sin reentrenar),
                            contra A' con el B1 lineal recalculado igual sobre la gran escala actual
Compuertas: gran escala de 15 km ≥ +0.004 y proxy ≥ +0.0015, mejorando en los 3 cortes.
Las variantes entrenadas sin las 00 UTC (sin00) usan la red de A' a esa hora.
Corre en Modal (CPU): modal run scripts/modal_b1.py --script eval_fisica.py
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np

_src = open(os.path.join(os.path.dirname(__file__), "eval_23dp.py")).read()
exec(_src.split("res = {")[0])          # Ap, rfit, rpred, rep, st, d, OOF, Y, fid, hr, CO, ...
from hackathon.ensemble import convex_weights

OUTF = os.path.join(MD, "_e1fis")
B1d = os.path.join(ARTIFACTS, "b1")
CV_ = lambda p, y: 1 - (np.sqrt(((p - y) ** 2).reshape(-1, 4).mean(0)) / np.asarray(OFICIAL)).mean()
yc = {b: d.Y.astype(np.float64).reshape(d.n_tr, 70 // b, b, 35 // b, b, 4).mean((2, 4))[OOF] for b in (5, 7)}
ens = {b: np.load(os.path.join(B1d, f"etapa1_final_liviano_enc{'' if b == 5 else '_b7'}.npz"))["oof"].astype(np.float64) for b in (5, 7)}
dp = {b: np.load(os.path.join(B1d, f"etapa1_dp{'' if b == 5 else '_b7'}.npz"))["oof"].astype(np.float64) for b in (5, 7)}
s00 = hr != 0


def combo(piezas, y):
    """Combinación convexa por variable, honesta (pesos con los otros dos cortes)."""
    out = np.empty_like(piezas[0])
    for k in range(3):
        W = np.stack([convex_weights([p[fid != k] for p in piezas], y[fid != k], v) for v in range(4)], 1)
        out[fid == k] = sum(W[i][None, None, None, :] * p[fid == k] for i, p in enumerate(piezas))
    out[..., 0] = np.clip(out[..., 0], 0, 100)
    return out


def cortes(a, b_, y, m=None):
    m = np.ones(len(y), bool) if m is None else m
    return [round(CV_(a[(fid == k) & m], y[(fid == k) & m]) - CV_(b_[(fid == k) & m], y[(fid == k) & m]), 4) for k in range(3)]


def lineal_oof(c5):
    """B1 lineal (ridge gran escala verdadera 15 km → 3 km, λ = 100) aplicado a la gran escala c5, honesto por corte."""
    ef = c5.reshape(len(OOF), -1); out = np.empty((len(OOF), P, 4), np.float32)
    for k in range(3):
        tr, va = fold_masks(d, k); tr = np.where(tr[: d.n_tr])[0]; mva = fid == k
        out[mva] = rpred(rfit(CO, tr, 100), ef[mva], OOF[mva])
    return out


base_o, lin_o, r2_o, b7_o = Ap[0]
hA = st(Ap[0])
ref_c5 = combo([ens[5], dp[5]], yc[5])
lo_ref = lineal_oof(ref_c5)
hR = st([base_o, lo_ref, r2_o, b7_o])
print(f"A' CV {score(hA, Y)[0]:.4f} · A' con el B1 lineal recalculado sobre ensamble + red de A' {score(hR, Y)[0]:.4f}", flush=True)
for b in (5, 7):
    print(f"bloque {b}: ensamble {CV_(ens[b], yc[b]):.4f} · red de A' {CV_(dp[b], yc[b]):.4f} · "
          f"ensamble + red de A' {CV_(combo([ens[b], dp[b]], yc[b]), yc[b]):.4f}", flush=True)

REFN = sys.argv[1] if len(sys.argv) > 1 else "f_base"          # referencia con las mismas semillas
FILTRO = sys.argv[2] if len(sys.argv) > 2 else ""                # solo variantes que empiezan así (más la referencia)
nombres = sorted(n_ for n_ in (os.path.basename(f)[:-5] for f in glob.glob(os.path.join(OUTF, "*.json")))
                 if not n_.startswith("_") and (n_.startswith(FILTRO) or n_ == REFN))
V = {}
for n in nombres:
    cfg = json.load(open(os.path.join(OUTF, f"{n}.json")))["cfg"]
    V[n] = {b: np.load(os.path.join(OUTF, f"{n}_b{b}.npy")).astype(np.float64) for b in (5, 7)}
    if cfg.get("sin00"):
        for b in (5, 7):
            V[n][b][hr == 0] = dp[b][hr == 0]
# promedios de semillas de una misma configuración (pesos = número de semillas)
for nuevo, partes in {"fis_x8": [("f_fis", 3), ("g_s3_7", 5)]}.items():
    if all(n_ in V for n_, _ in partes):
        V[nuevo] = {b: sum(V[n_][b] * w for n_, w in partes) / sum(w for _, w in partes) for b in (5, 7)}
        nombres.append(nuevo)
fb = V.get(REFN)
resumen = {}
for n in nombres:
    v = V[n]; fila = {}
    print(f"\n=== {n}", flush=True)
    for b in (5, 7):
        y = yc[b]
        r_ab = combo([ens[b], dp[b]], y); n_abv = combo([ens[b], dp[b], v[b]], y)
        txt = f"  bloque {b}: sola {CV_(v[b], y):.4f}"
        if fb is not None:
            r_b = combo([ens[b], fb[b]], y); n_v = combo([ens[b], v[b]], y)
            txt += (f" · ens + esta {CV_(n_v, y):.4f} vs ens + {REFN} {CV_(r_b, y):.4f} ({CV_(n_v, y) - CV_(r_b, y):+.4f}, "
                    f"cortes {cortes(n_v, r_b, y)})")
            fila[f"d_base_b{b}"] = round(CV_(n_v, y) - CV_(r_b, y), 4)
        dl = CV_(n_abv, y) - CV_(r_ab, y)
        txt += (f"\n            ens + red A' + esta {CV_(n_abv, y):.4f} ({dl:+.4f}, cortes {cortes(n_abv, r_ab, y)}; sin 00 UTC "
                f"{CV_(n_abv[s00], y[s00]) - CV_(r_ab[s00], y[s00]):+.4f})")
        fila[f"d_Lhat_b{b}"] = round(dl, 4)
        print(txt, flush=True)
    c5 = combo([ens[5], dp[5], v[5]], yc[5])
    lo_new = lineal_oof(c5)
    hN = st([base_o, lo_new, r2_o, b7_o])
    rep("proxy: A' con B1 lineal sobre la gran escala nueva", hN, hR)
    fila["proxy"] = round(score(hN, Y)[0] - score(hR, Y)[0], 4)
    fila["proxy_cortes"] = [round(score(hN[fid == k], Y[fid == k])[0] - score(hR[fid == k], Y[fid == k])[0], 4) for k in range(3)]
    fila["pasa"] = bool(fila["d_Lhat_b5"] >= 0.004 and fila["proxy"] >= 0.0015 and min(fila["proxy_cortes"]) > 0)
    resumen[n] = fila
print("\nRESUMEN (compuerta: gran escala 15 km ≥ +0.004 y proxy ≥ +0.0015 en los 3 cortes)", flush=True)
for n, f in resumen.items():
    print(f"  {n:9s} {json.dumps(f)}", flush=True)
json.dump(resumen, open(os.path.join(OUTF, f"_resumen_{REFN}.json"), "w"), indent=1)
print("\nlisto", flush=True)
