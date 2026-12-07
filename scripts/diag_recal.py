"""29 nov (noche): posproceso tipo MOS sobre W70T (W70 + sesgo de T por hora; público 0.52642, +0.0010).

  1. Fuerza de la corrección de T por hora: ×1.25, ×1.5, ×2.0, y con más peso al corte más reciente (julio es más frío).
  2. Recalibración de amplitud por variable y hora. La predicción p de cada instante se separa en la media del dominio (m_t)
     y la anomalía espacial (s = p − m_t). Con los cortes anteriores se ajusta y − p = γs·s + γt·(m_t − M) por mínimos
     cuadrados (sin intercepto; M = media de m_t en el ajuste). γ > 0: la predicción es demasiado suave; γ < 0: exagerada.
     Modos: solo s, solo t, ambos; por hora o un solo γ para todas las horas; entero o a la mitad.
Validación secuencial honesta (corte 1 ← corte 0, corte 2 ← cortes 0–1), contra W70T con el sesgo de T de esos mismos cortes.
Usa _ultimo/w70_oof_test.npz. Arma _ultimo/ens_W70T_*.csv si algo mejora los 2 cortes y suma ≥ 0.0002.
Corre en Modal (CPU): modal run scripts/modal_b1.py --script diag_recal.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import pandas as pd

from hackathon.data import ARTIFACTS, VARS, load, oof_rows, test_rows
from hackathon.metrics import score

MD = os.path.join(ARTIFACTS, "models")
z = np.load(os.path.join(MD, "_ultimo", "w70_oof_test.npz"))
Wo, Wt, Y = z["oof"].astype(np.float64), z["test"].astype(np.float64), z["y"].astype(np.float64)
fid, hr, hr_te = z["fid"], z["hr"], z["hr_te"]
HORAS = list(range(0, 24, 3)); NV = ["RH", "T", "U", "V"]
n1, n2 = (fid == 1).sum(), (fid == 2).sum()
SEQ = ((1, [0]), (2, [0, 1]))


def sesgo_T(cortes_, pesos=None):
    pesos = pesos or [1.0] * len(cortes_); b = np.zeros(24)
    for h in HORAS:
        b[h] = sum(w * (Wo[(fid == c) & (hr == h)][..., 1] - Y[(fid == c) & (hr == h)][..., 1]).mean()
                   for c, w in zip(cortes_, pesos)) / sum(pesos)
    return b


def con_T(W, horas, b, enc=1.0):
    out = W.copy(); out[..., 1] -= enc * b[horas][:, None]
    return out


def media(r):
    return (r[0] * n1 + r[1] * n2) / (n1 + n2)


print("1 · fuerza de la corrección de T (Δ contra W70T ×1.0 con pesos iguales; corte 1 · corte 2 · media)", flush=True)
FUERZA = {}
for etq, enc, rec in (("×1.25", 1.25, False), ("×1.5", 1.5, False), ("×2.0", 2.0, False),
                      ("reciente ×1.0", 1.0, True), ("reciente ×1.5", 1.5, True)):
    r = []
    for k, past in SEQ:
        m = fid == k; pes = [float(i + 1) for i in range(len(past))] if rec else None
        r.append(score(con_T(Wo[m], hr[m], sesgo_T(past, pes), enc), Y[m])[0] - score(con_T(Wo[m], hr[m], sesgo_T(past)), Y[m])[0])
    FUERZA[etq] = (enc, rec, r)
    print(f"  {etq:14s} {r[0]:+.5f} · {r[1]:+.5f} · media {media(r):+.5f}", flush=True)


def ajusta(B, v, filas, modo, pool):
    piezas = {}
    for h in HORAS:
        m = filas & (hr == h); Pm = B[m][..., v]; R = Y[m][..., v] - Pm
        mt = Pm.mean(1, keepdims=True); s = Pm - mt; M = float(mt.mean())
        cols = ([s] if "s" in modo else []) + ([np.broadcast_to(mt - M, s.shape)] if "t" in modo else [])
        piezas[h] = (np.stack([c.ravel() for c in cols], 1), R.ravel(), M)
    if pool:
        X = np.concatenate([p[0] for p in piezas.values()]); R = np.concatenate([p[1] for p in piezas.values()])
        beta = np.linalg.lstsq(X, R, rcond=None)[0]
        return {h: (beta, piezas[h][2]) for h in HORAS}
    return {h: (np.linalg.lstsq(X, R, rcond=None)[0], M) for h, (X, R, M) in piezas.items()}


def aplica(B, v, betas, modo, enc, horas_):
    out = B.copy()
    for h in HORAS:
        mh = horas_ == h
        if not mh.any():
            continue
        Pm = out[mh][..., v]; mt = Pm.mean(1, keepdims=True); s = Pm - mt
        beta, M = betas[h]; i = 0; c = np.zeros_like(Pm)
        if "s" in modo:
            c += beta[i] * s; i += 1
        if "t" in modo:
            c += beta[i] * (mt - M); i += 1
        out[mh, :, v] = Pm + enc * c
    out[..., 0] = np.clip(out[..., 0], 0, 100)
    return out


print("\n2 · recalibración de amplitud sobre W70T (Δ; corte 1 · corte 2 · media)", flush=True)
REC = {}
for v in range(4):
    for modo in ("s", "t", "st"):
        for pool in (False, True):
            for enc in (0.5, 1.0):
                r = []
                for k, past in SEQ:
                    B = con_T(Wo, hr, sesgo_T(past)); m = fid == k
                    bet = ajusta(B, v, np.isin(fid, past), modo, pool)
                    r.append(score(aplica(B[m], v, bet, modo, enc, hr[m]), Y[m])[0] - score(B[m], Y[m])[0])
                REC[(v, modo, pool, enc)] = r
                print(f"  {NV[v]:2s} {modo:2s} {'una para todas' if pool else 'por hora      '} × {enc:.1f}: "
                      f"{r[0]:+.5f} · {r[1]:+.5f} · media {media(r):+.5f}", flush=True)

print("\nγ ajustados con los 3 cortes (modo st, por hora): [γs, γt]", flush=True)
B3 = con_T(Wo, hr, sesgo_T([0, 1, 2]))
for v in range(4):
    bet = ajusta(B3, v, np.ones(len(fid), bool), "st", False)
    print(f"  {NV[v]:2s} " + " · ".join(f"{h:02d} {np.round(bet[h][0], 3).tolist()}" for h in HORAS), flush=True)

# CSV: lo que mejore los 2 cortes y sume ≥ 0.0002 (la mejor variante por variable), sobre W70T con el sesgo de los 3 cortes
elegidas = {}
for (v, modo, pool, enc), r in REC.items():
    if min(r) > 0 and media(r) >= 0.0002 and (v not in elegidas or media(r) > media(REC[elegidas[v]])):
        elegidas[v] = (v, modo, pool, enc)
fz = [(etq, x) for etq, x in FUERZA.items() if min(x[2]) > 0 and media(x[2]) >= 0.0002]
print(f"\nelegidas: recalibración {[(NV[v], c[1], 'pool' if c[2] else 'hora', c[3]) for v, c in elegidas.items()]} · "
      f"fuerza de T {[e for e, _ in fz]}", flush=True)
if elegidas or fz:
    d = load(); TEST = test_rows(d)
    ss = pd.read_csv(os.path.join(os.path.dirname(ARTIFACTS), "data", "sample_submission.csv"), usecols=["id"])
    parts = ss["id"].str.split("_", expand=True); tt = d.times[TEST]
    tkey = pd.Series(np.arange(len(TEST)), index=tt.strftime("%Y%m%d%H"))
    ti = tkey.reindex(parts[0]).values.astype(int); px = parts[1].astype(int).values * 35 + parts[2].astype(int).values

    def csv(te, nombre):
        out = pd.DataFrame({"id": ss["id"]})
        for k_, vv in enumerate(VARS):
            out[vv] = np.clip(te[ti, px, k_], 0, 100).round(3) if k_ == 0 else te[ti, px, k_].round(3)
        assert out[VARS].notna().all().all()
        dest = os.path.join(MD, "_ultimo", nombre); out.to_csv(dest, index=False)
        print(f"  → {dest}", flush=True)

    enc_T, rec_T = (1.0, False)
    if fz:
        etq = max(fz, key=lambda x: media(x[1][2]))[0]; enc_T, rec_T = FUERZA[etq][:2]
    bT = sesgo_T([0, 1, 2], [1.0, 2.0, 3.0] if rec_T else None)
    Bo, Bt = con_T(Wo, hr, bT, enc_T), con_T(Wt, hr_te, bT, enc_T)
    for v, (_, modo, pool, enc) in elegidas.items():
        bet = ajusta(Bo, v, np.ones(len(fid), bool), modo, pool)
        Bt = aplica(Bt, v, bet, modo, enc, hr_te)
    nom = "ens_W70T" + (f"_T{enc_T:g}{'r' if rec_T else ''}" if fz else "") + "".join(f"_{NV[v]}{c[1]}{'p' if c[2] else 'h'}{int(c[3] * 100)}" for v, c in elegidas.items())
    csv(Bt, nom.replace(".", "") + ".csv")
print("\nlisto", flush=True)
