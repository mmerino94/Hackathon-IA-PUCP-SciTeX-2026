"""28 nov (meta 0.53): B1 lineal con coeficientes que dependen del régimen del día (modelo de coeficientes variables).

  ŷ = W₀·x + Σ_r s_r·W_r·x     x = gran escala 15 km estandarizada; s_r = escalares del régimen calculados de la
                                 MISMA gran escala (media del dominio de RH, T, U, V y, en la versión «grad», también sus
                                 gradientes este-oeste y norte-sur), estandarizados con el train
Ridge con penalización λ₀ = 100 para W₀ y λ_i para las interacciones. Oráculo (gran escala verdadera) y con la de A5.
Corre en Modal (CPU): modal run scripts/modal_b1.py --script diag_b1reg.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np

from hackathon.data import ARTIFACTS, EVAL_HOURS, OFICIAL, fold_masks, load, oof_rows

d = load(); ntr = d.n_tr; hr = d.times.hour.values; C = np.asarray(OFICIAL)
OOF = oof_rows(d); pos = {r: i for i, r in enumerate(OOF)}
Yf = d.Y.astype(np.float64).reshape(ntr, -1)
CO = d.Y.astype(np.float64).reshape(ntr, 14, 5, 7, 5, 4).mean((2, 4)).reshape(ntr, -1)
E5 = np.load(os.path.join(ARTIFACTS, "b1", "etapa1_mixfisb.npz"))["oof"].astype(np.float64).reshape(len(OOF), -1)
H = np.eye(24)[hr]


def sc(p, y):
    return 1 - (np.sqrt(((p - y) ** 2).reshape(-1, 4).mean(0)) / C).mean()


def regimen(F, grad):
    G = F.reshape(len(F), 14, 7, 4)
    s = [G.mean((1, 2))]
    if grad:
        s += [G[:, :, -2:].mean((1, 2)) - G[:, :, :2].mean((1, 2)), G[:, -4:].mean((1, 2)) - G[:, :4].mean((1, 2))]
    return np.concatenate(s, 1)


def ajuste(filas, lam_i, grad):
    mu, sd = CO[filas].mean(0), CO[filas].std(0) + 1e-9
    S = regimen(CO[filas], grad); smu, ssd = S.mean(0), S.std(0) + 1e-9
    X = (CO[filas] - mu) / sd; Sz = (S - smu) / ssd
    Z = np.column_stack([X, H[filas] * 3] + [X * Sz[:, [r]] for r in range(Sz.shape[1])])
    pen = np.r_[np.full(X.shape[1] + 24, 100.0), np.full(X.shape[1] * Sz.shape[1], lam_i)]
    ym = Yf[filas].mean(0)
    B = np.linalg.solve(Z.T @ Z + np.diag(pen), Z.T @ (Yf[filas] - ym))
    return mu, sd, smu, ssd, ym, B


def predice(fit, F, filas_h, grad):
    mu, sd, smu, ssd, ym, B = fit
    X = (F - mu) / sd; Sz = (regimen(F, grad) - smu) / ssd
    Z = np.column_stack([X, H[filas_h] * 3] + [X * Sz[:, [r]] for r in range(Sz.shape[1])])
    return Z @ B + ym


CONF = [("medias", False, lam) for lam in (300.0, 1000.0, 3000.0, 10000.0)] + [("medias+grad", True, lam) for lam in (1000.0, 3000.0, 10000.0)]
res = {"oráculo": {}, "A5": {}}
for k in range(3):
    tr, va = fold_masks(d, k); filas = np.where(tr[:ntr])[0]
    ev = np.where(va[:ntr] & np.isin(hr[:ntr], EVAL_HOURS))[0]; e5 = E5[[pos[r] for r in ev]]
    fg = ajuste(filas, 1e12, False)    # interacciones anuladas = B1 lineal global
    res["oráculo"].setdefault("global", []).append(sc(predice(fg, CO[ev], ev, False), Yf[ev]))
    res["A5"].setdefault("global", []).append(sc(predice(fg, e5, ev, False), Yf[ev]))
    for nom, grad, lam in CONF:
        f_ = ajuste(filas, lam, grad); clave = f"{nom} λ={lam:g}"
        res["oráculo"].setdefault(clave, []).append(sc(predice(f_, CO[ev], ev, grad), Yf[ev]))
        res["A5"].setdefault(clave, []).append(sc(predice(f_, e5, ev, grad), Yf[ev]))
    print(f"corte {k} listo", flush=True)
for nom, r in res.items():
    print(f"\nB1 lineal con gran escala {nom}:", flush=True)
    g = np.array(r["global"])
    for clave, v in r.items():
        v = np.array(v)
        print(f"  {clave:24s} cortes {np.round(v, 4).tolist()} · media {v.mean():.4f} · Δ {np.round(v - g, 4).tolist()} "
              f"(media {(v - g).mean():+.4f})", flush=True)
print("\nlisto", flush=True)
