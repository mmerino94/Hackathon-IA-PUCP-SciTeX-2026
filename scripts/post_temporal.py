"""28 nov (meta 0.53): pruebas baratas en CPU sobre las finales ya armadas.

  T   suavizado temporal honesto de la predicción final: f_s(t) = f(t) + β₁·(f(t−3) − f(t)) + β₂·(f(t+3) − f(t)),
      β por hora UTC y variable, ajustados con los otros cortes (00 UTC sin tocar)
  S   A''' + B' (mezcla convexa honesta, como A5 + B') y los promedios P1' = A''' + B' con A5 + B'
Referencias: A5, A5 + B', P1 (subida: público 0.52340). Corre en Modal (CPU); arma _ultimo/ens_T*.csv y ens_S*.csv.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import pandas as pd

_src = open(os.path.join(os.path.dirname(__file__), "eval_23dp.py")).read()
exec(_src.split("res = {")[0])


def piezas(cl, pr):
    Ev = np.load(os.path.join(B1, f"etapa1_{cl}.npz")); lo, lt = lineal_sobre(Ev["oof"], Ev["test"])
    r_, b_ = par(f"{pr}_r2_{cl}", f"{pr}_r2_s345_{cl}"), par(f"{pr}_r2_b7_{cl}", f"{pr}_r2_b7_s345_{cl}")
    return [lo, r_[0], b_[0]], [lt, r_[1], b_[1]]


p3o, p3t = piezas("mixfisz", "b1fz"); p5o, p5t = piezas("mixfisb", "b1fb")
V = {"A'''": mezcla([blo] + p3o, [blt] + p3t)[:2], "A5": mezcla([blo] + p5o, [blt] + p5t)[:2],
     "A5+B'": mezcla([blo] + p5o + list(Bp[0]), [blt] + p5t + list(Bp[1]))[:2],
     "A'''+B'": mezcla([blo] + p3o + list(Bp[0]), [blt] + p3t + list(Bp[1]))[:2]}
prom = lambda a, b: tuple((V[a][i].astype(np.float64) + V[b][i].astype(np.float64)) / 2 for i in range(2))
V["P1 (A''' y A5+B')"] = prom("A'''", "A5+B'")
V["P1' (A'''+B' y A5+B')"] = prom("A'''+B'", "A5+B'")
ref = V["P1 (A''' y A5+B')"][0]
print("Referencias y combinaciones nuevas (CV honesto, 8 decimales):", flush=True)
for n_, (ho, _) in V.items():
    print(f"  {n_:24s} CV {score(ho, Y)[0]:.8f} · cortes {[round(score(ho[fid == k], Y[fid == k])[0], 6) for k in range(3)]}", flush=True)
rep("A'''+B' contra A'''", V["A'''+B'"][0], V["A'''"][0])
rep("P1' contra P1", V["P1' (A'''+B' y A5+B')"][0], ref)


# ------------------------------------------------ T: suavizado temporal
def vecino(times, h):
    pos = pd.Series(np.arange(len(times)), index=times)
    v = pos.reindex(times + pd.Timedelta(hours=h)).values
    return np.where(np.isnan(v), -1, v).astype(int)


to, tt_ = d.times[OOF], d.times[TEST]
VO = {h: vecino(to, h) for h in (-3, 3)}; VT = {h: vecino(tt_, h) for h in (-3, 3)}


def suaviza(ho, te):
    """β por (hora, variable) con los otros cortes para el OOF; con todo el OOF para el test."""
    def disenio(f, vec, filas):
        a = np.where(vec[-3][filas][:, None, None] >= 0, f[np.maximum(vec[-3][filas], 0)] - f[filas], 0.0)
        b = np.where(vec[3][filas][:, None, None] >= 0, f[np.maximum(vec[3][filas], 0)] - f[filas], 0.0)
        return a, b
    so, st_ = ho.astype(np.float64).copy(), te.astype(np.float64).copy(); betas = {}
    for h in range(3, 24, 3):
        mh, mt = np.where(hr == h)[0], np.where(hr_te == h)[0]
        ao, bo = disenio(ho.astype(np.float64), VO, mh); at, bt_ = disenio(te.astype(np.float64), VT, mt)
        r = Y[mh].astype(np.float64) - ho[mh].astype(np.float64)
        for v in range(4):
            def ajusta(m):
                A_ = np.column_stack([ao[m][..., v].ravel(), bo[m][..., v].ravel()])
                return np.linalg.lstsq(A_.T @ A_ + 1e-6 * np.eye(2), A_.T @ r[m][..., v].ravel(), rcond=None)[0]
            for k in range(3):
                mk = fid[mh] == k; bk = ajusta(~mk)
                so[mh[mk], :, v] += bk[0] * ao[mk][..., v] + bk[1] * bo[mk][..., v]
            bg = ajusta(np.ones(len(mh), bool)); betas[(h, v)] = bg.round(3).tolist()
            st_[mt, :, v] += bg[0] * at[..., v] + bg[1] * bt_[..., v]
    so[..., 0] = np.clip(so[..., 0], 0, 100); st_[..., 0] = np.clip(st_[..., 0], 0, 100)
    return so, st_, betas


print("\nT · suavizado temporal honesto", flush=True)
T = {}
for n_ in ("A5", "A5+B'", "P1 (A''' y A5+B')", "P1' (A'''+B' y A5+B')"):
    so, st_, be = suaviza(*V[n_])
    T[n_] = (so, st_)
    print(f"  {n_:24s} CV {score(V[n_][0], Y)[0]:.8f} → {score(so, Y)[0]:.8f} (Δ {score(so, Y)[0] - score(V[n_][0], Y)[0]:+.8f}) · "
          f"cortes Δ {[round(score(so[fid == k], Y[fid == k])[0] - score(V[n_][0][fid == k], Y[fid == k])[0], 6) for k in range(3)]}",
          flush=True)
    if n_.startswith("P1 "):
        nv = ["RH", "T", "U", "V"]
        sel = {str(h) + "-" + nv[v]: b for (h, v), b in be.items() if h in (3, 12, 21)}
        print("    β (hora-variable) → [t−3, t+3]:", sel, flush=True)
rep("P1 suavizado contra P1", T["P1 (A''' y A5+B')"][0], ref)
csv(V["A'''+B'"][1], "ens_S_A3B.csv")
csv(V["P1' (A'''+B' y A5+B')"][1], "ens_S_P1p.csv")
csv(T["P1 (A''' y A5+B')"][1], "ens_T_P1.csv")
csv(T["P1' (A'''+B' y A5+B')"][1], "ens_T_P1p.csv")
print("\nlisto", flush=True)
