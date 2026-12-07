"""1 dic, ronda 8: GBDT local sobre el residuo de la etapa 1 (Hydrogen P4, ronda 7).

Un modelo de árboles por variable, común a los 98 bloques de 15 km, que aprende el residuo WRF − etapa 1 (familia global,
etapa1_mixfiszm) con: la vecindad 3 × 3 del GFS alrededor del bloque (4 variables + 14 canales físicos), el relieve del
bloque (altura media y desvío, TPI, pendientes x e y), la hora y la propia predicción de la red.
Validación secuencial (solo el pasado): corte 1 ← residuos OOF del corte 0 · corte 2 ← residuos OOF de los cortes 0–1.
Hiperparámetros de la propuesta (profundidad 5, 23 hojas, 200 muestras por hoja, 60 % de columnas, tasa 0.03), con
HistGradientBoosting de scikit-learn. Se suma con peso α.
Compuerta de Hydrogen: gran escala de 15 km ≥ +0.0015 en los cortes.
Corre en Modal con la imagen que trae scikit-learn: modal run scripts/modal_b1.py --tabpfn "diag_gbdt_r8.py"
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from hackathon.data import ARTIFACTS, FOLDS, OFICIAL, load, oof_rows
from etapa1_fisica import canales_gfs

t0 = time.time()
d = load(); OOF = oof_rows(d); ntr = d.n_tr; C = np.asarray(OFICIAL, np.float64)
t = d.times[OOF]; fid = np.zeros(len(OOF), int)
for k, (a_, b_) in enumerate(FOLDS):
    fid[(t >= a_) & (t < b_)] = k
Yb = d.Y[OOF].astype(np.float64).reshape(len(OOF), 14, 5, 7, 5, 4).mean((2, 4)).reshape(len(OOF), 98, 4)
E1 = np.load(os.path.join(ARTIFACTS, "b1", "etapa1_mixfiszm.npz"))["oof"].astype(np.float64).reshape(len(OOF), 98, 4)
cv = lambda p, y: 1 - (np.sqrt(((p - y) ** 2).reshape(-1, 4).mean(0)) / C).mean()
print(f"gran escala de 15 km de la etapa 1 (global): {cv(E1, Yb):.5f} · cortes {[round(cv(E1[fid == k], Yb[fid == k]), 5) for k in range(3)]}", flush=True)

# vecindad 3 × 3 del GFS alrededor de cada bloque
X = d.X[OOF].astype(np.float64)                                             # (351, 17, 13, 4)
F = np.concatenate([np.moveaxis(X, -1, 1), canales_gfs(X, d.glat, d.glon, True)], 1)   # (351, 18, 17, 13)
blat = d.wlat.reshape(14, 5).mean(1); blon = d.wlon.reshape(7, 5).mean(1)
gi = np.abs(d.glat[None, :] - blat[:, None]).argmin(1); gj = np.abs(d.glon[None, :] - blon[:, None]).argmin(1)
vec = []
for j in range(14):
    for i in range(7):
        ii = np.clip(gi[j] + np.array([-1, 0, 1]), 0, 16); jj = np.clip(gj[i] + np.array([-1, 0, 1]), 0, 12)
        vec.append(F[:, :, ii][:, :, :, jj].reshape(len(OOF), -1))            # (351, 18·9)
vec = np.stack(vec, 1)                                                      # (351, 98, 162)
# relieve del bloque
dem = d.dem.astype(np.float64); gy, gx = np.gradient(dem)
bm = lambda f: f.reshape(14, 5, 7, 5).mean((1, 3))
zm = bm(dem); zs = dem.reshape(14, 5, 7, 5).std((1, 3)); zp = np.pad(zm, 1, mode="edge")
tpi = zm - sum(zp[a:a + 14, b:b + 7] for a in range(3) for b in range(3)) / 9.0
est = np.stack([zm, zs, tpi, bm(gx), bm(gy)], -1).reshape(98, 5)
feat = np.concatenate([vec, np.broadcast_to(est[None], (len(OOF), 98, 5)),
                       np.broadcast_to(t.hour.values[:, None, None].astype(np.float64), (len(OOF), 98, 1)), E1], 2)
res = (Yb - E1) / C                                                         # residuo normalizado por la métrica
print(f"predictores por bloque: {feat.shape[2]} · {time.time() - t0:.0f} s", flush=True)

pred = np.zeros_like(E1); ALFAS = (0.10, 0.25, 0.5, 1.0)
for k in (1, 2):
    tr, va = fid < k, fid == k
    Xtr, Xva = feat[tr].reshape(-1, feat.shape[2]), feat[va].reshape(-1, feat.shape[2])
    for v in range(4):
        m = HistGradientBoostingRegressor(max_depth=5, max_leaf_nodes=23, min_samples_leaf=200, learning_rate=0.03, max_iter=300,
                                          max_features=0.6, early_stopping=False, random_state=0)
        m.fit(Xtr, res[tr][..., v].ravel())
        pred[va, :, v] = m.predict(Xva).reshape(-1, 98) * C[v]
        if v == 3:
            en = m.predict(Xtr); r = res[tr][..., v].ravel()
            print(f"  corte {k}: {len(Xtr)} muestras de entrenamiento · en muestra el residuo de V baja {1 - np.sqrt(((r - en) ** 2).mean() / (r ** 2).mean()):.1%}", flush=True)
print("\nΔ de la gran escala de 15 km al sumar α × GBDT (validación secuencial)", flush=True)
for a in ALFAS:
    dk = []
    for k in (1, 2):
        m_ = fid == k; n_ = E1[m_] + a * pred[m_]; n_[..., 0] = np.clip(n_[..., 0], 0, 100)
        dk.append(cv(n_, Yb[m_]) - cv(E1[m_], Yb[m_]))
    m_ = fid > 0; n_ = E1[m_] + a * pred[m_]; n_[..., 0] = np.clip(n_[..., 0], 0, 100)
    pv = (np.sqrt(((n_ - Yb[m_]) ** 2).reshape(-1, 4).mean(0)) - np.sqrt(((E1[m_] - Yb[m_]) ** 2).reshape(-1, 4).mean(0))) / C
    print(f"  α {a:<4}: corte 1 {dk[0]:+.5f} · corte 2 {dk[1]:+.5f} · ambos {cv(n_, Yb[m_]) - cv(E1[m_], Yb[m_]):+.5f} · "
          f"cambio de RMSE / c por variable (RH, T, U, V) {np.round(pv, 4).tolist()}", flush=True)
dmin = {a: min(cv(E1[fid == k] + a * pred[fid == k], Yb[fid == k]) - cv(E1[fid == k], Yb[fid == k]) for k in (1, 2)) for a in ALFAS}
mej = max(dmin, key=dmin.get)
print(f"\ncompuerta de Hydrogen (≥ +0.0015 en los cortes): con el mejor α ({mej}), peor corte {dmin[mej]:+.5f} → "
      f"{'PASA' if dmin[mej] >= 0.0015 else 'NO PASA'}", flush=True)
print(f"listo · {time.time() - t0:.0f} s", flush=True)
