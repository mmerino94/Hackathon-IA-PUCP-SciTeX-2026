"""28 nov (meta 0.53): ¿conviene darle más peso a lo reciente o a lo que se parece al test (jul–ago)?
Prueba barata en CPU con modelos lineales y la CV con origen móvil (cada corte se entrena SOLO con lo anterior a su
inicio, igual que el test se predice con lo anterior al 1 jul):

  L1  MOS lineal de gran escala: GFS (t−3, t, t+3) estandarizado → bloques 5×5 del WRF (score sobre la grilla gruesa)
  L2  B1 lineal con la gran escala VERDADERA → 3 km (oráculo: mide si cambia la relación gran escala → detalle fino)
  L3  B1 lineal con la gran escala de A5 (etapa1_mixfisb.npz): el efecto que tendría en la final

Pesos por fila de entrenamiento:
  unif       todos iguales (lo actual)
  rec15/30/60  exp(−edad/τ), τ en días, edad respecto del inicio del corte
  ult45      solo los últimos 45 días
  cov        desplazamiento de covariables: logística train vs. filas objetivo con resúmenes del GFS (sin etiquetas),
             w = clip(p/(1−p), 0.25, 4)
Corre en Modal (CPU): modal run scripts/modal_b1.py --script diag_reciente.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np

from hackathon.data import ARTIFACTS, EVAL_HOURS, FOLDS, OFICIAL, fold_masks, load, oof_rows, shift_idx

d = load(); ntr = d.n_tr; t = d.times; hr = t.hour.values; C = np.asarray(OFICIAL)
OOF = oof_rows(d)
Ytr = d.Y.astype(np.float64)
CO = Ytr.reshape(ntr, 14, 5, 7, 5, 4).mean((2, 4)).reshape(ntr, -1)          # (ntr, 392) gran escala verdadera
YF = Ytr.reshape(ntr, -1)                                                     # (ntr, 9800)
X = d.X.astype(np.float64)
Xz = ((X - X[:ntr].mean((0, 1, 2))) / X[:ntr].std((0, 1, 2))).reshape(d.n, -1)
lag = {h: shift_idx(t, h, ntr) for h in (-3, 3)}
G = np.column_stack([Xz, Xz[lag[-3]], Xz[lag[3]]])                           # (n, 2652)
H = np.eye(24)[hr]
E5 = np.load(os.path.join(ARTIFACTS, "b1", "etapa1_mixfisb.npz"))["oof"].astype(np.float64).reshape(len(OOF), -1)
pos_oof = {r: i for i, r in enumerate(OOF)}


def sc(p, y):
    r = np.sqrt(((p - y) ** 2).reshape(-1, 4).mean(0))
    return 1 - (r / C).mean()


def wridge(F, Yt, w, lam, hfac):
    """Ridge ponderado con la hora (one-hot × hfac); devuelve una función de predicción."""
    w = w / w.mean()
    sd = F.std(0) + 1e-9; mu = (w[:, None] * F).sum(0) / w.sum()
    Z = np.column_stack([(F - mu) / sd, H[filas_actuales] * hfac]); zm = (w[:, None] * Z).sum(0) / w.sum()
    ym = (w[:, None] * Yt).sum(0) / w.sum(); Zc = Z - zm
    A = Zc.T @ (w[:, None] * Zc) + lam * np.eye(Z.shape[1])
    B = np.linalg.solve(A, Zc.T @ (w[:, None] * (Yt - ym)))
    return lambda F2, h2: (np.column_stack([(F2 - mu) / sd, H[h2] * hfac]) - zm) @ B + ym


def resumen(filas):
    """Resúmenes por fila del GFS para el clasificador: media y desvío del dominio de RH, T, U, V."""
    Xr = X[filas]
    return np.column_stack([Xr.mean((1, 2)), Xr.std((1, 2))])


def logistica(A, B, lam=1.0, it=300):
    """Logística L2 (Newton) que separa A (0) de B (1); devuelve p(B | x) para A."""
    Z = np.vstack([A, B]); mu, sd = Z.mean(0), Z.std(0) + 1e-9; Z = np.column_stack([(Z - mu) / sd, np.ones(len(Z))])
    y = np.r_[np.zeros(len(A)), np.ones(len(B))]; wcl = np.where(y == 1, len(A) / len(B), 1.0)   # clases balanceadas
    b = np.zeros(Z.shape[1])
    for _ in range(it):
        p = 1 / (1 + np.exp(-Z @ b)); g = Z.T @ (wcl * (p - y)) + lam * b
        Hs = (Z * (wcl * p * (1 - p))[:, None]).T @ Z + lam * np.eye(len(b))
        paso = np.linalg.solve(Hs, g); b -= paso
        if np.abs(paso).max() < 1e-8:
            break
    p = 1 / (1 + np.exp(-Z[: len(A)] @ b))
    auc_p = 1 / (1 + np.exp(-Z @ b)); orden = np.argsort(auc_p); rk = np.empty(len(orden)); rk[orden] = np.arange(len(orden))
    auc = (rk[y == 1].mean() - (y == 1).sum() / 2 + 0.5) / (y == 0).sum()
    return p, auc


ESQ = ["unif", "rec15", "rec30", "rec60", "ult45", "cov"]
res = {m: {e: [] for e in ESQ} for m in ("L1", "L2", "L3")}
for k in range(3):
    tr, va = fold_masks(d, k)
    filas_actuales = np.where(tr[:ntr])[0]
    ev = np.where(va[:ntr] & np.isin(hr[:ntr], EVAL_HOURS))[0]
    ini = np.datetime64(FOLDS[k][0]); edad = (ini - t[filas_actuales].values.astype("datetime64[h]")).astype(float) / 24.0
    pcl, auc = logistica(resumen(filas_actuales), resumen(np.where(va[:ntr])[0]))
    W = {"unif": np.ones(len(filas_actuales)), "rec15": np.exp(-edad / 15), "rec30": np.exp(-edad / 30),
         "rec60": np.exp(-edad / 60), "ult45": (edad <= 45).astype(float) + 1e-6,
         "cov": np.clip(pcl / (1 - pcl), 0.25, 4.0)}
    print(f"corte {k} ({FOLDS[k][0]}): {len(filas_actuales)} filas de entrenamiento · {len(ev)} de evaluación · "
          f"AUC del clasificador {auc:.3f} · n efectivo por esquema "
          f"{ {e: int(w.sum() ** 2 / (w ** 2).sum()) for e, w in W.items()} }", flush=True)
    for e, w in W.items():
        f1 = wridge(G[filas_actuales], CO[filas_actuales], w, 1000.0, 3.0)
        res["L1"][e].append(sc(f1(G[ev], ev), CO[ev]))
        f2 = wridge(CO[filas_actuales], YF[filas_actuales], w, 100.0, 3.0)
        res["L2"][e].append(sc(f2(CO[ev], ev), YF[ev]))
        e5 = E5[[pos_oof[r] for r in ev]]
        res["L3"][e].append(sc(np.clip(f2(e5, ev), -1e9, 1e9), YF[ev]))
    print("  " + " · ".join(f"{m} {e} {res[m][e][-1]:.4f}" for m in res for e in ESQ if e in ("unif", "rec30", "cov")), flush=True)

nom = {"L1": "MOS lineal de gran escala (GFS → 5×5)", "L2": "B1 lineal con gran escala verdadera (oráculo)",
       "L3": "B1 lineal con la gran escala de A5"}
for m in res:
    print(f"\n{nom[m]}: score por corte y diferencia contra uniforme", flush=True)
    u = np.array(res[m]["unif"])
    for e in ESQ:
        v = np.array(res[m][e])
        print(f"  {e:6s} cortes {np.round(v, 4).tolist()} · media {v.mean():.4f} · Δ {np.round(v - u, 4).tolist()} "
              f"(media {(v - u).mean():+.4f})", flush=True)
print("\nlisto", flush=True)
