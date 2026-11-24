"""Carga de la data oficial, interpolación GFS → WRF, ventanas temporales y cortes de validación.

Convenciones (iguales a la competencia):
- Variables en el último eje: RH (%), T (K), U (m/s), V (m/s).
- GFS 17×13: fila 0 = norte. WRF y DEM 70×35: fila 0 = sur. Columna 0 = oeste en ambas.
- Los píxeles WRF se aplanan como p = fila * 35 + columna.
"""
from __future__ import annotations

import glob
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

VARS = ["RH", "T", "U", "V"]
UNITS = ["%", "K", "m/s", "m/s"]
OFICIAL = np.array([25.360, 2.0652, 2.6776, 2.0876])  # RMSE de la climatología en el test (Evaluation)
EVAL_HOURS = np.arange(0, 24, 3)
NR, NC = 70, 35
P = NR * NC
GR, GC = 17, 13
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ARTIFACTS = os.path.join(REPO, "artifacts")

# Cortes de validación con origen móvil: se entrena con todo lo anterior a `inicio`.
# El tercero (16–30 jun) es el corte de confirmación: Optuna nunca lo ve.
FOLDS = [("2024-05-16", "2024-06-01"), ("2024-06-01", "2024-06-16"), ("2024-06-16", "2024-07-01")]


def find(name: str) -> str:
    cands = [os.path.join(REPO, "data", name)]
    cands += glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    cands += glob.glob(f"data/**/{name}", recursive=True) + glob.glob(f"../data/**/{name}", recursive=True)
    for c in cands:
        if os.path.exists(c):
            return c
    raise FileNotFoundError(name)


@dataclass
class Data:
    """Train y test concatenados en una sola línea de tiempo: filas [0, n_tr) = train, [n_tr, n) = test."""
    X: np.ndarray          # (n, 17, 13, 4) GFS
    Y: np.ndarray          # (n_tr, 70, 35, 4) WRF (solo train)
    times: pd.DatetimeIndex
    n_tr: int
    dem: np.ndarray
    glat: np.ndarray
    glon: np.ndarray
    wlat: np.ndarray
    wlon: np.ndarray

    @property
    def n(self) -> int:
        return len(self.times)

    @property
    def hours(self) -> np.ndarray:
        return self.times.hour.values

    @property
    def is_test(self) -> np.ndarray:
        m = np.zeros(self.n, bool)
        m[self.n_tr:] = True
        return m


def load() -> Data:
    tr, te, st = np.load(find("train.npz")), np.load(find("test.npz")), np.load(find("static.npz"))
    ttr = pd.to_datetime(tr["times"].astype(str), format="%Y%m%d%H")
    tte = pd.to_datetime(te["times"].astype(str), format="%Y%m%d%H")
    X = np.concatenate([tr["X"], te["X"]]).astype(np.float32)
    return Data(X=X, Y=tr["Y"].astype(np.float32), times=ttr.append(tte), n_tr=len(ttr),
                dem=st["dem"].astype(np.float64), glat=st["gfs_lats"].astype(np.float64),
                glon=st["gfs_lons"].astype(np.float64), wlat=st["wrf_lats"].astype(np.float64),
                wlon=st["wrf_lons"].astype(np.float64))


def interp_matrix(d: Data) -> np.ndarray:
    """Matriz (P, 221) de pesos bilineales: I_flat = W @ X_flat. Equivale a RegularGridInterpolator."""
    W = np.zeros((P, GR * GC))
    dlat = d.glat[0] - d.glat[1]
    dlon = d.glon[1] - d.glon[0]
    for r in range(NR):
        fr = (d.glat[0] - d.wlat[r]) / dlat
        i0 = int(np.clip(np.floor(fr), 0, GR - 2)); a = fr - i0
        for c in range(NC):
            fc = (d.wlon[c] - d.glon[0]) / dlon
            j0 = int(np.clip(np.floor(fc), 0, GC - 2)); b = fc - j0
            p = r * NC + c
            W[p, i0 * GC + j0] += (1 - a) * (1 - b)
            W[p, i0 * GC + j0 + 1] += (1 - a) * b
            W[p, (i0 + 1) * GC + j0] += a * (1 - b)
            W[p, (i0 + 1) * GC + j0 + 1] += a * b
    return W


def interp_gfs(d: Data, W: np.ndarray | None = None) -> np.ndarray:
    """GFS interpolado a la grilla WRF, aplanado: (n, P, 4)."""
    W = interp_matrix(d) if W is None else W
    Xf = d.X.reshape(d.n, GR * GC, 4).astype(np.float64)
    return np.einsum("pg,ngv->npv", W, Xf).astype(np.float32)


def shift_idx(times: pd.DatetimeIndex, h: int, n_tr: int) -> np.ndarray:
    """Índice de la hora t+h para cada fila (h<0 = pasado). Si falta, usa la hora disponible más
    cercana hacia t (por ejemplo t+h-1 … t). Train y test se buscan por separado."""
    out = np.arange(len(times))
    for lo, hi in [(0, n_tr), (n_tr, len(times))]:
        ts = times[lo:hi]
        pos = pd.Series(np.arange(lo, hi), index=ts)
        res = np.full(hi - lo, -1)
        sgn = 1 if h > 0 else -1
        for L in (list(range(h, 0, -sgn)) if h != 0 else []) + [0]:
            look = pos.reindex(ts + pd.Timedelta(hours=L)).values
            fill = (res < 0) & ~np.isnan(look)
            res[fill] = look[fill].astype(int)
        out[lo:hi] = res
    return out


def fold_masks(d: Data, k: int) -> tuple[np.ndarray, np.ndarray]:
    """(train, val) sobre las filas de train. k = 0, 1, 2 son los cortes; k = -1 es el ajuste final."""
    t = d.times
    tr = np.zeros(d.n, bool)
    va = np.zeros(d.n, bool)
    if k < 0:
        tr[: d.n_tr] = True
        return tr, va
    ini, fin = pd.Timestamp(FOLDS[k][0]), pd.Timestamp(FOLDS[k][1])
    tr[: d.n_tr] = t[: d.n_tr] < ini
    va[: d.n_tr] = (t[: d.n_tr] >= ini) & (t[: d.n_tr] < fin)
    return tr, va


def eval_rows(d: Data, mask: np.ndarray) -> np.ndarray:
    """Filas de `mask` en las horas que evalúa Kaggle (00, 03, …, 21 UTC)."""
    return np.where(mask & np.isin(d.hours, EVAL_HOURS))[0]


def oof_rows(d: Data) -> np.ndarray:
    """Filas evaluadas de los tres cortes de validación juntos (16 may – 30 jun)."""
    m = np.zeros(d.n, bool)
    for k in range(len(FOLDS)):
        m |= fold_masks(d, k)[1]
    return eval_rows(d, m)


def test_rows(d: Data) -> np.ndarray:
    return eval_rows(d, d.is_test)
