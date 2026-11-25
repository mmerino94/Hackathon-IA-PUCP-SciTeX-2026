"""LightGBM residual: aprende Y − B (B = MOS) por píxel‑hora con features físicas, del relieve y del
régimen sinóptico. Un modelo por variable."""
from __future__ import annotations

import numpy as np

from .data import NC, P
from .features import SOLAR_NAMES, Context, es_hpa, solar_pairs

LAGS = (-3, -1, 0, 1, 3)


def feature_names(ctx: Context) -> list[str]:
    v = ["RH", "T", "U", "V"]
    n = [f"B_{x}" for x in v]
    n += [f"gfs_{x}_t{h:+d}" for h in LAGS for x in v]
    n += ["t_phys", "rh_phys", "e_vapor", "vel_viento", "viento_ladera", "abrigo_viento"]
    n += list(ctx.static_names)
    n += ["hora_sin", "hora_cos", "hora_sin2", "hora_cos2", "gamma"]
    n += [f"eof{i + 1}" for i in range(ctx.pcs.shape[1])] + [f"media_{x}" for x in v]
    if ctx.solar is not None:
        n += SOLAR_NAMES
    if ctx.forcing is not None:
        n += [f"arranque00_{x}" for x in v] + [f"salto_ciclo_{x}" for x in v]
    return n


def pair_features(ctx: Context, B: np.ndarray, r: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Features para pares (fila, píxel) del mismo largo N: (N, n_features) float32."""
    cols = [B[r, p]]
    for h in LAGS:
        src = ctx.lag(h)[r] if h else r
        cols.append(ctx.I[src, p])
    I = ctx.I[r, p]
    raw = ctx.raw
    dz, gx, gy = raw["dz"].ravel()[p], raw["gx"].ravel()[p], raw["gy"].ravel()[p]
    tc = I[:, 1] - 273.15
    e = np.clip(I[:, 0], 1, 100) / 100 * es_hpa(tc)
    t_phys = tc + ctx.gamma[r] * dz
    rh_phys = np.clip(100 * e / es_hpa(t_phys), 0, 100)
    u, v = I[:, 2], I[:, 3]
    ang = (np.degrees(np.arctan2(-u, -v)) % 360) / 45.0
    k0 = np.floor(ang).astype(int) % 8; w = ang - np.floor(ang)
    sx = raw["sx"].reshape(8, -1)
    sx_w = (1 - w) * sx[k0, p] + w * sx[(k0 + 1) % 8, p]
    cols.append(np.stack([t_phys + 273.15, rh_phys, e, np.hypot(u, v), u * gx + v * gy, sx_w], 1))
    cols.append(ctx.static.reshape(ctx.static.shape[0], -1)[:, p].T)
    cols.append(np.concatenate([ctx.harm[r], ctx.gamma[r][:, None], ctx.pcs[r], ctx.dmeans[r]], 1))
    if ctx.solar is not None:
        cols.append(solar_pairs(ctx, r, p, I))
    if ctx.forcing is not None:
        cols.append(ctx.forcing["x00"][r, p]); cols.append(ctx.forcing["jcum"][r, p])
    return np.concatenate(cols, 1).astype(np.float32)


def grid_pairs(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.repeat(rows, P), np.tile(np.arange(P), len(rows))


def fit_predict(ctx: Context, B: np.ndarray, tr_rows: np.ndarray, pred_rows: np.ndarray, params: dict,
                frac: float = 0.2, seed: int = 0, weights: np.ndarray | None = None,
                verbose: bool = False, drop: tuple = ()) -> tuple[np.ndarray, dict]:
    import lightgbm as lgb
    rng = np.random.default_rng(seed)
    N = int(frac * len(tr_rows) * P)
    r = rng.choice(tr_rows, N)
    p = rng.integers(0, P, N)
    names = feature_names(ctx)
    keep = np.array([not any(n.startswith(x) for x in drop) for n in names])
    names = [n for n, k_ in zip(names, keep) if k_]
    Xtr = pair_features(ctx, B, r, p)[:, keep]
    Yf = ctx.d.Y.reshape(ctx.d.n_tr, P, 4)
    R = Yf[r, p] - B[r, p]
    w = None if weights is None else weights[r]
    pred = np.empty((len(pred_rows), P, 4), np.float32)
    imp = {}
    models = []
    for k in range(4):
        m = lgb.LGBMRegressor(**params, random_state=seed + k, verbose=-1)
        m.fit(Xtr, R[:, k], sample_weight=w)
        models.append(m)
        imp[["RH", "T", "U", "V"][k]] = dict(sorted(zip(names, m.booster_.feature_importance("gain").tolist()),
                                                    key=lambda x: -x[1])[:15])
        if verbose:
            print(f"   LightGBM var {k} listo", flush=True)
    del Xtr
    for s in range(0, len(pred_rows), 40):
        rows = pred_rows[s:s + 40]
        rr, pp = grid_pairs(rows)
        Xp = pair_features(ctx, B, rr, pp)[:, keep]
        out = np.stack([m.predict(Xp) for m in models], 1).reshape(len(rows), P, 4)
        pred[s:s + 40] = B[rows] + out
    return pred, imp


DEFAULT = dict(n_estimators=700, learning_rate=0.05, num_leaves=127, min_child_samples=200, subsample=0.8,
               subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0, n_jobs=6, max_bin=127)
