"""MOS (Model Output Statistics): una regresión ridge por píxel y variable.

Es la base B sobre la que los modelos no lineales predicen el residuo. Se ajusta con cross‑fitting
temporal: las predicciones de B en las filas de entrenamiento son fuera de muestra, para que el
residuo que aprenden GBM y redes tenga la misma distribución que en validación y test.
"""
from __future__ import annotations

import numpy as np

from .data import P
from .features import Context

FULL_LAGS = (-3, -1, 0, 1, 3)
BASIC_LAGS = (-2, -1, 0)


def mos_features(ctx: Context, rows: np.ndarray, pix: np.ndarray, kind: str = "full") -> np.ndarray:
    lags = FULL_LAGS if kind == "full" else BASIC_LAGS
    parts = [ctx.gather(rows, pix, h) for h in lags]
    r, p = len(rows), len(pix)
    glob = [ctx.harm[rows]]
    if kind == "full":
        der = ctx.derived(rows, pix)
        parts.append(np.stack([der["rh_phys"], der["spd"], der["upslope"], der["sx_viento"]], -1))
        glob += [ctx.gamma[rows][:, None], ctx.pcs[rows]]
    G = np.concatenate(glob, 1)
    F = np.concatenate(parts + [np.broadcast_to(G[:, None, :], (r, p, G.shape[1]))], -1)
    return F.astype(np.float64)


def _stats(ctx: Context, rows: np.ndarray, kind: str, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    sub = np.sort(rng.choice(rows, min(400, len(rows)), replace=False))
    F = mos_features(ctx, sub, np.arange(P), kind)
    F = F.reshape(-1, F.shape[-1])
    return F.mean(0), F.std(0) + 1e-9


def fit_mos(ctx: Context, Y: np.ndarray, tr_rows: np.ndarray, pred_rows: np.ndarray, kind: str = "full",
            lams=(1.0, 10.0, 100.0, 1000.0), n_blocks: int = 5, chunk: int = 245, verbose: bool = False) -> dict:
    """Devuelve {'lam': λ elegido por cross‑fitting, 'oof': (len(tr_rows),P,4), 'pred': (len(pred_rows),P,4),
    'cv': {λ: score interno}}. Y es (n_tr, 70, 35, 4)."""
    from .metrics import score
    tr_rows = np.sort(tr_rows)
    mu, sd = _stats(ctx, tr_rows, kind)
    k = len(mu) + 1
    Yf = Y.reshape(len(Y), P, 4)
    blocks = np.array_split(np.arange(len(tr_rows)), n_blocks)
    oof = {l: np.empty((len(tr_rows), P, 4), np.float32) for l in lams}
    pred = {l: np.empty((len(pred_rows), P, 4), np.float32) for l in lams}
    for s in range(0, P, chunk):
        pix = np.arange(s, min(P, s + chunk))
        Ft = (mos_features(ctx, tr_rows, pix, kind) - mu) / sd
        Ft = np.concatenate([Ft, np.ones(Ft.shape[:2] + (1,))], -1).transpose(1, 0, 2)  # (p, n, k)
        Yt = Yf[tr_rows[:, None], pix[None, :]].astype(np.float64).transpose(1, 0, 2)                    # (p, n, 4)
        Gb = [Ft[:, b].transpose(0, 2, 1) @ Ft[:, b] for b in blocks]
        Rb = [Ft[:, b].transpose(0, 2, 1) @ Yt[:, b] for b in blocks]
        Gt, Rt = sum(Gb), sum(Rb)
        Fp = (mos_features(ctx, pred_rows, pix, kind) - mu) / sd
        Fp = np.concatenate([Fp, np.ones(Fp.shape[:2] + (1,))], -1).transpose(1, 0, 2)
        for l in lams:
            reg = l * np.eye(k); reg[-1, -1] = 0
            W = np.linalg.solve(Gt + reg, Rt)
            pred[l][:, pix] = (Fp @ W).transpose(1, 0, 2)
            for b, ib in enumerate(blocks):
                Wb = np.linalg.solve(Gt - Gb[b] + reg, Rt - Rb[b])
                oof[l][ib[:, None], pix[None, :]] = (Ft[:, ib] @ Wb).transpose(1, 0, 2)
        if verbose and s % (chunk * 4) == 0:
            print(f"  MOS píxeles {s}/{P}", flush=True)
    Ytr = Yf[tr_rows]
    cv = {l: score(clip_rh(oof[l]), Ytr)[0] for l in lams}
    best = max(cv, key=cv.get)
    return {"lam": best, "oof": oof[best], "pred": pred[best], "cv": cv}


def clip_rh(A: np.ndarray) -> np.ndarray:
    A = A.copy()
    A[..., 0] = np.clip(A[..., 0], 0, 100)
    return A


def mos_base(ctx: Context, fold_tr: np.ndarray, kind: str = "full", verbose: bool = False) -> tuple[np.ndarray, dict]:
    """Base B para TODAS las filas (n, P, 4): fuera de muestra en las filas de entrenamiento del corte,
    predicción del ajuste completo en el resto (validación, train posterior y test)."""
    d = ctx.d
    tr_rows = np.where(fold_tr)[0]
    other = np.where(~fold_tr)[0]
    res = fit_mos(ctx, d.Y, tr_rows, other, kind=kind, verbose=verbose)
    B = np.empty((d.n, P, 4), np.float32)
    B[tr_rows] = res["oof"]
    B[other] = res["pred"]
    B[..., 0] = np.clip(B[..., 0], 0, 100)
    return B, {"lam": res["lam"], "cv_interno": res["cv"]}
