"""Métrica oficial y herramientas estadísticas para comparar modelos con rigor.

score = 1 − ¼ Σ_k RMSE_k / c_k, con c = RMSE de la climatología en el test (constantes oficiales).
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from .data import OFICIAL, VARS


def rmse(P: np.ndarray, Y: np.ndarray) -> np.ndarray:
    d = (P.astype(np.float64) - Y.astype(np.float64)).reshape(-1, 4)
    return np.sqrt((d ** 2).mean(0))


def score(P: np.ndarray, Y: np.ndarray, ref: np.ndarray = OFICIAL) -> tuple[float, np.ndarray]:
    r = rmse(P, Y)
    return float(1 - (r / ref).mean()), r


def daily_sse(P: np.ndarray, Y: np.ndarray, days: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Suma de errores al cuadrado por día y variable (para bootstrap por bloques de día)."""
    se = ((P.astype(np.float64) - Y.astype(np.float64)) ** 2).reshape(len(P), -1, 4).sum(1)  # (filas, 4)
    ud, inv = np.unique(days, return_inverse=True)
    sse = np.zeros((len(ud), 4))
    np.add.at(sse, inv, se)
    cnt = np.bincount(inv) * (P.shape[1] * P.shape[2] if P.ndim == 4 else P.shape[1])
    return ud, sse, cnt


def score_from_sse(sse: np.ndarray, cnt: np.ndarray) -> float:
    r = np.sqrt(sse.sum(0) / cnt.sum())
    return float(1 - (r / OFICIAL).mean())


def bootstrap_diff(PA: np.ndarray, PB: np.ndarray, Y: np.ndarray, days: np.ndarray, n_boot: int = 2000,
                   seed: int = 0) -> dict:
    """IC de score(A) − score(B) remuestreando días completos (las horas de un día no son independientes)."""
    _, sa, cnt = daily_sse(PA, Y, days)
    _, sb, _ = daily_sse(PB, Y, days)
    rng = np.random.default_rng(seed)
    nd = len(cnt)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        i = rng.integers(0, nd, nd)
        diffs[b] = score_from_sse(sa[i], cnt[i]) - score_from_sse(sb[i], cnt[i])
    point = score_from_sse(sa, cnt) - score_from_sse(sb, cnt)
    return {"diff": point, "ic90": (float(np.percentile(diffs, 5)), float(np.percentile(diffs, 95))),
            "p_mejor": float((diffs > 0).mean())}


def bootstrap_score(P: np.ndarray, Y: np.ndarray, days: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple:
    _, s, cnt = daily_sse(P, Y, days)
    rng = np.random.default_rng(seed)
    nd = len(cnt)
    v = [score_from_sse(s[i], cnt[i]) for i in (rng.integers(0, nd, nd) for _ in range(n_boot))]
    return float(np.percentile(v, 5)), float(np.percentile(v, 95))


def diebold_mariano(PA: np.ndarray, PB: np.ndarray, Y: np.ndarray, days: np.ndarray, lag: int = 1) -> dict:
    """Test de Diebold‑Mariano sobre la pérdida diaria L_d = Σ_k RMSE_k,d / c_k (la métrica por día).
    d_t = L_A − L_B; H0: igual precisión. Varianza HAC de Newey‑West con `lag` rezagos."""
    _, sa, cnt = daily_sse(PA, Y, days)
    _, sb, _ = daily_sse(PB, Y, days)
    la = (np.sqrt(sa / cnt[:, None]) / OFICIAL).sum(1)
    lb = (np.sqrt(sb / cnt[:, None]) / OFICIAL).sum(1)
    dd = la - lb
    n = len(dd)
    m = dd.mean()
    g0 = ((dd - m) ** 2).mean()
    v = g0 + 2 * sum((1 - k / (lag + 1)) * ((dd[k:] - m) * (dd[:-k] - m)).mean() for k in range(1, lag + 1))
    dm = m / np.sqrt(max(v, 1e-18) / n)
    # corrección de Harvey‑Leybourne‑Newbold para muestras chicas
    hln = dm * np.sqrt((n + 1 - 2 * (lag + 1) + (lag + 1) * lag / n) / n)
    p = 2 * stats.t.sf(abs(hln), df=n - 1)
    return {"dm": float(hln), "p": float(p), "n_dias": int(n), "A_mejor": bool(m < 0)}


def per_var_skill(P: np.ndarray, Y: np.ndarray) -> dict:
    r = rmse(P, Y)
    return {v: float(1 - r[k] / OFICIAL[k]) for k, v in enumerate(VARS)}
