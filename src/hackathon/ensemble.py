"""Ensamble por variable: combinación convexa (pesos ≥ 0 que suman 1) aprendida con predicciones OOF.

Convexa porque las predicciones son absolutas (T ≈ 283 K): pesos que no suman 1 cambiarían el nivel.
La evaluación honesta del ensamble ajusta los pesos con dos cortes y evalúa en el tercero.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def convex_weights(preds: list[np.ndarray], y: np.ndarray, var: int) -> np.ndarray:
    """Pesos convexos que minimizan el MSE de una variable. preds: lista de (rows, P, 4)."""
    A = np.stack([p[..., var].ravel().astype(np.float64) for p in preds], 1)
    b = y[..., var].ravel().astype(np.float64)
    # Con Σw = 1, restar una constante a todo no cambia la solución; centrar y escalar evita que
    # el optimizador se estanque con T en Kelvin (~283).
    c, s = b.mean(), b.std() + 1e-9
    A, b = (A - c) / s, (b - c) / s
    G, h = A.T @ A / len(b), A.T @ b / len(b)
    m = len(preds)
    fun = lambda w: w @ G @ w - 2 * w @ h
    jac = lambda w: 2 * G @ w - 2 * h
    res = minimize(fun, np.full(m, 1 / m), jac=jac, method="SLSQP", bounds=[(0, 1)] * m,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(m)}])
    w = np.clip(res.x, 0, None)
    return w / w.sum()


def fit_weights(preds: list[np.ndarray], y: np.ndarray) -> np.ndarray:
    return np.stack([convex_weights(preds, y, k) for k in range(4)], 1)    # (m, 4)


def blend(preds: list[np.ndarray], W: np.ndarray) -> np.ndarray:
    out = sum(p * W[i][None, None, :] for i, p in enumerate(preds))
    out = out.astype(np.float32)
    out[..., 0] = np.clip(out[..., 0], 0, 100)
    return out


def honest_stack(preds: list[np.ndarray], y: np.ndarray, fold_id: np.ndarray) -> np.ndarray:
    """OOF del ensamble: para cada corte, pesos ajustados con los otros dos."""
    out = np.empty_like(preds[0])
    for f in np.unique(fold_id):
        m = fold_id == f
        W = fit_weights([p[~m] for p in preds], y[~m])
        out[m] = blend([p[m] for p in preds], W)
    return out
