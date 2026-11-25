"""Ensamble por variable: combinación convexa (pesos ≥ 0 que suman 1) aprendida con predicciones OOF.

Convexa porque las predicciones son absolutas (T ≈ 283 K): pesos que no suman 1 cambiarían el nivel.
La evaluación honesta del ensamble ajusta los pesos con dos cortes y evalúa en el tercero.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import nnls


def convex_weights(preds: list[np.ndarray], y: np.ndarray, var: int) -> np.ndarray:
    """Pesos convexos que minimizan el MSE de una variable. preds: lista de (rows, P, 4).

    Con Σw = 1, el error del ensamble es Σ w_i e_i (e_i = error del modelo i), así que el MSE es w'Gw con
    G = E'E/n. Se resuelve exacto como NNLS: ‖Rw‖² con R'R = G, más la fila ρ·1'w = ρ para Σw = 1.
    (Antes se usaba SLSQP, que a veces no se movía del punto de partida 1/m: el 25 nov dejó los pesos de T
    en 1/3 cuando el óptimo era 0.10 / 0.45 / 0.45.)
    """
    E = np.stack([(p[..., var].astype(np.float64) - y[..., var].astype(np.float64)).ravel() for p in preds], 1)
    G = E.T @ E / len(E)
    m = len(preds)
    G = G / (np.trace(G) / m + 1e-12)
    ev, V = np.linalg.eigh(G)
    R = (V * np.sqrt(np.clip(ev, 0, None))).T
    rho = 1e3
    w, _ = nnls(np.vstack([R, rho * np.ones((1, m))]), np.r_[np.zeros(m), rho], maxiter=50 * m)
    w = np.clip(w, 0, None)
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
