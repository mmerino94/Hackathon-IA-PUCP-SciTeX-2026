"""Registro de modelos: guarda y carga predicciones fuera de muestra (OOF) y de test, con su evaluación."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from .data import ARTIFACTS, FOLDS, P, Data, oof_rows, test_rows
from .metrics import score


def model_dir(name: str) -> str:
    p = os.path.join(ARTIFACTS, "models", name)
    os.makedirs(p, exist_ok=True)
    return p


def evaluate(d: Data, oof: np.ndarray) -> dict:
    """Score oficial por corte y total. `oof` está alineado con oof_rows(d)."""
    rows = oof_rows(d)
    Y = d.Y.reshape(d.n_tr, P, 4)[rows]
    out = {}
    t = d.times[rows]
    for k, (a, b) in enumerate(FOLDS):
        m = (t >= pd.Timestamp(a)) & (t < pd.Timestamp(b))
        s, r = score(oof[m], Y[m])
        out[f"corte{k + 1}"] = round(s, 4)
    s, r = score(oof, Y)
    out["total"] = round(s, 4)
    out["promedio_cortes"] = round(float(np.mean([out[f"corte{k + 1}"] for k in range(len(FOLDS))])), 4)
    out["rmse"] = [round(float(x), 4) for x in r]
    return out


def save(d: Data, name: str, oof: np.ndarray, test: np.ndarray, meta: dict) -> dict:
    assert oof.shape == (len(oof_rows(d)), P, 4) and test.shape == (len(test_rows(d)), P, 4)
    oof = oof.astype(np.float32).copy(); test = test.astype(np.float32).copy()
    oof[..., 0] = np.clip(oof[..., 0], 0, 100); test[..., 0] = np.clip(test[..., 0], 0, 100)
    p = model_dir(name)
    np.save(os.path.join(p, "oof.npy"), oof)
    np.save(os.path.join(p, "test.npy"), test)
    meta = dict(meta, nombre=name, cv=evaluate(d, oof))
    with open(os.path.join(p, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1, ensure_ascii=False, default=str)
    print(f"[{name}] CV oficial: {meta['cv']}", flush=True)
    return meta


def load_model(name: str) -> tuple[np.ndarray, np.ndarray, dict]:
    p = model_dir(name)
    with open(os.path.join(p, "meta.json")) as f:
        meta = json.load(f)
    return np.load(os.path.join(p, "oof.npy")), np.load(os.path.join(p, "test.npy")), meta


def list_models() -> list[str]:
    root = os.path.join(ARTIFACTS, "models")
    return sorted(n for n in os.listdir(root) if os.path.exists(os.path.join(root, n, "meta.json"))) \
        if os.path.isdir(root) else []
