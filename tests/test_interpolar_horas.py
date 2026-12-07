"""Interpolación horaria de la salida del modelo (cada 3 h) guiada por el GFS."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from qasa.pronostico import interpolar_horas  # noqa: E402


def _static():
    return {"glat": np.linspace(-11, -8, 17), "glon": np.linspace(-78.5, -76.5, 13),
            "wlat": np.linspace(-10.8, -8.2, 70), "wlon": np.linspace(-78.3, -76.7, 35)}


def test_respeta_horas_del_modelo_y_sigue_al_gfs():
    rng = np.random.default_rng(0)
    times = pd.date_range("2026-12-06 00:00", periods=13, freq="h")
    t3 = times[::3]
    X = rng.normal(size=(len(times), 17, 13, 4)).astype(np.float32)
    Y3 = rng.normal(size=(len(t3), 2450, 4)).astype(np.float32) + np.array([50, 280, 0, 0], np.float32)
    Y = interpolar_horas(Y3, t3, X, times, _static())
    assert Y.shape == (len(times), 2450, 4) and np.isfinite(Y).all()
    np.testing.assert_allclose(Y[::3, :, 1:], Y3[:, :, 1:], atol=1e-4)      # en las horas del modelo, su salida
    assert (Y[..., 0] >= 0).all() and (Y[..., 0] <= 100).all()


def test_gfs_constante_da_interpolacion_lineal():
    times = pd.date_range("2026-12-06 00:00", periods=4, freq="h"); t3 = times[[0, 3]]
    X = np.ones((4, 17, 13, 4), np.float32)
    Y3 = np.zeros((2, 2450, 4), np.float32); Y3[1, :, 1] = 3.0
    Y = interpolar_horas(Y3, t3, X, times, _static())
    np.testing.assert_allclose(Y[:, 0, 1], [0, 1, 2, 3], atol=1e-5)
