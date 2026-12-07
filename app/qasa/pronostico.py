"""Qasa · pronóstico de 3 km con el motor de SciTeX.

GFS (Open-Meteo) → piezas base (MOS, rango reducido, init00) → redes (si hay pesos en motor/redes/)
→ ensamble liviano (motor/ensamble.json) → B1 (si está motor/b1/ completo) → Y (horas, P, 4) en unidades físicas.

modo: "final" (liviano + etapa 1 profunda + B1: el modelo A' de la submission ens_etapa1dp_simple),
"ensamble" (sin B1) o "base" (sin redes).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(RAIZ / "app"))

from gfs_forecast import get_gfs_forecast  # noqa: E402
from hackathon import b1  # noqa: E402
from hackathon.motor import Motor, predecir_redes  # noqa: E402

MOTOR = RAIZ / "motor"
HISTORIA_H = 30          # las redes miran 24 h hacia atrás; se piden 30 para tener margen
HORIZONTE_H = 78        # horas de pronóstico que muestra la app
EXTRA_H = 6             # la etapa 1 de B1 mira el GFS hasta 6 h después de cada hora: se piden y no se muestran
# GFS ya descargado de las fechas de demostración (gfs_<desde>_<hasta>.npz, lo deja scripts/guardar_gfs_demo.py).
# El archivo histórico de Open-Meteo puede tardar más de un minuto en responder: la demo no depende de él.
DEMOS = RAIZ / "app" / "demo"


def descargar_gfs(horas: int = HORIZONTE_H, desde: str | None = None, hasta: str | None = None, cache: str | None = None):
    """GFS de Open-Meteo. Con `desde`/`hasta` (YYYY-MM-DD) baja fechas pasadas (modo demostración/validación);
    si esas fechas están guardadas en app/demo/, las lee de ahí."""
    if desde:
        guardado = DEMOS / f"gfs_{desde}_{hasta or desde}.npz"
        if guardado.is_file():
            with np.load(guardado) as d:
                X, t = d["X"], d["times"]
        else:
            X, t = get_gfs_forecast(start_date=desde, end_date=hasta or desde)
    else:
        X, t = get_gfs_forecast(forecast_hours=horas, past_hours=HISTORIA_H, cache_path=cache, cache_max_age_h=6)
    return X, pd.to_datetime(pd.Series(t).astype(str), format="%Y%m%d%H").values


def combinar(piezas: dict, redes: dict, pesos: dict, horas: np.ndarray) -> tuple[np.ndarray, str]:
    """Ensamble con los pesos de la submission (general y aparte a las 00 UTC).
    Si faltan las redes, usa la mejor pieza sin redes (rango reducido) y lo indica."""
    todo = {**{k: v for k, v in piezas.items() if k != "ctx"}, **redes}
    nombres = set(pesos["general"]) | set(pesos["00utc"])
    if not nombres <= set(todo):
        return piezas["rrr_opt2"], "base"
    Y = np.zeros_like(piezas["mos_full"], dtype=np.float64)
    for grupo, m in (("general", horas != 0), ("00utc", horas == 0)):
        # Los pesos del JSON están redondeados a 3 decimales: si suman 0.999 o 1.001, con T en Kelvin (~283 K)
        # aparece un sesgo de ±0.28 °C. Se normalizan para que cada variable sume exactamente 1.
        W = {n: np.asarray(w, dtype=np.float64) for n, w in pesos[grupo].items()}
        tot = sum(W.values())
        for n, w in W.items():
            Y[m] += todo[n][m] * (w / tot)[None, None, :]
    Y[..., 0] = np.clip(Y[..., 0], 0, 100)
    return Y.astype(np.float32), "ensamble"


def pronosticar(desde: str | None = None, hasta: str | None = None, cache: str | None = None) -> dict:
    X, times = descargar_gfs(horas=HORIZONTE_H + EXTRA_H, desde=desde, hasta=hasta, cache=cache)
    motor = Motor(str(MOTOR))
    piezas = motor.piezas_base(X, times)
    redes = {}
    if (MOTOR / "redes").is_dir():
        redes = predecir_redes(piezas["ctx"], {"": piezas["mos_full"], "rrr": piezas["rrr_opt2"]}, str(MOTOR / "redes"))
    pesos = json.load(open(MOTOR / "ensamble.json"))
    horas = pd.DatetimeIndex(times).hour.values
    Y, modo = combinar(piezas, redes, pesos, horas)
    if modo == "ensamble" and not b1.faltan(MOTOR / "b1"):
        Y, _ = b1.MotorB1(MOTOR / "b1").aplicar(Y, X, times, motor.static)
        modo = "final"
    # Pronóstico actual: las EXTRA_H horas del final solo dan contexto (una caché vieja puede no traerlas)
    n = len(times) if desde else min(len(times), HISTORIA_H + HORIZONTE_H)
    return {"Y": Y[:n], "times": pd.DatetimeIndex(times)[:n], "modo": modo, "static": motor.static}
