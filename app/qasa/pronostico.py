"""Qasa · pronóstico de 3 km con el modelo de la submission final de SciTeX.

GFS (Open-Meteo) → W70T sin B' + 0.6 %RH (src/hackathon/w70t.py; los pesos de la final ens_W70T_sinBp_RH060.csv,
en artifacts/producto_w70t/modelo_w70t/ y motor/redes/) → Y (horas, P, 4) en unidades físicas.

El modelo predice cada 3 h (00, 03, …, 21 UTC), como el WRF con el que se entrenó. Las horas intermedias se
interpolan en el tiempo guiadas por el GFS horario: Y(t) = interp(W70T) + (GFS_3km(t) − interp(GFS_3km)). Es un
posproceso sin pesos nuevos; la probabilidad de helada y el nivel de aviso usan solo las horas del modelo.

modo: "w70t" (el modelo de la final). Si faltan sus pesos, cae al motor anterior: "final" (A'), "ensamble" (sin B1)
o "base" (sin redes), y la app lo muestra.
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
import hashlib  # noqa: E402

from hackathon import b1  # noqa: E402
from hackathon.motor import Motor, predecir_redes  # noqa: E402

MOTOR = RAIZ / "motor"
MODELO_W70T = RAIZ / "artifacts" / "producto_w70t" / "modelo_w70t"
SALIDAS = RAIZ / "app" / "salidas"
HISTORIA_H = 30          # las redes miran 24 h hacia atrás; se piden 30 para tener margen
HORIZONTE_H = 78        # horas de pronóstico que muestra la app
EXTRA_H = 6             # la etapa 1 de B1 mira el GFS hasta 6 h después de cada hora: se piden y no se muestran


def descargar_gfs(horas: int = HORIZONTE_H, desde: str | None = None, hasta: str | None = None, cache: str | None = None):
    """GFS de Open-Meteo. Con `desde`/`hasta` (YYYY-MM-DD) baja fechas pasadas (modo demostración/validación)."""
    if desde:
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


def interpolar_horas(Y3: np.ndarray, t3: pd.DatetimeIndex, X: np.ndarray, times: pd.DatetimeIndex, static: dict) -> np.ndarray:
    """Salida del modelo cada 3 h (Y3 en t3) → todas las horas de `times`, guiada por el GFS horario.
    En las horas del modelo devuelve exactamente su salida; fuera de [t3[0], t3[-1]] repite el extremo."""
    from hackathon.b1_red import gfs_3km
    G = gfs_3km(np.asarray(X, np.float32), static).reshape(len(X), -1, 4).astype(np.float64)
    times, t3 = pd.DatetimeIndex(times), pd.DatetimeIndex(t3)
    x = np.asarray((times - t3[0]) / pd.Timedelta(hours=1), np.float64)
    x3 = np.asarray((t3 - t3[0]) / pd.Timedelta(hours=1), np.float64)
    pos = {t: i for i, t in enumerate(times)}
    G3 = G[[pos[t] for t in t3]]
    k = np.clip(np.searchsorted(x3, x, side="right") - 1, 0, len(t3) - 2)
    w = np.clip((x - x3[k]) / (x3[k + 1] - x3[k]), 0, 1)[:, None, None]
    lin = lambda A: (1 - w) * A[k] + w * A[k + 1]
    dentro = ((x >= x3[0]) & (x <= x3[-1]))[:, None, None]
    Y = lin(Y3.astype(np.float64)) + np.where(dentro, G - lin(G3), 0.0)
    Y[..., 0] = np.clip(Y[..., 0], 0, 100)
    return Y.astype(np.float32)


_MODELO = None


def modelo_w70t():
    """El modelo de la final, cargado una sola vez (None si faltan sus pesos)."""
    global _MODELO
    if _MODELO is None and (MODELO_W70T / "w70t_parametros.json").exists() and (MOTOR / "redes").is_dir():
        from hackathon.w70t import ModeloW70T
        _MODELO = ModeloW70T(str(MODELO_W70T), motor_dir=str(MOTOR))
    return _MODELO


def _pronostico_w70t(X: np.ndarray, times: pd.DatetimeIndex, static: dict) -> np.ndarray:
    """Corre el W70T (~8 min con 8 CPU) y guarda el resultado en app/salidas/, atado al GFS de entrada."""
    clave = hashlib.sha1(np.ascontiguousarray(X, np.float32).tobytes() + str(list(times)).encode()).hexdigest()[:16]
    ruta = SALIDAS / f"w70t_{clave}.npz"
    if ruta.exists():
        z = np.load(ruta)
        Y3, t3 = z["Y"], pd.DatetimeIndex(z["tiempos"])
    else:
        r = modelo_w70t().predecir(X, times)
        Y3, t3 = r["Y"].astype(np.float32), pd.DatetimeIndex(r["tiempos"])
        SALIDAS.mkdir(parents=True, exist_ok=True)
        corridas = sorted(SALIDAS.glob("w70t_*.npz"), key=lambda f: f.stat().st_mtime)
        for viejo in corridas[:-3]:                    # se guardan las 4 últimas (en vivo y demostración)
            viejo.unlink()
        np.savez_compressed(ruta, Y=Y3, tiempos=t3.values)   # salida del modelo cada 3 h, sin interpolar
    return interpolar_horas(Y3, t3, X, times, static)


def pronosticar(desde: str | None = None, hasta: str | None = None, cache: str | None = None) -> dict:
    if cache:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
    X, times = descargar_gfs(horas=HORIZONTE_H + EXTRA_H, desde=desde, hasta=hasta, cache=cache)
    times = pd.DatetimeIndex(times)
    motor = Motor(str(MOTOR))
    if modelo_w70t() is not None:
        Y = _pronostico_w70t(X, times, motor.static)
        n = len(times) if desde else min(len(times), HISTORIA_H + HORIZONTE_H)
        corrida = max(SALIDAS.glob("w70t_*.npz"), key=lambda f: f.stat().st_mtime, default=None)
        generado = pd.Timestamp(corrida.stat().st_mtime, unit="s", tz="UTC") if corrida else pd.Timestamp.now(tz="UTC")
        return {"Y": Y[:n], "X": np.asarray(X)[:n], "times": times[:n], "modo": "w70t", "static": motor.static, "generado": generado}
    # Sin los pesos de la final: motor anterior (la app muestra el modo)
    piezas = motor.piezas_base(X, times)
    redes = {}
    if (MOTOR / "redes").is_dir():
        redes = predecir_redes(piezas["ctx"], {"": piezas["mos_full"], "rrr": piezas["rrr_opt2"]}, str(MOTOR / "redes"))
    pesos = json.load(open(MOTOR / "ensamble.json"))
    horas = times.hour.values
    Y, modo = combinar(piezas, redes, pesos, horas)
    if modo == "ensamble" and not b1.faltan(MOTOR / "b1"):
        Y, _ = b1.MotorB1(MOTOR / "b1").aplicar(Y, X, times, motor.static)
        modo = "final"
    # Pronóstico actual: las EXTRA_H horas del final solo dan contexto (una caché vieja puede no traerlas)
    n = len(times) if desde else min(len(times), HISTORIA_H + HORIZONTE_H)
    return {"Y": Y[:n], "X": np.asarray(X)[:n], "times": times[:n], "modo": modo, "static": motor.static, "generado": pd.Timestamp.now(tz="UTC")}
