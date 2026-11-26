"""Qasa · mínima nocturna corregida con estaciones del SENAMHI (solo en el producto).

En el fondo de los valles el aire frío se junta en las noches secas y despejadas, y el WRF (y por lo tanto el motor)
no lo ve: en Pachacoto el motor sale 3–5 °C más cálido esas noches y no avisa heladas que sí ocurrieron.
La corrección se ajusta por estación con scripts/ajustar_senamhi.py:

    mínima real = a + c · mínima del motor + e · HR media de la noche

y la probabilidad es P(T < u) = Φ((u − mínima corregida) / s), con s el error medido fuera de muestra.

En motor/senamhi.json solo van los coeficientes y la validación; los datos del SENAMHI no se guardan en el repo.
Vale en el punto de cada estación, no en la puna alta: ninguna estación con datos está sobre los 3750 m.

Uso en la app:
    cfg = cargar()
    if cfg and vigente(cfg):
        tabla = por_estacion(r["Y"], r["times"], r["static"], cfg)
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .heladas import HORAS_PRED, pixel

RAIZ = Path(__file__).resolve().parents[2]
MOTOR = RAIZ / "motor"
RUTA = MOTOR / "senamhi.json"
# Archivos de motor/ que no cambian la salida Y del motor (no entran en la huella)
NO_HUELLA = {"senamhi.json", "calibracion_tmin.json", "verificacion.json"}


def cargar(ruta: Path = RUTA) -> dict | None:
    """Coeficientes por estación, o None si todavía no se corrió scripts/ajustar_senamhi.py."""
    if not Path(ruta).exists():
        return None
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)


def huella_motor(carpeta: Path = MOTOR) -> str:
    """Identifica la versión del motor por el contenido de sus archivos, pesos de las redes incluidos
    (reentrenar una red deja el mismo nombre y tamaño con otros pesos). Si cambia (B1, otros pesos o modo
    base sin redes), los coeficientes guardados ya no corresponden. Lee ~320 MB con las redes: en la app,
    cachear con firma_motor()."""
    h = hashlib.sha256()
    for f in sorted(p for p in Path(carpeta).rglob("*") if p.is_file() and p.name not in NO_HUELLA):
        h.update(f"{f.relative_to(carpeta).as_posix()}\n".encode())
        if f.suffix == ".json":   # git en Windows (autocrlf) puede cambiar los saltos de línea
            h.update(f.read_bytes().replace(b"\r\n", b"\n"))
            continue
        with open(f, "rb") as fh:
            for bloque in iter(lambda: fh.read(1 << 20), b""):
                h.update(bloque)
    return h.hexdigest()[:16]


def firma_motor(carpeta: Path = MOTOR) -> tuple:
    """Nombre, tamaño y fecha de modificación de cada archivo de motor/ (incluido senamhi.json): barata de
    calcular, cambia si se reemplaza cualquier archivo. Sirve de clave de caché para no recalcular la huella."""
    return tuple((p.relative_to(carpeta).as_posix(), s.st_size, s.st_mtime_ns)
                 for p in sorted(Path(carpeta).rglob("*")) if p.is_file() for s in [p.stat()])


def vigente(cfg: dict, carpeta: Path = MOTOR) -> bool:
    """True si los coeficientes se ajustaron con el mismo motor que está corriendo."""
    return cfg.get("motor", {}).get("huella") == huella_motor(carpeta)


def tmin_noches(Y: np.ndarray, times: pd.DatetimeIndex) -> tuple[pd.DatetimeIndex, np.ndarray, np.ndarray]:
    """Mínima nocturna (°C) y HR media (%) por noche y píxel, con las mismas horas que heladas.noches().
    La noche D va de la tarde del día anterior a la mañana de D (03, 06, 09 y 12 UTC = 22, 01, 04 y 07 h local)."""
    times = pd.DatetimeIndex(times)
    fechas, tmin, hr = [], [], []
    for D in sorted(set(times.normalize())):
        idx = [np.where(times == D + pd.Timedelta(hours=h))[0] for h in HORAS_PRED]
        if any(len(i) == 0 for i in idx):
            continue
        rows = np.array([i[0] for i in idx])
        fechas.append(D)
        tmin.append(Y[rows, :, 1].astype(np.float64).min(0) - 273.15)
        hr.append(Y[rows, :, 0].astype(np.float64).mean(0))
    P = Y.shape[1]
    if not fechas:
        return pd.DatetimeIndex([]), np.zeros((0, P)), np.zeros((0, P))
    return pd.DatetimeIndex(fechas), np.array(tmin), np.array(hr)


def corregir(coef: list[float], tmin: np.ndarray, hr: np.ndarray) -> np.ndarray:
    """Mínima corregida: a + c·tmin (+ e·HR si hay tercer coeficiente)."""
    out = coef[0] + coef[1] * np.asarray(tmin, dtype=np.float64)
    if len(coef) > 2:
        out = out + coef[2] * np.clip(np.asarray(hr, dtype=np.float64), 0, 100)
    return out


def prob(tcorr: np.ndarray, s: float | np.ndarray, umbral: float) -> np.ndarray:
    """P(mínima real < umbral), con error normal de desvío s alrededor de la mínima corregida."""
    z = (umbral - np.asarray(tcorr, dtype=np.float64)) / (s * math.sqrt(2))
    return 0.5 * (1 + np.vectorize(math.erf)(z))


def por_estacion(Y: np.ndarray, times: pd.DatetimeIndex, static: dict, cfg: dict,
                 ahora: pd.Timestamp | None = None) -> pd.DataFrame:
    """Una fila por noche y estación: mínima del motor, mínima corregida y P de helada (< 0 y < −3 °C).
    Con `ahora` (UTC), omite las noches que ya pasaron, como heladas.noches()."""
    fechas, T, H = tmin_noches(Y, times)
    filas = []
    for i, D in enumerate(fechas):
        if ahora is not None and D + pd.Timedelta(hours=12) < ahora:
            continue
        for clave, e in cfg["estaciones"].items():
            p = pixel(static, e["lat"], e["lon"])
            tc = float(corregir(e["coef"], T[i, p], H[i, p]))
            filas.append({"fecha": D, "estacion": clave, "nombre": e["nombre"], "altitud_m": e["altitud_m"],
                          "tmin_motor": float(T[i, p]), "hr": float(H[i, p]), "tmin": tc,
                          "p0": float(prob(tc, e["s"], 0.0)), "p3": float(prob(tc, e["s"], -3.0))})
    return pd.DataFrame(filas, columns=["fecha", "estacion", "nombre", "altitud_m", "tmin_motor", "hr", "tmin", "p0", "p3"])
