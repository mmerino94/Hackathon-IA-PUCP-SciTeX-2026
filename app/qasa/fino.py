"""Qasa · el mapa fino: el pronóstico de Qasa AI a 3 km, repartido según la altura real del terreno (~90 m).

Qasa AI da la mínima de la noche en cada cuadro de 3 km, a la altura promedio del cuadro. Dentro del cuadro, un punto
más alto suele estar más frío y uno más bajo, más templado. Este módulo reparte la mínima así:

    mínima(punto) = mínima(cuadro) + γ · (altura(punto) − altura(cuadro))

γ (°C por metro) no es un número fijo de libro: sale cada noche de los propios cuadros de Qasa AI, comparando cuadros
vecinos de distinta altura (regresión en ventanas de 5 × 5 cuadros, limitada a −9…−2 °C/km). Después la mínima fina
pasa por la misma calibración de probabilidad y las mismas reglas de nivel que el resto de la plataforma.

Límites (la página los dice): no es un modelo nuevo ni está validado con estaciones; en hondonadas casi planas el aire
frío se junta de noche y puede helar más de lo que dice este ajuste (qasa_hoyas.png las marca).
"""
from __future__ import annotations

import io
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates, uniform_filter

from .heladas import cargar_calibracion, nivel, probabilidad

ASSETS = Path(__file__).resolve().parents[1] / "assets"
COLORES = {1: (242, 178, 40), 2: (30, 90, 168), 3: (140, 24, 44)}   # Atención, Helada, Helada fuerte (como en «Su noche»)
NIVELES = ["Sin aviso", "Atención", "Helada", "Helada fuerte"]


@lru_cache(maxsize=1)
def terreno() -> tuple[np.ndarray, dict]:
    """Altura (m, fila 0 = norte) a ~90 m y sus límites."""
    Image.MAX_IMAGE_PIXELS = None
    z = np.array(Image.open(ASSETS / "qasa_terreno.png"), dtype=np.float32)
    meta = json.loads((ASSETS / "qasa_terreno.json").read_text())
    return z, meta


@lru_cache(maxsize=1)
def hondonadas() -> np.ndarray:
    """True donde el aire frío se junta de noche (scripts/preparar_terreno.py), en la misma rejilla del terreno."""
    return np.array(Image.open(ASSETS / "qasa_hoyas.png"))[..., 3] > 0


def _rejilla(meta: dict) -> tuple[np.ndarray, np.ndarray]:
    lat = meta["norte"] - (np.arange(meta["filas"]) + 0.5) * meta["paso_grados"]
    lon = meta["oeste"] + (np.arange(meta["columnas"]) + 0.5) * meta["paso_grados"]
    return lat, lon


def gradiente_altura(tmin: np.ndarray, z3: np.ndarray) -> np.ndarray:
    """γ por cuadro (°C/m): pendiente de la mínima contra la altura entre cuadros vecinos de esa misma noche."""
    def media(a):
        return uniform_filter(a, 5, mode="nearest")
    mz, mt = media(z3), media(tmin)
    cov, var = media(z3 * tmin) - mz * mt, media(z3 * z3) - mz * mz
    g = np.where(var > 1e3, cov / np.maximum(var, 1.0), -0.0065)
    return np.clip(g, -0.009, -0.002)


def calcular(tmin_p: np.ndarray, static: dict) -> dict:
    """Mapa fino de una noche. tmin_p: mínima de Qasa AI por cuadro (P,), en el orden de la grilla del reto."""
    wl, wo = np.asarray(static["wlat"], float), np.asarray(static["wlon"], float)
    z3 = np.asarray(static["dem"], float).reshape(len(wl), len(wo))
    t3 = np.asarray(tmin_p, float).reshape(len(wl), len(wo))
    g3 = gradiente_altura(t3, z3)
    z, meta = terreno()
    lat, lon = _rejilla(meta)
    LA, LO = np.meshgrid(lat, lon, indexing="ij")
    ri = (LA - wl[0]) / (wl[1] - wl[0])
    ci = (LO - wo[0]) / (wo[1] - wo[0])

    def bil(a):
        return map_coordinates(a, [ri, ci], order=1, mode="nearest")
    t = bil(t3) + bil(g3) * (z - bil(z3))
    cal = cargar_calibracion()
    p0 = probabilidad(cal, t.ravel(), z.ravel(), 0.0).reshape(t.shape)
    p3 = probabilidad(cal, t.ravel(), z.ravel(), -3.0).reshape(t.shape)
    lev = np.select([p3 > 0.5, p0 > 0.6, p0 >= 0.3], [3, 2, 1], 0).astype(np.uint8)
    return {"t": t.astype(np.float32), "p0": p0.astype(np.float32), "p3": p3.astype(np.float32), "nivel": lev,
            "t3": t3, "z3": z3, "wl": wl, "wo": wo, "gamma_mediana_c_km": float(np.median(g3) * 1000)}


def png_niveles(lev: np.ndarray, alfa: int = 235) -> bytes:
    """Capa de niveles bien visible: relleno casi opaco y un borde más oscuro donde cambia el nivel.
    La página la pinta con mezcla «multiplicar», así los caminos y nombres del mapa base se siguen viendo."""
    rgba = np.zeros(lev.shape + (4,), np.uint8)
    for k, c in COLORES.items():
        rgba[lev == k] = (*c, alfa)
    borde = np.zeros(lev.shape, bool)
    borde[1:, :] |= lev[1:, :] != lev[:-1, :]
    borde[:, 1:] |= lev[:, 1:] != lev[:, :-1]
    borde &= lev > 0
    for k, c in COLORES.items():
        m = borde & (lev == k)
        rgba[m] = (*(int(v * 0.6) for v in c), 255)
    buf = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, "PNG", optimize=True)
    return buf.getvalue()


def png_cuadros(t3_niveles: np.ndarray) -> bytes:
    """Los cuadros de 3 km tal cual (fila 0 = norte), para el botón «Ver los cuadros de 3 km»."""
    return png_niveles(np.asarray(t3_niveles, np.uint8))


def punto(mapa: dict, lat: float, lon: float) -> dict:
    """La noche en un punto: mínima ajustada, altura real, probabilidad, nivel y qué hacer; y el cuadro de 3 km de origen."""
    z, meta = terreno()
    if not (meta["sur"] <= lat <= meta["norte"] and meta["oeste"] <= lon <= meta["este"]):
        raise ValueError("El punto está fuera de la zona que cubre Qasa.")
    r = min(int((meta["norte"] - lat) / meta["paso_grados"]), meta["filas"] - 1)
    c = min(int((lon - meta["oeste"]) / meta["paso_grados"]), meta["columnas"] - 1)
    p0, p3 = float(mapa["p0"][r, c]), float(mapa["p3"][r, c])
    niv, accion = nivel(p0, p3)
    r3 = int(np.abs(mapa["wl"] - lat).argmin())
    c3 = int(np.abs(mapa["wo"] - lon).argmin())
    return {"lat": lat, "lon": lon, "alturaM": round(float(z[r, c])), "minimaC": round(float(mapa["t"][r, c]), 1),
            "probabilidad0": round(p0, 2), "probabilidad3": round(p3, 2), "nivel": niv, "accion": accion,
            "hondonada": bool(hondonadas()[max(r - 1, 0):r + 2, max(c - 1, 0):c + 2].any()),
            "cuadro3km": {"minimaC": round(float(mapa["t3"][r3, c3]), 1), "alturaM": round(float(mapa["z3"][r3, c3]))}}
