"""Qasa · de los mapas de 3 km a la probabilidad de helada, el nivel de aviso y el mensaje.

La probabilidad usa la calibración de scripts/calibrar_heladas.py (motor/calibracion_tmin.json): una logística
por banda de altura sobre la mínima nocturna predicha (03, 06, 09 y 12 UTC), validada fuera de muestra.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
NC = 35
HORAS_PRED = [3, 6, 9, 12]
DIAS = ["lun", "mar", "mié", "jue", "vie", "sáb", "dom"]
MESES = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]

# Zonas de puna PRELIMINARES (coordenadas aproximadas; nombres y puntos a confirmar con los usuarios)
ZONAS = {
    "Conococha": (-10.12, -77.28),
    "Pastoruri": (-9.92, -77.18),
    "Puna de Cátac (Pachacoto)": (-9.88, -77.22),
    "Querococha": (-9.73, -77.33),
    "Punta Olímpica": (-9.13, -77.40),
    "Llanganuco": (-9.07, -77.64),
    "Laguna Parón": (-8.99, -77.68),
    "Cordillera Negra (Punta Callán)": (-9.47, -77.72),
}


def cargar_calibracion() -> dict:
    return json.load(open(RAIZ / "motor" / "calibracion_tmin.json"))


def pixel(static: dict, lat: float, lon: float) -> int:
    r = int(np.abs(static["wlat"] - lat).argmin())
    c = int(np.abs(static["wlon"] - lon).argmin())
    return r * NC + c


def probabilidad(cal: dict, tmin: np.ndarray, z: np.ndarray, umbral: float) -> np.ndarray:
    """P(mínima real < umbral) por píxel, con la logística de la banda de altura del píxel."""
    p = np.zeros_like(tmin, dtype=np.float64)
    cortes = [b[1] for b in cal["bandas_m"][:-1]]
    banda = np.digitize(z, cortes)
    for b, nombre in enumerate(cal["nombres"]):
        m = banda == b
        mod = cal["modelos"][str(float(umbral))][nombre]
        if "constante" in mod:
            p[m] = mod["constante"]
            continue
        pm, zz = tmin[m], z[m] / 1000
        x = mod["coef"][0] * pm + mod["coef"][1] * pm ** 2 / 10 + mod["coef"][2] * zz + mod["intercepto"]
        p[m] = 1 / (1 + np.exp(-x))
    return p


@dataclass
class Noche:
    etiqueta: str            # "noche del mar 24 al mié 25 nov"
    tmin: np.ndarray         # (P,) °C, mínima predicha 03–12 UTC
    p0: np.ndarray           # (P,) P(T < 0 °C)
    p3: np.ndarray           # (P,) P(T < −3 °C)
    hora_min: np.ndarray     # (P,) hora local de la mínima (0–23)


def _fecha(ts: pd.Timestamp) -> str:
    return f"{DIAS[ts.weekday()]} {ts.day}"


def noches(Y: np.ndarray, times: pd.DatetimeIndex, static: dict, cal: dict, ahora: pd.Timestamp | None = None) -> list[Noche]:
    """Noches completas del pronóstico (19–08 h local). Con `ahora` (UTC), omite las noches que ya pasaron."""
    T = Y[..., 1].astype(np.float64) - 273.15
    z = static["dem"].reshape(-1)
    out = []
    for D in sorted(set(times.normalize())):
        idx = [np.where(times == D + pd.Timedelta(hours=h))[0] for h in HORAS_PRED]
        if any(len(i) == 0 for i in idx) or (ahora is not None and D + pd.Timedelta(hours=12) < ahora):
            continue
        rows = np.array([i[0] for i in idx])
        tmin = T[rows].min(0)
        allr = np.where((times >= D) & (times <= D + pd.Timedelta(hours=13)))[0]
        hora_min = ((times[allr][T[allr].argmin(0)].hour - 5) % 24).astype(int)
        ayer = D - pd.Timedelta(days=1)
        etiqueta = f"noche del {_fecha(ayer)} al {_fecha(D)} {MESES[D.month - 1]}"
        out.append(Noche(etiqueta, tmin, probabilidad(cal, tmin, z, 0.0), probabilidad(cal, tmin, z, -3.0), hora_min))
    return out


def nivel(p0: float, p3: float) -> tuple[str, str]:
    """(nivel, acción) según las reglas del spec (umbrales a validar con usuarios)."""
    if p3 > 0.5:
        return "Helada fuerte", "Resguarda a todo el rebaño joven en el cobertizo y refuerza la alimentación."
    if p0 > 0.6:
        return "Helada", "Resguarda crías y hembras gestantes en el cobertizo."
    if p0 >= 0.3:
        return "Atención", "Ten listo el cobertizo y el heno por si baja más la temperatura."
    return "Sin aviso", "No se espera helada."


def aviso(zona: str, ns: list[Noche], p: int) -> str:
    """Mensaje corto listo para WhatsApp para la zona (píxel p) y la primera noche del pronóstico."""
    n0 = ns[0]
    niv, accion = nivel(float(n0.p0[p]), float(n0.p3[p]))
    icono = "❄️" if niv != "Sin aviso" else "✅"
    txt = (f"{icono} *Qasa · {niv} — {zona}* ({n0.etiqueta}). "
           f"Probabilidad de helada: {n0.p0[p]:.0%}. Mínima esperada {n0.tmin[p]:.0f} °C hacia las {n0.hora_min[p]}:00. {accion}")
    if len(ns) > 1:
        txt += " Próximas noches: " + ", ".join(f"{n.p0[p]:.0%}" for n in ns[1:3]) + "."
    return txt
