"""Qasa · de los mapas de 3 km a la probabilidad de helada, el nivel de aviso y el mensaje.

La probabilidad usa la calibración de scripts/calibrar_heladas.py: una logística por banda de altura sobre la mínima
nocturna predicha (03, 06, 09 y 12 UTC), validada fuera de muestra. Con el modelo de la final se usa la suya
(artifacts/producto_w70t/modelo_w70t/calibracion_tmin_w70t.json); sin sus pesos, la del motor anterior.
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
    w70t = RAIZ / "artifacts" / "producto_w70t" / "modelo_w70t" / "calibracion_tmin_w70t.json"
    return json.load(open(w70t if w70t.exists() else RAIZ / "motor" / "calibracion_tmin.json"))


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
    dia_utc: pd.Timestamp    # día UTC que identifica el perfil nocturno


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
        out.append(Noche(etiqueta, tmin, probabilidad(cal, tmin, z, 0.0), probabilidad(cal, tmin, z, -3.0),
                         hora_min, D))
    return out


def punto_rocio(temperatura_c: np.ndarray, humedad_pct: np.ndarray) -> np.ndarray:
    """Punto de rocío en °C con la aproximación de Magnus."""
    t = np.asarray(temperatura_c, dtype=np.float64)
    rh = np.clip(np.asarray(humedad_pct, dtype=np.float64), 0.1, 100.0)
    gamma = np.log(rh / 100.0) + 17.625 * t / (243.04 + t)
    return 243.04 * gamma / (17.625 - gamma)


def sensacion_viento(temperatura_c: np.ndarray, viento_ms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sensación térmica Wind Chill; devuelve valores y una máscara de validez del índice."""
    t = np.asarray(temperatura_c, dtype=np.float64)
    viento_kmh = np.maximum(np.asarray(viento_ms, dtype=np.float64), 0) * 3.6
    valida = (t <= 10) & (viento_kmh >= 4.8)
    exponente = np.power(np.maximum(viento_kmh, 0), 0.16)
    wc = 13.12 + 0.6215 * t - 11.37 * exponente + 0.3965 * t * exponente
    return np.where(valida, wc, t), valida


def perfil_nocturno(Y: np.ndarray, times: pd.DatetimeIndex, p: int, dia_utc: pd.Timestamp) -> pd.DataFrame:
    """Variables horarias del píxel para una noche, con timestamps convertidos de UTC a hora de Lima."""
    if Y.ndim not in (3, 4) or Y.shape[-1] != 4:
        raise ValueError("Y debe tener forma (horas, píxeles, 4) o (horas, filas, columnas, 4).")
    utc = pd.DatetimeIndex(pd.to_datetime(times))
    if len(utc) != len(Y):
        raise ValueError("times y Y deben contener el mismo número de horas.")
    utc = utc.tz_localize("UTC") if utc.tz is None else utc.tz_convert("UTC")
    utc_naive = utc.tz_localize(None)
    dia = pd.Timestamp(dia_utc)
    dia = dia.tz_convert("UTC").tz_localize(None) if dia.tzinfo else dia
    dia = dia.normalize()
    indices = np.flatnonzero((utc_naive >= dia) & (utc_naive <= dia + pd.Timedelta(hours=13)))
    plano = Y.reshape(len(Y), -1, 4)
    if not 0 <= p < plano.shape[1]:
        raise IndexError(f"El píxel {p} está fuera de la grilla de pronóstico.")
    if not len(indices):
        return pd.DataFrame()

    datos = plano[indices, p].astype(np.float64)
    humedad = np.clip(datos[:, 0], 0, 100)
    temperatura = datos[:, 1] - 273.15
    viento = np.hypot(datos[:, 2], datos[:, 3])
    sensacion, wc_valida = sensacion_viento(temperatura, viento)
    local = utc[indices].tz_convert("America/Lima").tz_localize(None)
    return pd.DataFrame({
        "Temperatura (°C)": temperatura,
        "Humedad relativa (%)": humedad,
        "Viento (m/s)": viento,
        "Viento (km/h)": viento * 3.6,
        "Punto de rocío (°C)": punto_rocio(temperatura, humedad),
        "Sensación térmica ref. (°C)": sensacion,
        "Wind Chill aplicable": wc_valida,
    }, index=local)


def tipo_helada(temperatura_c: np.ndarray, humedad_pct: np.ndarray) -> tuple[str, str]:
    """Clasificación orientativa por HR durante horas bajo cero; no es una probabilidad calibrada."""
    t = np.asarray(temperatura_c, dtype=np.float64)
    rh = np.asarray(humedad_pct, dtype=np.float64)
    bajo_cero = np.isfinite(t) & np.isfinite(rh) & (t < 0)
    if not bajo_cero.any():
        return "Sin helada bajo 0 °C", "El perfil horario no baja de 0 °C."
    hr_media = float(np.mean(rh[bajo_cero]))
    if hr_media >= 80:
        return "Compatible con helada blanca", f"Humedad relativa media de {hr_media:.0f}% durante las horas bajo cero."
    if hr_media <= 60:
        return "Compatible con helada negra", f"Aire seco: humedad relativa media de {hr_media:.0f}% durante las horas bajo cero."
    return "Tipo de helada incierto", f"Humedad relativa media de {hr_media:.0f}%; no permite distinguir con confianza."


def ventanas_accion(perfil: pd.DataFrame, umbral_c: float) -> dict:
    """Tramos horarios bajo el umbral y salida sugerida tras dos horas consecutivas por encima."""
    columna = "Temperatura (°C)"
    if perfil.empty or columna not in perfil:
        return {"intervalos": [], "preparacion": None, "salida_sugerida": None}

    temperaturas = perfil[columna].to_numpy(dtype=float)
    horas = pd.DatetimeIndex(perfil.index)
    bajo = np.isfinite(temperaturas) & (temperaturas < umbral_c)
    intervalos = []
    inicio = None
    anterior = None
    for i, en_riesgo in enumerate(bajo):
        consecutiva = anterior is not None and horas[i] - horas[anterior] == pd.Timedelta(hours=1)
        if en_riesgo and (inicio is None or not consecutiva):
            if inicio is not None:
                intervalos.append((inicio, anterior))
            inicio = i
        elif not en_riesgo and inicio is not None:
            intervalos.append((inicio, anterior))
            inicio = None
        anterior = i
    if inicio is not None:
        intervalos.append((inicio, anterior))

    tramos = [{
        "inicio": horas[primero],
        "fin": horas[ultimo] + pd.Timedelta(hours=1),
        "duracion_horas": ultimo - primero + 1,
    } for primero, ultimo in intervalos]
    if not tramos:
        return {"intervalos": [], "preparacion": None, "salida_sugerida": None}

    preparacion = tramos[0]["inicio"] - pd.Timedelta(hours=1)
    salida = None
    ultimo_riesgo = intervalos[-1][1]
    for i in range(ultimo_riesgo + 1, len(horas) - 1):
        if (temperaturas[i] >= umbral_c and temperaturas[i + 1] >= umbral_c
                and horas[i + 1] - horas[i] == pd.Timedelta(hours=1)):
            salida = horas[i]
            break
    return {"intervalos": tramos, "preparacion": preparacion, "salida_sugerida": salida}


def nivel(p0: float, p3: float) -> tuple[str, str]:
    """(nivel, acción) según las reglas del spec (umbrales a validar con usuarios)."""
    if p3 > 0.5:
        return "Helada fuerte", "Resguarde a todo el rebaño joven en el cobertizo y refuerce la alimentación."
    if p0 > 0.6:
        return "Helada", "Resguarde a las crías y a las hembras preñadas en el cobertizo."
    if p0 >= 0.3:
        return "Atención", "Tenga listo el cobertizo y el heno por si baja más la temperatura."
    return "Sin aviso", "No se espera helada."


def aviso(zona: str, ns: list[Noche], p: int) -> str:
    """Mensaje corto listo para WhatsApp para la zona (píxel p) y la primera noche del pronóstico."""
    n0 = ns[0]
    niv, accion = nivel(float(n0.p0[p]), float(n0.p3[p]))
    txt = (f"*Qasa · {zona} · {niv}* ({n0.etiqueta}). {accion} "
           f"Probabilidad estimada bajo 0 °C: {n0.p0[p]:.0%}. "
           f"Mínima prevista: {n0.tmin[p]:.0f} °C, cerca de las {n0.hora_min[p]}:00.")
    if len(ns) > 1:
        txt += " Próximas noches: " + ", ".join(f"{n.p0[p]:.0%}" for n in ns[1:3]) + "."
    return txt
