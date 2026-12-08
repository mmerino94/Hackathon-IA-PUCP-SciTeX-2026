"""Servidor web liviano para la interfaz HTML de Qasa."""
from __future__ import annotations

import argparse
import json
import logging
import mimetypes
import os
import re
import threading
import time
from datetime import date, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd

from qasa.heladas import (
    ZONAS,
    cargar_calibracion,
    nivel,
    noches,
    perfil_nocturno,
    pixel,
    tipo_helada,
    ventanas_accion,
)
from qasa import fino
from qasa import senamhi
from qasa.pronostico import pronosticar

ROOT = Path(__file__).resolve().parents[1]
APP_PATH = ROOT / "app" / "qasa.html"                    # inicio: el aviso de su zona y la lupa 27 → 3 km
MAPA_PATH = ROOT / "app" / "qasa_mapa.html"              # el mapa de la helada y el detalle de la noche
METHODOLOGY_PATH = ROOT / "app" / "qasa_metodologia.html"
MARCA_CSS = ROOT / "app" / "qasa_marca.css"              # la marca común de las tres pantallas
FAVICON_PATH = ROOT / "app" / "assets" / "favicon.svg"
FONTS_DIR = ROOT / "app" / "assets" / "fonts"
AUDIO_DIR = ROOT / "app" / "audio" / "elena"   # voz del aviso (ElevenLabs, generada con IA)
IMAGE_ASSETS = {
    "qasa_conococha.webp": ROOT / "app" / "assets" / "qasa_conococha.webp",
    "qasa_conococha_mini.webp": ROOT / "app" / "assets" / "qasa_conococha_mini.webp",
    "qasa_og.jpg": ROOT / "app" / "assets" / "qasa_og.jpg",
    # portada: ovejas criollas con escarcha en la puna (ilustración generada con IA, Codex)
    "qasa_portada.webp": ROOT / "app" / "assets" / "qasa_portada.webp",
    "qasa_portada_movil.webp": ROOT / "app" / "assets" / "qasa_portada_movil.webp",
    "qasa_portada_frente.webp": ROOT / "app" / "assets" / "qasa_portada_frente.webp",   # capa de la oveja y el cordero del frente
    "qasa_nivel0.webp": ROOT / "app" / "assets" / "qasa_nivel0.webp",   # escenas de los 4 niveles de aviso (ilustraciones generadas con IA, Codex)
    "qasa_nivel1.webp": ROOT / "app" / "assets" / "qasa_nivel1.webp",
    "qasa_nivel2.webp": ROOT / "app" / "assets" / "qasa_nivel2.webp",
    "qasa_nivel3.webp": ROOT / "app" / "assets" / "qasa_nivel3.webp",
    # Cómo funciona: la misma madrugada a 27 km (GFS) y a 3 km (Qasa AI), 4 a. m. del 7 dic 2026
    "qasa_lupa_27km.webp": ROOT / "app" / "assets" / "qasa_lupa_27km.webp",
    "qasa_lupa_3km.webp": ROOT / "app" / "assets" / "qasa_lupa_3km.webp",
    "qasa_qr_telegram.png": ROOT / "app" / "assets" / "qasa_qr_telegram.png",
    "qasa_hoyas.png": ROOT / "app" / "assets" / "qasa_hoyas.png",   # hondonadas donde el frío se junta (scripts/preparar_terreno.py)   # QR del bot @qasa_heladas_bot (hecho con Telegram)
    # equipo SciTeX (Cómo funciona y pie de página): imagotipo y retratos (los de Jorge, Alondra y Jamir, generados con IA, Codex, a partir de sus fotos)
    "scitex_blanco.png": ROOT / "app" / "assets" / "scitex_blanco.png",
    "scitex_color.png": ROOT / "app" / "assets" / "scitex_color.png",
    "equipo_manuel.webp": ROOT / "app" / "assets" / "equipo_manuel.webp",
    "equipo_jorge.webp": ROOT / "app" / "assets" / "equipo_jorge.webp",
    "equipo_alondra.webp": ROOT / "app" / "assets" / "equipo_alondra.webp",
    "equipo_jamir.webp": ROOT / "app" / "assets" / "equipo_jamir.webp",
}
# fecha de la demostración: la noche más fría del periodo de prueba (21–22 jul 2024, 5 de las 8 zonas bajo 0 °C)
DEMO_DESDE = "2024-07-20"
CACHE_PATH = ROOT / "app" / "salidas" / "gfs_cache.npz"
CACHE_TTL_SECONDS = 6 * 60 * 60
_forecast_cache: dict[str, tuple[float, dict]] = {}
_forecast_lock = threading.Lock()
_refreshing: set[str] = set()


def _compute(key: str, desde: str | None) -> dict:
    hasta = (date.fromisoformat(desde) + timedelta(days=3)).isoformat() if desde else None
    result = pronosticar(desde=desde, hasta=hasta, cache=str(CACHE_PATH))
    _forecast_cache[key] = (time.monotonic(), result)
    return result


def _refresh(key: str, desde: str | None) -> None:
    try:
        with _forecast_lock:
            _compute(key, desde)
    except Exception:  # noqa: BLE001
        logging.exception("No se pudo actualizar el pronóstico")
    finally:
        _refreshing.discard(key)


def _forecast(desde: str | None) -> dict:
    """El modelo tarda ~8 min: si hay un pronóstico vencido, se entrega ese y se actualiza en segundo plano."""
    key = desde or "actual"
    cached = _forecast_cache.get(key)
    if cached:
        if time.monotonic() - cached[0] >= CACHE_TTL_SECONDS and key not in _refreshing:
            _refreshing.add(key)
            threading.Thread(target=_refresh, args=(key, desde), daemon=True).start()
        return cached[1]
    with _forecast_lock:
        cached = _forecast_cache.get(key)
        return cached[1] if cached else _compute(key, desde)


def _noches(forecast: dict, desde: str | None):
    """Noches del pronóstico. En vivo, las que no pasaron; con fecha pasada, las que tienen ≥ 24 h de GFS antes."""
    ahora = None if desde else pd.Timestamp.now(tz="UTC").tz_localize(None)
    ns = noches(forecast["Y"], forecast["times"], forecast["static"], cargar_calibracion(), ahora=ahora)
    if desde:
        t0 = pd.DatetimeIndex(forecast["times"])[0]
        ns = [n for n in ns if n.dia_utc - t0 >= pd.Timedelta(hours=24)]
    if not ns:
        raise RuntimeError("El pronóstico no contiene noches completas para mostrar.")
    return ns


def _number(value: object) -> float | None:
    result = float(value)
    return result if np.isfinite(result) else None


def _hour(value: object) -> str | None:
    return value.strftime("%H:%M") if value is not None else None


def build_payload(
    zone: str,
    night_index: int = 0,
    threshold_c: float = 0.0,
    desde: str | None = None,
) -> dict:
    """Construye la respuesta de una noche a partir del pronóstico real del motor."""
    if zone not in ZONAS:
        raise ValueError(f"Zona desconocida: {zone}")
    if threshold_c not in (0.0, -3.0):
        raise ValueError("El umbral debe ser 0 o -3 °C.")

    forecast = _forecast(desde)
    nights = _noches(forecast, desde)
    if not 0 <= night_index < len(nights):
        raise ValueError("La noche seleccionada no está disponible.")

    lat, lon = ZONAS[zone]
    cell = pixel(forecast["static"], lat, lon)
    night = nights[night_index]
    profile = perfil_nocturno(forecast["Y"], forecast["times"], cell, night.dia_utc)
    if profile.empty:
        raise RuntimeError("No hay perfil horario disponible para esa zona y noche.")

    temperatures = profile["Temperatura (°C)"].to_numpy(dtype=float)
    humidity = profile["Humedad relativa (%)"].to_numpy(dtype=float)
    wind = profile["Viento (km/h)"].to_numpy(dtype=float)
    wind_chill = profile["Sensación térmica ref. (°C)"].to_numpy(dtype=float)
    wind_chill_valid = profile["Wind Chill aplicable"].to_numpy(dtype=bool)
    dew_point = profile["Punto de rocío (°C)"].to_numpy(dtype=float)
    window = ventanas_accion(profile, threshold_c)
    frost_type, frost_detail = tipo_helada(temperatures, humidity)
    risk, action = nivel(float(night.p0[cell]), float(night.p3[cell]))
    under_zero = np.isfinite(temperatures) & (temperatures < 0)
    wc_values = wind_chill[wind_chill_valid & np.isfinite(wind_chill)]

    timeline = []
    for timestamp, row in profile.iterrows():
        timeline.append({
            "time": timestamp.strftime("%H:%M"),
            "date": timestamp.strftime("%d %b"),
            "temperatureC": _number(row["Temperatura (°C)"]),
            "humidityPct": _number(row["Humedad relativa (%)"]),
            "windKmh": _number(row["Viento (km/h)"]),
            "dewPointC": _number(row["Punto de rocío (°C)"]),
            "windChillC": _number(row["Sensación térmica ref. (°C)"])
            if bool(row["Wind Chill aplicable"]) else None,
        })

    return {
        "zone": zone,
        "coordinates": {"latitude": lat, "longitude": lon},
        "altitudeM": _number(forecast["static"]["dem"].reshape(-1)[cell]),
        "night": night.etiqueta,
        "nights": [item.etiqueta for item in nights],
        "nightIndex": night_index,
        "mode": forecast["modo"],
        "updatedAt": _updated(forecast),
        "hourlyInterpolated": forecast["modo"] == "w70t",   # el modelo da cada 3 h; las demás horas se interpolan
        "minimumC": _number(night.tmin[cell]),
        "minimumHour": int(night.hora_min[cell]),
        "probability0": _number(night.p0[cell]),
        "probability3": _number(night.p3[cell]),
        "risk": risk,
        "action": action,
        "thresholdC": threshold_c,
        "window": {
            "intervals": [
                {
                    "start": _hour(item["inicio"]),
                    "end": _hour(item["fin"]),
                    "hours": int(item["duracion_horas"]),
                }
                for item in window["intervalos"]
            ],
            "preparation": _hour(window["preparacion"]),
            "safeExit": _hour(window["salida_sugerida"]),
        },
        "thermal": {
            "frostType": frost_type,
            "frostDetail": frost_detail,
            "windMaxKmh": _number(np.nanmax(wind)) if np.isfinite(wind).any() else None,
            "windChillMinC": _number(np.min(wc_values)) if wc_values.size else None,
            "windChillHours": int(wc_values.size),
            "dewPointMinC": _number(np.nanmin(dew_point)) if np.isfinite(dew_point).any() else None,
            "humidityBelowZeroPct": _number(np.mean(humidity[under_zero])) if under_zero.any() else None,
        },
        "timeline": timeline,
    }


def build_map_payload(night_index: int = 0, desde: str | None = None) -> dict:
    """Construye el mapa de avisos y las zonas desde la misma salida del modelo."""
    forecast = _forecast(desde)
    nights = _noches(forecast, desde)
    if not 0 <= night_index < len(nights):
        raise ValueError("La noche seleccionada no está disponible.")

    night = nights[night_index]
    probability0 = np.asarray(night.p0, dtype=np.float64)
    probability3 = np.asarray(night.p3, dtype=np.float64)
    level = np.select(
        [probability3 > 0.5, probability0 > 0.6, probability0 >= 0.3],
        [3, 2, 1],
        default=0,
    ).astype(int)
    static = forecast["static"]
    latitude = np.asarray(static["wlat"], dtype=np.float64)
    longitude = np.asarray(static["wlon"], dtype=np.float64)
    altitude = np.asarray(static["dem"], dtype=np.float64)
    rows, cols = altitude.shape

    zones = []
    for name, (lat, lon) in ZONAS.items():
        cell = pixel(static, lat, lon)
        row, col = divmod(cell, cols)
        zones.append({
            "name": name,
            "latitude": lat,
            "longitude": lon,
            "altitudeM": _number(altitude[row, col]),
        })

    return {
        "night": night.etiqueta,
        "nights": [item.etiqueta for item in nights],
        "nightIndex": night_index,
        "mode": forecast["modo"],
        "updatedAt": _updated(forecast),
        "levels": ["Sin aviso", "Atención", "Helada", "Helada fuerte"],
        "grid": {
            "rows": rows,
            "cols": cols,
            "lat": latitude.tolist(),
            "lon": longitude.tolist(),
            "altitudeM": altitude.reshape(-1).tolist(),
            "level": level.tolist(),
            # lo que muestra el recuadro al pasar el mouse por una celda del mapa
            "minimumC": np.round(np.asarray(night.tmin, dtype=np.float64), 2).tolist(),
            "probability0": np.round(probability0, 4).tolist(),
            "probability3": np.round(probability3, 4).tolist(),
        },
        "zones": zones,
        "stations": {"available": False, "items": []},
        "contours": [],
    }


_fino_cache: dict[tuple, tuple[float, dict]] = {}
_fino_lock = threading.Lock()


def _mapa_fino(night_index: int = 0, desde: str | None = None) -> dict:
    """El mapa fino de una noche (app/qasa/fino.py), en caché mientras no cambie la corrida de Qasa AI."""
    forecast = _forecast(desde)
    nights = _noches(forecast, desde)
    if not 0 <= night_index < len(nights):
        raise ValueError("La noche seleccionada no está disponible.")
    clave = (desde, night_index, id(forecast))
    with _fino_lock:
        hit = _fino_cache.get(clave)
        if hit is None:
            night = nights[night_index]
            mapa = fino.calcular(night.tmin, forecast["static"])
            p0, p3 = np.asarray(night.p0, float), np.asarray(night.p3, float)
            lev3 = np.select([p3 > 0.5, p0 > 0.6, p0 >= 0.3], [3, 2, 1], 0).reshape(mapa["t3"].shape)
            if mapa["wl"][0] < mapa["wl"][-1]:      # la grilla del reto va de sur a norte; las imágenes, de norte a sur
                lev3 = lev3[::-1]
            mapa["nivel3"] = lev3
            mapa["noche"] = night.etiqueta
            _fino_cache.clear()
            _fino_cache[clave] = hit = (time.monotonic(), mapa)
    return hit[1]


_senamhi_cfg = senamhi.cargar()
_senamhi_ok: dict = {}


def senamhi_activo() -> bool:
    """La corrección con estaciones del SENAMHI vale si sus coeficientes son del motor que corre (se revisa una vez)."""
    if "ok" not in _senamhi_ok:
        try:
            _senamhi_ok["ok"] = bool(_senamhi_cfg) and senamhi.vigente(_senamhi_cfg)
        except Exception:
            _senamhi_ok["ok"] = False
    return _senamhi_ok["ok"]


def build_estaciones(night_index: int = 0, desde: str | None = None) -> list[dict]:
    """La noche corregida en el punto de cada estación del SENAMHI (fondo de valle), con su validación fuera de muestra."""
    if not senamhi_activo():
        return []
    forecast = _forecast(desde)
    night = _noches(forecast, desde)[night_index]
    tabla = senamhi.por_estacion(forecast["Y"], forecast["times"], forecast["static"], _senamhi_cfg)
    tabla = tabla[pd.DatetimeIndex(tabla["fecha"]).normalize() == pd.Timestamp(night.dia_utc).normalize()]
    out = []
    for _, f in tabla.iterrows():
        e = _senamhi_cfg["estaciones"][f["estacion"]]
        v = e["validacion"]["corregido"]
        niv, acc = nivel(float(f["p0"]), float(f["p3"]))
        out.append({"id": f["estacion"], "name": f["nombre"], "latitude": e["lat"], "longitude": e["lon"],
                    "altitudeM": e["altitud_m"], "minimaC": round(float(f["tmin"]), 1),
                    "minimaModeloC": round(float(f["tmin_motor"]), 1), "probabilidad0": round(float(f["p0"]), 2),
                    "probabilidad3": round(float(f["p3"]), 2), "nivel": niv, "accion": acc,
                    "validacion": {"noches": e["validacion"]["noches"], "heladas": e["validacion"]["heladas"],
                                   "aciertos": v["aciertos"], "falsasAlarmas": v["falsas_alarmas"],
                                   "errorMedioC": v["error_medio"]}})
    return out


def build_fino_payload(night_index: int = 0, desde: str | None = None) -> dict:
    mapa = _mapa_fino(night_index, desde)
    _, meta = fino.terreno()
    forecast = _forecast(desde)
    try:
        estaciones = build_estaciones(night_index, desde)
    except Exception as exc:                 # la capa de estaciones nunca debe tumbar el mapa
        logging.warning("estaciones SENAMHI: %s", exc)
        estaciones = []
    return {
        "stations": estaciones,
        "night": mapa["noche"],
        "nights": [n.etiqueta for n in _noches(forecast, desde)],
        "nightIndex": night_index,
        "updatedAt": _updated(forecast),
        "bounds": [[meta["sur"], meta["oeste"]], [meta["norte"], meta["este"]]],
        "gammaCPerKm": round(mapa["gamma_mediana_c_km"], 1),
        "terrain": meta["fuente"],
        "levels": fino.NIVELES,
    }


def build_zones_payload() -> list[dict]:
    """Devuelve las zonas disponibles para la interfaz ganadera."""
    return [
        {"name": name, "latitude": lat, "longitude": lon}
        for name, (lat, lon) in ZONAS.items()
    ]


def build_nights_payload(desde: str | None = None) -> dict:
    """Lista las noches disponibles usando la salida actual del modelo."""
    forecast = _forecast(desde)
    available_nights = _noches(forecast, desde)
    return {
        "nights": [night.etiqueta for night in available_nights],
        "demo": None,
        "updatedAt": _updated(forecast),
    }


def build_lupa_payload(night_index: int = 0, desde: str | None = None) -> dict:
    """La lupa: mínima de la noche (03–12 UTC) en el GFS que entra al modelo (27 km) y en la salida del modelo (3 km)."""
    forecast = _forecast(desde)
    nights = _noches(forecast, desde)
    if not 0 <= night_index < len(nights):
        raise ValueError("La noche seleccionada no está disponible.")
    night = nights[night_index]
    times = pd.DatetimeIndex(forecast["times"])
    filas = [i for i, t in enumerate(times) if t in {night.dia_utc + pd.Timedelta(hours=h) for h in (3, 6, 9, 12)}]
    static = forecast["static"]
    gfs = np.asarray(forecast["X"])[filas, :, :, 1].astype(np.float64).min(0) - 273.15      # (17, 13)
    qasa = np.asarray(night.tmin, dtype=np.float64).reshape(np.asarray(static["dem"]).shape)  # (70, 35)
    glat, glon = np.asarray(static["glat"], float), np.asarray(static["glon"], float)
    wlat, wlon = np.asarray(static["wlat"], float), np.asarray(static["wlon"], float)
    zones = []
    for name, (lat, lon) in ZONAS.items():
        r, c = int(np.abs(wlat - lat).argmin()), int(np.abs(wlon - lon).argmin())
        gr, gc = int(np.abs(glat - lat).argmin()), int(np.abs(glon - lon).argmin())
        zones.append({"name": name, "latitude": lat, "longitude": lon,
                      "altitudeM": _number(static["dem"][r, c]),
                      "qasaC": _number(round(qasa[r, c], 2)), "gfsC": _number(round(gfs[gr, gc], 2))})
    return {
        "night": night.etiqueta, "nights": [n.etiqueta for n in nights], "nightIndex": night_index,
        "mode": forecast["modo"], "updatedAt": _updated(forecast),
        "gfs": {"lat": glat.tolist(), "lon": glon.tolist(), "minimumC": np.round(gfs, 2).tolist()},
        "qasa": {"lat": wlat.tolist(), "lon": wlon.tolist(), "minimumC": np.round(qasa, 2).tolist(),
                 "altitudeM": np.round(np.asarray(static["dem"], float), 0).tolist()},
        "zones": zones,
    }


def _updated(forecast: dict) -> str | None:
    """Hora de la corrida del modelo (ISO, hora de Lima)."""
    t = forecast.get("generado")
    return t.tz_convert("America/Lima").isoformat(timespec="minutes") if t is not None else None


def build_config_payload() -> dict:
    """Lo que las páginas necesitan saber del producto: el bot de Telegram (si ya está publicado) y si la corrección
    con el SENAMHI está activa para el modelo actual."""
    return {
        "telegram": os.environ.get("QASA_TELEGRAM_URL", "https://t.me/qasa_heladas_bot") or None,
        "senamhi": senamhi_activo(),
        "demoDate": DEMO_DESDE,
    }


class QasaHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        request = urlparse(self.path)
        pages = {
            "/": APP_PATH,
            "/mapa": MAPA_PATH,
            "/metodologia": METHODOLOGY_PATH,
            "/qasa_marca.css": MARCA_CSS,
            "/qasa_comun.js": ROOT / "app" / "qasa_comun.js",
        }
        viejas = {   # direcciones de versiones anteriores → su pantalla actual
            "/ganadero": "/", "/inicio": "/", "/portal": "/", "/portada-original": "/",
            "/main": "/mapa", "/pronostico": "/mapa", "/ventana-horaria": "/mapa#noche", "/estres-termico": "/mapa#noche",
            "/metodologia.html": "/metodologia",
        }
        if request.path in viejas:
            self.send_response(301)
            self.send_header("Location", viejas[request.path] + (f"?{request.query}" if request.query else ""))
            self.end_headers()
            return
        if request.path in pages:
            self._send_file(pages[request.path])
            return
        if request.path in ("/favicon.svg", "/favicon.ico"):
            self._send_file(FAVICON_PATH)
            return
        if request.path == "/api/config":
            self._send_json(build_config_payload())
            return
        if request.path.startswith("/assets/"):
            self._send_font(request.path.removeprefix("/assets/"))
            return
        if request.path.startswith("/images/"):
            image = IMAGE_ASSETS.get(request.path.removeprefix("/images/"))
            if image is None:
                self.send_error(404)
                return
            self._send_file(image)
            return
        # voz del aviso: piezas pregrabadas (scripts/generar_audios.py) y su índice; nombres fijos, sin rutas libres
        m = re.fullmatch(r"/audio/elena/([0-9a-f]{12}\.mp3|indice\.json)", request.path)
        if m:
            pieza = AUDIO_DIR / m.group(1)
            if not pieza.is_file():
                self.send_error(404)
                return
            self._send_file(pieza)
            return
        if request.path == "/api/caserios":
            self._send_file(ROOT / "app" / "assets" / "qasa_caserios.json")
            return
        if request.path in ("/api/fino", "/api/fino.png", "/api/cuadros.png", "/api/punto"):
            params = parse_qs(request.query)
            try:
                noche = int(params.get("night", ["0"])[0])
                desde = params.get("date", [None])[0]
                if desde:
                    date.fromisoformat(desde)
                if request.path == "/api/fino":
                    self._send_json(build_fino_payload(noche, desde))
                elif request.path == "/api/punto":
                    lat, lon = float(params["lat"][0]), float(params["lon"][0])
                    self._send_json({"night": _mapa_fino(noche, desde)["noche"], **fino.punto(_mapa_fino(noche, desde), lat, lon)})
                else:
                    mapa = _mapa_fino(noche, desde)
                    img = fino.png_niveles(mapa["nivel"]) if request.path == "/api/fino.png" else fino.png_cuadros(mapa["nivel3"])
                    self._send_bytes(img, "image/png")
            except (ValueError, KeyError) as exc:
                self._send_json({"error": str(exc)}, status=400)
            except Exception:
                logging.exception("No se pudo generar el mapa fino")
                self._send_json({"error": "No se pudo generar el mapa fino."}, status=500)
            return
        if request.path == "/api/zones":
            self._send_json(build_zones_payload())
            return
        if request.path not in ("/api/forecast", "/api/map", "/api/nights", "/api/lupa"):
            self.send_error(404)
            return

        params = parse_qs(request.query)
        try:
            if request.path == "/api/nights":
                desde = params.get("date", [None])[0]
                if desde:
                    date.fromisoformat(desde)
                payload = build_nights_payload(desde)
                self._send_json(payload)
                return
            if request.path == "/api/lupa":
                desde = params.get("date", [None])[0]
                if desde:
                    date.fromisoformat(desde)
                self._send_json(build_lupa_payload(int(params.get("night", ["0"])[0]), desde))
                return
            if request.path == "/api/map":
                night_index = int(params.get("night", ["0"])[0])
                desde = params.get("date", [None])[0]
                if desde:
                    date.fromisoformat(desde)
                payload = build_map_payload(night_index, desde)
                self._send_json(payload)
                return

            zone = params.get("zone", ["Conococha"])[0]
            night_index = int(params.get("night", ["0"])[0])
            threshold_c = float(params.get("threshold", ["0"])[0])
            desde = params.get("date", [None])[0]
            if desde:
                date.fromisoformat(desde)
            payload = build_payload(zone, night_index, threshold_c, desde)
        except ValueError as exc:
            self._send_json({"error": str(exc)}, status=400)
        except Exception:
            logging.exception("No se pudo generar el pronóstico de Qasa")
            self._send_json(
                {"error": "No se pudo generar el pronóstico. Revisa el servidor y los datos del modelo."},
                status=500,
            )
        else:
            self._send_json(payload)

    def _send_file(self, path: Path) -> None:
        try:
            content = path.read_bytes()
        except OSError:
            logging.exception("No se pudo leer el recurso web: %s", path)
            self.send_error(500, "No se pudo cargar la interfaz de Qasa.")
            return
        self.send_response(200)
        mime_type = {".webp": "image/webp", ".svg": "image/svg+xml"}.get(path.suffix.lower()) \
            or mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        charset = "; charset=utf-8" if mime_type.startswith(("text/", "application/javascript")) else ""
        self.send_header("Content-Type", f"{mime_type}{charset}")
        self.send_header("Content-Length", str(len(content)))
        # la hoja de estilos se revalida siempre (cambia seguido); imágenes y fuentes, un día de caché
        estatico = path.suffix.lower() in (".webp", ".jpg", ".png", ".svg", ".woff2", ".mp3")
        self.send_header("Cache-Control", "public, max-age=86400" if estatico else "no-cache")
        self.end_headers()
        self.wfile.write(content)

    def _send_font(self, name: str) -> None:
        path = FONTS_DIR / name
        if "/" in name or not name.endswith(".woff2") or not path.is_file():
            self.send_error(404)
            return
        content = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "font/woff2")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "public, max-age=86400")
        self.end_headers()
        self.wfile.write(content)

    def _send_bytes(self, content: bytes, tipo: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", tipo)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)

    def _send_json(self, payload: object, status: int = 200) -> None:
        content = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)

    def log_message(self, fmt: str, *args: object) -> None:
        logging.info("%s - %s", self.address_string(), fmt % args)


def main() -> None:
    parser = argparse.ArgumentParser(description="Servidor HTML de Qasa y API de pronóstico.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), QasaHandler)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.info("Qasa disponible en http://%s:%s", args.host, args.port)
    # El primer pronóstico tarda ~8 min con el modelo de la final: se calcula al arrancar
    threading.Thread(target=lambda: (_forecast(None), _forecast(DEMO_DESDE)), daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logging.info("Cerrando servidor Qasa")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
