"""Servidor web liviano para la interfaz HTML de Qasa."""
from __future__ import annotations

import argparse
import base64
import json
import logging
import mimetypes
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
from qasa.pronostico import pronosticar

ROOT = Path(__file__).resolve().parents[1]
HTML_PATH = ROOT / "Qasa_Alertas_de_heladas_para_el_ganado_Glaciar_v2_12.html"
MAIN_PATH = ROOT / "app" / "qasa_main.html"
GANADERO_PATH = ROOT / "app" / "qasa_ganadero.html"
METHODOLOGY_PATH = ROOT / "app" / "qasa_metodologia.html"
PORTAL_PATH = ROOT / "app" / "qasa_portal.html"
WINDOW_PATH = ROOT / "app" / "qasa_ventana_horaria.html"
STRESS_PATH = ROOT / "app" / "qasa_estres_termico.html"
SECTIONS_CSS_PATH = ROOT / "app" / "qasa_sections.css"
SECTIONS_JS_PATH = ROOT / "app" / "qasa_sections.js"
IMAGE_ASSETS = {
    "qasa_ventana_horaria.jpg": ROOT / "app" / "assets" / "qasa_ventana_horaria.jpg",
    "qasa_estres_termico.jpg": ROOT / "app" / "assets" / "qasa_estres_termico.jpg",
    "qasa_ganadero.webp": ROOT / "app" / "assets" / "qasa_ganadero.webp",
    "qasa_ganadero_mini.webp": ROOT / "app" / "assets" / "qasa_ganadero_mini.webp",
}
CACHE_PATH = ROOT / "app" / "salidas" / "gfs_cache.npz"
CACHE_TTL_SECONDS = 6 * 60 * 60
_forecast_cache: dict[str, tuple[float, dict]] = {}
_forecast_lock = threading.Lock()
_bundled_fonts: dict[str, bytes] | None = None
_font_lock = threading.Lock()


def _forecast(desde: str | None) -> dict:
    key = desde or "actual"
    now = time.monotonic()
    with _forecast_lock:
        cached = _forecast_cache.get(key)
        if cached and now - cached[0] < CACHE_TTL_SECONDS:
            return cached[1]
        hasta = (date.fromisoformat(desde) + timedelta(days=3)).isoformat() if desde else None
        result = pronosticar(desde=desde, hasta=hasta, cache=str(CACHE_PATH))
        _forecast_cache[key] = (now, result)
        return result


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
    current_time = None if desde else pd.Timestamp.now(tz="UTC").tz_localize(None)
    nights = noches(
        forecast["Y"], forecast["times"], forecast["static"],
        cargar_calibracion(), ahora=current_time,
    )
    if not nights:
        raise RuntimeError("El pronóstico no contiene noches completas para mostrar.")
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
    current_time = None if desde else pd.Timestamp.now(tz="UTC").tz_localize(None)
    nights = noches(
        forecast["Y"], forecast["times"], forecast["static"],
        cargar_calibracion(), ahora=current_time,
    )
    if not nights:
        raise RuntimeError("El pronóstico no contiene noches completas para mostrar.")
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
        "levels": ["Sin aviso", "Atención", "Helada", "Helada fuerte"],
        "grid": {
            "rows": rows,
            "cols": cols,
            "lat": latitude.tolist(),
            "lon": longitude.tolist(),
            "altitudeM": altitude.reshape(-1).tolist(),
            "level": level.tolist(),
        },
        "zones": zones,
        "stations": {"available": False, "items": []},
        "contours": [],
    }


def build_zones_payload() -> list[dict]:
    """Devuelve las zonas disponibles para la interfaz ganadera."""
    return [
        {"name": name, "latitude": lat, "longitude": lon}
        for name, (lat, lon) in ZONAS.items()
    ]


def build_nights_payload(desde: str | None = None) -> dict:
    """Lista las noches disponibles usando la salida actual del motor.

    Con `desde` (fecha pasada, como ?date= en las vistas técnicas) las noches salen de ese pronóstico y se marca
    como demostración la que empieza ese día: con 2024-07-17, la del 17 al 18 (el pronóstico arranca a las 00 UTC
    del 17, así que su primera noche es la del 16 al 17). La app ganadera abre esa y muestra su cartel."""
    forecast = _forecast(desde)
    current_time = None if desde else pd.Timestamp.now(tz="UTC").tz_localize(None)
    available_nights = noches(
        forecast["Y"], forecast["times"], forecast["static"],
        cargar_calibracion(), ahora=current_time,
    )
    if not available_nights:
        raise RuntimeError("El pronóstico no contiene noches completas para mostrar.")
    demo = None
    if desde:   # la noche que amanece al día siguiente de `desde`; si no está, la primera
        demo = next((i for i, night in enumerate(available_nights)
                     if night.dia_utc.normalize() > pd.Timestamp(desde)), 0)
    return {
        "nights": [night.etiqueta for night in available_nights],
        "demo": demo,
    }


def _fonts() -> dict[str, bytes]:
    global _bundled_fonts
    with _font_lock:
        if _bundled_fonts is None:
            html = HTML_PATH.read_text(encoding="utf-8")
            match = re.search(
                r'<script type="__bundler/manifest">\s*(.*?)\s*</script>',
                html,
                re.DOTALL,
            )
            if not match:
                raise RuntimeError("No se encontró el manifiesto de recursos de la página principal.")
            manifest = json.loads(match.group(1))
            _bundled_fonts = {
                asset_id: base64.b64decode(asset["data"])
                for asset_id, asset in manifest.items()
                if asset.get("mime") == "font/woff2" and not asset.get("compressed")
            }
        return _bundled_fonts


class QasaHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        request = urlparse(self.path)
        pages = {
            "/": MAIN_PATH,
            "/ganadero": GANADERO_PATH,
            "/main": MAIN_PATH,
            "/portal": PORTAL_PATH,
            "/metodologia": METHODOLOGY_PATH,
            "/metodologia.html": METHODOLOGY_PATH,
            "/portada-original": HTML_PATH,
            f"/{HTML_PATH.name}": HTML_PATH,
            "/ventana-horaria": WINDOW_PATH,
            "/estres-termico": STRESS_PATH,
            "/qasa_sections.css": SECTIONS_CSS_PATH,
            "/qasa_sections.js": SECTIONS_JS_PATH,
        }
        if request.path in pages:
            self._send_file(pages[request.path])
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
        if request.path == "/api/zones":
            self._send_json(build_zones_payload())
            return
        if request.path not in ("/api/forecast", "/api/map", "/api/nights"):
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
        if path == MAIN_PATH:
            marker = b'<\\/nav>\\n<a href=\\"#alertas\\" style='
            app_link = (
                b'<\\/nav>\\n<a href=\\"/ganadero\\" style=\\"display:inline-flex;'
                b'align-items:center;padding:10px 16px;border:1px solid #1E5AA8;'
                b'border-radius:999px;color:#1E5AA8;font-size:13px;font-weight:700;'
                b'text-decoration:none\\">Experiencia ganadera<\\/a>\\n'
                b'<a href=\\"#alertas\\" style='
            )
            if content.count(marker) != 1:
                logging.error("No se encontró el punto de navegación esperado en %s", path)
                self.send_error(500, "No se pudo preparar la navegación de Qasa.")
                return
            content = content.replace(marker, app_link, 1)
        self.send_response(200)
        mime_type = (
            "image/webp" if path.suffix.lower() == ".webp"
            else mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        )
        charset = "; charset=utf-8" if mime_type.startswith(("text/", "application/javascript")) else ""
        self.send_header("Content-Type", f"{mime_type}{charset}")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)

    def _send_font(self, asset_id: str) -> None:
        content = _fonts().get(asset_id)
        if content is None:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "font/woff2")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "public, max-age=86400")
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
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logging.info("Cerrando servidor Qasa")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
