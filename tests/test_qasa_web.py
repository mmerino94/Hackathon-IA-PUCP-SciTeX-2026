"""Pruebas del contrato de datos de la interfaz web de Qasa."""
import json
import sys
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.request import urlopen
from unittest.mock import patch

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "app"))

from qasa.heladas import Noche  # noqa: E402
import qasa_web  # noqa: E402


class TestPayloadWeb(unittest.TestCase):
    def setUp(self):
        self.times = pd.date_range("2024-07-02", periods=14, freq="h")
        self.Y = np.zeros((14, 1, 4), dtype=np.float32)
        self.Y[..., 0] = 85.0
        self.Y[..., 1] = np.array([-1, -2, -2, -1, 0.5, 1, 2, 1, 0.5, -1, -2, -1, 1, 2])[:, None] + 273.15
        self.Y[..., 2] = 4.0
        self.forecast = {
            "Y": self.Y,
            "times": self.times,
            "modo": "final",
            "static": {
                "wlat": np.array([-10.12]),
                "wlon": np.array([-77.28]),
                "dem": np.array([[3723.0]]),
            },
        }
        self.night = Noche(
            "noche de prueba",
            np.array([-2.0]),
            np.array([0.8]),
            np.array([0.2]),
            np.array([4]),
            pd.Timestamp("2024-07-02"),
        )

    def test_payload_incluye_perfil_local_decision_y_variables_termicas(self):
        with (
            patch.object(qasa_web, "_forecast", return_value=self.forecast),
            patch.object(qasa_web, "cargar_calibracion", return_value={}),
            patch.object(qasa_web, "noches", return_value=[self.night]),
        ):
            payload = qasa_web.build_payload("Conococha")

        self.assertEqual(payload["mode"], "final")
        self.assertEqual(payload["timeline"][0]["time"], "19:00")
        self.assertEqual(payload["window"]["intervals"][0]["start"], "19:00")
        self.assertEqual(payload["window"]["intervals"][0]["end"], "23:00")
        self.assertEqual(payload["thermal"]["frostType"], "Compatible con helada blanca")
        self.assertAlmostEqual(payload["thermal"]["windMaxKmh"], 14.4)
        self.assertEqual(payload["altitudeM"], 3723.0)
        self.assertEqual(payload["probability0"], 0.8)

    def test_rechaza_zona_y_umbral_invalidos_antes_de_ejecutar_el_motor(self):
        with patch.object(qasa_web, "_forecast") as forecast:
            with self.assertRaises(ValueError):
                qasa_web.build_payload("Zona inexistente")
            with self.assertRaises(ValueError):
                qasa_web.build_payload("Conococha", threshold_c=-5.0)
        forecast.assert_not_called()

    def test_mapa_usa_probabilidades_calibradas_y_altitud_del_dem(self):
        with (
            patch.object(qasa_web, "_forecast", return_value=self.forecast),
            patch.object(qasa_web, "cargar_calibracion", return_value={}),
            patch.object(qasa_web, "noches", return_value=[self.night]),
        ):
            payload = qasa_web.build_map_payload()

        self.assertEqual(payload["mode"], "final")
        self.assertEqual(payload["levels"][payload["grid"]["level"][0]], "Helada")
        self.assertEqual(payload["grid"]["altitudeM"], [3723.0])
        self.assertEqual(payload["zones"][0]["altitudeM"], 3723.0)

    def test_zonas_y_noches_para_la_interfaz_ganadera_salen_del_modelo(self):
        zones = qasa_web.build_zones_payload()
        self.assertIn({"name": "Conococha", "latitude": -10.12, "longitude": -77.28}, zones)
        with (
            patch.object(qasa_web, "_forecast", return_value=self.forecast),
            patch.object(qasa_web, "cargar_calibracion", return_value={}),
            patch.object(qasa_web, "noches", return_value=[self.night]),
        ):
            payload = qasa_web.build_nights_payload()
        self.assertEqual(payload, {"nights": ["noche de prueba"], "demo": None, "updatedAt": None})

    def test_endpoints_de_zonas_y_noches_responden_en_json(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), qasa_web.QasaHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{server.server_port}/api/zones") as response:
                zones = json.loads(response.read().decode("utf-8"))
            self.assertEqual(zones[0]["name"], "Conococha")

            with (
                patch.object(
                    qasa_web,
                    "build_nights_payload",
                    return_value={"nights": ["noche de prueba"], "demo": None},
                ),
                urlopen(f"http://127.0.0.1:{server.server_port}/api/nights") as response,
            ):
                nights = json.loads(response.read().decode("utf-8"))
            self.assertEqual(nights["nights"], ["noche de prueba"])
            self.assertIsNone(nights["demo"])
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_tres_pantallas_con_una_marca_y_redirecciones(self):
        from urllib.error import HTTPError
        from urllib.request import HTTPRedirectHandler, build_opener

        class SinSeguir(HTTPRedirectHandler):
            def redirect_request(self, *a, **k):
                return None

        server = ThreadingHTTPServer(("127.0.0.1", 0), qasa_web.QasaHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}"
        try:
            paginas = {}
            for ruta in ("/", "/mapa", "/metodologia"):
                with urlopen(base + ruta) as response:
                    paginas[ruta] = response.read().decode("utf-8")
                # las tres usan la misma marca y la misma cabecera
                self.assertIn('href="/qasa_marca.css', paginas[ruta])
                self.assertIn('class="q-nav"', paginas[ruta])
                self.assertNotIn("<iframe", paginas[ruta])
            self.assertTrue(all(e in paginas["/"] for e in ("/api/zones", "/api/nights", "/api/forecast", "/api/lupa")))
            self.assertTrue(all(e in paginas["/mapa"] for e in ("/api/fino", "/api/punto", "/api/caserios")))
            for ruta in ("/qasa_marca.css", "/qasa_comun.js", "/assets/manrope.woff2", "/favicon.svg"):
                with urlopen(base + ruta) as response:
                    self.assertEqual(response.status, 200)
            # las direcciones de versiones anteriores llevan a su pantalla actual
            for vieja, nueva in (("/ganadero", "/"), ("/main", "/mapa"), ("/ventana-horaria", "/mapa#noche"), ("/portal", "/")):
                with self.assertRaises(HTTPError) as ctx:
                    build_opener(SinSeguir).open(base + vieja)
                self.assertEqual(ctx.exception.code, 301)
                self.assertEqual(ctx.exception.headers["Location"], nueva)
            with urlopen(base + "/api/config") as response:
                config = json.loads(response.read())
            self.assertIn("telegram", config)
            self.assertEqual(config["demoDate"], qasa_web.DEMO_DESDE)
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_imagenes_de_producto_se_sirven_con_tipo_mime_correcto(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), qasa_web.QasaHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            for name, path in qasa_web.IMAGE_ASSETS.items():
                with urlopen(f"http://127.0.0.1:{server.server_port}/images/{name}") as response:
                    self.assertEqual(response.status, 200)
                    expected_type = {".webp": "image/webp", ".png": "image/png"}.get(path.suffix, "image/jpeg")
                    self.assertEqual(response.headers.get_content_type(), expected_type)
                    self.assertEqual(
                        int(response.headers["Content-Length"]),
                        path.stat().st_size,
                    )
        finally:
            server.shutdown()
            server.server_close()
            thread.join()


if __name__ == "__main__":
    unittest.main()
