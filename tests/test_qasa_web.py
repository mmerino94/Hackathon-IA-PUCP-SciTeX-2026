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
        self.assertEqual(payload, {"nights": ["noche de prueba"], "demo": None})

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

    def test_app_ganadera_y_vistas_tecnicas_tienen_rutas_separadas(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), qasa_web.QasaHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{server.server_port}/") as response:
                technical = response.read().decode("utf-8")
            self.assertIn("Vistas principales Qasa", technical)
            self.assertIn(r'href=\"/ganadero\"', technical)
            with urlopen(f"http://127.0.0.1:{server.server_port}/main") as response:
                self.assertEqual(
                    int(response.headers["Content-Length"]),
                    len(technical.encode("utf-8")),
                )
            with urlopen(f"http://127.0.0.1:{server.server_port}/ganadero") as response:
                farmer = response.read().decode("utf-8")
            self.assertIn('href="/main"', farmer)
            self.assertNotIn("<iframe", farmer)
            self.assertNotIn('id="tecnica"', farmer)
            self.assertTrue(all(
                endpoint in farmer
                for endpoint in ("/api/zones", "/api/nights", "/api/forecast")
            ))
            self.assertNotIn("window.QASA_DATA", farmer)
            self.assertNotIn("window.QASA_AUDIO", farmer)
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
                    expected_type = "image/webp" if path.suffix == ".webp" else "image/jpeg"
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
