"""Pruebas del contrato de datos de la interfaz web de Qasa."""
import json
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen
from unittest.mock import patch

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "app"))

from qasa import pronostico  # noqa: E402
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


class TestDemostracionGanadera(unittest.TestCase):
    """/ganadero?date=AAAA-MM-DD muestra una noche pasada (la del video y la del jurado), como ya lo hace /main."""

    def setUp(self):
        def noche(etiqueta, dia):
            return Noche(etiqueta, np.array([-6.0]), np.array([0.95]), np.array([0.6]), np.array([4]),
                         pd.Timestamp(dia))
        # El pronóstico desde el 17 (00 UTC) empieza con la noche del 16 al 17 (19:00 local del 16)
        self.nights = [noche("noche del mar 16 al mié 17 jul", "2024-07-17"),
                       noche("noche del mié 17 al jue 18 jul", "2024-07-18")]

    def test_noches_con_fecha_salen_de_ese_pronostico_y_abren_la_que_empieza_ese_dia(self):
        with (
            patch.object(qasa_web, "_forecast", return_value={"Y": None, "times": None, "static": None}) as fc,
            patch.object(qasa_web, "cargar_calibracion", return_value={}),
            patch.object(qasa_web, "noches", return_value=self.nights) as noches,
        ):
            payload = qasa_web.build_nights_payload("2024-07-17")
        fc.assert_called_once_with("2024-07-17")
        self.assertIsNone(noches.call_args.kwargs["ahora"])        # una fecha pasada no se recorta por la hora actual
        # ?date=2024-07-17 es la noche del 17 al 18 (la de la helada en Pachacoto), no la del 16 al 17
        self.assertEqual(payload["demo"], 1)
        self.assertEqual(payload["nights"][payload["demo"]], "noche del mié 17 al jue 18 jul")

    def test_api_de_noches_recibe_la_fecha_y_rechaza_una_invalida(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), qasa_web.QasaHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}/api/nights"
        try:
            with (
                patch.object(qasa_web, "build_nights_payload", return_value={"nights": ["x"], "demo": 0}) as build,
                urlopen(f"{base}?date=2024-07-17") as response,
            ):
                self.assertEqual(json.loads(response.read().decode("utf-8"))["demo"], 0)
            build.assert_called_once_with("2024-07-17")
            with self.assertRaises(HTTPError) as error:
                urlopen(f"{base}?date=17-07-2024")
            self.assertEqual(error.exception.code, 400)
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_la_pagina_del_ganadero_pasa_la_fecha_a_las_dos_consultas(self):
        farmer = qasa_web.GANADERO_PATH.read_text(encoding="utf-8")
        self.assertIn('new URLSearchParams(location.search).get("date")', farmer)
        self.assertIn('api(conFecha("/api/nights"))', farmer)
        self.assertIn("conFecha(`/api/forecast?zone=", farmer)

    @unittest.skipUnless(shutil.which("node"), "hace falta Node para correr el JavaScript de la página")
    def test_el_saludo_escribe_completos_los_dias_con_tilde(self):
        # «Esta es la noche del mié 17 al jueves 18»: \b no reconoce la «é» final y el miércoles quedaba abreviado
        farmer = qasa_web.GANADERO_PATH.read_text(encoding="utf-8")
        codigo = "\n".join(re.search(rf"^\s*const {nombre} = .*$", farmer, re.M).group(0)
                           for nombre in ("DIAS", "MESES", "nocheLarga"))
        prueba = codigo + "\nconsole.log(JSON.stringify(['noche del mié 17 al jue 18 jul', "
        prueba += "'noche del vie 19 al sáb 20 jul', 'noche del mar 16 al mié 17 jul'].map(nocheLarga)));"
        salida = subprocess.run(["node", "-e", prueba], capture_output=True, text=True, encoding="utf-8", check=True)
        self.assertEqual(json.loads(salida.stdout), [
            "noche del miércoles 17 al jueves 18 de julio",
            "noche del viernes 19 al sábado 20 de julio",
            "noche del martes 16 al miércoles 17 de julio",
        ])

    def test_la_demostracion_trae_su_gfs_y_no_depende_de_open_meteo(self):
        # El archivo histórico de Open-Meteo puede tardar más de 60 s (pasó el 6 dic 2026): la demo no lo usa
        with tempfile.TemporaryDirectory() as tmp:
            X = np.zeros((2, 17, 13, 4), dtype=np.float32)
            np.savez_compressed(Path(tmp) / "gfs_2024-07-17_2024-07-20.npz", X=X,
                                times=np.array(["2024071700", "2024071701"]))
            with (
                patch.object(pronostico, "DEMOS", Path(tmp)),
                patch.object(pronostico, "get_gfs_forecast", side_effect=AssertionError("bajó de internet")),
            ):
                Xd, t = pronostico.descargar_gfs(desde="2024-07-17", hasta="2024-07-20")
        self.assertEqual(Xd.shape, (2, 17, 13, 4))
        self.assertEqual(pd.Timestamp(t[1]), pd.Timestamp("2024-07-17 01:00"))

    def test_el_gfs_de_la_demostracion_esta_en_el_repo_y_completo(self):
        d = np.load(pronostico.DEMOS / "gfs_2024-07-17_2024-07-20.npz")
        self.assertEqual(d["X"].shape, (96, 17, 13, 4))                 # 17 al 20 de julio, cada hora
        self.assertEqual((str(d["times"][0]), str(d["times"][-1])), ("2024071700", "2024072023"))
        self.assertFalse(np.isnan(d["X"]).any())


if __name__ == "__main__":
    unittest.main()
