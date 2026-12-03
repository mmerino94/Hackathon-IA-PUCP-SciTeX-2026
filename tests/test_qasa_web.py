"""Pruebas del contrato de datos de la interfaz web de Qasa."""
import sys
import unittest
from pathlib import Path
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
            "static": {"wlat": np.array([-10.12]), "wlon": np.array([-77.28])},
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
        self.assertEqual(payload["probability0"], 0.8)

    def test_rechaza_zona_y_umbral_invalidos_antes_de_ejecutar_el_motor(self):
        with patch.object(qasa_web, "_forecast") as forecast:
            with self.assertRaises(ValueError):
                qasa_web.build_payload("Zona inexistente")
            with self.assertRaises(ValueError):
                qasa_web.build_payload("Conococha", threshold_c=-5.0)
        forecast.assert_not_called()


if __name__ == "__main__":
    unittest.main()
