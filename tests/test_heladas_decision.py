"""Pruebas de los indicadores horarios de decisión de Qasa."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "app"))

from qasa.heladas import perfil_nocturno, punto_rocio, sensacion_viento, tipo_helada, ventanas_accion  # noqa: E402


class TestIndicadoresTermicos(unittest.TestCase):
    def test_punto_rocio_y_limite_de_humedad(self):
        np.testing.assert_allclose(punto_rocio(np.array([20.0]), np.array([100.0])), [20.0], atol=0.02)
        self.assertTrue(np.isfinite(punto_rocio(np.array([0.0]), np.array([0.0]))).all())

    def test_wind_chill_solo_se_calcula_en_su_rango_valido(self):
        wc, valida = sensacion_viento(np.array([0.0, 0.0]), np.array([10.0, 0.5]))
        self.assertTrue(valida[0])
        self.assertLess(wc[0], 0.0)
        self.assertFalse(valida[1])
        self.assertEqual(wc[1], 0.0)

    def test_tipo_de_helada_se_infiere_solo_con_horas_bajo_cero(self):
        self.assertEqual(tipo_helada(np.array([1.0, -1.0]), np.array([90.0, 85.0]))[0],
                         "Compatible con helada blanca")
        self.assertEqual(tipo_helada(np.array([-1.0]), np.array([50.0]))[0],
                         "Compatible con helada negra")
        self.assertEqual(tipo_helada(np.array([1.0]), np.array([50.0]))[0],
                         "Sin helada bajo 0 °C")

    def test_perfil_convierte_horas_utc_a_lima(self):
        times = pd.date_range("2024-07-02", periods=14, freq="h")
        Y = np.zeros((14, 1, 4), dtype=float)
        Y[..., 0] = 85.0
        Y[..., 1] = 272.15
        Y[..., 2] = 3.0
        perfil = perfil_nocturno(Y, times, 0, pd.Timestamp("2024-07-02"))
        self.assertEqual(perfil.index[0], pd.Timestamp("2024-07-01 19:00"))
        self.assertEqual(perfil.index[-1], pd.Timestamp("2024-07-02 08:00"))
        self.assertAlmostEqual(perfil["Temperatura (°C)"].iloc[0], -1.0)
        self.assertAlmostEqual(perfil["Viento (m/s)"].iloc[0], 3.0)


class TestVentanaAccion(unittest.TestCase):
    def test_detecta_tramo_preparacion_y_salida_confirmada(self):
        horas = pd.date_range("2024-07-01 19:00", periods=5, freq="h")
        perfil = pd.DataFrame({"Temperatura (°C)": [-1.0, -2.0, 0.5, 1.0, 2.0]}, index=horas)
        resultado = ventanas_accion(perfil, 0.0)
        self.assertEqual(resultado["intervalos"][0]["inicio"], horas[0])
        self.assertEqual(resultado["intervalos"][0]["fin"], horas[2])
        self.assertEqual(resultado["intervalos"][0]["duracion_horas"], 2)
        self.assertEqual(resultado["preparacion"], horas[0] - pd.Timedelta(hours=1))
        self.assertEqual(resultado["salida_sugerida"], horas[2])

    def test_no_recomienda_resguardo_sin_cruce_del_umbral(self):
        horas = pd.date_range("2024-07-01 19:00", periods=3, freq="h")
        perfil = pd.DataFrame({"Temperatura (°C)": [1.0, 2.0, 3.0]}, index=horas)
        resultado = ventanas_accion(perfil, 0.0)
        self.assertEqual(resultado["intervalos"], [])
        self.assertIsNone(resultado["preparacion"])
        self.assertIsNone(resultado["salida_sugerida"])


if __name__ == "__main__":
    unittest.main()
