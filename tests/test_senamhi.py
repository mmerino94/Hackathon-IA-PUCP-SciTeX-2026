"""Pruebas de la corrección del SENAMHI (app/qasa/senamhi.py y scripts/ajustar_senamhi.py), con datos sintéticos.

    python -m unittest discover -s tests -v
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "app"))
sys.path.insert(0, str(RAIZ / "scripts"))

import ajustar_senamhi as aj  # noqa: E402
from qasa import senamhi  # noqa: E402

P = 70 * 35


def serie(dias: int, inicio: str = "2024-07-01") -> tuple[np.ndarray, pd.DatetimeIndex]:
    """Y horario sintético (horas, P, 4): T = 280 K + hora UTC / 10, HR = 50 %."""
    t = pd.date_range(inicio, periods=24 * dias, freq="h")
    Y = np.zeros((len(t), P, 4), np.float32)
    Y[..., 1] = 280 + (t.hour.values / 10)[:, None]
    Y[..., 0] = 50
    return Y, t


def estatico() -> dict:
    return {"wlat": np.linspace(-10.5, -8.0, 70), "wlon": np.linspace(-78.2, -77.0, 35), "dem": np.full((70, 35), 3800.0)}


class TestNoches(unittest.TestCase):
    def test_minima_y_hr_con_las_horas_de_la_app(self):
        Y, t = serie(2)
        fechas, T, H = senamhi.tmin_noches(Y, t)
        self.assertEqual(list(fechas), list(pd.to_datetime(["2024-07-01", "2024-07-02"])))
        # La mínima de 03, 06, 09 y 12 UTC es la de las 03 (280.3 K), no la de las 00 (fuera de la noche)
        np.testing.assert_allclose(T[:, 0], 280.3 - 273.15, atol=1e-4)
        np.testing.assert_allclose(H, 50)

    def test_omite_noches_incompletas(self):
        Y, t = serie(2)
        quitar = t == pd.Timestamp("2024-07-02 09:00")
        fechas, _, _ = senamhi.tmin_noches(Y[~quitar], t[~quitar])
        self.assertEqual(list(fechas), [pd.Timestamp("2024-07-01")])


class TestCorreccion(unittest.TestCase):
    def test_corregir_con_y_sin_hr(self):
        self.assertAlmostEqual(float(senamhi.corregir([1.0, 2.0], 3.0, 99.0)), 7.0)
        self.assertAlmostEqual(float(senamhi.corregir([1.0, 2.0, -0.1], 3.0, 50.0)), 2.0)
        # La HR se acota a 0–100
        self.assertAlmostEqual(float(senamhi.corregir([0.0, 0.0, 1.0], 0.0, 130.0)), 100.0)

    def test_probabilidad(self):
        self.assertAlmostEqual(float(senamhi.prob(0.0, 1.5, 0.0)), 0.5)
        p = senamhi.prob(np.array([-4.0, 0.0, 4.0]), 1.0, 0.0)
        self.assertTrue(p[0] > 0.99 and p[2] < 0.01 and np.all(np.diff(p) < 0))
        # Con s distinto por fila (validación por pliegues)
        np.testing.assert_allclose(senamhi.prob(np.array([1.0, 1.0]), np.array([1.0, 2.0]), 0.0),
                                   [senamhi.prob(1.0, 1.0, 0.0), senamhi.prob(1.0, 2.0, 0.0)])

    def test_por_estacion(self):
        Y, t = serie(3)
        cfg = {"estaciones": {"X": {"nombre": "Prueba", "lat": -9.85, "lon": -77.4, "altitud_m": 3700,
                                    "coef": [-4.0, 1.0, 0.0], "s": 1.0}}}
        tabla = senamhi.por_estacion(Y, t, estatico(), cfg)
        self.assertEqual(len(tabla), 3)
        np.testing.assert_allclose(tabla["tmin"], tabla["tmin_motor"] - 4.0)
        self.assertTrue((tabla["p3"] <= tabla["p0"]).all())
        # `ahora` omite las noches que ya pasaron
        self.assertEqual(len(senamhi.por_estacion(Y, t, estatico(), cfg, ahora=pd.Timestamp("2024-07-02 13:00"))), 1)


class TestHuella(unittest.TestCase):
    def test_cambia_con_el_motor_y_no_con_la_calibracion(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "ensamble.json").write_text("{}")
            (d / "redes" / "red").mkdir(parents=True)
            (d / "redes" / "red" / "pesos_s0.pt").write_bytes(b"x" * 10)
            h0 = senamhi.huella_motor(d)
            (d / "calibracion_tmin.json").write_text("{}")
            (d / "senamhi.json").write_text("{}")
            self.assertEqual(senamhi.huella_motor(d), h0)
            (d / "redes" / "red" / "pesos_s1.pt").write_bytes(b"x" * 10)
            h1 = senamhi.huella_motor(d)
            self.assertNotEqual(h1, h0)
            (d / "ensamble.json").write_text('{"general": 1}')
            self.assertNotEqual(senamhi.huella_motor(d), h1)
            self.assertTrue(senamhi.vigente({"motor": {"huella": senamhi.huella_motor(d)}}, d))
            self.assertFalse(senamhi.vigente({}, d))

    def test_cambia_si_se_reemplazan_pesos_del_mismo_tamano(self):
        # Reentrenar la misma red deja un archivo con el mismo nombre y tamaño, pero otros pesos
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "redes" / "red").mkdir(parents=True)
            pesos = d / "redes" / "red" / "pesos_s0.pt"
            pesos.write_bytes(b"a" * 10)
            h0 = senamhi.huella_motor(d)
            pesos.write_bytes(b"b" * 10)
            self.assertNotEqual(senamhi.huella_motor(d), h0)

    def test_firma_cambia_con_el_archivo(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            pesos = d / "pesos_s0.pt"
            pesos.write_bytes(b"a" * 10)
            os.utime(pesos, ns=(1_000_000_000, 1_000_000_000))
            f0 = senamhi.firma_motor(d)
            pesos.write_bytes(b"b" * 10)
            os.utime(pesos, ns=(2_000_000_000, 2_000_000_000))
            self.assertNotEqual(senamhi.firma_motor(d), f0)
            (d / "senamhi.json").write_text("{}")   # la firma sí incluye el JSON de la corrección
            self.assertEqual(len(senamhi.firma_motor(d)), 2)

    def test_no_cambia_con_los_saltos_de_linea(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "ensamble.json").write_bytes(b'{\n "a": 1\n}\n')
            h0 = senamhi.huella_motor(d)
            (d / "ensamble.json").write_bytes(b'{\r\n "a": 1\r\n}\r\n')
            self.assertEqual(senamhi.huella_motor(d), h0)

    def test_cargar_sin_archivo(self):
        self.assertIsNone(senamhi.cargar(Path(tempfile.gettempdir()) / "no_existe_senamhi.json"))


class TestObservaciones(unittest.TestCase):
    def test_horaria_y_diaria(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "senamhi_EST_a.csv"), "w", encoding="utf-8") as f:
                f.write("# cabecera\n")
                for h in range(24):   # 1-jul completo: mínima de 00 a 08 h = 1.0 (a las 05); a las 20 h hay −9 que no cuenta
                    f.write(f'"2024/07/01","{h:02d}:00","{-9 if h == 20 else (1.0 if h == 5 else 4.0)}","0","90"\n')
                for h in range(6):    # 2-jul con solo 6 horas nocturnas: se descarta
                    f.write(f'"2024/07/02","{h:02d}:00","-2","0","90"\n')
                f.write('"2024/07/03","03:00","S/D","0","90"\n')
            with open(os.path.join(d, "senamhi_DIA_a.csv"), "w", encoding="utf-8") as f:
                f.write("# cabecera\n")
                f.write('"2024-07-01","18","-1.5","60","0"\n"2024-07-31","17","2","60","0"\n"2024-07-31","17","3","60","0"\n'
                        '"2024-08-01","17","S/D","60","0"\n')
            h = aj.leer_obs(d, "EST")
            self.assertEqual(h.to_dict(), {pd.Timestamp("2024-07-01"): 1.0})
            dd = aj.leer_obs(d, "DIA")
            self.assertEqual(dd.to_dict(), {pd.Timestamp("2024-07-01"): -1.5, pd.Timestamp("2024-07-31"): 3.0})


class TestAjuste(unittest.TestCase):
    def datos(self, ruido: float = 0.0) -> pd.DataFrame:
        rng = np.random.default_rng(0)
        n = 40
        df = pd.DataFrame({"tmin": rng.uniform(-2, 8, 2 * n), "hr": rng.uniform(40, 95, 2 * n),
                           "periodo": ["a"] * n + ["b"] * n})
        df["obs"] = -3 + 1.2 * df.tmin + 0.03 * df.hr + ruido * rng.normal(size=2 * n)
        return df

    def test_recupera_los_coeficientes(self):
        np.testing.assert_allclose(aj.ajustar(self.datos(), True), [-3, 1.2, 0.03], atol=1e-8)

    def test_validacion_fuera_de_muestra(self):
        df = self.datos(ruido=1.0)
        v = aj.validar(df, True)
        self.assertEqual(len(v), len(df))
        # Cada periodo se predice con lo ajustado en el otro: no coincide con el ajuste sobre todo
        todo = senamhi.corregir(aj.ajustar(df, True), df.tmin, df.hr)
        self.assertFalse(np.allclose(v.sort_index()["pred"], todo))
        m = aj.metricas(v)
        self.assertEqual(m["noches"], len(df))
        self.assertEqual(m["heladas"], int((df.obs < 0).sum()))
        self.assertLess(m["corregido"]["error_medio"], m["motor"]["error_medio"])

    def test_un_solo_periodo_no_se_valida(self):
        df = self.datos()
        self.assertIsNone(aj.validar(df[df.periodo == "a"], True))

    def test_metricas_sin_heladas(self):
        v = pd.DataFrame({"obs": [3.0, 4.0], "tmin": [5.0, 6.0], "pred": [3.5, 4.5], "s": [1.0, 1.0], "clim": [0.0, 0.0]})
        m = aj.metricas(v)
        self.assertIsNone(m["corregido"]["aciertos"])
        self.assertIsNone(m["corregido"]["falsas_alarmas"])
        self.assertIsNone(m["corregido"]["bss"])


if __name__ == "__main__":
    unittest.main()
