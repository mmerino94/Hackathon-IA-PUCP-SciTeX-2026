"""Pruebas del B1 en el motor del producto (src/hackathon/b1.py y b1_red.py), con datos sintéticos.
Las de la red necesitan torch y se saltan sin él (el CI solo instala numpy y pandas).

    python -m unittest discover -s tests -v
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from hackathon import b1  # noqa: E402
from hackathon.data import NC, NR, P  # noqa: E402

try:
    import torch
except ImportError:
    torch = None


def campo(n: int, seed: int = 0) -> np.ndarray:
    """(n, P, 4) con RH, T (K), U y V de valores típicos."""
    rng = np.random.default_rng(seed)
    Y = np.empty((n, P, 4), np.float32)
    Y[..., 0] = rng.uniform(20, 100, (n, P))
    Y[..., 1] = rng.normal(280, 5, (n, P))
    Y[..., 2:] = rng.normal(0, 3, (n, P, 2))
    return Y


# Copia de las cuentas de scripts/b1_final.py (ridge_fit / ridge_pred), para comprobar que el motor hace lo mismo
def _g(A, br):
    return A.astype(np.float64).reshape(len(A), 70 // br, br, 35 // br, br, 4).mean((2, 4)).astype(np.float32)


def _ridge_fit(Y, H):
    co = _g(Y, 5).reshape(len(Y), -1).astype(np.float64); Yf = Y.astype(np.float64).reshape(len(Y), -1)
    mu, sd = co.mean(0), co.std(0) + 1e-9
    Z = np.column_stack([(co - mu) / sd, H * 3]); ym = Yf.mean(0)
    W = np.linalg.solve(Z.T @ Z + 100.0 * np.eye(Z.shape[1]), Z.T @ (Yf - ym))
    return mu, sd, ym, W


def _ridge_pred(fit, campo_, H):
    mu, sd, ym, W = fit
    p = (np.column_stack([(_g(campo_, 5).reshape(len(campo_), -1) - mu) / sd, H * 3]) @ W + ym).reshape(-1, P, 4)
    p[..., 0] = np.clip(p[..., 0], 0, 100)
    return p.astype(np.float32)


class TestGruesa(unittest.TestCase):
    def test_promedio_por_bloque(self):
        Y = campo(2)
        g = b1.gruesa(Y, 5)
        self.assertEqual(g.shape, (2, 14, 7, 4))
        self.assertEqual(g.dtype, np.float32)
        bloque = Y.reshape(2, NR, NC, 4)[1, 5:10, 10:15, 1].astype(np.float64).mean()
        self.assertAlmostEqual(float(g[1, 1, 2, 1]), bloque, places=4)
        self.assertEqual(b1.gruesa(Y, 7).shape, (2, 10, 5, 4))


class TestLineal(unittest.TestCase):
    def test_igual_que_b1_final(self):
        Y, base = campo(30, 1), campo(6, 2)
        horas, horas_b = np.arange(30) % 24, np.array([0, 3, 7, 12, 21, 23])
        coef = b1.ajustar_lineal(Y, horas)
        ref = _ridge_pred(_ridge_fit(Y, np.eye(24)[horas]), base, np.eye(24)[horas_b])
        np.testing.assert_allclose(b1.lineal(coef, base, horas_b), ref, rtol=0, atol=1e-4)

    def test_acota_la_humedad(self):
        coef = {"mu": np.zeros(14 * 7 * 4), "sd": np.ones(14 * 7 * 4), "W": np.zeros((14 * 7 * 4 + 24, P * 4)),
                "ym": np.tile([130.0, 280.0, 1.0, -1.0], P)}
        out = b1.lineal(coef, campo(2), np.array([0, 5]))
        np.testing.assert_allclose(out[..., 0], 100)
        np.testing.assert_allclose(out[..., 1], 280)


class TestMezcla(unittest.TestCase):
    def test_pesos_aparte_a_las_00(self):
        a, c = campo(3, 3), campo(3, 4)
        pesos = {"00utc": {"a": [1, 1, 1, 1], "c": [0, 0, 0, 0]}, "resto": {"a": [0.25] * 4, "c": [0.75] * 4}}
        out = b1.mezclar([a, c], pesos, ["a", "c"], np.array([0, 3, 13]))
        np.testing.assert_allclose(out[0], a[0])
        esp = (0.25 * a[1:].astype(np.float64) + 0.75 * c[1:].astype(np.float64)).astype(np.float32)
        np.testing.assert_array_equal(out[1:], esp)
        self.assertEqual(out.dtype, np.float32)

    def test_recupera_los_pesos_de_una_mezcla(self):
        # La gran escala de una mezcla es la mezcla de las grandes escalas: los pesos se recuperan de la gran escala
        pz = [campo(8, s) for s in range(4)]
        horas = np.array([0, 3, 6, 0, 9, 12, 15, 18])
        verdad = {"00utc": {"a": [0.6, 1.0, 0.0, 0.3], "b": [0.4, 0.0, 0.5, 0.0], "c": [0.0, 0.0, 0.5, 0.2], "d": [0.0, 0.0, 0.0, 0.5]},
                  "resto": {"a": [0.1, 0.2, 0.0, 0.0], "b": [0.0, 0.3, 0.7, 0.25], "c": [0.9, 0.5, 0.0, 0.25], "d": [0.0, 0.0, 0.3, 0.5]}}
        nombres = ["a", "b", "c", "d"]
        mezcla = b1.mezclar(pz, verdad, nombres, horas)
        pesos, res = b1.recuperar_pesos([[b1.gruesa(p, br) for p in pz] for br in (5, 7)],
                                        [b1.gruesa(mezcla, br) for br in (5, 7)], horas, nombres)
        for g in verdad:
            for n in nombres:
                np.testing.assert_allclose(pesos[g][n], verdad[g][n], atol=1e-5)
            self.assertLess(max(res[g]), 1e-3)


class TestArchivos(unittest.TestCase):
    def test_faltan(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            self.assertEqual(len(b1.faltan(d)), 2 + len(b1.REDES))
            (d / "mezcla.json").write_text("{}")
            np.savez(d / "lineal.npz", W=np.zeros(1))
            for n in b1.REDES:
                (d / "redes" / n).mkdir(parents=True)
                (d / "redes" / n / "pesos_s0.pt").write_bytes(b"x")
            self.assertEqual(b1.faltan(d), [])


@unittest.skipIf(torch is None, "sin torch")
class TestRed(unittest.TestCase):
    def guardar(self, carpeta: Path, cfg_extra: dict | None = None) -> dict:
        from hackathon.b1_red import B1Net
        cfg = {"width": 8, "dropout": 0.1, "bloque": 5, "gfs": True, "gfs_lags": [-3, 0, 3], "ruido": 2.0,
               "ruido_tipo": "gauss", "relieve": False, "refinador": False, **(cfg_extra or {})}
        torch.manual_seed(0)
        red = B1Net(cfg["width"], cfg["dropout"], cin=20, gdim=4)   # la cabeza arranca en cero: corrección nula
        carpeta.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": red.state_dict(), "cfg": cfg, "seed": 0,
                    "mu": torch.full((1, 4, 1, 1), 10.0), "sd": torch.full((1, 4, 1, 1), 2.0), "cin": 20, "gdim": 4,
                    "xi_mu": np.zeros(4, np.float32), "xi_sd": np.ones(4, np.float32)}, carpeta / "pesos_s0.pt")
        return cfg

    def datos(self, n=5):
        static = {"dem": np.linspace(2000, 5000, P).reshape(NR, NC), "wlat": np.linspace(-10.5, -8.0, NR),
                  "wlon": np.linspace(-78.2, -77.0, NC), "glat": np.linspace(-7.5, -11.5, 17), "glon": np.linspace(-79, -76, 13)}
        X = np.random.default_rng(0).normal(0, 1, (n, 17, 13, 4)).astype(np.float32)
        return X, pd.date_range("2025-06-01", periods=n, freq="h"), static

    def test_red_sin_entrenar_devuelve_la_gran_escala_interpolada(self):
        import torch.nn.functional as F
        from hackathon.b1_red import predecir_red
        with tempfile.TemporaryDirectory() as d:
            self.guardar(Path(d))
            X, t, st = self.datos()
            cg = b1.gruesa(campo(5), 5)
            out = predecir_red(d, cg, X, t, st, dev=torch.device("cpu"))
            esp = F.interpolate(torch.tensor(cg).permute(0, 3, 1, 2), size=(NR, NC), mode="bilinear", align_corners=False)
            esp[:, 0] = esp[:, 0].clamp(0, 100)
            np.testing.assert_allclose(out, esp.permute(0, 2, 3, 1).reshape(5, P, 4).numpy(), atol=1e-5)

    def test_rechaza_variantes_que_cambian_la_entrada(self):
        from hackathon.b1_red import predecir_red
        with tempfile.TemporaryDirectory() as d:
            self.guardar(Path(d), {"relieve": True})
            X, t, st = self.datos()
            with self.assertRaises(ValueError):
                predecir_red(d, b1.gruesa(campo(5), 5), X, t, st, dev=torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()
