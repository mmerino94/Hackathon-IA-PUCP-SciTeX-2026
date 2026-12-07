"""La voz del aviso: el índice cubre todas las piezas que puede pedir la página y cada archivo existe."""
import importlib.util
import json
import pathlib
import unittest

RAIZ = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("generar_audios", RAIZ / "scripts" / "generar_audios.py")
ga = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ga)


class TestAudios(unittest.TestCase):
    def setUp(self):
        self.indice = json.loads((ga.SALIDA / "indice.json").read_text(encoding="utf-8"))["piezas"]

    def test_todas_las_piezas_estan_y_existen(self):
        for p in ga.piezas():
            self.assertIn(p["texto"], self.indice)
            self.assertTrue((ga.SALIDA / self.indice[p["texto"]]).is_file(), p["texto"])

    def test_cubre_cada_combinacion_del_guion(self):
        horas = list(range(19, 24)) + list(range(0, 9))
        for z in ga.ZONAS.values():
            for q in ga.QUE.values():
                self.assertIn(f"Esta noche en {z} {q}.", self.indice)
        for h in horas:
            self.assertIn(f"Lo más frío, {ga.hora_hablada(h)}:", self.indice)
        for n in range(-15, 16):
            self.assertIn(f"{ga.grados_dichos(n)}.", self.indice)


if __name__ == "__main__":
    unittest.main()
