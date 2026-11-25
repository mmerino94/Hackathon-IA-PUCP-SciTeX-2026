"""B1 · grilla de la etapa 2 en red (para correr en una GPU). Cada variante entrena 3 semillas y predice para las dos
bases (23 libre y liviano encogido). Requiere artifacts/b1/etapa1_*.npz (en el repo).

Uso:   python scripts/b1_grilla.py            # todas
       python scripts/b1_grilla.py --solo b1_r0 b1_w64
       python scripts/b1_grilla.py --dry
Deja artifacts/models/<variante>_<base>/{oof,test,meta.json}. Subir esas carpetas al Drive.
"""
import argparse
import json
import os
import subprocess
import sys

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VARIANTES = {   # base: width 32, dropout 0.1, 30 épocas, ruido 0.5 (ya medido: +0.0022 sobre B1 lineal)
    "b1_r0": {"ruido": 0.0},
    "b1_r1": {"ruido": 1.0},
    "b1_w64": {"width": 64},
    "b1_e60": {"epochs": 60},
    "b1_w64_r1": {"width": 64, "ruido": 1.0},
}
ap = argparse.ArgumentParser()
ap.add_argument("--solo", nargs="*", default=None)
ap.add_argument("--dry", action="store_true")
a = ap.parse_args()
E1 = [os.path.join(RAIZ, "artifacts", "b1", f"etapa1_{b}.npz") for b in ("23_libre", "liviano_enc")]
for nombre, cfg in VARIANTES.items():
    if a.solo and nombre not in a.solo:
        continue
    cmd = [sys.executable, os.path.join(RAIZ, "scripts", "run_b1.py"), "--name", nombre, "--etapa1", *E1,
           "--cfg", json.dumps(cfg), "--seeds", "0", "1", "2"]
    print(f"== {nombre} · {cfg}", flush=True)
    if not a.dry:
        subprocess.run(cmd, check=True, cwd=RAIZ)
