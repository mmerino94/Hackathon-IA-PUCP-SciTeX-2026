"""Reentrena solo el ajuste final (con todo train) de las redes del ensamble liviano y guarda sus pesos.

Los pesos son los que usa el producto (regla 3: el producto usa los pesos de una de las 2 submissions finales).

Uso:   python scripts/pesos_finales.py                 # las 4 redes
       python scripts/pesos_finales.py --solo unet_v2  # solo algunas
       python scripts/pesos_finales.py --dry           # solo muestra los comandos

Deja artifacts/models/<nombre>/pesos_s<semilla>.pt y no toca oof.npy ni test.npy. Después se copian a motor/redes/<nombre>/.
Requiere artifacts/mos/B_k-1.npy (run_mos.py) y artifacts/mos/Brrr_k-1.npy (run_rrr_base.py).
"""
import argparse
import json
import os
import subprocess
import sys

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def cfg(archivo, **cambios):
    c = json.load(open(os.path.join(RAIZ, "experiments", "optuna", archivo)))["cfg"]
    c.update(cambios)
    return c


SEIS = [0, 1, 2, 3, 4, 5]
REDES = {   # nombre: (cfg, base, semillas), idénticos a los del registro que entran al ensamble liviano
    "unet_optuna_6s": (cfg("unet_best.json"), "", SEIS),
    "unet_brrr_6s": (cfg("unet_best.json"), "rrr", SEIS),
    "unet_opt30_cnn_6s": (cfg("unet_best.json", coarse="cnn"), "", SEIS),
    "unet_v2": (cfg("unet_v2_best.json"), "", [0, 1, 2]),
}

ap = argparse.ArgumentParser()
ap.add_argument("--solo", nargs="*", default=None)
ap.add_argument("--dry", action="store_true")
a = ap.parse_args()

for nombre, (c, base, semillas) in REDES.items():
    if a.solo and nombre not in a.solo:
        continue
    cmd = [sys.executable, os.path.join(RAIZ, "scripts", "run_nn.py"), "--name", nombre, "--cfg", json.dumps(c),
           "--seeds", *map(str, semillas), "--folds", "-1", "--save-weights", "--no-save"]
    if base:
        cmd += ["--base", base]
    print(f"== {nombre} · semillas {semillas}{' · base ' + base if base else ''}", flush=True)
    if a.dry:
        print("   " + " ".join(cmd[1:4] + cmd[6:]), flush=True)
        continue
    subprocess.run(cmd, check=True, cwd=RAIZ)
