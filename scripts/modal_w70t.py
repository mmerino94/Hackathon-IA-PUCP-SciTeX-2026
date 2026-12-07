"""Lanzador de Modal (CPU) para el paquete del modelo del producto (W70T sin B' + 0.6 %RH).

Como modal_b1.py --script, pero la imagen lleva también motor/ completo (la base liviano de la app).
  .venv/bin/python -m modal run scripts/modal_w70t.py --script verificar_w70t.py
"""
import os
import subprocess

import modal

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REM = "/root/repo"
imagen = (modal.Image.debian_slim(python_version="3.11").pip_install("torch==2.15.0", "numpy==2.4.6", "pandas==3.1.1", "scipy==1.17.1")
          .add_local_dir(os.path.join(RAIZ, "src"), f"{REM}/src", ignore=["**/__pycache__"])
          .add_local_dir(os.path.join(RAIZ, "scripts"), f"{REM}/scripts", ignore=["**/__pycache__", "*.ipynb"])
          .add_local_dir(os.path.join(RAIZ, "motor"), f"{REM}/motor"))
datos = modal.Volume.from_name("scitex-datos")
salidas = modal.Volume.from_name("scitex-salidas")
app = modal.App("scitex-w70t", image=imagen)


@app.function(cpu=8.0, memory=32768, timeout=2 * 3600, volumes={f"{REM}/data": datos, f"{REM}/artifacts/models": salidas})
def cpu(script: str):
    partes = script.split()
    r = subprocess.run(["python", f"{REM}/scripts/{partes[0]}", *partes[1:]], cwd=REM, capture_output=True, text=True)
    salidas.commit()
    return r.stdout[-20000:] + (("\n" + r.stderr[-4000:]) if r.returncode else "")


@app.local_entrypoint()
def main(script: str):
    print(cpu.remote(script))
