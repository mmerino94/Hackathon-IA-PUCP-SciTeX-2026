"""Lanzador de Modal para B1: cada variante de scripts/run_b1.py corre en su propia GPU, todas en paralelo.

Una sola vez (sube los datos de la competencia a un volumen privado):
  .venv/bin/python -m modal volume create scitex-datos
  .venv/bin/python -m modal volume put scitex-datos data/train.npz /train.npz   (ídem test.npz y static.npz)
Correr una tanda:
  .venv/bin/python -m modal run --detach scripts/modal_b1.py --tanda 1
Bajar resultados (quedan en el volumen scitex-salidas, una carpeta por variante y base):
  .venv/bin/python -m modal volume get scitex-salidas <carpeta> artifacts/models/
"""
import json
import os
import subprocess

import modal

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REM = "/root/repo"

imagen = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.15.0", "numpy==2.4.6", "pandas==3.1.1", "scipy==1.17.1")
    .add_local_dir(os.path.join(RAIZ, "src"), f"{REM}/src", ignore=["**/__pycache__"])
    .add_local_dir(os.path.join(RAIZ, "scripts"), f"{REM}/scripts", ignore=["**/__pycache__", "*.ipynb"])
    .add_local_file(os.path.join(RAIZ, "motor", "static.npz"), f"{REM}/motor/static.npz")
    .add_local_dir(os.path.join(RAIZ, "artifacts", "b1"), f"{REM}/artifacts/b1", ignore=["*.json"])
)
datos = modal.Volume.from_name("scitex-datos", create_if_missing=True)
salidas = modal.Volume.from_name("scitex-salidas", create_if_missing=True)
app = modal.App("scitex-b1", image=imagen)

E1 = {("orig", 5): ["etapa1_23_libre.npz", "etapa1_liviano_enc.npz"],
      ("orig", 7): ["etapa1_23_libre_b7.npz", "etapa1_liviano_enc_b7.npz"],
      # B1 iterado: la etapa 1 es la mezcla ya mejorada (base + B1 lineal + r2 + r2_b7)
      ("iter", 5): ["etapa1_iter_23_libre.npz", "etapa1_iter_liviano_enc.npz"],
      ("iter", 7): ["etapa1_iter_23_libre_b7.npz", "etapa1_iter_liviano_enc_b7.npz"],
      # reentreno final del modelo del producto (liviano): base recalculada con los pesos guardados
      ("final", 5): ["etapa1_final_liviano_enc.npz"], ("final", 7): ["etapa1_final_liviano_enc_b7.npz"],
      ("final_iter", 5): ["etapa1_final_iter_liviano_enc.npz"], ("final_iter", 7): ["etapa1_final_iter_liviano_enc_b7.npz"]}
TANDAS = {
    # tanda 1: afinar la red que ya funciona (base: ancho 32, ruido 0.5, 30 épocas, bloque 5, sin GFS)
    "1": {"b1_r0": {"ruido": 0.0}, "b1_r1": {"ruido": 1.0}, "b1_w64": {"width": 64}, "b1_e60": {"epochs": 60},
          "b1_w64_r1": {"width": 64, "ruido": 1.0}},
    # tanda 2: lo nuevo: gran escala a 21 km y GFS como entrada extra
    "2": {"b1_b7": {"bloque": 7}, "b1_gfs": {"gfs": True}, "b1_b7_gfs": {"bloque": 7, "gfs": True},
          "b1_gfs_w64": {"gfs": True, "width": 64}, "b1_gfs_r1": {"gfs": True, "ruido": 1.0}},
    # tanda 3: seguir la dirección ganadora (GFS + ruido); "_semillas" fija las semillas de esa variante
    "3": {"b1_gfs_r15": {"gfs": True, "ruido": 1.5}, "b1_gfs_r2": {"gfs": True, "ruido": 2.0},
          "b1_gfs6_r1": {"gfs": True, "ruido": 1.0, "gfs_lags": [-6, -3, 0, 3, 6]},
          "b1_gfs_r1_b7": {"gfs": True, "ruido": 1.0, "bloque": 7},
          "b1_gfs_r1_s34": {"gfs": True, "ruido": 1.0, "_semillas": [3, 4]}},
    # tanda 4: el ruido seguía subiendo (1 → 1.5 → 2): buscar el óptimo, también con bloques de 21 km
    "4": {"b1_gfs_r3": {"gfs": True, "ruido": 3.0}, "b1_gfs_r4": {"gfs": True, "ruido": 4.0},
          "b1_gfs_r6": {"gfs": True, "ruido": 6.0}, "b1_gfs_r2_b7": {"gfs": True, "ruido": 2.0, "bloque": 7},
          "b1_gfs_r3_b7": {"gfs": True, "ruido": 3.0, "bloque": 7}},
    # tanda 5: P1 ruido realista (errores reales de la etapa 1) y P3 relieve más rico
    "5": {"b1_boot_r1": {"gfs": True, "ruido_tipo": "bootstrap", "ruido": 1.0},
          "b1_boot_r15": {"gfs": True, "ruido_tipo": "bootstrap", "ruido": 1.5},
          "b1_boot_r2": {"gfs": True, "ruido_tipo": "bootstrap", "ruido": 2.0},
          "b1_rel_r2": {"gfs": True, "ruido": 2.0, "relieve": True},
          "b1_boot_rel_r15": {"gfs": True, "ruido_tipo": "bootstrap", "ruido": 1.5, "relieve": True},
          "b1_boot_r15_b7": {"gfs": True, "ruido_tipo": "bootstrap", "ruido": 1.5, "bloque": 7}},
    # tanda 6: P2 refinador a 3 km (entrada = pronóstico completo de la base)
    "6": {"b1_ref_r05": {"gfs": True, "refinador": True, "ruido_tipo": "bootstrap", "ruido": 0.5},
          "b1_ref_r1": {"gfs": True, "refinador": True, "ruido_tipo": "bootstrap", "ruido": 1.0},
          "b1_ref_r15": {"gfs": True, "refinador": True, "ruido_tipo": "bootstrap", "ruido": 1.5},
          "b1_ref_r1_rel": {"gfs": True, "refinador": True, "ruido_tipo": "bootstrap", "ruido": 1.0, "relieve": True}},
    # tanda 7: B1 iterado, especialista en viento, ajuste fino alrededor del óptimo y más semillas
    "7": {"b1_it_r2": {"gfs": True, "ruido": 2.0, "_etapa1": "iter"},
          "b1_it_r2_b7": {"gfs": True, "ruido": 2.0, "bloque": 7, "_etapa1": "iter"},
          "b1_viento_r2": {"gfs": True, "ruido": 2.0, "pesos_var": [0, 0, 1, 1]},
          "b1_viento_r2_b7": {"gfs": True, "ruido": 2.0, "bloque": 7, "pesos_var": [0, 0, 1, 1]},
          "b1_gfs_r175": {"gfs": True, "ruido": 1.75}, "b1_gfs_r25": {"gfs": True, "ruido": 2.5},
          "b1_gfs_r2_d2": {"gfs": True, "ruido": 2.0, "dropout": 0.2},
          "b1_gfs_r2_lr1": {"gfs": True, "ruido": 2.0, "lr": 1e-3, "epochs": 40},
          "b1_gfs_r2_s345": {"gfs": True, "ruido": 2.0, "_semillas": [3, 4, 5]},
          "b1_gfs_r2_b7_s345": {"gfs": True, "ruido": 2.0, "bloque": 7, "_semillas": [3, 4, 5]}},
    # tanda 8: ideas de la literatura (relieve según la dirección del viento, forzamiento solar, estabilidad)
    "8": {"b1_vdir": {"gfs": True, "ruido": 2.0, "viento_dir": True},
          "b1_sol": {"gfs": True, "ruido": 2.0, "solar": True},
          "b1_est": {"gfs": True, "ruido": 2.0, "estab": True},
          "b1_fis": {"gfs": True, "ruido": 2.0, "viento_dir": True, "solar": True, "estab": True},
          "b1_vdir_est": {"gfs": True, "ruido": 2.0, "viento_dir": True, "estab": True},
          "b1_fis_r15": {"gfs": True, "ruido": 1.5, "viento_dir": True, "solar": True, "estab": True},
          "b1_vdir_b7": {"gfs": True, "ruido": 2.0, "bloque": 7, "viento_dir": True},
          "b1_fis_b7": {"gfs": True, "ruido": 2.0, "bloque": 7, "viento_dir": True, "solar": True, "estab": True}},
    # reentreno final (todo train, pesos guardados) del modelo del producto: fase 1 (redes de ruido 2) y fase 2 (iteradas)
    "final1": {"fin_r2": {"gfs": True, "ruido": 2.0, "_etapa1": "final", "_final": True, "_semillas": [0, 1, 2, 3, 4, 5]},
               "fin_r2_b7": {"gfs": True, "ruido": 2.0, "bloque": 7, "_etapa1": "final", "_final": True, "_semillas": [0, 1, 2, 3, 4, 5]}},
    "final2": {"fin_it_r2": {"gfs": True, "ruido": 2.0, "_etapa1": "final_iter", "_final": True, "_semillas": [0, 1, 2]},
               "fin_it_r2_b7": {"gfs": True, "ruido": 2.0, "bloque": 7, "_etapa1": "final_iter", "_final": True, "_semillas": [0, 1, 2]}},
    # tanda 9: corrección de B1 de los expertos (error de medición): σ por hora, error de Berkson, nivel de ruido como entrada
    "9": {"b1_v1_hora": {"gfs": True, "ruido": 2.0, "sigma_hora": True},
          "b1_v1_hora15": {"gfs": True, "ruido": 1.5, "sigma_hora": True},
          "b1_v2_berk1": {"gfs": True, "ruido": 1.0, "sigma_hora": True, "ruido_tipo": "berkson"},
          "b1_v2_berk15": {"gfs": True, "ruido": 1.5, "sigma_hora": True, "ruido_tipo": "berkson"},
          "b1_v3_berk_niv": {"gfs": True, "sigma_hora": True, "ruido_tipo": "berkson", "nivel_entrada": True},
          "b1_v4_berkboot_niv": {"gfs": True, "sigma_hora": True, "ruido_tipo": "berkson_boot", "nivel_entrada": True},
          "b1_v5_gaussboot_niv": {"gfs": True, "sigma_hora": True, "ruido_tipo": "gauss_boot", "nivel_entrada": True},
          "b1_v3_berk_niv_b7": {"gfs": True, "bloque": 7, "sigma_hora": True, "ruido_tipo": "berkson", "nivel_entrada": True}},
}


@app.function(cpu=8.0, memory=32768, timeout=2 * 3600, volumes={f"{REM}/data": datos, f"{REM}/artifacts/models": salidas})
def cpu(script: str):
    """Corre un script de análisis (CPU) con los datos y los modelos del volumen; devuelve su salida."""
    r = subprocess.run(["python", f"{REM}/scripts/{script}"], cwd=REM, capture_output=True, text=True)
    salidas.commit()
    return r.stdout[-20000:] + (("\n" + r.stderr[-3000:]) if r.returncode else "")


@app.function(gpu="A10", timeout=3 * 3600, volumes={f"{REM}/data": datos, f"{REM}/artifacts/models": salidas})
def correr(nombre: str, cfg: dict, semillas: list[int]):
    cfg = dict(cfg); semillas = cfg.pop("_semillas", semillas); tipo = cfg.pop("_etapa1", "orig")
    extra = ["--folds", "-1", "--save-weights"] if cfg.pop("_final", False) else []
    e1 = [f"{REM}/artifacts/b1/{f}" for f in E1[(tipo, cfg.get("bloque", 5))]]
    cmd = ["python", f"{REM}/scripts/run_b1.py", "--name", nombre, "--etapa1", *e1, "--cfg", json.dumps(cfg),
           "--seeds", *map(str, semillas), *extra]
    r = subprocess.run(cmd, cwd=REM, capture_output=True, text=True)
    salidas.commit()
    clave = [l for l in r.stdout.splitlines() if "CV oficial" in l or "listo en" in l or "época 01" in l or "test final" in l]
    return nombre, r.returncode, "\n".join(clave) + (("\n" + r.stderr[-1500:]) if r.returncode else "")


@app.local_entrypoint()
def main(tanda: str = "1", semillas: str = "0,1,2", script: str = ""):
    if script:   # análisis en CPU dentro de Modal
        print(cpu.remote(script), flush=True)
        return
    sem = [int(x) for x in semillas.split(",")]
    variantes = {}
    for t in (tanda.split(",") if tanda != "todas" else list(TANDAS)):
        variantes.update(TANDAS[t])
    print(f"Lanzando {len(variantes)} variantes en paralelo: {list(variantes)} · semillas {sem}", flush=True)
    for nombre, rc, txt in correr.starmap([(n, c, sem) for n, c in variantes.items()], order_outputs=False):
        print(f"== {nombre} (código {rc})\n{txt}", flush=True)
