"""Genera train/submission_notebook.ipynb (el notebook reproducible del entregable) sin ejecutarlo.
  python scripts/crear_notebook.py
"""
import os

import nbformat as nbf

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# SciTeX · Notebook de entrenamiento y submission final

Entrena desde cero, **solo con la data oficial de la competencia**, el modelo de nuestra submission final y escribe su
`submission.csv`. Es el mismo modelo que usa el producto (Qasa): **W70T sin B' + 0.6 %RH**, público **0.52739**.

| | |
|---|---|
| Submission final | `ens_W70T_sinBp_RH060.csv` (público 0.52739, CV honesto 0.52583) |
| Validación | 3 cortes temporales con origen móvil: 16–31 may, 1–15 jun y 16–30 jun 2024 (cada uno entrena solo con lo anterior) |
| Hardware | 1 GPU (corrido en una NVIDIA A10; en Kaggle, GPU T4 o P100) · ~10 h en total |
| Pesos | `artifacts/models/…` (registro), `motor/` y `artifacts/models/_e1fis_final/` dentro de la carpeta de trabajo |

**El modelo, en cuatro pasos**

1. **Base liviano (3 km):** ensamble convexo de MOS por píxel, regresión de rango reducido y 4 U-Net residuales
   (24 semillas en total), con un modelo de arranque aparte para las 00 UTC.
2. **Etapa 1, la gran escala (bloques de 15 y 21 km):** redes que leen el GFS de 17×13 en 11 horas (t − 12 … t + 6) con
   canales físicos (gradientes, divergencia, vorticidad, advección, déficit de presión de vapor) y predicen la gran
   escala y las bandas de altura (sobre y bajo la mediana de cada bloque), con el contraste valle–ladera. Se combinan
   con la gran escala de la base (α por variable). Dos familias: estandarización global (mitad A''') y por celda y
   hora (mitad A5).
3. **B1, la bajada a 3 km:** sobre cada gran escala, un ridge lineal (global, por hora y temporal t − 3, t, t + 3), un
   ridge de bandas, un ridge secuencial (bandas + contraste de valle) y U-Net con el GFS (6 semillas por bloque).
4. **Mezcla final:** cada mitad es una mezcla convexa por variable de 11 piezas (00 UTC aparte);
   `W70 = 0.7·A''' + 0.3·A5`, menos el sesgo de T de cada hora (W70T), y RH + 0.6 recortada a [0, 100].

**Reproducibilidad.** Las semillas están fijadas en cada script (las redes usan las semillas 0–7 según el paso). Los
cortes y los hiperparámetros son los de la submission (`experiments/optuna/*.json`). Las redes en otra GPU varían en el
cuarto decimal, así que el puntaje reproducido puede diferir en ~±0.0005 del subido. Cada paso guarda su log; si el
notebook se corta, al volver a correrlo salta los pasos terminados.

**Cómo correrlo**
- *Local o Colab:* clona el repo del equipo, baja la data de Kaggle a `data/` (`train.npz`, `test.npz`, `static.npz`,
  `sample_submission.csv`) y corre el notebook desde `train/`.
- *Kaggle:* agrega la data de la competencia como entrada y activa la GPU. Si el repo no está al lado, el notebook lo
  clona de GitHub.
""")

code(r"""
import os, sys, re, json, time, glob, shutil, subprocess
from pathlib import Path

PRUEBA = os.environ.get("SCITEX_PRUEBA") == "1"     # prueba rápida de la cadena: 1 época y 1 semilla por paso
REPO_URL = "https://github.com/mmerino94/Hackathon-IA-PUCP-SciTeX-2026.git"

# Raíz del repo (este notebook vive en train/); si no está, se clona.
REPO = next((p for p in (Path.cwd().parent, Path.cwd()) if (p / "src" / "hackathon").is_dir()), None)
if REPO is None:
    REPO = Path("repo_scitex").resolve()
    if not REPO.exists():
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(REPO)], check=True)
# Carpeta de trabajo aparte: el entrenamiento escribe ahí sus artefactos y no toca motor/ ni artifacts/ del repo.
TRABAJO = Path(os.environ.get("SCITEX_TRABAJO", REPO / "trabajo_notebook")).absolute()
for sub in ("src", "scripts", "experiments/optuna"):
    if not (TRABAJO / sub).exists():
        shutil.copytree(REPO / sub, TRABAJO / sub, ignore=shutil.ignore_patterns("__pycache__", "*.ipynb"))
(TRABAJO / "motor").mkdir(parents=True, exist_ok=True)
shutil.copy2(REPO / "motor" / "static.npz", TRABAJO / "motor" / "static.npz")
(TRABAJO / "logs").mkdir(exist_ok=True)

# Data oficial: data/ del repo o la entrada de Kaggle
OFICIAL = ["train.npz", "test.npz", "static.npz", "sample_submission.csv"]
def buscar(nombre):
    for c in [REPO / "data" / nombre, *map(Path, glob.glob(f"/kaggle/input/**/{nombre}", recursive=True))]:
        if c.exists():
            return c.resolve()
    raise FileNotFoundError(f"falta {nombre}: bájalo de Kaggle a data/")
(TRABAJO / "data").mkdir(exist_ok=True)
for f in OFICIAL:
    dst = TRABAJO / "data" / f
    if not dst.exists():
        os.symlink(buscar(f), dst)

import torch, numpy, pandas, scipy, optuna
print(f"repo {REPO}\ntrabajo {TRABAJO}\nprueba rápida: {PRUEBA}")
print(f"python {sys.version.split()[0]} · torch {torch.__version__} · numpy {numpy.__version__} · pandas {pandas.__version__} · "
      f"scipy {scipy.__version__} · optuna {optuna.__version__}")
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no hay (en CPU tardaría días)")
""")

code(r"""
CLAVE = re.compile(r"CV|cortes|corte \d+ \(promedio|TOTAL|listo|guardad|exportado|α|diferencia|score|base liviano|mitad|W70|→|ok", re.I)

def paso(nombre, args, salidas, env=None):
    # Corre un script del repo dentro de la carpeta de trabajo y guarda su log. Si sus salidas ya existen
    # (el notebook se cortó y se volvió a correr), no lo repite y muestra el log guardado.
    log = TRABAJO / "logs" / f"{nombre}.log"
    if all((TRABAJO / s).exists() for s in salidas) and log.exists():
        lineas = log.read_text().splitlines(); print(f"[{nombre}] ya estaba hecho (log guardado):")
    else:
        t0 = time.time(); e = dict(os.environ, PYTHONHASHSEED="0", **(env or {}))
        if PRUEBA:
            e["SCITEX_EPOCAS"] = "1"
        with open(log, "w") as f:
            p = subprocess.Popen([sys.executable, *args], cwd=TRABAJO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=e)
            for linea in p.stdout:
                f.write(linea); f.flush()
            p.wait()
            f.write(f"\n[{nombre}] {(time.time() - t0) / 60:.1f} min\n")
        lineas = log.read_text().splitlines()
        if p.returncode:
            print("\n".join(lineas[-40:])); raise RuntimeError(f"falló el paso {nombre}")
        faltan = [s for s in salidas if not (TRABAJO / s).exists()]
        assert not faltan, f"{nombre}: no se generó {faltan}"
    clave = [l for l in lineas if CLAVE.search(l)]
    print("\n".join(clave[-25:] if len(clave) > 25 else clave)); print(lineas[-1])

S = lambda *s: [str(x) for x in (s[:1] if PRUEBA else s)]     # semillas (en la prueba rápida, solo la primera)
R = "artifacts/models"; B1 = "artifacts/b1"; FIN = "artifacts/models/_e1fis_final"
""")

md(r"""
## 1. Base liviano

Piezas de la base, cada una en los 3 cortes (OOF) y en un ajuste final con todo el train (test):
MOS por píxel y baselines; modelo de arranque de las 00 UTC; regresión de rango reducido (hiperparámetros de
`experiments/optuna/rrr_best_r2.json`) y su base cruzada para las redes; 4 U-Net residuales (hiperparámetros de
`experiments/optuna/unet_best.json` y `unet_v2_best.json`) con los pesos del ajuste final guardados.
""")
code(r"""
paso("mos", ["scripts/run_mos.py"], [f"{R}/mos_full/test.npy", f"{R}/gfs_interp/test.npy", "artifacts/mos/B_k-1.npy"])
paso("init00", ["scripts/run_init00.py"], [f"{R}/init00/test.npy"])
paso("rrr_opt2", ["scripts/optuna_rrr.py", "--trials", "1"], [f"{R}/rrr_opt2/test.npy"], env={"RRR_NAME": "rrr_opt2", "RRR_FIXED": "{}"})
paso("rrr_base", ["scripts/run_rrr_base.py"], ["artifacts/mos/Brrr_k-1.npy"])
""")
code(r"""
CFG = json.load(open(TRABAJO / "experiments/optuna/unet_best.json"))["cfg"]
CFG_V2 = json.load(open(TRABAJO / "experiments/optuna/unet_v2_best.json"))["cfg"]
redes = {"unet_optuna_6s": (CFG, S(0, 1, 2, 3, 4, 5), []),
         "unet_opt30_cnn_6s": (dict(CFG, coarse="cnn"), S(0, 1, 2, 3, 4, 5), []),
         "unet_brrr_6s": (CFG, S(0, 1, 2, 3, 4, 5), ["--base", "rrr"]),
         "unet_v2": (CFG_V2, S(0, 1, 2), [])}
for n, (cfg, sem, extra) in redes.items():
    paso(n, ["scripts/run_nn.py", "--name", n, "--cfg", json.dumps(cfg), "--seeds", *sem, "--save-weights", *extra],
         [f"{R}/{n}/test.npy", f"{R}/{n}/pesos_s{sem[0]}.pt"])
""")
code(r"""
# Motor del producto (coeficientes de MOS, rango reducido e init00) y base liviano: OOF honesto y test desde el motor
paso("motor", ["scripts/exportar_motor.py"], ["motor/base.npz"])
paso("base_liviano", ["scripts/base_liviano.py"], [f"{B1}/base_liviano_enc_oof.npy", f"{B1}/base_final_liviano_enc_test.npy",
     f"{B1}/etapa1_final_liviano_enc.npz", f"{B1}/etapa1_final_liviano_enc_b7.npz", "motor/ensamble.json"])
""")

md(r"""
## 2. Etapa 1: la gran escala

Primero la red de A' (5 semillas) combinada con la gran escala de la base (`mixdp`). Después las redes con canales
físicos (8 semillas cada una): `fisz` / `fiszm` / `fiszv` con estandarización global y `fisb` / `fisbm` / `fisbv` por
celda y hora; las `m` predicen además las bandas de altura y los contrastes, y las `v` el contraste de valle.
Cada una se combina con `mixdp` por variable (α honesto por corte para el OOF, global para el test).
""")
code(r"""
paso("etapa1_dp", ["scripts/run_etapa1.py", "--nombre", "dp", "--cfg", json.dumps({"width": 96, "dropout": 0.25, "wd": 0.01, "epochs": 40, "ruido_x": 0.2}),
                   "--seeds", *S(0, 1, 2, 3, 4)], [f"{B1}/etapa1_dp.npz", f"{B1}/etapa1_dp_b7.npz", f"{B1}/etapa1_dp_pesos_s0.pt"])
paso("mixdp", ["scripts/etapa1_combinar.py", "--nombre", "mixdp", "--piezas", "etapa1_final_liviano_enc", "etapa1_dp"],
     [f"{B1}/etapa1_mixdp.npz", f"{B1}/etapa1_mixdp_b7.npz", f"{B1}/etapa1_mixdp_pesos.json"])
""")
code(r"""
OCHO = S(0, 1, 2, 3, 4, 5, 6, 7)
paso("e1_fisz", ["scripts/etapa1_fisica.py", "--final", "k_suave3", "--nombre", "fisz", "--seeds", *OCHO], [f"{FIN}/etapa1_fisz.npz"])
paso("e1_fisb", ["scripts/etapa1_fisica.py", "--final", "c_anom_sh2", "--nombre", "fisb", "--seeds", *OCHO], [f"{FIN}/etapa1_fisb.npz"])
for nombre, variante, sem in (("fiszm", "bm3", OCHO), ("fisbm", "bm5", OCHO),
                              ("fiszva", "bmv3", S(0, 1, 2, 3)), ("fiszvb", "bmv3", S(4, 5, 6, 7)),
                              ("fisbva", "bmv5", S(0, 1, 2, 3)), ("fisbvb", "bmv5", S(4, 5, 6, 7))):
    paso(f"e1_{nombre}", ["scripts/etapa1_bandas_final.py", "--variante", variante, "--nombre", nombre, "--seeds", *sem],
         [f"{FIN}/etapa1_{nombre}_bandas.npz"])
""")
code(r"""
paso("mixfisz", ["scripts/combinar_fis.py", "--redes", "fisz", "--nombre", "mixfisz"], [f"{FIN}/etapa1_mixfisz.npz"])
paso("mixfisb", ["scripts/combinar_fis.py", "--redes", "fisb", "--nombre", "mixfisb"], [f"{FIN}/etapa1_mixfisb.npz"])
paso("mixfisbm_zm", ["scripts/combinar_bm.py"], [f"{FIN}/etapa1_mixfisbm.npz", f"{FIN}/etapa1_mixfiszm.npz"])
for g in ("mixfisz", "mixfisb", "mixfiszm", "mixfisbm"):      # las U-Net de B1 y el ensamblado leen la gran escala de artifacts/b1
    for suf in ("", "_b7"):
        shutil.copy2(TRABAJO / FIN / f"etapa1_{g}{suf}.npz", TRABAJO / B1 / f"etapa1_{g}{suf}.npz")
print("grandes escalas copiadas a", B1)
""")

md(r"""
## 3. B1: U-Net de la bajada a 3 km

16 corridas: 4 familias (`b1fz` sobre mixfisz, `b1fzn` sobre mixfiszm con las bandas de fiszm, `b1fb` sobre mixfisb,
`b1fbn` sobre mixfisbm con las bandas de fisbm) × bloques de 15 y 21 km × semillas 0–2 y 3–5. Cada corrida entrena en
los 3 cortes y en todo el train, y guarda los pesos del ajuste final.
""")
code(r"""
for pr, gran, bandas in (("b1fz", "mixfisz", None), ("b1fzn", "mixfiszm", "fiszm"), ("b1fb", "mixfisb", None), ("b1fbn", "mixfisbm", "fisbm")):
    for bloque, suf in ((5, ""), (7, "_b7")):
        for tanda, sem in (("", S(0, 1, 2)), ("_s345", S(3, 4, 5))):
            nombre = f"{pr}_r2{suf}{tanda}"
            cfg = {"gfs": True, "ruido": 2.0, **({"bloque": 7} if bloque == 7 else {}), **({"bandas_cg": bandas} if bandas else {})}
            paso(nombre, ["scripts/run_b1.py", "--name", nombre, "--etapa1", f"{B1}/etapa1_{gran}{suf}.npz", "--cfg", json.dumps(cfg),
                          "--seeds", *sem, "--save-weights"], [f"{R}/{nombre}_{gran}/test.npy", f"{R}/{nombre}/pesos_s{sem[0]}.pt"])
""")

md(r"""
## 4. Ensamblado final y `submission.csv`

`scripts/armar_w70t.py`: las piezas lineales (ridge desde la gran escala verdadera del train), las bandas combinadas,
las dos mitades (mezclas convexas por variable con 00 UTC aparte), W70, el sesgo de T por hora y el nivel de RH.
Todo lo que se ajusta tiene su versión honesta por corte: el CV que imprime es fuera de muestra.
""")
code(r"""
SALIDA = Path("submission.csv").resolve()      # junto a este notebook (train/)
paso("armar", ["scripts/armar_w70t.py", "--salida", str(SALIDA), "--parametros", "artifacts/w70t_parametros.json",
               "--oof", "artifacts/oof_honesto_w70t.npy"], ["artifacts/w70t_parametros.json"])
import pandas as pd
sub = pd.read_csv(SALIDA)
print(sub.shape, sub.columns.tolist()); print(sub.describe().loc[["mean", "min", "max"]].round(3))
""")
code(r"""
# Pesos que deja el entrenamiento (los que carga el producto: src/hackathon/w70t.py y motor/)
tam = lambda p: sum(f.stat().st_size for f in Path(p).rglob("*") if f.is_file()) / 1e6
pesos = sorted(TRABAJO.glob("artifacts/**/pesos_s*.pt")) + sorted(TRABAJO.glob("artifacts/**/etapa1_*_pesos_s*.pt")) + sorted(TRABAJO.glob("motor/redes/*/pesos_s*.pt"))
print(f"{len(set(pesos))} archivos de pesos · motor/ {tam(TRABAJO / 'motor'):.0f} MB · etapa 1 {tam(TRABAJO / FIN):.0f} MB")
print(f"submission: {SALIDA}")
""")

nb["cells"] = C
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
dest = os.path.join(RAIZ, "train", "submission_notebook.ipynb")
nbf.write(nb, dest)
print("→", dest, f"({len(C)} celdas)")
