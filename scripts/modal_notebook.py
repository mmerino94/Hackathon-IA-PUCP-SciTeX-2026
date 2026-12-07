"""Ejecuta train/submission_notebook.ipynb de principio a fin en una GPU A10 de Modal y guarda el notebook con sus salidas.

  .venv/bin/python -m modal run --detach scripts/modal_notebook.py --modo prueba     # 1 época y 1 semilla (revisa la cadena)
  .venv/bin/python -m modal run --detach scripts/modal_notebook.py --modo completo   # el entrenamiento real (~10 h)
Más robusto (no depende de la conexión de la Mac): desplegar y lanzar con spawn
  .venv/bin/python -m modal deploy scripts/modal_notebook.py
  .venv/bin/python -c "import modal; print(modal.Function.from_name('scitex-notebook', 'ejecutar').spawn('completo').object_id)"
La carpeta de trabajo queda en el volumen scitex-notebook (/<modo>/): si se corta, al relanzar salta los pasos hechos.
Bajar el resultado: .venv/bin/python -m modal volume get scitex-notebook completo/submission_notebook.ipynb train/
"""
import os
import shutil
import threading
import time

import modal

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REM = "/root/repo"
imagen = (modal.Image.debian_slim(python_version="3.11")
          .pip_install("torch==2.15.0", "numpy==2.4.6", "pandas==3.1.1", "scipy==1.17.1", "optuna==5.1.0",
                       "nbformat==5.11.1", "nbclient==0.11.0", "ipykernel==7.4.0")
          .add_local_dir(os.path.join(RAIZ, "src"), f"{REM}/src", ignore=["**/__pycache__"])
          .add_local_dir(os.path.join(RAIZ, "scripts"), f"{REM}/scripts", ignore=["**/__pycache__", "*.ipynb"])
          .add_local_dir(os.path.join(RAIZ, "experiments", "optuna"), f"{REM}/experiments/optuna")
          .add_local_file(os.path.join(RAIZ, "motor", "static.npz"), f"{REM}/motor/static.npz")
          .add_local_file(os.path.join(RAIZ, "train", "submission_notebook.ipynb"), f"{REM}/train/submission_notebook.ipynb"))
datos = modal.Volume.from_name("scitex-datos")
trabajo = modal.Volume.from_name("scitex-notebook", create_if_missing=True)
app = modal.App("scitex-notebook", image=imagen)


@app.function(gpu="A10", timeout=24 * 3600, retries=1, volumes={f"{REM}/data": datos, "/root/trabajo": trabajo})
def ejecutar(modo: str):
    import nbformat
    from nbclient import NotebookClient
    dest = f"/root/trabajo/{modo}"; os.makedirs(dest, exist_ok=True)
    os.environ["SCITEX_TRABAJO"] = dest
    if modo == "prueba":
        os.environ["SCITEX_PRUEBA"] = "1"
    vivo = {"si": True}

    def guardar():   # el volumen se confirma cada 5 min: si algo se corta, los pasos terminados quedan
        while vivo["si"]:
            time.sleep(300)
            try:
                trabajo.commit()
            except Exception as e:  # noqa: BLE001
                print("commit:", e, flush=True)
    threading.Thread(target=guardar, daemon=True).start()
    nb = nbformat.read(f"{REM}/train/submission_notebook.ipynb", 4)
    t0 = time.time(); err = None
    try:
        NotebookClient(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": f"{REM}/train"}}).execute()
    except Exception as e:  # noqa: BLE001
        err = e
    finally:
        nbformat.write(nb, f"{dest}/submission_notebook.ipynb")
        if os.path.exists(f"{REM}/train/submission.csv"):
            shutil.copy2(f"{REM}/train/submission.csv", f"{dest}/submission.csv")
        vivo["si"] = False; trabajo.commit()
    msg = f"[{modo}] {(time.time() - t0) / 3600:.2f} h · " + ("OK" if err is None else f"ERROR: {type(err).__name__}: {str(err)[-3000:]}")
    print(msg, flush=True)
    return msg


@app.local_entrypoint()
def main(modo: str = "prueba"):
    print(ejecutar.remote(modo))
