"""Kernel de Kaggle `hackathon-pucp-etapa1-profunda` (26 nov, GPU T4, 134 min): etapa 1 profunda (red que predice solo la gran escala) + B1 sobre la gran escala combinada.

1) run_etapa1.py: 5 semillas × (3 cortes + ajuste final), bloques 5×5 y 7×7; combina por variable con la etapa 1 del
   producto (etapa1_final_liviano_enc) → etapa1_mixdp(.npz, _b7.npz). Guarda los pesos del ajuste final.
2) run_b1.py (ruido 2 + GFS, la receta de la final) sobre etapa1_mixdp, bloques 5 y 7, semillas 0-5, con pesos guardados.
El código entra como dataset privado aplanado (MANIFEST_SCITEX.json: nombre plano → ruta en el repo).
Localmente las salidas se renombraron: redes → artifacts/models/b1_gfs_r2*_mixdp (oof/test) y *_kaggle_pesos (pesos);
pesos de la etapa 1 → artifacts/models/etapa1_dp/.
"""
import glob, json, os, shutil, subprocess, time

man_path = glob.glob("/kaggle/input/**/MANIFEST_SCITEX.json", recursive=True)[0]
src_dir = os.path.dirname(man_path)
REPO = "/kaggle/working/repo"
for flat, rel in json.load(open(man_path)).items():
    os.makedirs(os.path.dirname(os.path.join(REPO, rel)), exist_ok=True)
    shutil.copy(os.path.join(src_dir, flat), os.path.join(REPO, rel))
os.chdir(REPO)
subprocess.run("nvidia-smi -L || true", shell=True)
E1 = {"width": 96, "dropout": 0.25, "wd": 0.01, "epochs": 40, "ruido_x": 0.2}
R2, R2B7 = {"gfs": True, "ruido": 2.0}, {"gfs": True, "ruido": 2.0, "bloque": 7}
B5, B7 = "artifacts/b1/etapa1_mixdp.npz", "artifacts/b1/etapa1_mixdp_b7.npz"
STEPS = [
    ["python", "scripts/run_etapa1.py", "--nombre", "dp", "--seeds", "0", "1", "2", "3", "4", "--cfg", json.dumps(E1)],
    ["python", "scripts/run_b1.py", "--name", "b1_gfs_r2", "--etapa1", B5, "--cfg", json.dumps(R2), "--seeds", "0", "1", "2", "--save-weights"],
    ["python", "scripts/run_b1.py", "--name", "b1_gfs_r2_b7", "--etapa1", B7, "--cfg", json.dumps(R2B7), "--seeds", "0", "1", "2", "--save-weights"],
    ["python", "scripts/run_b1.py", "--name", "b1_gfs_r2_s345", "--etapa1", B5, "--cfg", json.dumps(R2), "--seeds", "3", "4", "5", "--save-weights"],
    ["python", "scripts/run_b1.py", "--name", "b1_gfs_r2_b7_s345", "--etapa1", B7, "--cfg", json.dumps(R2B7), "--seeds", "3", "4", "5", "--save-weights"],
]
out = "/kaggle/working/out"
os.makedirs(os.path.join(out, "b1"), exist_ok=True)
for s in STEPS:
    print(f"\n=== {' '.join(s[:4])}", flush=True); t = time.time()
    r = subprocess.run(s)
    print(f"=== fin ({(time.time() - t) / 60:.1f} min, código {r.returncode})", flush=True)
    for f in glob.glob("artifacts/b1/etapa1_*dp*"):
        shutil.copy(f, os.path.join(out, "b1"))
    for dd in glob.glob("artifacts/models/b1_gfs_r2*"):
        shutil.copytree(dd, os.path.join(out, "models", os.path.basename(dd)), dirs_exist_ok=True)
    if r.returncode != 0 and s[1].endswith("run_etapa1.py"):
        break
shutil.rmtree("artifacts/models", ignore_errors=True)
