"""Arma motor/b1/ (el B1 del modelo del producto, A') y verifica que el motor reproduzca su submission.

    python scripts/exportar_b1.py --drive <carpeta modelo_dp del Drive> [--csv <ens_etapa1dp_simple.csv>]

1. Copia la red de etapa 1 (5 semillas y su normalización) a motor/b1/etapa1/ y las 12 redes B1 a motor/b1/redes/:
   dp_r2 = b1_gfs_r2_kaggle_pesos (s0–s2) + b1_gfs_r2_s345_kaggle_pesos (s3–s5), dp_r2_b7 = ídem con _b7.
   Antes vacía esas dos carpetas, para que no queden redes de otro modelo.
2. Ajusta el B1 lineal con todo el train, igual que scripts/b1_final.py (ridge cerrado: sale idéntico) → lineal.npz.
3. Pesos de las mezclas (b1/etapa1_mixdp_pesos.json y b1/pesos_final_dp.json) → motor/b1/mezcla.json.
4. Corre el motor completo (ensamble liviano + MotorB1, el mismo código que la app) sobre el GFS del test y, con
   --csv, lo compara fila por fila con la submission. Resultados → motor/verificacion.json (clave "b1").
Requiere la data oficial (data/) y los pesos de motor/redes/.
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))
import numpy as np
import pandas as pd

from hackathon.b1 import ETAPA1, FINAL, MotorB1, ajustar_lineal
from hackathon.data import OFICIAL, REPO, VARS, load, test_rows
from hackathon.motor import Motor, predecir_redes
from qasa.pronostico import combinar

MOTOR = Path(REPO) / "motor"
CARPETA = MOTOR / "b1"
ORIGEN_REDES = {"dp_r2": ["b1_gfs_r2_kaggle_pesos", "b1_gfs_r2_s345_kaggle_pesos"],
                "dp_r2_b7": ["b1_gfs_r2_b7_kaggle_pesos", "b1_gfs_r2_b7_s345_kaggle_pesos"]}
TOLERANCIA = 0.002      # diferencias entre GPU y CPU (LEEME_modelo_dp.md)


def copiar(D: Path) -> None:
    e1 = CARPETA / "etapa1"
    shutil.rmtree(e1, ignore_errors=True); e1.mkdir(parents=True)
    pesos = sorted((D / "models" / "etapa1_dp").glob("etapa1_dp_pesos_s*.pt"))
    assert len(pesos) == 5, f"etapa 1: {len(pesos)} semillas, se esperaban 5"
    for f in pesos + [D / "models" / "etapa1_dp" / "etapa1_dp_normalizacion.npz"]:
        shutil.copy2(f, e1 / f.name)
    shutil.rmtree(CARPETA / "redes", ignore_errors=True)
    for n, origenes in ORIGEN_REDES.items():
        dest = CARPETA / "redes" / n
        dest.mkdir(parents=True)
        for o in origenes:
            for f in sorted((D / "models" / o).glob("pesos_s*.pt")):
                assert not (dest / f.name).exists(), f"semilla repetida: {f}"
                shutil.copy2(f, dest / f.name)
        assert len(list(dest.glob("pesos_s*.pt"))) == 6, f"{n}: se esperaban 6 semillas"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drive", required=True, help="carpeta modelo_dp bajada del Drive")
    ap.add_argument("--csv", help="submission del modelo (ens_etapa1dp_simple.csv) para comparar")
    a = ap.parse_args()
    D = Path(a.drive)
    D = D / "modelo_dp" if (D / "modelo_dp").is_dir() else D
    t0 = time.time()

    # 1. redes
    copiar(D)
    print(f"redes copiadas a {CARPETA / 'etapa1'} y {CARPETA / 'redes'}", flush=True)

    # 2. B1 lineal con todo el train
    d = load()
    np.savez(CARPETA / "lineal.npz", **ajustar_lineal(d.Y, d.times[: d.n_tr].hour.values))

    # 3. mezclas
    e1 = json.loads((D / "b1" / "etapa1_mixdp_pesos.json").read_text(encoding="utf-8"))
    assert e1["piezas"] == ["etapa1_final_liviano_enc", "etapa1_dp"]
    fin = json.loads((D / "b1" / "pesos_final_dp.json").read_text(encoding="utf-8"))
    assert fin["piezas"] == FINAL
    mezcla = {"etapa1": {"piezas": ETAPA1,
                         "pesos": {b: {"base": w["etapa1_final_liviano_enc"], "red": w["etapa1_dp"]} for b, w in e1["pesos"].items()},
                         "origen": "b1/etapa1_mixdp_pesos.json (etapa1_final_liviano_enc → base, etapa1_dp → red)"},
              "final": {"piezas": FINAL, "pesos": fin["pesos"], "cv_honesto": fin.get("cv_honesto"),
                        "origen": "b1/pesos_final_dp.json (scripts/b1_final_dp.py)"}}
    (CARPETA / "mezcla.json").write_text(json.dumps(mezcla, indent=1), encoding="utf-8")

    # 4. el motor completo sobre el GFS del test (sin train), con el código de la app
    X, tt = d.X[d.n_tr:], d.times[d.n_tr:]
    TE = test_rows(d) - d.n_tr
    m = Motor(str(MOTOR))
    pz = m.piezas_base(X, tt)
    redes = predecir_redes(pz["ctx"], {"": pz["mos_full"], "rrr": pz["rrr_opt2"]}, str(MOTOR / "redes"))
    base, modo = combinar(pz, redes, json.loads((MOTOR / "ensamble.json").read_text()), tt.hour.values)
    assert modo == "ensamble", "faltan las redes de motor/redes/"
    Y, _ = MotorB1(CARPETA).aplicar(base, X, tt, m.static)
    ver = {"modelo": "A' (etapa 1 profunda + B1): ens_etapa1dp_simple, público 0.51938", "cv_honesto": fin.get("cv_honesto")}
    if a.csv:
        ref = pd.read_csv(a.csv)
        parts = ref["id"].str.split("_", expand=True)
        tkey = pd.Series(np.arange(len(TE)), index=tt[TE].strftime("%Y%m%d%H"))
        ti = tkey.reindex(parts[0]).values.astype(int)
        px = parts[1].astype(int).values * 35 + parts[2].astype(int).values
        Yt = Y[TE]
        out = {}
        for k, v in enumerate(VARS):
            dif = np.abs(Yt[ti, px, k].round(3) - ref[v].values)
            out[v] = {"max_abs": round(float(dif.max()), 4), "media_abs": float(dif.mean()),
                      f"sobre_{TOLERANCIA}": int((dif > TOLERANCIA + 1e-9).sum()), "rmse_rel": float(np.sqrt((dif ** 2).mean()) / OFICIAL[k])}
        ver["vs_submission"] = {"archivo": os.path.basename(a.csv), "filas": len(ref), **out}
        print(f"motor vs {os.path.basename(a.csv)} ({len(ref)} filas): {out}", flush=True)
    ver["minutos"] = round((time.time() - t0) / 60, 1)
    vj = MOTOR / "verificacion.json"
    todo = json.loads(vj.read_text(encoding="utf-8")) if vj.exists() else {}
    todo.pop("b1_final", None)          # la verificación de final-2, que ya no es el modelo del producto
    todo["b1"] = ver
    vj.write_text(json.dumps(todo, indent=1), encoding="utf-8")
    print(f"listo en {ver['minutos']} min · {vj}", flush=True)


if __name__ == "__main__":
    main()
