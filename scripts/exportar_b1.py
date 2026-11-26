"""Arma motor/b1/ (el B1 del modelo final del producto) y verifica que el motor reproduzca la submission final-2.

    python scripts/exportar_b1.py --drive <carpeta b1_final del Drive> [--csv <ens_final_liviano_b1.csv>]

1. Copia las 4 redes (fin_r2 y fin_r2_b7 con 6 semillas, fin_it_r2 y fin_it_r2_b7 con 3) a motor/b1/redes/.
2. Ajusta el B1 lineal con todo el train, igual que scripts/b1_final.py (ridge cerrado: sale idéntico) → lineal.npz.
3. Corre el motor (ensamble liviano) sobre el GFS del test y compara su gran escala con la etapa 1 del reentreno
   (etapa1_final_liviano_enc*.npz): confirma que la base es la misma.
4. Pesos de la mezcla «iter»: se usan los de pesos_iter_liviano.json si está en la carpeta. Igual se recuperan de
   la etapa 1 iterada del reentreno (etapa1_final_iter_liviano_enc*.npz) como control: la gran escala de una mezcla
   es la mezcla de las grandes escalas, así que son 4 incógnitas por variable y grupo de horas en un sistema de
   miles de ecuaciones. Se informa el residuo y cuánto difieren de los exactos.
5. Pesos de la mezcla final: pesos_final_liviano.json. Las dos mezclas → motor/b1/mezcla.json.
6. Corre MotorB1 (el mismo código que la app) y, con --csv, compara con la submission final-2.
   Resultados → motor/verificacion.json (clave "b1_final").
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

from hackathon.b1 import FINAL, ITER, REDES, MotorB1, ajustar_lineal, gruesa, lineal, recuperar_pesos
from hackathon.b1_red import predecir_red
from hackathon.data import OFICIAL, REPO, VARS, load, test_rows
from hackathon.motor import Motor, predecir_redes
from qasa.pronostico import combinar

MOTOR = Path(REPO) / "motor"
CARPETA = MOTOR / "b1"
SEMILLAS = {"fin_r2": 6, "fin_r2_b7": 6, "fin_it_r2": 3, "fin_it_r2_b7": 3}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drive", required=True, help="carpeta b1_final bajada del Drive")
    ap.add_argument("--csv", help="submission final-2 (ens_final_liviano_b1.csv) para comparar")
    a = ap.parse_args()
    D = Path(a.drive)
    D = D / "b1_final" if (D / "b1_final").is_dir() else D
    t0 = time.time()
    ver = {}

    # 1. redes
    for n in REDES:
        files = sorted((D / n).glob("pesos_s*.pt"))
        assert len(files) == SEMILLAS[n], f"{n}: {len(files)} semillas, se esperaban {SEMILLAS[n]}"
        dest = CARPETA / "redes" / n
        dest.mkdir(parents=True, exist_ok=True)
        for f in files:
            shutil.copy2(f, dest / f.name)
    print(f"redes copiadas a {CARPETA / 'redes'}", flush=True)

    # 2. B1 lineal con todo el train
    d = load()
    coef = ajustar_lineal(d.Y, d.times[: d.n_tr].hour.values)
    np.savez(CARPETA / "lineal.npz", **coef)
    print(f"B1 lineal ajustado ({time.time() - t0:.0f} s)", flush=True)

    # 3. base: motor sobre el GFS del test (sin train)
    X, tt = d.X[d.n_tr:], d.times[d.n_tr:]
    TE = test_rows(d) - d.n_tr
    horas_te = tt.hour.values[TE]
    m = Motor(str(MOTOR))
    pz = m.piezas_base(X, tt)
    redes = predecir_redes(pz["ctx"], {"": pz["mos_full"], "rrr": pz["rrr_opt2"]}, str(MOTOR / "redes"))
    base, modo = combinar(pz, redes, json.loads((MOTOR / "ensamble.json").read_text()), tt.hour.values)
    assert modo == "ensamble", "faltan las redes de motor/redes/"
    ver["base_vs_etapa1"] = {}
    for br, suf in ((5, ""), (7, "_b7")):
        ref = np.load(D / f"etapa1_final_liviano_enc{suf}.npz")["test"]
        dif = np.abs(gruesa(base[TE], br) - ref).reshape(-1, 4).max(0)
        ver["base_vs_etapa1"][f"bloque{br}_max_abs"] = dif.round(6).tolist()
        print(f"base vs etapa 1 del reentreno (bloque {br}): diferencia máxima {dif.round(6)}", flush=True)

    # 4. pesos de la mezcla «iter»
    p1 = {"base": base, "b1_lineal": lineal(coef, base, tt.hour.values)}
    for n in ("fin_r2", "fin_r2_b7"):
        p1[n] = predecir_red(str(CARPETA / "redes" / n), gruesa(base, REDES[n]), X, tt, m.static)
    objetivos = [np.load(D / f"etapa1_final_iter_liviano_enc{suf}.npz")["test"] for suf in ("", "_b7")]
    piezas = [[gruesa(p1[n][TE], br) for n in ITER] for br in (5, 7)]
    w_iter, res = recuperar_pesos(piezas, objetivos, horas_te, ITER)
    ver["pesos_iter_residuo_max"] = res
    print(f"pesos «iter» recuperados; residuo máximo por variable: {res}", flush=True)
    origen = "recuperados de etapa1_final_iter_liviano_enc*.npz (scripts/exportar_b1.py)"
    exactos = D / "pesos_iter_liviano.json"
    if exactos.exists():   # los guardados por b1_final.py: se usan esos; los recuperados quedan como control
        ex = json.loads(exactos.read_text(encoding="utf-8"))
        assert ex["piezas"] == ITER
        dif = max(abs(a_ - b_) for g in ex["pesos"] for n in ITER for a_, b_ in zip(ex["pesos"][g][n], w_iter[g][n]))
        ver["pesos_iter_recuperados_vs_exactos_max_abs"] = dif
        print(f"pesos «iter» exactos (pesos_iter_liviano.json); los recuperados difieren en {dif:.2e} como máximo", flush=True)
        w_iter, origen = ex["pesos"], "pesos_iter_liviano.json (scripts/b1_final.py iter)"

    # 5. mezcla.json
    final = json.loads((D / "pesos_final_liviano.json").read_text(encoding="utf-8"))
    assert final["piezas"] == FINAL
    mezcla = {"iter": {"piezas": ITER, "pesos": w_iter, "origen": origen},
              "final": {"piezas": FINAL, "pesos": final["pesos"], "cv_honesto": final.get("cv_honesto"),
                        "origen": "pesos_final_liviano.json (scripts/b1_final.py sub)"}}
    (CARPETA / "mezcla.json").write_text(json.dumps(mezcla, indent=1), encoding="utf-8")

    # 6. el motor completo con el código de la app
    Y, pzs = MotorB1(CARPETA).aplicar(base, X, tt, m.static)
    ver["iter_vs_etapa1"] = {f"bloque{br}_max_abs": np.abs(gruesa(pzs["iter"][TE], br) - o).reshape(-1, 4).max(0).round(6).tolist()
                             for br, o in zip((5, 7), objetivos)}
    print(f"mezcla «iter» del motor vs etapa 1 iterada: {ver['iter_vs_etapa1']}", flush=True)
    if a.csv:
        ref = pd.read_csv(a.csv)
        parts = ref["id"].str.split("_", expand=True)
        tkey = pd.Series(np.arange(len(TE)), index=tt[TE].strftime("%Y%m%d%H"))
        ti = tkey.reindex(parts[0]).values.astype(int)
        px = parts[1].astype(int).values * 35 + parts[2].astype(int).values
        Yt = Y[TE]
        out = {}
        for k, v in enumerate(VARS):
            nuevo = Yt[ti, px, k].round(3)
            dif = np.abs(nuevo - ref[v].values)
            out[v] = {"max_abs": round(float(dif.max()), 4), "distintos": int((dif > 5e-4).sum()),
                      "rmse_rel": float(np.sqrt((dif ** 2).mean()) / OFICIAL[k])}
        ver["vs_submission_final2"] = {"filas": len(ref), **out}
        print(f"motor vs submission final-2 ({len(ref)} filas): {out}", flush=True)
    ver["minutos"] = round((time.time() - t0) / 60, 1)
    vj = MOTOR / "verificacion.json"
    todo = json.loads(vj.read_text(encoding="utf-8")) if vj.exists() else {}
    todo["b1_final"] = ver
    vj.write_text(json.dumps(todo, indent=1), encoding="utf-8")
    print(f"listo en {ver['minutos']} min · {vj}", flush=True)


if __name__ == "__main__":
    main()
