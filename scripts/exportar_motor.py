"""Exporta el motor del producto (coeficientes del MOS, rango reducido e init00) a motor/ y verifica que,
corriendo SOLO con esos coeficientes sobre el GFS del test, reproduce las predicciones de la competencia.

Requiere la data oficial y artifacts/mos/B_k-1.npy (scripts/run_mos.py).
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np

from hackathon import registry
from hackathon.data import ARTIFACTS, OFICIAL, REPO, load, test_rows
from hackathon.features import build_context
from hackathon.motor import Motor, exportar

CARPETA = os.path.join(REPO, "motor")
t0 = time.time()
d = load()
ctx = build_context(d)
B = np.load(os.path.join(ARTIFACTS, "mos", "B_k-1.npy"))
meta_mos = registry.load_model("mos_full")[2]["detalle"]["final"]
meta_rrr = registry.load_model("rrr_opt2")[2]
meta_i00 = registry.load_model("init00")[2]["lams"]
rrr = {k: meta_rrr[k] for k in ("K", "lam", "npc", "lags", "extra")}
assert meta_rrr["modo"] == "conjunto" and meta_rrr["hw"] == 0
exportar(d, ctx, B, CARPETA, float(meta_mos["lam"]), rrr, {v: meta_i00[f"corte-1_{v}"] for v in ("RH", "T", "U", "V")})
print(f"exportado en {time.time() - t0:.0f}s:", {f: f"{os.path.getsize(os.path.join(CARPETA, f)) / 1e6:.1f} MB" for f in os.listdir(CARPETA)}, flush=True)

# Verificación: el motor sobre el GFS del test (sin train) contra las predicciones de test de la competencia
m = Motor(CARPETA)
piezas = m.piezas_base(d.X[d.n_tr:], d.times[d.n_tr:])
TE = test_rows(d) - d.n_tr
hrs = d.times[d.n_tr:].hour.values[TE]
res = {}
for n in ("gfs_interp", "mos_full", "rrr_opt2", "init00"):
    ref = registry.load_model(n)[1]
    new = piezas[n][TE]
    sel = hrs == 0 if n == "init00" else np.ones(len(TE), bool)
    dif = np.abs(new[sel] - ref[sel]).reshape(-1, 4).max(0)
    rel = np.sqrt(((new[sel] - ref[sel]) ** 2).reshape(-1, 4).mean(0)) / OFICIAL
    res[n] = {"max_abs": dif.round(5).tolist(), "rmse_rel": rel.round(6).tolist()}
    print(f"{n:11s} diferencia máxima {dif.round(5)} · RMSE/c {rel.round(6)}", flush=True)
json.dump(res, open(os.path.join(CARPETA, "verificacion.json"), "w"), indent=1)
