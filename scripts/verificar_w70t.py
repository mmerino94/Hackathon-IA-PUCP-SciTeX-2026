"""2 dic · verificación del paquete del modelo del producto (W70T sin B' + 0.6 %RH).

Rearma el test SOLO desde los pesos con src/hackathon/w70t.py (la misma función que usará la app) y compara cada etapa
con lo que entró en ens_W70T_sinBp_RH060.csv (referencias de exportar_w70t.py). Además:
  1. la base liviano del motor (lo que la app ya calcula) contra la usada en la cadena;
  2. prueba de ventana: con solo 10 días de GFS (como en la app), las horas interiores deben salir iguales que con el
     test completo; muestra que el modelo no depende de qué otras horas lleguen.
Escribe _ultimo/ens_w70t_desde_pesos.csv. Corre en Modal (CPU): modal run scripts/modal_w70t.py --script verificar_w70t.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
import pandas as pd
import torch

from hackathon.data import ARTIFACTS, REPO, VARS, load, test_rows
from hackathon.w70t import MITADES, PIEZAS, ModeloW70T, base_liviano

torch.set_num_threads(8)
t0 = time.time()
MD = os.path.join(ARTIFACTS, "models"); PKG = os.path.join(MD, "modelo_w70t"); MOTOR = os.path.join(REPO, "motor")
ref = np.load(os.path.join(MD, "_ultimo", "w70t_referencia.npz"))
d = load(); TEST = test_rows(d); loc = TEST - d.n_tr; Xn, tn = d.X[d.n_tr:], d.times[d.n_tr:]
PEOR = {}


def fila(nombre, a, b):
    e = np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64))
    mx = e.reshape(-1, 4).max(0) if e.shape[-1] == 4 else np.full(4, e.max())
    PEOR[nombre] = float(e.max())
    print(f"  {nombre:30s} máx |dif| {e.max():.2e} (RH, T, U, V {np.array2string(mx, precision=1, formatter={'float': lambda x: f'{x:.0e}'})}) · media {e.mean():.1e}", flush=True)


print("1. base liviano del motor (la de la app) contra la usada en la cadena", flush=True)
Yb = base_liviano(Xn, tn, MOTOR, dev=torch.device("cpu"))
fila("base", Yb[loc], ref["base"]); print(f"   {time.time() - t0:.0f} s", flush=True)

print("2. modelo completo desde los pesos (test oficial), etapa por etapa", flush=True)
m = ModeloW70T(PKG, motor_dir=MOTOR)
r = m.predecir(Xn, tn, base=Yb, detalle=True)
assert len(r["tiempos"]) == len(TEST) and (r["tiempos"] == d.times[TEST]).all()
for b in (5, 7):
    fila(f"mixdp bloque {b}", r["mixdp"][b], ref[f"mixdp_{b}"])
for mitad, (simple, conb, nb, _) in MITADES.items():
    for e1n in (simple[0], conb[0]):
        for b in (5, 7):
            fila(f"{e1n} bloque {b}", r[mitad]["gran_escala"][e1n][b], ref[f"{e1n}_{b}"])
    for k in ("a5", "b5", "v5"):
        fila(f"bandas {nb} {k}", r[mitad]["bandas"][k], ref[f"bandas_{nb}_{k}"])
    for n_ in PIEZAS:
        fila(f"{mitad} · {n_}", r[mitad]["piezas"][n_], ref[f"{mitad}_{n_}"])
    fila(f"mitad {mitad}", r["mitades"][mitad], ref[mitad])
fila("FINAL (W70T sin B' + 0.6)", r["Y"], ref["final"])
print(f"   {time.time() - t0:.0f} s", flush=True)

print("3. submission rehecha desde los pesos contra la subida (ens_W70T_sinBp_RH060.csv, público 0.52739)", flush=True)
sub = pd.read_csv(os.path.join(MD, "_ultimo", "ens_W70T_sinBp_RH060.csv")); parts = sub["id"].str.split("_", expand=True)
tkey = pd.Series(np.arange(len(TEST)), index=d.times[TEST].strftime("%Y%m%d%H"))
ti = tkey.reindex(parts[0]).values.astype(int); px = parts[1].astype(int).values * 35 + parts[2].astype(int).values
out = pd.DataFrame({"id": sub["id"]})
for k, v in enumerate(VARS):
    out[v] = r["Y"][ti, px, k].round(3)
assert len(out) == 646800 and out[VARS].notna().all().all()
out.to_csv(os.path.join(MD, "_ultimo", "ens_w70t_desde_pesos.csv"), index=False)
for v in VARS:
    e = (out[v] - sub[v]).abs()
    print(f"  {v}: máx |dif| {e.max():.4f} · media {e.mean():.6f} · filas con |dif| > 0.002: {(e > 0.002).mean() * 100:.3f} %", flush=True)

print("4. prueba de ventana: 10 días de GFS, con la base calculada por el motor dentro de la ventana (como la app)", flush=True)
ini = tn[0].normalize() + pd.Timedelta(days=10); fin = ini + pd.Timedelta(days=10)
sel = (tn >= ini) & (tn < fin)
rv = m.predecir(Xn[sel], tn[sel])
pos = pd.Series(np.arange(len(r["tiempos"])), index=r["tiempos"])
interior = (rv["tiempos"] >= ini + pd.Timedelta(hours=24)) & (rv["tiempos"] < fin - pd.Timedelta(hours=12))
a_ = rv["Y"][interior]; b_ = r["Y"][pos.reindex(rv["tiempos"][interior]).values.astype(int)]
fila(f"ventana ({interior.sum()} horas interiores)", a_, b_)
borde = ~interior
if borde.any():
    e_b = np.abs(rv["Y"][borde].astype(np.float64) - r["Y"][pos.reindex(rv["tiempos"][borde]).values.astype(int)]).reshape(-1, 4).max(0)
    print(f"  (bordes de la ventana, sin historia completa: máx |dif| RH, T, U, V {np.round(e_b, 3).tolist()})", flush=True)
print(f"\nlisto · {time.time() - t0:.0f} s", flush=True)
