"""Compara todos los modelos registrados, arma ensambles y escribe las submissions candidatas.

Salidas:
- experiments/RESULTADOS.md y experiments/resultados.json (tabla, IC por bootstrap, Diebold‑Mariano)
- submissions/<candidato>.csv (formato exacto de sample_submission)
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import pandas as pd

from hackathon import registry
from hackathon.data import FOLDS, P, REPO, VARS, find, load, oof_rows, test_rows
from hackathon.ensemble import blend, fit_weights, honest_stack
from hackathon.metrics import bootstrap_diff, bootstrap_score, diebold_mariano, score

d = load()
OOF, TEST = oof_rows(d), test_rows(d)
Y = d.Y.reshape(d.n_tr, P, 4)[OOF]
t = d.times[OOF]
days = t.strftime("%Y-%m-%d").values
fold_id = np.zeros(len(OOF), int)
for k, (a, b) in enumerate(FOLDS):
    fold_id[(t >= pd.Timestamp(a)) & (t < pd.Timestamp(b))] = k

EXCLUDE = {"clim", "gfs_interp"}
ALL = {n: registry.load_model(n) for n in registry.list_models() if not n.startswith("smoke")}
# Modelos que solo valen a las 00 UTC (arranque del WRF): no entran al ensamble general
SOLO_00 = [n for n, m in ALL.items() if m[2].get("solo_00utc")]
names = [n for n in ALL if n not in EXCLUDE and n not in SOLO_00]
M = {n: ALL[n] for n in names}


def row(name, oof):
    cv = registry.evaluate(d, oof)
    lo, hi = bootstrap_score(oof, Y, days, n_boot=1000)
    return {"modelo": name, **{f"corte{k + 1}": cv[f"corte{k + 1}"] for k in range(3)},
            "cv_total": cv["total"], "ic90": f"[{lo:.3f}, {hi:.3f}]",
            **{f"RMSE_{v}": cv["rmse"][k] for k, v in enumerate(VARS)}}


rows = [row(n, M[n][0]) for n in names]
singles = sorted(rows, key=lambda r: -r["cv_total"])
best_single = singles[0]["modelo"]

# --- Ensambles ---
cands = {}
pool = [r["modelo"] for r in singles if r["modelo"] not in {"sesgo_pixel_hora", "mos_basic"}]
preds_oof = [M[n][0] for n in pool]
preds_test = [M[n][1] for n in pool]
W_all = fit_weights(preds_oof, Y)
ens_oof = honest_stack(preds_oof, Y, fold_id)
cands["ens_stack_todos"] = (ens_oof, blend(preds_test, W_all), {n: W_all[i].round(3).tolist() for i, n in enumerate(pool)})
# Promedio diverso: el mejor modelo de cada familia (LightGBM, red con codificador CNN, red con ConvGRU)
def fam(n):
    m = M[n][2]
    if m.get("familia") == "red":
        return "red_" + m.get("cfg", {}).get("coarse", "cnn")
    return m.get("familia", n)
best_by_fam = {}
for n in pool:
    best_by_fam.setdefault(fam(n), n)
div = [best_by_fam[f] for f in best_by_fam if f in {"LightGBM", "red_cnn", "red_gru"}]
wd = np.full((len(div), 4), 1 / len(div))
cands["ens_promedio_diverso"] = (blend([M[n][0] for n in div], wd), blend([M[n][1] for n in div], wd),
                                 {n: [round(1 / len(div), 3)] * 4 for n in div})
# Ensamble robusto: solo modelos sin features estacionales extrapolables (sin EOF) + redes
rob = [n for n in pool if n == "gbm_resid_sin_eof" or fam(n).startswith("red_")]
if len(rob) >= 2:
    Wr = fit_weights([M[n][0] for n in rob], Y)
    cands["ens_stack_robusto"] = (honest_stack([M[n][0] for n in rob], Y, fold_id), blend([M[n][1] for n in rob], Wr),
                                  {n: Wr[i].round(3).tolist() for i, n in enumerate(rob)})
# Ensamble con tratamiento especial a las 00 UTC: el WRF arranca desde el GFS a esa hora, así que se
# apila aparte con el GFS interpolado y los modelos de inicialización (honesto: pesos de 2 cortes).
if SOLO_00:
    h0_oof = t.hour.values == 0
    h0_test = d.times[TEST].hour.values == 0
    extra = ["gfs_interp"] + SOLO_00
    p00_oof = [M[n][0][h0_oof] for n in pool] + [ALL[n][0][h0_oof] for n in extra]
    p00_test = [M[n][1][h0_test] for n in pool] + [ALL[n][1][h0_test] for n in extra]
    W00 = fit_weights(p00_oof, Y[h0_oof])
    # El resto de horas con pesos ajustados SIN las 00 UTC (esa hora ya tiene su propio ensamble)
    nh, nh_t = ~h0_oof, ~h0_test
    Wr = fit_weights([p[nh] for p in preds_oof], Y[nh])
    o, te = np.empty_like(ens_oof), np.empty_like(cands["ens_stack_todos"][1])
    o[nh] = honest_stack([p[nh] for p in preds_oof], Y[nh], fold_id[nh])
    te[nh_t] = blend([p[nh_t] for p in preds_test], Wr)
    o[h0_oof] = honest_stack(p00_oof, Y[h0_oof], fold_id[h0_oof])
    te[h0_test] = blend(p00_test, W00)
    cands["ens_stack_00utc"] = (o, te, {"resto": {n: Wr[i].round(3).tolist() for i, n in enumerate(pool)},
                                        "00utc": {n: W00[i].round(3).tolist() for i, n in enumerate(pool + extra)}})
for cn, (o, _, _) in cands.items():
    r = row(cn, o)
    r["nota"] = ("ensamble general + ensamble aparte a las 00 UTC con modelos de arranque" if cn == "ens_stack_00utc" else
                 "pesos por variable ajustados en 2 cortes, evaluado en el tercero" if "stack" in cn else "promedio simple del mejor de cada familia")
    rows.append(r)

table = pd.DataFrame(rows).sort_values("cv_total", ascending=False)
ref = M[best_single][0]
tests = {}
for r in table.itertuples():
    o = cands[r.modelo][0] if r.modelo in cands else M[r.modelo][0]
    if r.modelo == best_single:
        continue
    bd = bootstrap_diff(o, ref, Y, days, n_boot=1000)
    dm = diebold_mariano(o, ref, Y, days)
    tests[r.modelo] = {"dif_vs_mejor_individual": round(bd["diff"], 4), "ic90_dif": [round(x, 4) for x in bd["ic90"]],
                       "p_supera": round(bd["p_mejor"], 3), "DM": round(dm["dm"], 2), "p_DM": round(dm["p"], 4)}

# --- Submissions candidatas ---
sub_dir = os.path.join(REPO, "submissions")
os.makedirs(sub_dir, exist_ok=True)
sample = pd.read_csv(find("sample_submission.csv"))
parts = sample["id"].str.split("_", expand=True)
tkey = pd.Series(np.arange(len(TEST)), index=d.times[TEST].strftime("%Y%m%d%H"))
ti = tkey.reindex(parts[0]).values
assert not np.isnan(ti).any()
pix = parts[1].astype(int).values * 35 + parts[2].astype(int).values


def write(name, test_pred):
    out = pd.DataFrame({"id": sample["id"]})
    for k, v in enumerate(VARS):
        out[v] = test_pred[ti.astype(int), pix, k].round(3)
    assert len(out) == 646800 and out[VARS].notna().all().all()
    path = os.path.join(sub_dir, f"{name}.csv")
    out.to_csv(path, index=False)
    return path


written = {}
for r in table.itertuples():
    tp = cands[r.modelo][1] if r.modelo in cands else M[r.modelo][1]
    written[r.modelo] = os.path.relpath(write(r.modelo, tp), REPO)

# Guarda el mejor ensamble (OOF honesto y test) para usarlo como "profesor" de pseudo-etiquetas
best_ens = max(cands, key=lambda c: next(r_["cv_total"] for r_ in rows if r_["modelo"] == c))
os.makedirs(os.path.join(REPO, "artifacts", "ens"), exist_ok=True)
np.save(os.path.join(REPO, "artifacts", "ens", "mejor_oof.npy"), cands[best_ens][0].astype(np.float32))
np.save(os.path.join(REPO, "artifacts", "ens", "mejor_test.npy"), cands[best_ens][1].astype(np.float32))
print("mejor ensamble guardado:", best_ens)
res = {"tabla": table.to_dict("records"), "comparacion_vs_mejor_individual": {"referencia": best_single, **tests},
       "pesos_ensamble": {k: v[2] for k, v in cands.items()}, "submissions": written}
with open(os.path.join(REPO, "experiments", "resultados.json"), "w") as f:
    json.dump(res, f, indent=1, ensure_ascii=False, default=str)
pd.set_option("display.width", 200)
print(table.to_string(index=False))
print(json.dumps(tests, indent=1, ensure_ascii=False))
print(json.dumps(res["pesos_ensamble"], indent=1))
