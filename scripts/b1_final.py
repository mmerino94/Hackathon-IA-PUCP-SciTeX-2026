"""Modelo final del producto (liviano + B1) armado SOLO con pesos guardados (regla 3: la app usa el mismo modelo que
generó una submission final).

  python scripts/b1_final.py base   # base del liviano con el motor (pesos en motor/redes) → etapa 1 final (test)
  (Modal: modal_b1.py --tanda final1 → fin_r2, fin_r2_b7 con pesos)
  python scripts/b1_final.py iter   # mezcla base + B1 lineal + fin_r2 + fin_r2_b7 → etapa 1 del B1 iterado (test)
  (Modal: modal_b1.py --tanda final2 → fin_it_r2, fin_it_r2_b7 con pesos)
  python scripts/b1_final.py sub    # submission final + pesos de la mezcla + coeficientes del B1 lineal

Los pesos de cada mezcla se ajustan con el OOF de validación (00 UTC aparte), igual que en las submissions; el test se
arma con las predicciones hechas por los pesos guardados.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))
import numpy as np
import pandas as pd

from hackathon import registry
from hackathon.data import ARTIFACTS, FOLDS, P, REPO, VARS, fold_masks, load, oof_rows, test_rows
from hackathon.ensemble import blend, fit_weights, honest_stack
from hackathon.metrics import score

B1 = os.path.join(ARTIFACTS, "b1")
paso = sys.argv[1]
d = load(); OOF, TEST = oof_rows(d), test_rows(d)
Y = d.Y.reshape(d.n_tr, P, 4)[OOF]; t = d.times[OOF]; hr, hr_te = t.hour.values, d.times[TEST].hour.values
fid = np.zeros(len(OOF), int)
for k, (x, y) in enumerate(FOLDS):
    fid[(t >= x) & (t < y)] = k
GRUPOS = (("00utc", [0]), ("resto", [3, 6, 9, 12, 15, 18, 21]))


def g_(A, br):
    return A.astype(np.float64).reshape(len(A), 70 // br, br, 35 // br, br, 4).mean((2, 4)).astype(np.float32)


# ---- B1 lineal: ridge gran escala 5×5 VERDADERA → 3 km (λ = 100)
Yf = d.Y.astype(np.float64).reshape(d.n_tr, -1); H = np.eye(24)[d.times.hour.values]
co = g_(d.Y, 5).reshape(d.n_tr, -1).astype(np.float64)


def ridge_fit(tr):
    mu, sd = co[tr].mean(0), co[tr].std(0) + 1e-9
    Z = np.column_stack([(co[tr] - mu) / sd, H[tr] * 3]); ym = Yf[tr].mean(0)
    W = np.linalg.solve(Z.T @ Z + 100.0 * np.eye(Z.shape[1]), Z.T @ (Yf[tr] - ym))
    return mu, sd, ym, W


def ridge_pred(fit, campo, filas):
    mu, sd, ym, W = fit
    p = (np.column_stack([(g_(campo, 5).reshape(len(campo), -1) - mu) / sd, H[filas] * 3]) @ W + ym).reshape(-1, P, 4)
    p[..., 0] = np.clip(p[..., 0], 0, 100)
    return p.astype(np.float32)


def lineal_oof(base_oof):
    out = np.empty_like(base_oof)
    for k in range(3):
        tr, va = fold_masks(d, k); tr = np.where(tr[: d.n_tr])[0]; mva = np.isin(OOF, np.where(va)[0])
        out[mva] = ridge_pred(ridge_fit(tr), base_oof[mva], OOF[mva])
    return out


def mezcla(piezas_o, piezas_t, nombres):
    """Pesos con el OOF (00 UTC aparte) → (OOF honesto, test, pesos)."""
    hon = np.empty_like(piezas_o[0]); te = np.empty_like(piezas_t[0]); pesos = {}
    for grupo, horas in GRUPOS:
        m, mt = np.isin(hr, horas), np.isin(hr_te, horas)
        po = [p[m] for p in piezas_o]
        hon[m] = honest_stack(po, Y[m], fid[m]); W = fit_weights(po, Y[m])
        te[mt] = blend([p[mt] for p in piezas_t], W)
        pesos[grupo] = {n: W[i].tolist() for i, n in enumerate(nombres)}
    return hon, te, pesos


base_oof = np.load(os.path.join(B1, "base_liviano_enc_oof.npy"))
if paso == "base":
    from hackathon.motor import Motor, predecir_redes
    from qasa.pronostico import combinar
    m = Motor(os.path.join(REPO, "motor")); tt = d.times[d.n_tr:]
    pz = m.piezas_base(d.X[d.n_tr:], tt)
    r = predecir_redes(pz["ctx"], {"": pz["mos_full"], "rrr": pz["rrr_opt2"]}, os.path.join(REPO, "motor", "redes"))
    Yb, modo = combinar(pz, r, json.load(open(os.path.join(REPO, "motor", "ensamble.json"))), tt.hour.values)
    assert modo == "ensamble"
    bt = Yb[TEST - d.n_tr].astype(np.float32)
    np.save(os.path.join(B1, "base_final_liviano_enc_test.npy"), bt)
    for br, suf in ((5, ""), (7, "_b7")):
        orig = np.load(os.path.join(B1, f"etapa1_liviano_enc{suf}.npz"))
        np.savez(os.path.join(B1, f"etapa1_final_liviano_enc{suf}.npz"), oof=orig["oof"], test=g_(bt, br))
    old = np.load(os.path.join(B1, "base_liviano_enc_test.npy"))
    print("base final (pesos guardados) vs base de las submissions: RMSE/c de la diferencia",
          np.round(np.sqrt(((bt - old) ** 2).reshape(-1, 4).mean(0)) / np.array([25.36, 2.0652, 2.6776, 2.0876]), 4))

elif paso == "iter":
    bt = np.load(os.path.join(B1, "base_final_liviano_enc_test.npy"))
    lo = lineal_oof(base_oof); lt = ridge_pred(ridge_fit(np.arange(d.n_tr)), bt, TEST)
    r2o, r2bo = registry.load_model("b1_gfs_r2_liviano_enc")[0], registry.load_model("b1_gfs_r2_b7_liviano_enc")[0]
    r2t = np.load(os.path.join(ARTIFACTS, "models", "fin_r2_final_liviano_enc", "test_final.npy"))
    r2bt = np.load(os.path.join(ARTIFACTS, "models", "fin_r2_b7_final_liviano_enc", "test_final.npy"))
    hon, te, _ = mezcla([base_oof, lo, r2o, r2bo], [bt, lt, r2t, r2bt], ["base", "lineal", "r2", "r2_b7"])
    print(f"etapa 1 del B1 iterado: OOF honesto {score(hon, Y)[0]:.4f}")
    for br, suf in ((5, ""), (7, "_b7")):
        orig = np.load(os.path.join(B1, f"etapa1_iter_liviano_enc{suf}.npz"))
        np.savez(os.path.join(B1, f"etapa1_final_iter_liviano_enc{suf}.npz"), oof=orig["oof"], test=g_(te, br))
    print("ok etapa1_final_iter_liviano_enc{,_b7}.npz")

elif paso == "sub":
    bt = np.load(os.path.join(B1, "base_final_liviano_enc_test.npy"))
    lo = lineal_oof(base_oof); fit = ridge_fit(np.arange(d.n_tr)); lt = ridge_pred(fit, bt, TEST)
    oofs = [registry.load_model(n)[0] for n in ("b1_gfs_r2x6_liviano_enc", "b1_gfs_r2_b7x6_liviano_enc",
                                                "b1_it_r2_iter_liviano_enc", "b1_it_r2_b7_iter_liviano_enc")]
    tests = [np.load(os.path.join(ARTIFACTS, "models", f"{n}", "test_final.npy")) for n in
             ("fin_r2_final_liviano_enc", "fin_r2_b7_final_liviano_enc", "fin_it_r2_final_iter_liviano_enc", "fin_it_r2_b7_final_iter_liviano_enc")]
    nombres = ["base", "b1_lineal", "fin_r2", "fin_r2_b7", "fin_it_r2", "fin_it_r2_b7"]
    hon, te, pesos = mezcla([base_oof, lo] + oofs, [bt, lt] + tests, nombres)
    print(f"modelo final del producto: CV honesto {score(hon, Y)[0]:.4f} · por corte {[round(score(hon[fid == k], Y[fid == k])[0], 4) for k in range(3)]}")
    json.dump({"piezas": nombres, "pesos": pesos, "cv_honesto": round(score(hon, Y)[0], 4)},
              open(os.path.join(B1, "pesos_final_liviano.json"), "w"), indent=1)
    mu, sd, ym, W = fit
    np.savez(os.path.join(B1, "b1_lineal_final.npz"), mu=mu, sd=sd, ym=ym, W=W)
    ref = pd.read_csv(os.path.join(REPO, "submissions", "ens_23_libre.csv")); parts = ref["id"].str.split("_", expand=True)
    tkey = pd.Series(np.arange(len(TEST)), index=d.times[TEST].strftime("%Y%m%d%H"))
    ti = tkey.reindex(parts[0]).values.astype(int); px = parts[1].astype(int).values * 35 + parts[2].astype(int).values
    out = pd.DataFrame({"id": ref["id"]})
    for k, v in enumerate(VARS):
        out[v] = te[ti, px, k].round(3)
    assert len(out) == 646800 and out[VARS].notna().all().all()
    dest = os.path.join(REPO, "submissions", "ens_final_liviano_b1.csv"); out.to_csv(dest, index=False)
    prev = pd.read_csv(os.path.join(REPO, "submissions", "ens_liviano_enc_gfs_r2x6_gfs_r2_b7x6_it_r2_iter_it_r2_b7_iter.csv"))
    print("diferencia media vs la versión de validación:", {v: round(float((out[v] - prev[v]).abs().mean()), 3) for v in VARS})
    print("ok", dest)
