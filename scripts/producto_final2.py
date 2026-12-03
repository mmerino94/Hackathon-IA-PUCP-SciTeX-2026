"""Piezas del producto que faltaban para final-2 (pedido de Jorge, 26 nov):

1) pesos EXACTOS de la mezcla del B1 iterado (b1_final.py iter los calculaba y los descartaba)
   → artifacts/b1/pesos_iter_liviano.json; se verifica que reproducen etapa1_final_iter_liviano_enc{,_b7}.npz
2) OOF honesto del modelo final-2 (3 cortes) → artifacts/b1/oof_honesto_final_liviano.npy; se verifica que la mezcla
   reproduce submissions/ens_final_liviano_b1.csv y pesos_final_liviano.json
Luego: python scripts/calibrar_heladas.py --oof artifacts/b1/oof_honesto_final_liviano.npy --salida ...
"""
import json
import os
import sys

sys.argv = [sys.argv[0], "ninguno"]
_f = os.path.join(os.path.dirname(os.path.abspath(__file__)), "b1_final.py")
exec(compile(open(_f).read(), _f, "exec"))

bt = np.load(os.path.join(B1, "base_final_liviano_enc_test.npy"))
lo = lineal_oof(base_oof); lt = ridge_pred(ridge_fit(np.arange(d.n_tr)), bt, TEST)
TF = lambda n: np.load(os.path.join(ARTIFACTS, "models", n, "test_final.npy"))

# ---- 1) mezcla del B1 iterado
r2o, r2bo = registry.load_model("b1_gfs_r2_liviano_enc")[0], registry.load_model("b1_gfs_r2_b7_liviano_enc")[0]
_, te_it, pesos_it = mezcla([base_oof, lo, r2o, r2bo], [bt, lt, TF("fin_r2_final_liviano_enc"), TF("fin_r2_b7_final_liviano_enc")],
                            ["base", "b1_lineal", "fin_r2", "fin_r2_b7"])
for br, suf in ((5, ""), (7, "_b7")):
    ref = np.load(os.path.join(B1, f"etapa1_final_iter_liviano_enc{suf}.npz"))["test"]
    print(f"etapa 1 iterada bloque {br}: diferencia máxima con el archivo guardado {np.abs(g_(te_it, br) - ref).max():.2e}")
json.dump({"uso": "etapa 1 del B1 iterado = gran escala (bloques 5 y 7) de esta mezcla; pesos por variable [RH, T, U, V]",
           "piezas": ["base", "b1_lineal", "fin_r2", "fin_r2_b7"], "pesos": pesos_it},
          open(os.path.join(B1, "pesos_iter_liviano.json"), "w"), indent=1)
print("ok artifacts/b1/pesos_iter_liviano.json")

# ---- 2) OOF honesto de final-2
oofs = [registry.load_model(n)[0] for n in ("b1_gfs_r2x6_liviano_enc", "b1_gfs_r2_b7x6_liviano_enc",
                                            "b1_it_r2_iter_liviano_enc", "b1_it_r2_b7_iter_liviano_enc")]
tests = [TF(n) for n in ("fin_r2_final_liviano_enc", "fin_r2_b7_final_liviano_enc",
                         "fin_it_r2_final_iter_liviano_enc", "fin_it_r2_b7_final_iter_liviano_enc")]
nombres = ["base", "b1_lineal", "fin_r2", "fin_r2_b7", "fin_it_r2", "fin_it_r2_b7"]
hon, te, pesos = mezcla([base_oof, lo] + oofs, [bt, lt] + tests, nombres)
guard = json.load(open(os.path.join(B1, "pesos_final_liviano.json")))["pesos"]
dp = max(abs(a - b) for g in pesos for n in pesos[g] for a, b in zip(pesos[g][n], guard[g][n]))
sub = pd.read_csv(os.path.join(REPO, "submissions", "ens_final_liviano_b1.csv")); parts = sub["id"].str.split("_", expand=True)
tkey = pd.Series(np.arange(len(TEST)), index=d.times[TEST].strftime("%Y%m%d%H"))
ti = tkey.reindex(parts[0]).values.astype(int); px = parts[1].astype(int).values * 35 + parts[2].astype(int).values
dcsv = {v: float(np.abs(te[ti, px, k].round(3) - sub[v].values).max()) for k, v in enumerate(VARS)}
print(f"final-2: CV honesto {score(hon, Y)[0]:.4f} · pesos vs pesos_final_liviano.json: dif. máx {dp:.1e} · "
      f"test vs CSV subido: dif. máx {dcsv}")
np.save(os.path.join(B1, "oof_honesto_final_liviano.npy"), hon.astype(np.float32))
print("ok artifacts/b1/oof_honesto_final_liviano.npy", hon.shape)
