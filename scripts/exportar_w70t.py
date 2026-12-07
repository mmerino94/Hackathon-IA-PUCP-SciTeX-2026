"""2 dic · paquete del modelo del producto (W70T sin B' + 0.6 %RH, final de Kaggle ens_W70T_sinBp_RH060.csv, público 0.52739).

Corre la cadena original (eval_sinBp.py → … → ultimo_intento.py), que es la que armó la submission, y exporta:
  modelo_w70t/w70t_parametros.json   lo que depende del OOF: α de las grandes escalas, pesos de las bandas combinadas,
                                     pesos de mezcla de cada mitad (00 UTC aparte), 0.7, sesgo de T por hora y + 0.6
  modelo_w70t/etapa1_dp/ · etapa1_fis/ · b1/<red>/   copia de todos los pesos que usa src/hackathon/w70t.py
  _ultimo/w70t_referencia.npz         cada etapa del test tal como entró en la submission (para verificar_w70t.py)
  _ultimo/oof_honesto_w70t.npy        OOF honesto del modelo final (para recalibrar la helada)
Corre en Modal (CPU): modal run scripts/modal_b1.py --script exportar_w70t.py
"""
import json
import os
import shutil
import sys
import time

t00 = time.time()
_s = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_sinBp.py")).read()
exec(_s.split("\nfor q, c in (")[0])
from hackathon.ensemble import convex_weights

PKG = os.path.join(MD, "modelo_w70t"); os.makedirs(PKG, exist_ok=True)
dif = lambda a, b: float(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64)).max())
par = {"modelo": "W70T sin B' + 0.6 %RH", "submission": "ens_W70T_sinBp_RH060.csv (público 0.52739, CV honesto 0.52583)",
       "peso_A3": 0.7, "rh_nivel": 0.6}

# ---- mixdp: pesos de A' (los mismos de docs/MODELO_PRODUCTO_DP.md)
_aj = os.path.join(B1, "etapa1_mixdp_pesos.json")   # la imagen de Modal no sube los .json de artifacts/b1: copia exacta
aj = json.load(open(_aj))["pesos"] if os.path.exists(_aj) else {
    "b5": {"etapa1_final_liviano_enc": [0.312371, 0.47263, 0.488783, 0.388212], "etapa1_dp": [0.687629, 0.52737, 0.511217, 0.611788]},
    "b7": {"etapa1_final_liviano_enc": [0.263277, 0.502854, 0.540258, 0.400159], "etapa1_dp": [0.736723, 0.497146, 0.459742, 0.599841]}}
par["mixdp"] = {str(b): {"w_base": list(map(float, aj[f"b{b}"]["etapa1_final_liviano_enc"])), "w_red": list(map(float, aj[f"b{b}"]["etapa1_dp"]))}
                for b in (5, 7)}
ref = {}
gg = lambda A, b: A.astype(np.float64).reshape(len(A), 70 // b, b, 35 // b, b, 4).mean((2, 4))
for b, suf in ((5, ""), (7, "_b7")):
    ref[f"mixdp_{b}"] = np.load(os.path.join(B1, f"etapa1_mixdp{suf}.npz"))["test"]

# ---- α de cada gran escala con canales físicos (global, con todo el OOF; como combinar_fis.py / combinar_bm.py)
alf = lambda y, r, n: np.clip([((y[..., v] - r[..., v]) * (n[..., v] - r[..., v])).sum() / (((n[..., v] - r[..., v]) ** 2).sum() + 1e-12)
                               for v in range(4)], 0, 1)
par["alfa"] = {}
for mx, red in (("mixfisz", "fisz"), ("mixfiszm", "fiszm"), ("mixfisb", "fisb"), ("mixfisbm", "fisbm")):
    par["alfa"][mx] = {}
    for b, suf in ((5, ""), (7, "_b7")):
        y = gg(d.Y, b)[OOF]; R = np.load(os.path.join(B1, f"etapa1_mixdp{suf}.npz")); N = np.load(os.path.join(FIN, f"etapa1_{red}{suf}.npz"))
        a_ = alf(y, R["oof"].astype(np.float64), N["oof"].astype(np.float64)); par["alfa"][mx][str(b)] = a_.tolist()
        mt = R["test"].astype(np.float64) + a_ * (N["test"].astype(np.float64) - R["test"].astype(np.float64)); mt[..., 0] = np.clip(mt[..., 0], 0, 100)
        usado = np.load(os.path.join(B1, f"etapa1_{mx}{suf}.npz"))["test"]; ref[f"{mx}_{b}"] = usado
        print(f"{mx} bloque {b}: α {np.round(a_, 4).tolist()} · test rehecho vs el usado: máx |dif| {dif(mt, usado):.2e}", flush=True)

# ---- pesos de las bandas combinadas (base liviano y red de bandas, convexos por variable; combina() de eval_estados_final)
par["bandas"] = {}
for nb in (N5, N3):
    z = np.load(os.path.join(FIN, f"etapa1_{nb}_bandas.npz")); par["bandas"][nb] = {}
    for k in ("a5", "b5", "v5"):
        no = z[f"oof_{k}"].astype(np.float64).reshape(len(OOF), 98, 4)
        W = np.stack([convex_weights([ens[k][0], no], YS[k], v) for v in range(4)], 1)
        par["bandas"][nb][k] = W.tolist()
        nt = z[f"test_{k}"].astype(np.float64).reshape(len(TEST), 98, 4); tt_ = W[0][None, None] * ens[k][1] + W[1][None, None] * nt
        tt_[..., 0] = np.clip(tt_[..., 0], 0, 100); ref[f"bandas_{nb}_{k}"] = tt_.astype(np.float32)
        print(f"bandas {nb} {k}: peso de la red {np.round(W[1], 4).tolist()}", flush=True)

# ---- pesos de mezcla de cada mitad (con todo el OOF, 00 UTC aparte) y control contra arma()
NOMBRES = ["base", "lineal", "unet5", "unet7", "temporal", "lineal_m", "unet5_m", "unet7_m", "temporal_m", "bandas", "secuencial"]
par["mezcla"] = {}
for mitad, po, pt, A_ in (("A3", po3, pt3, A3), ("A5", po5, pt5, A5s)):
    P_o, P_t = [blo] + po, [blt] + pt; assert len(P_o) == len(NOMBRES); te = np.empty((len(TEST), P, 4)); par["mezcla"][mitad] = {"piezas": NOMBRES}
    for g, horas in (("00utc", [0]), ("resto", [3, 6, 9, 12, 15, 18, 21])):
        m, mt = np.isin(hr, horas), np.isin(hr_te, horas)
        W = fit_weights([p[m] for p in P_o], Y[m]); par["mezcla"][mitad][g] = W.tolist()
        te[mt] = blend([p[mt] for p in P_t], W)
    print(f"mitad {mitad}: test rehecho con los pesos exportados vs arma(): máx |dif| {dif(te, A_[1]):.2e}", flush=True)
    for i, n_ in enumerate(NOMBRES):
        ref[f"{mitad}_{n_}"] = np.asarray(P_t[i], np.float32)
    ref[f"{mitad}"] = A_[1].astype(np.float32)

# ---- W70T sin B': sesgo de T por hora (con todo el OOF, como las finales) y control contra el CSV subido
wo, wt, o_h, t_h = F["sin B'"]
par["sesgo_T"] = {str(h): float((wo[hr == h][..., 1] - Yd[hr == h][..., 1]).mean()) for h in range(0, 24, 3)}
fin = rh(t_h, 0.6); ref["final"] = fin.astype(np.float32); ref["base"] = blt.astype(np.float32)
sub = pd.read_csv(os.path.join(MD, "_ultimo", "ens_W70T_sinBp_RH060.csv"))
parts = sub["id"].str.split("_", expand=True); tkey = pd.Series(np.arange(len(TEST)), index=tt.strftime("%Y%m%d%H"))
ti = tkey.reindex(parts[0]).values.astype(int); px = parts[1].astype(int).values * 35 + parts[2].astype(int).values
print("final rehecho vs ens_W70T_sinBp_RH060.csv: máx |dif| por variable",
      {v: round(float(np.abs(fin[ti, px, k].round(3) - sub[v].values).max()), 4) for k, v in enumerate(VARS)}, flush=True)
oof_fin = rh(o_h, 0.6)
print(f"OOF honesto del modelo final: CV {score(oof_fin, Y)[0]:.5f} · cortes {[round(score(oof_fin[fid == k], Y[fid == k])[0], 5) for k in range(3)]}", flush=True)
np.save(os.path.join(MD, "_ultimo", "oof_honesto_w70t.npy"), oof_fin.astype(np.float32))
np.savez_compressed(os.path.join(MD, "_ultimo", "w70t_referencia.npz"), **ref)
json.dump(par, open(os.path.join(PKG, "w70t_parametros.json"), "w"), indent=1)

# ---- copia de los pesos al paquete
def copia(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True); shutil.copy2(src, dst)


n = 0
for f in sorted(os.listdir(os.path.join(MD, "etapa1_dp"))):
    copia(os.path.join(MD, "etapa1_dp", f), os.path.join(PKG, "etapa1_dp", f)); n += 1
import run_etapa1 as e1_   # normalización de la red de A' (sale del train; igual que b1_final_dp.py)
e1_.guardar_normalizacion(d, os.path.join(PKG, "etapa1_dp", "etapa1_dp_normalizacion.npz"))
for red in ("fisz", "fiszm", "fisb", "fisbm", "fiszva", "fiszvb", "fisbva", "fisbvb"):
    for f in sorted(x for x in os.listdir(FIN) if x.startswith(f"etapa1_{red}_pesos_s")):
        copia(os.path.join(FIN, f), os.path.join(PKG, "etapa1_fis", f)); n += 1
for pr in ("b1fz", "b1fzn", "b1fb", "b1fbn"):
    for b in ("", "_b7"):
        for s in ("", "_s345"):
            dn = f"{pr}_r2{b}{s}"
            for f in sorted(os.listdir(os.path.join(MD, dn))):
                if f.startswith("pesos_s"):
                    copia(os.path.join(MD, dn, f), os.path.join(PKG, "b1", dn, f)); n += 1
tam = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(PKG) for f in fs)
print(f"\npaquete {PKG}: {n} archivos de pesos · {tam / 1e6:.0f} MB · {time.time() - t00:.0f} s", flush=True)
print("listo", flush=True)
