"""28 nov · ronda 13 (CPU): reforzar la mitad global (A''') de W70 (público 0.52543) y medir por variable la deriva de la mitad A5.
  c  bandas de la mitad A''' promediadas de las tres redes globales (fiszm, fiszv, fiszb) o como tres piezas aparte
  d  diferencia A5 − A''' por variable y hora: media y RMS en validación y en el test (¿dónde se separa A5 en jul–ago?)
  W  mezclas 0.7·A''' + 0.3·A5 con cada variante de A''' (el CV de la familia global se traslada ~85 %)
Corre en Modal (CPU); arma _ultimo/ens_glob_*.csv."""
import os
import sys

sys.argv = [sys.argv[0], "fisbv", "fiszv", "v5"]
_s2 = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_secuencial.py")).read()
exec(_s2.split('\nVAR = {"G"')[0])

zs = [np.load(os.path.join(FIN, f"etapa1_{n_}_bandas.npz")) for n_ in ("fiszm", "fiszv", "fiszb")]
claves = [k for k in zs[2].files]
np.savez(os.path.join(FIN, "etapa1_fiszavg_bandas.npz"), **{k: sum(z_[k].astype(np.float64) for z_ in zs) / 3 for k in claves})
VAR = {"G": {}, "LH": {"tau": 60.0, "lam_h": 3000.0}}
p3, p5 = piezas("mixfisz", "b1fz"), piezas("mixfisb", "b1fb")
n3, n5 = piezas("mixfiszm", "b1fzn"), piezas("mixfisbm", "b1fbn")
qb5, qv3, qm3, qz3, qa3 = (pieza_bandas(n_) for n_ in ("fisbv", "fiszv", "fiszm", "fiszb", "fiszavg"))
s5, s3 = secuencial("fisbv", ("v5",), 300.0), secuencial("fiszv", ("v5",), 300.0)
junta = lambda *ps: ([x for p_ in ps for x in p_[0]], [x for p_ in ps for x in p_[1]])
bq = lambda q: ([q["LH"][0]], [q["LH"][1]])
sq = lambda s_: ([s_[0]], [s_[1]])
A5 = arma(*junta(p5["LH"], n5["LH"], bq(qb5), sq(s5)), True)
A3 = {"A''' (X2V)": arma(*junta(p3["G"], n3["G"], bq(qv3), sq(s3))),
      "A''' bandas promediadas": arma(*junta(p3["G"], n3["G"], bq(qa3), sq(s3))),
      "A''' tres piezas de bandas": arma(*junta(p3["G"], n3["G"], bq(qv3), bq(qm3), bq(qz3), sq(s3))),
      "A''' bandas promediadas + B'": arma(*junta(p3["G"], n3["G"], bq(qa3), sq(s3)), True)}
print(f"\n  B1 lineal de bandas solo: fiszv {score(qv3['LH'][0], Y)[0]:.5f} · fiszm {score(qm3['LH'][0], Y)[0]:.5f} · "
      f"fiszb {score(qz3['LH'][0], Y)[0]:.5f} · promedio {score(qa3['LH'][0], Y)[0]:.5f}", flush=True)
ref3 = A3["A''' (X2V)"][0]
print("\nc · mitad A''' (CV honesto)", flush=True)
for n_, (ho, _) in A3.items():
    print(f"  {n_:30s} CV {score(ho, Y)[0]:.8f} · cortes {[round(score(ho[fid == k], Y[fid == k])[0], 5) for k in range(3)]}", flush=True)
    if n_ != "A''' (X2V)":
        rep(f"    {n_} contra A''' (X2V)", ho, ref3)
print("\nW · 0.7·A''' + 0.3·A5", flush=True)
for n_, (ho, te) in A3.items():
    mo = 0.7 * ho.astype(np.float64) + 0.3 * A5[0].astype(np.float64); mt = 0.7 * te.astype(np.float64) + 0.3 * A5[1].astype(np.float64)
    print(f"  {n_:30s} CV {score(mo, Y)[0]:.8f}", flush=True)
    csv(mt, "ens_glob_W70_" + n_.replace("'", "p").replace(" ", "_").replace("(", "").replace(")", "").replace("+", "mas") + ".csv")
# ------------------------------------------------ d: deriva de A5 respecto de A''' por variable y hora
a3o, a3t = (A3["A''' (X2V)"][i].astype(np.float64) for i in range(2)); a5o, a5t = (A5[i].astype(np.float64) for i in range(2))
dvo, dvt = a5o - a3o, a5t - a3t; nv = ["RH", "T", "U", "V"]
print("\nd · A5 − A''': media y RMS por variable (validación → test)", flush=True)
for v in range(4):
    print(f"  {nv[v]:2s} media {dvo[..., v].mean():+.4f} → {dvt[..., v].mean():+.4f} · RMS {np.sqrt((dvo[..., v] ** 2).mean()):.4f} → "
          f"{np.sqrt((dvt[..., v] ** 2).mean()):.4f}", flush=True)
print("  por hora UTC: media de A5 − A''' en el test menos en validación (RH, T, U, V)", flush=True)
for h in range(0, 24, 3):
    mo_, mt_ = hr == h, hr_te == h
    print(f"    {h:02d} {np.round(dvt[mt_].mean((0, 1)) - dvo[mo_].mean((0, 1)), 4).tolist()}", flush=True)
# peso de A''' por variable con la misma curva: cuánto pierde cada variable en validación al pasar de 50/50 a 70/30
print("\n  CV por variable (RMSE/c) de las mitades y mezclas:", flush=True)
for n_, ho in (("A'''", a3o), ("A5", a5o), ("50/50", 0.5 * a3o + 0.5 * a5o), ("70/30", 0.7 * a3o + 0.3 * a5o)):
    print(f"    {n_:6s} {np.round(score(ho, Y)[1] / np.asarray(OFICIAL), 4).tolist()}", flush=True)
print("\nlisto", flush=True)
