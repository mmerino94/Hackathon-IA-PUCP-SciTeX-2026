"""29 nov (noche), opción 1a: U-Net de la base con canales físicos (unetfis_gru, unetfis_cnn; scripts/run_nn_fis.py) como
piezas extra de cada mitad de W70. Compara cada una con su original (unet_optuna_6s, unet_opt30_cnn_6s; ojo: 6 semillas
contra 3) y W70 con y sin las piezas nuevas (CV honesto, 3 cortes). Si suma ≥ 0.0002, arma _ultimo/ens_W70T_basefis.csv
con la corrección de T por hora recalculada sobre la mezcla nueva.
Corre en Modal (CPU): modal run scripts/modal_b1.py --script eval_basefis.py
"""
import os
import sys
import time

t0 = time.time()
_s = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_pesos_mitades.py")).read()
exec(_s.split("\nA3 = arma(")[0])

NUEVAS = {"unetfis_gru": "unet_optuna_6s", "unetfis_cnn": "unet_opt30_cnn_6s"}
cortes = lambda h: [round(score(h[fid == k], Y[fid == k])[0], 5) for k in range(3)]
print(f"\npiezas listas · {time.time() - t0:.0f} s\npiezas solas (CV honesto; la original tiene 6 semillas y la nueva 3):", flush=True)
nuevas = []
for n_, orig in NUEVAS.items():
    o, t = L(n_).astype(np.float64), LT(n_).astype(np.float64); og = L(orig).astype(np.float64)
    print(f"  {n_:12s} CV {score(o, Y)[0]:.5f} · cortes {cortes(o)} · original {orig} {score(og, Y)[0]:.5f} · cortes {cortes(og)}"
          f" · corr. de errores {np.corrcoef((o - Y).ravel(), (og - Y).ravel())[0, 1]:.3f}", flush=True)
    nuevas.append((o, t))
no, nt = [x[0] for x in nuevas], [x[1] for x in nuevas]
A3 = arma(po3, pt3); A5 = arma(po5, pt5, True)
A3n = arma(po3 + no, pt3 + nt); A5n = arma(po5 + no, pt5 + nt, True)
mix = lambda a, b: tuple(0.7 * a[i].astype(np.float64) + 0.3 * b[i].astype(np.float64) for i in range(2))
V = {"W70": mix(A3, A5), "W70 + base física en A'''": mix(A3n, A5), "W70 + base física en A5": mix(A3, A5n),
     "W70 + base física en ambas": mix(A3n, A5n)}
print("\nmezclas (CV honesto):", flush=True)
for n_, (ho, _) in V.items():
    print(f"  {n_:28s} CV {score(ho, Y)[0]:.8f} · cortes {cortes(ho)}", flush=True)
print(f"  mitades: A''' {score(A3[0], Y)[0]:.5f} → {score(A3n[0], Y)[0]:.5f} · A5 {score(A5[0], Y)[0]:.5f} → {score(A5n[0], Y)[0]:.5f}", flush=True)
pw = mezcla([blo] + po3 + no, [blt] + pt3 + nt)[2]
print(f"  pesos de las piezas nuevas en A''' (resto de horas; RH, T, U, V): {pw['resto'][-2:]}", flush=True)
for n_ in list(V)[1:]:
    rep(f"  {n_} contra W70", V[n_][0], V["W70"][0])

mejor = max(list(V)[1:], key=lambda n_: score(V[n_][0], Y)[0])
gan = score(V[mejor][0], Y)[0] - score(V["W70"][0], Y)[0]
print(f"\nmejor: {mejor} ({gan:+.5f})", flush=True)
if gan >= 0.0002:
    Wo, Wt = V[mejor]; b = np.zeros(24)
    for h in range(0, 24, 3):
        b[h] = (Wo[hr == h][..., 1] - Y[hr == h][..., 1].astype(np.float64)).mean()
    print(f"  sesgo de T por hora de la mezcla nueva: {dict((h, round(float(b[h]), 3)) for h in range(0, 24, 3))}", flush=True)
    Wt = Wt.copy(); Wt[..., 1] -= b[hr_te][:, None]
    csv(Wt, "ens_W70T_basefis.csv")
print(f"\nlisto · {time.time() - t0:.0f} s", flush=True)
