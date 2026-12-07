"""29 nov (noche): especialistas por franja horaria (tanda «esp» de modal_b1.py) dentro de W70.

Pieza especialista = noche (03–12 UTC) de la U-Net N + día (15–21 UTC) de la U-Net D + 00 UTC de la U-Net general
(6 semillas). Se suma a cada mitad (A''': b1fzn*, A5: b1fbn*) y se compara W70 con y sin ella (CV honesto, 3 cortes).
Si suma ≥ 0.0002, arma _ultimo/ens_W70T_esp.csv con la corrección de T por hora recalculada sobre la mezcla nueva.
Corre en Modal (CPU): modal run scripts/modal_b1.py --script eval_esp.py
"""
import os
import sys
import time

t0 = time.time()
_s = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_pesos_mitades.py")).read()
exec(_s.split("\nA3 = arma(")[0])

NOCHE, DIA = [3, 6, 9, 12], [15, 18, 21]


def especialista(pr, cl, b):
    g_o, g_t = par(f"{pr}_r2{b}_{cl}", f"{pr}_r2{b}_s345_{cl}")
    o, t = g_o.astype(np.float64).copy(), g_t.astype(np.float64).copy()
    for g, horas in (("N", NOCHE), ("D", DIA)):
        n_ = f"{pr}{g}_r2{b}_{cl}"; so, st = L(n_), LT(n_)
        m, mt = np.isin(hr, horas), np.isin(hr_te, horas)
        print(f"  {n_:24s} en sus horas {score(so[m], Y[m])[0]:.5f} · general (6 semillas) {score(g_o[m], Y[m])[0]:.5f}", flush=True)
        o[m] = so[m]; t[mt] = st[mt]
    return o, t


print(f"\npiezas listas · {time.time() - t0:.0f} s\nespecialistas contra la U-Net general en sus propias horas:", flush=True)
E3 = [especialista("b1fzn", "mixfiszm", b) for b in ("", "_b7")]
E5 = [especialista("b1fbn", "mixfisbm", b) for b in ("", "_b7")]
A3 = arma(po3, pt3); A5 = arma(po5, pt5, True)
A3e = arma(po3 + [e[0] for e in E3], pt3 + [e[1] for e in E3])
A5e = arma(po5 + [e[0] for e in E5], pt5 + [e[1] for e in E5], True)
mix = lambda a, b: tuple(0.7 * a[i].astype(np.float64) + 0.3 * b[i].astype(np.float64) for i in range(2))
V = {"W70": mix(A3, A5), "W70 + esp en A'''": mix(A3e, A5), "W70 + esp en A5": mix(A3, A5e), "W70 + esp en ambas": mix(A3e, A5e)}
print("\nmezclas (CV honesto):", flush=True)
for n_, (ho, _) in V.items():
    print(f"  {n_:22s} CV {score(ho, Y)[0]:.8f} · cortes {[round(score(ho[fid == k], Y[fid == k])[0], 5) for k in range(3)]}", flush=True)
print(f"  mitades: A''' {score(A3[0], Y)[0]:.5f} → {score(A3e[0], Y)[0]:.5f} · A5 {score(A5[0], Y)[0]:.5f} → {score(A5e[0], Y)[0]:.5f}", flush=True)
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
    csv(Wt, "ens_W70T_esp.csv")
print(f"\nlisto · {time.time() - t0:.0f} s", flush=True)
