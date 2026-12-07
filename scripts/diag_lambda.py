"""28 nov · ¿la penalización λ = 100 del B1 lineal es la mejor? En todas las grillas probadas (100, 300, 1000) ganó el
borde inferior, y el oráculo cae mucho al subirla (bandas: 0.7470 con λ = 100, 0.7257 con 300). Nunca se probó λ < 100.
Aquí: piezas lineales de X2 (B1 lineal y temporal sobre las dos grandes escalas de cada mitad + pieza de bandas) con
λ = 30 y 10 (temporal 100 y 30), solas y dentro de X2 (público 0.52518). Corre en Modal (CPU)."""
import os
import sys

_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_estados_final.py")).read()
exec(_src.split('VAR = {"G": {}')[0])

VAR = {"G": {}, "LH": {"tau": 60.0, "lam_h": 3000.0}}
KW = {"G": {}, "LH": {"tau": 60.0, "lam_h": 3000.0}}
p3, p5 = piezas("mixfisz", "b1fz"), piezas("mixfisb", "b1fb")
n3, n5 = piezas("mixfiszm", "b1fzn"), piezas("mixfisbm", "b1fbn")
EST = {}
def estados_bandas(nombre):
    if nombre not in EST:
        z = np.load(os.path.join(FIN, f"etapa1_{nombre}_bandas.npz")); bo, bt = {}, {}
        for k in ("a5", "b5"):
            no, nt = z[f"oof_{k}"].astype(np.float64).reshape(len(OOF), 98, 4), z[f"test_{k}"].astype(np.float64).reshape(len(TEST), 98, 4)
            bo[k], bt[k], _ = combina(ens[k][0], ens[k][1], no, nt, YS[k])
        EST[nombre] = (np.column_stack([bo[k].reshape(len(OOF), -1) for k in ("a5", "b5")]),
                       np.column_stack([bt[k].reshape(len(TEST), -1) for k in ("a5", "b5")]))
    return EST[nombre]
CBm = np.column_stack([CS["a5"], CS["b5"]])


def lin_temp(cl, v, lam, lam_t):
    Ev = np.load(os.path.join(B1, f"etapa1_{cl}.npz"))
    eo, et = Ev["oof"].astype(np.float64).reshape(len(OOF), -1), Ev["test"].astype(np.float64).reshape(len(TEST), -1)
    Fo3 = np.column_stack([eo, eo[VO[-3]], eo[VO[3]]]); Ft3 = np.column_stack([et, et[VT[-3]], et[VT[3]]])
    return lineal(eo, et, CO, lam, **KW[v]), lineal(Fo3, Ft3, F3, lam_t, **KW[v])


def mitad(pv, nv, cl_p, cl_n, v, nb, lam, lam_t, lam_b, con_b):
    """Mitad de X2: piezas viejas [lin, r2, b7, temp] + nuevas [lin, r2n, b7n, temp] + bandas, con otras λ en las lineales."""
    po = list(pv[0]) + list(nv[0]); pt = list(pv[1]) + list(nv[1])
    if (lam, lam_t) != (100.0, 300.0):
        for base, cl in ((0, cl_p), (4, cl_n)):
            (lo, lt), (l3o, l3t) = lin_temp(cl, v, lam, lam_t)
            po[base], pt[base], po[base + 3], pt[base + 3] = lo, lt, l3o, l3t
            print(f"    {cl} {v} λ={lam:g}/{lam_t:g}: lineal {score(lo, Y)[0]:.5f} · temporal {score(l3o, Y)[0]:.5f}", flush=True)
    Fo, Ft = estados_bandas(nb); qo, qt = lineal(Fo, Ft, CBm, lam_b, **KW["LH"])
    print(f"    bandas {nb} λ={lam_b:g}: {score(qo, Y)[0]:.5f}", flush=True)
    return arma(po + [qo], pt + [qt], con_b)


V = {}
for nom, (lam, lam_t, lam_b) in {"X2 (control: 100 / 300 / 100)": (100.0, 300.0, 100.0), "solo bandas λ=30": (100.0, 300.0, 30.0),
                                 "solo bandas λ=10": (100.0, 300.0, 10.0), "todas λ=30 (temporal 100)": (30.0, 100.0, 30.0),
                                 "todas λ=10 (temporal 30)": (10.0, 30.0, 10.0)}.items():
    print(f"  {nom}", flush=True)
    a3 = mitad(p3["G"], n3["G"], "mixfisz", "mixfiszm", "G", "fiszm", lam, lam_t, lam_b, False)
    a5 = mitad(p5["LH"], n5["LH"], "mixfisb", "mixfisbm", "LH", "fisbm", lam, lam_t, lam_b, True)
    V[nom] = tuple((a3[i].astype(np.float64) + a5[i].astype(np.float64)) / 2 for i in range(2))
print("\nCV honesto (8 decimales):", flush=True)
ref = V["X2 (control: 100 / 300 / 100)"][0]
for n_, (ho, _) in V.items():
    print(f"  {n_:32s} CV {score(ho, Y)[0]:.8f} · cortes {[round(score(ho[fid == k], Y[fid == k])[0], 6) for k in range(3)]}", flush=True)
print("", flush=True)
for n_ in list(V)[1:]:
    rep(f"{n_} contra X2", V[n_][0], ref)
    csv(V[n_][1], "ens_lam_" + n_.replace(" ", "_").replace("=", "").replace("(", "").replace(")", "").replace("λ", "l") + ".csv")
print("\nlisto", flush=True)
