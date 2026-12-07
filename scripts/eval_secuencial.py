"""28 nov · ronda 6, Fable B.1 («estado a la carta»): B1 lineal secuencial. Primero bandas → 3 km (por hora y antigüedad,
λ = 100); después los componentes extra predichos (contrastes x/y, contraste de valle) → residuo de ese mapa (ridge λ_x).
El mapa de las bandas no cambia por los extras. Se compara dentro de X2 (público 0.52518) reemplazando la pieza de bandas.
Uso: modal run scripts/modal_b1.py --script "eval_secuencial.py NOMBRE5 NOMBRE3 EXTRA..." (p. ej. fisbm fiszm x5 y5)."""
import os
import sys

ARGS = sys.argv[1:]
N5, N3, EXTRAS = ARGS[0], ARGS[1], tuple(ARGS[2:])
_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_estados_final.py")).read()
exec(_src.split('VAR = {"G": {}')[0])
from etapa1_fisica import matriz_valle

if "v5" in EXTRAS:
    PM["v5"] = matriz_valle(dem, 5); YS["v5"] = banda(PM["v5"], Yv); ens["v5"] = (banda(PM["v5"], base_o), banda(PM["v5"], base_t))
    CS["v5"] = banda(PM["v5"], Yall).reshape(ntr, -1)
for nom, partes in ((N5, (N5 + "a", N5 + "b")), (N3, (N3 + "a", N3 + "b"))):
    if not os.path.exists(os.path.join(FIN, f"etapa1_{nom}_bandas.npz")):
        zs = [np.load(os.path.join(FIN, f"etapa1_{p_}_bandas.npz")) for p_ in partes]
        np.savez(os.path.join(FIN, f"etapa1_{nom}_bandas.npz"), **{k: (zs[0][k].astype(np.float64) + zs[1][k].astype(np.float64)) / 2 for k in zs[0].files})


def estados(nombre, claves):
    z = np.load(os.path.join(FIN, f"etapa1_{nombre}_bandas.npz")); bo, bt = {}, {}
    for k in claves:
        no, nt = z[f"oof_{k}"].astype(np.float64).reshape(len(OOF), 98, 4), z[f"test_{k}"].astype(np.float64).reshape(len(TEST), 98, 4)
        bo[k], bt[k], W = combina(ens[k][0], ens[k][1], no, nt, YS[k])
    return (np.column_stack([bo[k].reshape(len(OOF), -1) for k in claves]), np.column_stack([bt[k].reshape(len(TEST), -1) for k in claves]),
            np.column_stack([CS[k] for k in claves]))


def secuencial(nombre, extras, lam_x):
    Bo, Bt, CBb = estados(nombre, ("a5", "b5")); Xo, Xt, CBx = estados(nombre, extras)
    kw = {"tau": 60.0, "lam_h": 3000.0}; out_o = np.empty((len(OOF), P, 4), np.float32)
    def uno(tr, Fb, Fx, filas):
        fit = ajusta(CBb, tr, 100.0, **kw)
        t8 = tr[np.isin(HORA[tr], np.arange(0, 24, 3))]    # el mapa por hora solo existe en las 8 horas evaluadas
        res = Yf[t8] - predice(fit, CBb[t8], t8).reshape(len(t8), -1).astype(np.float64)
        mu, sd = CBx[t8].mean(0), CBx[t8].std(0) + 1e-9; Z = (CBx[t8] - mu) / sd; rm = res.mean(0)
        Bx = np.linalg.solve(Z.T @ Z + lam_x * np.eye(Z.shape[1]), Z.T @ (res - rm))
        p = predice(fit, Fb, filas).reshape(len(filas), -1).astype(np.float64) + ((Fx - mu) / sd) @ Bx + rm
        p = p.reshape(-1, P, 4); p[..., 0] = np.clip(p[..., 0], 0, 100)
        return p.astype(np.float32)
    for k in range(3):
        tr, va = fold_masks(d, k); tr = np.where(tr[: d.n_tr])[0]; m = fid == k
        out_o[m] = uno(tr, Bo[m], Xo[m], OOF[m])
    return out_o, uno(np.arange(d.n_tr), Bt, Xt, TEST)


VAR = {"G": {}, "LH": {"tau": 60.0, "lam_h": 3000.0}}
p3, p5 = piezas("mixfisz", "b1fz"), piezas("mixfisb", "b1fb")
n3, n5 = piezas("mixfiszm", "b1fzn"), piezas("mixfisbm", "b1fbn")
qx5, qx3 = pieza_bandas("fisbm"), pieza_bandas("fiszm")
qb5, qb3 = pieza_bandas(N5), pieza_bandas(N3)
junta = lambda *ps: ([x for p_ in ps for x in p_[0]], [x for p_ in ps for x in p_[1]])
bq = lambda q: ([q["LH"][0]], [q["LH"][1]])
prom = lambda a, b: tuple((a[i].astype(np.float64) + b[i].astype(np.float64)) / 2 for i in range(2))
V = {"X2": prom(arma(*junta(p3["G"], n3["G"], bq(qx3))), arma(*junta(p5["LH"], n5["LH"], bq(qx5)), True))}
if N5 != "fisbm":
    V[f"X2 con bandas de {N5}"] = prom(arma(*junta(p3["G"], n3["G"], bq(qb3))), arma(*junta(p5["LH"], n5["LH"], bq(qb5)), True))
for lam_x in (300.0, 1000.0, 3000.0):
    s5, s3 = secuencial(N5, EXTRAS, lam_x), secuencial(N3, EXTRAS, lam_x)
    print(f"  secuencial bandas → {'+'.join(EXTRAS)} λ_x={lam_x:g}: pieza sola A5 {score(s5[0], Y)[0]:.5f} (solo bandas {score(qb5['LH'][0], Y)[0]:.5f})", flush=True)
    V[f"X2 secuencial λ_x={lam_x:g}"] = prom(arma(*junta(p3["G"], n3["G"], ([s3[0]], [s3[1]]))), arma(*junta(p5["LH"], n5["LH"], ([s5[0]], [s5[1]])), True))
    V[f"X2 + secuencial λ_x={lam_x:g}"] = prom(arma(*junta(p3["G"], n3["G"], bq(qb3), ([s3[0]], [s3[1]]))),
                                               arma(*junta(p5["LH"], n5["LH"], bq(qb5), ([s5[0]], [s5[1]])), True))
print("\nCV honesto (8 decimales):", flush=True)
for n_, (ho, _) in V.items():
    print(f"  {n_:32s} CV {score(ho, Y)[0]:.8f} · cortes {[round(score(ho[fid == k], Y[fid == k])[0], 6) for k in range(3)]}", flush=True)
print("", flush=True)
for n_ in V:
    if n_ != "X2":
        rep(f"{n_} contra X2", V[n_][0], V["X2"][0])
        csv(V[n_][1], f"ens_sec_{N5}_{'_'.join(EXTRAS)}_" + n_.replace(" ", "_").replace("=", "").replace("+", "mas") + ".csv")
print("\nlisto", flush=True)
