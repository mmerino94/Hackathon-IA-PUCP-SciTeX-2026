"""28 nov · ronda 11: cribado de variantes de la etapa 1 (scripts/etapa1_fisica.py q_*; 5 semillas pareadas, 3 cortes)
contra el control q_ref (bm5: A5 + bandas + contrastes como tareas auxiliares). Para cada variante, honesto por corte:
  1. gran escala de 15 y 21 km: ensamble + red de A' + esta red (combinación convexa por variable)
  2. bandas de altura: ensamble + esta red
  3. B1 lineal de bandas solo (ridge λ = 100, oráculo con bandas verdaderas → aplicado a las bandas predichas), a 3 km
Compuerta para pasar a la confirmación: (3) ≥ +0.0008 y (1, 15 km) ≥ +0.0005 sobre el control, con ≥ 2 de 3 cortes a favor
y ninguno por debajo de −0.0010.
Uso: modal run scripts/modal_b1.py --script "eval_r11.py q_ref q_ts q_mix ..." (el primero es el control)."""
import os
import sys

NOMBRES = sys.argv[1:] or ["q_ref", "q_ts", "q_mix", "q_bag", "q_ev", "q_sol"]
sys.argv = [sys.argv[0], "T"]
_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_b1lin.py")).read()
exec(_src.split("p3 = piezas(")[0])
from hackathon.ensemble import convex_weights
from etapa1_fisica import matriz_banda

ntr = d.n_tr; Cc = np.asarray(OFICIAL); OUTF = os.path.join(MD, "_e1fis"); B1d = os.path.join(ARTIFACTS, "b1")
cv = lambda p, y: 1 - (np.sqrt(((p - y) ** 2).reshape(-1, 4).mean(0)) / Cc).mean()
dem = d.dem.astype(np.float64); Pa, Pb = matriz_banda(dem, 5, True), matriz_banda(dem, 5, False)
banda = lambda Pm, A: np.einsum("cp,npv->ncv", Pm, A.reshape(len(A), -1, 4).astype(np.float64))
Yv = Y.astype(np.float64)
yb = {5: Yv.reshape(-1, 14, 5, 7, 5, 4).mean((2, 4)).reshape(len(Yv), -1, 4), 7: Yv.reshape(-1, 10, 7, 5, 7, 4).mean((2, 4)).reshape(len(Yv), -1, 4)}
ya, ybj = banda(Pa, Yv), banda(Pb, Yv)
ens = {b: np.load(os.path.join(B1d, f"etapa1_final_liviano_enc{'' if b == 5 else '_b7'}.npz"))["oof"].astype(np.float64).reshape(len(OOF), -1, 4) for b in (5, 7)}
dp = {b: np.load(os.path.join(B1d, f"etapa1_dp{'' if b == 5 else '_b7'}.npz"))["oof"].astype(np.float64).reshape(len(OOF), -1, 4) for b in (5, 7)}
base3 = np.load(os.path.join(B1d, "base_liviano_enc_oof.npy")).astype(np.float64); ea, eb_ = banda(Pa, base3), banda(Pb, base3)
Yall = d.Y.astype(np.float64); CB = np.column_stack([banda(Pa, Yall).reshape(ntr, -1), banda(Pb, Yall).reshape(ntr, -1)])
LB = lambda n_, k_: np.load(os.path.join(OUTF, f"{n_}_b{k_}.npy")).astype(np.float64).reshape(len(OOF), -1, 4)


def combo(piezas_, y):
    out = np.empty_like(piezas_[0])
    for k in range(3):
        W = np.stack([convex_weights([p[fid != k] for p in piezas_], y[fid != k], v) for v in range(4)], 1)
        out[fid == k] = sum(W[i][None, None, :] * p[fid == k] for i, p in enumerate(piezas_))
    out[..., 0] = np.clip(out[..., 0], 0, 100)
    return out


def lineal_b(Fo, lam=100.0):
    out = np.empty((len(OOF), P, 4), np.float32)
    for k in range(3):
        tr, va = fold_masks(d, k); tr = np.where(tr[:ntr])[0]; m_ = fid == k
        mu, sd = CB[tr].mean(0), CB[tr].std(0) + 1e-9; ym = Yf[tr].mean(0)
        Z = np.column_stack([(CB[tr] - mu) / sd, H[tr] * 3]); B_ = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (Yf[tr] - ym))
        p = (np.column_stack([(Fo[m_] - mu) / sd, H[OOF[m_]] * 3]) @ B_ + ym).reshape(-1, P, 4); p[..., 0] = np.clip(p[..., 0], 0, 100)
        out[m_] = p
    return out


R = {}
for n in NOMBRES:
    r = {}
    for b in (5, 7):
        c = combo([ens[b], dp[b], LB(n, b)], yb[b]); r[f"g{b}"] = (cv(c, yb[b]), [cv(c[fid == k], yb[b][fid == k]) for k in range(3)])
    sa, sb = combo([ea, LB(n, "a5")], ya), combo([eb_, LB(n, "b5")], ybj)
    r["bandas"] = ((cv(sa, ya) + cv(sb, ybj)) / 2, [(cv(sa[fid == k], ya[fid == k]) + cv(sb[fid == k], ybj[fid == k])) / 2 for k in range(3)])
    pl = lineal_b(np.column_stack([sa.reshape(len(OOF), -1), sb.reshape(len(OOF), -1)]))
    r["lineal"] = (score(pl, Y)[0], [score(pl[fid == k], Y[fid == k])[0] for k in range(3)]); r["_pl"] = pl
    R[n] = r
    print(f"{n}: 15 km {r['g5'][0]:.5f} · 21 km {r['g7'][0]:.5f} · bandas {r['bandas'][0]:.5f} · B1 lineal de bandas {r['lineal'][0]:.5f}", flush=True)
ref = R[NOMBRES[0]]
print(f"\nDiferencias contra {NOMBRES[0]} (total · por corte)", flush=True)
for n in NOMBRES[1:]:
    r = R[n]; txt = []
    for clave, nom in (("g5", "15 km"), ("g7", "21 km"), ("bandas", "bandas"), ("lineal", "B1 lineal de bandas")):
        dk = [round(a - b_, 4) for a, b_ in zip(r[clave][1], ref[clave][1])]
        txt.append(f"{nom} {r[clave][0] - ref[clave][0]:+.5f} {dk}")
    dl = r["lineal"][0] - ref["lineal"][0]; dkl = [a - b_ for a, b_ in zip(r["lineal"][1], ref["lineal"][1])]
    pasa = dl >= 0.0008 and (r["g5"][0] - ref["g5"][0]) >= 0.0005 and sum(x > 0 for x in dkl) >= 2 and min(dkl) > -0.0010
    print(f"  {n:7s} " + " · ".join(txt) + f" → {'PASA' if pasa else 'no pasa'}", flush=True)
    rep(f"    B1 lineal de bandas: {n} contra {NOMBRES[0]}", R[n]["_pl"], ref["_pl"])
print("\nlisto", flush=True)
