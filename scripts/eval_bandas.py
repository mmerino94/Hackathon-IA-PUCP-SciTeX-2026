"""28 nov · ronda 5, compuerta 2 de Fable B.1: ¿la etapa 1 puede PREDECIR las bandas de altura?

Etapa 1 con bandas (etapa1_fisica.py bnd5 / bnd3, semillas 10–14) contra su control (r5_ref / r3_ref, mismas semillas):
  1. cabeza de 15 km: combinación honesta con ensamble + red de A' (como eval_fisica.py); no debe empeorar más de 0.0005
  2. B1 lineal solo (oráculo entrenado con la verdad, aplicado a lo predicho), honesto por corte:
       S0  bloques de 15 km: ensamble + red de A' + esta red (combinación convexa honesta)
       S1  bandas: ensamble (bandas de su campo de 3 km) + bandas de esta red (combinación convexa honesta)
       S2  bandas armadas con la media de S0 y el contraste alta − baja de esta red (contraste combinado con el del ensamble)
     compuerta: max(S1, S2) − S0 ≥ +0.0015
  3. si pasa: el B1 lineal de bandas como pieza extra de A5 y de A5 + B' (mezcla convexa honesta, 00 UTC aparte)
Corre en Modal (CPU): modal run scripts/modal_b1.py --script "eval_bandas.py bnd5 r5_ref"
"""
import os
import sys

NOM, REFN = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("bnd5", "r5_ref")
sys.argv = [sys.argv[0], "T"]
_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_b1lin.py")).read()
exec(_src.split("p3 = piezas(")[0])
from hackathon.ensemble import convex_weights
from etapa1_fisica import matriz_banda

ntr = d.n_tr; Cc = np.asarray(OFICIAL); OUTF = os.path.join(MD, "_e1fis"); B1d = os.path.join(ARTIFACTS, "b1")
cv = lambda p, y: 1 - (np.sqrt(((p - y) ** 2).reshape(-1, 4).mean(0)) / Cc).mean()
dem = d.dem.astype(np.float64)
Pa, Pb = matriz_banda(dem, 5, True), matriz_banda(dem, 5, False)
na = (Pa > 0).sum(1)[:, None]; nb = (Pb > 0).sum(1)[:, None]                    # píxeles por banda y bloque
banda = lambda Pm, A: np.einsum("cp,npv->ncv", Pm, A.reshape(len(A), -1, 4).astype(np.float64))   # → (n, 98, 4)

Yv = Y.astype(np.float64)                                                       # (351, 2450, 4)
y5 = Yv.reshape(-1, 14, 5, 7, 5, 4).mean((2, 4)).reshape(len(Yv), 98, 4)
ya, yb = banda(Pa, Yv), banda(Pb, Yv)
ens5 = np.load(os.path.join(B1d, "etapa1_final_liviano_enc.npz"))["oof"].astype(np.float64).reshape(-1, 98, 4)
dp5 = np.load(os.path.join(B1d, "etapa1_dp.npz"))["oof"].astype(np.float64).reshape(-1, 98, 4)
base3 = np.load(os.path.join(B1d, "base_liviano_enc_oof.npy")).astype(np.float64)
ea, eb_ = banda(Pa, base3), banda(Pb, base3)
LB = lambda n_, k_: np.load(os.path.join(OUTF, f"{n_}_b{k_}.npy")).astype(np.float64).reshape(len(OOF), 98, 4)
n5, na_, nb_ = LB(NOM, 5), LB(NOM, "a5"), LB(NOM, "b5"); r5 = LB(REFN, 5)


def combo(piezas, y):
    out = np.empty_like(piezas[0])
    for k in range(3):
        W = np.stack([convex_weights([p[fid != k] for p in piezas], y[fid != k], v) for v in range(4)], 1)
        out[fid == k] = sum(W[i][None, None, :] * p[fid == k] for i, p in enumerate(piezas))
    out[..., 0] = np.clip(out[..., 0], 0, 100)
    return out


c_ref = combo([ens5, dp5, r5], y5); c_new = combo([ens5, dp5, n5], y5)
print(f"1 · cabeza de 15 km (ensamble + red A' + red): {REFN} {cv(c_ref, y5):.5f} · {NOM} {cv(c_new, y5):.5f} · Δ "
      f"{cv(c_new, y5) - cv(c_ref, y5):+.5f} · cortes {[round(cv(c_new[fid == k], y5[fid == k]) - cv(c_ref[fid == k], y5[fid == k]), 5) for k in range(3)]}",
      flush=True)
print(f"  bandas sola red: alta {cv(na_, ya):.4f} · baja {cv(nb_, yb):.4f} · ensamble: alta {cv(ea, ya):.4f} · baja {cv(eb_, yb):.4f}", flush=True)
s_a, s_b = combo([ea, na_], ya), combo([eb_, nb_], yb)
print(f"  bandas combinadas: alta {cv(s_a, ya):.4f} · baja {cv(s_b, yb):.4f}", flush=True)
# contraste alta − baja
yc, ec, nc = ya - yb, ea - eb_, na_ - nb_
def r2(p, y):
    return 1 - ((p - y) ** 2).sum((0, 1)) / ((y - y.mean(0)) ** 2).sum((0, 1))
cc = np.empty_like(nc)
for k in range(3):
    for v in range(4):
        m_ = fid != k; e_, n__ = ec[m_][..., v].ravel(), nc[m_][..., v].ravel(); t_ = yc[m_][..., v].ravel()
        A_ = np.column_stack([e_, n__]); w_ = np.clip(np.linalg.lstsq(A_, t_, rcond=None)[0], 0, None)
        cc[fid == k, :, v] = w_[0] * ec[fid == k][..., v] + w_[1] * nc[fid == k][..., v]
print(f"  R² del contraste alta − baja (RH, T, U, V): ensamble {np.round(r2(ec, yc), 3).tolist()} · red {np.round(r2(nc, yc), 3).tolist()} · "
      f"combinado {np.round(r2(cc, yc), 3).tolist()}", flush=True)

# ------------------------------------------------ 2: B1 lineal de bandas contra el de bloques
CO5 = d.Y.astype(np.float64).reshape(ntr, 14, 5, 7, 5, 4).mean((2, 4)).reshape(ntr, -1)
Yall = d.Y.astype(np.float64)
CBa, CBb = banda(Pa, Yall).reshape(ntr, -1), banda(Pb, Yall).reshape(ntr, -1)
CB = np.column_stack([CBa, CBb])


def lineal_b(Ftr, Fo, lam):
    out = np.empty((len(OOF), P, 4), np.float32)
    for k in range(3):
        tr, va = fold_masks(d, k); tr = np.where(tr[:ntr])[0]; m_ = fid == k
        mu, sd = Ftr[tr].mean(0), Ftr[tr].std(0) + 1e-9; ym = Yf[tr].mean(0)
        Z = np.column_stack([(Ftr[tr] - mu) / sd, H[tr] * 3]); B = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (Yf[tr] - ym))
        p = (np.column_stack([(Fo[m_] - mu) / sd, H[OOF[m_]] * 3]) @ B + ym).reshape(-1, P, 4); p[..., 0] = np.clip(p[..., 0], 0, 100)
        out[m_] = p
    return out


S = {}
S["S0 bloques (ens + A' + red)"] = lineal_b(CO5, c_new.reshape(len(OOF), -1), 100)
S["S0 bloques control"] = lineal_b(CO5, c_ref.reshape(len(OOF), -1), 100)
for lam in (100.0, 300.0, 1000.0):
    S[f"S1 bandas combinadas λ={lam:g}"] = lineal_b(CB, np.column_stack([s_a.reshape(len(OOF), -1), s_b.reshape(len(OOF), -1)]), lam)
    a2 = c_new + (nb / 25.0)[None] * cc; b2 = c_new - (na / 25.0)[None] * cc      # media de S0 + contraste combinado
    S[f"S2 media S0 + contraste λ={lam:g}"] = lineal_b(CB, np.column_stack([a2.reshape(len(OOF), -1), b2.reshape(len(OOF), -1)]), lam)
print("\n2 · B1 lineal solo (score a 3 km, cortes)", flush=True)
p0 = S["S0 bloques (ens + A' + red)"]; s0 = score(p0, Y)[0]
for n_, p in S.items():
    dk = [round(score(p[fid == k], Y[fid == k])[0] - score(p0[fid == k], Y[fid == k])[0], 5) for k in range(3)]
    print(f"  {n_:34s} {score(p, Y)[0]:.5f} · Δ vs S0 {score(p, Y)[0] - s0:+.5f} · cortes {dk}", flush=True)
mejor = max([n_ for n_ in S if n_.startswith(("S1", "S2"))], key=lambda n_: score(S[n_], Y)[0])
gana = score(S[mejor], Y)[0] - s0
print(f"  compuerta 2 (≥ +0.0015): mejor {mejor} {gana:+.5f} → {'PASA' if gana >= 0.0015 else 'no pasa'}", flush=True)

# ------------------------------------------------ 3: como pieza extra de la mezcla
VAR = {"G": {}, "LH": {"tau": 60.0, "lam_h": 3000.0}}
p5 = piezas("mixfisb", "b1fb")
lb = S[mejor]; lbt = np.zeros((len(TEST), P, 4), np.float32)   # sin test todavía: solo CV
def arma_cv(po, con_b=False, extra=None):
    po = [blo] + po + (list(Bp[0]) if con_b else []) + ([extra] if extra is not None else [])
    pt = [np.zeros((len(TEST), P, 4), np.float32)] * len(po)
    return mezcla(po, pt)[0]
for v in ("G", "LH"):
    a0 = arma_cv(p5[v][0], True); a1 = arma_cv(p5[v][0], True, lb)
    print(f"\n3 · A5{v}+B' (con temporal) {score(a0, Y)[0]:.5f} → + B1 lineal de bandas {score(a1, Y)[0]:.5f}", flush=True)
    rep(f"A5{v}+B' + bandas contra A5{v}+B'", a1, a0)
print("\nlisto", flush=True)
