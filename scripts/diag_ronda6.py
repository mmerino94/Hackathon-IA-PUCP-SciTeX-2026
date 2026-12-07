"""28 nov · ronda 6: compuertas baratas (CPU) de las propuestas de Terra, Hydrogen y Fable. CV con origen móvil.

  VCS (Terra B1, compuerta V1): estado de fondo de valle. Índice de depresión v = (G_σ·z − z)/(escala local + 50 m);
      en cada bloque de 15 km, pesos suaves w_V = sigmoid((v − mediana del bloque)/0.5) y w_R = 1 − w_V;
      C_V, C_R = medias ponderadas; D_V = C_V − C_R. Oráculos del B1 lineal (λ = 100):
      bandas · media + D_V · bandas + D_V. Compuerta V1: ≥ +0.008 sobre bandas.
  GFS (Hydrogen, ronda 5, M1): B1 lineal de bandas + 45 componentes principales del GFS 17×13 completo en t−3, t, t+3,
      conjunto y secuencial (primero bandas → 3 km; después GFS → residuo).
  FIAB (Fable B.1): fiabilidad de cada componente predicho por la etapa 1 fisbm (bandas a5/b5, contrastes x5/y5):
      R² y pendiente verdad~predicción por variable y corte.
Corre en Modal (CPU): modal run scripts/modal_b1.py --script diag_ronda6.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter

from etapa1_fisica import matriz_banda, matriz_momento
from hackathon.data import ARTIFACTS, EVAL_HOURS, OFICIAL, fold_masks, load, oof_rows, shift_idx

d = load(); ntr = d.n_tr; HR = d.times.hour.values; C = np.asarray(OFICIAL); OOF = oof_rows(d)
Y4 = d.Y.astype(np.float64); Yf = Y4.reshape(ntr, -1); H = np.eye(24)[HR]; dem = d.dem.astype(np.float64)
sc = lambda p, y: 1 - (np.sqrt(((p - y) ** 2).reshape(-1, 4).mean(0)) / C).mean()
fid = np.zeros(len(OOF), int)
for k in range(3):
    fid[np.isin(OOF, np.where(fold_masks(d, k)[1])[0])] = k
estado = lambda Pm, A: np.einsum("cp,npv->ncv", Pm, A.reshape(len(A), -1, 4)).reshape(len(A), -1)

# ------------------------------------------------ matrices de estado
Pa, Pb = matriz_banda(dem, 5, True), matriz_banda(dem, 5, False)
P15 = np.zeros((98, 2450)); idx = np.arange(2450).reshape(70, 35)
for j in range(14):
    for i in range(7):
        P15[j * 7 + i, idx[j * 5:(j + 1) * 5, i * 5:(i + 1) * 5].ravel()] = 1 / 25
dep = gaussian_filter(dem, 2.0, mode="reflect") - dem
esc = np.sqrt(np.maximum(uniform_filter(dem ** 2, 9, mode="reflect") - uniform_filter(dem, 9, mode="reflect") ** 2, 0))
v = dep / (esc + 50.0)
PV, PR = np.zeros((98, 2450)), np.zeros((98, 2450))
for j in range(14):
    for i in range(7):
        px = idx[j * 5:(j + 1) * 5, i * 5:(i + 1) * 5].ravel(); vb = v.ravel()[px]
        a = 1 / (1 + np.exp(-(vb - np.median(vb)) / 0.5))
        PV[j * 7 + i, px] = a / a.sum(); PR[j * 7 + i, px] = (1 - a) / (1 - a).sum()
print(f"VCS: v en [{v.min():.2f}, {v.max():.2f}] · masa media del valle por bloque {np.mean([(PV[r] > 0).sum() for r in range(98)]):.0f} px", flush=True)
S_b = np.column_stack([estado(Pa, Y4), estado(Pb, Y4)])
S_m = estado(P15, Y4); S_dv = estado(PV, Y4) - estado(PR, Y4)


def oraculo(S, lam=100.0):
    r = []
    for k in range(3):
        tr, va = fold_masks(d, k); fl = np.where(tr[:ntr])[0]; ev = np.where(va[:ntr] & np.isin(HR[:ntr], EVAL_HOURS))[0]
        mu, sd = S[fl].mean(0), S[fl].std(0) + 1e-9; Z = np.column_stack([(S[fl] - mu) / sd, H[fl] * 3]); ym = Yf[fl].mean(0)
        B = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (Yf[fl] - ym))
        r.append(sc(np.column_stack([(S[ev] - mu) / sd, H[ev] * 3]) @ B + ym, Yf[ev]))
    return np.array(r)


print("\nVCS · oráculos del B1 lineal (cortes · media)", flush=True)
ref = oraculo(S_b)
for nom, S in (("bandas", S_b), ("media + D_V", np.column_stack([S_m, S_dv])), ("bandas + D_V", np.column_stack([S_b, S_dv]))):
    r = oraculo(S) if nom != "bandas" else ref
    print(f"  {nom:14s} {np.round(r, 4).tolist()} · media {r.mean():.4f} · Δ vs bandas {r.mean() - ref.mean():+.4f}", flush=True)

# ------------------------------------------------ GFS completo (Hydrogen)
X = d.X.astype(np.float64); Xz = ((X - X[:ntr].mean((0, 1, 2))) / X[:ntr].std((0, 1, 2))).reshape(d.n, -1)
lag = {h: shift_idx(d.times, h, ntr) for h in (-3, 3)}
G3 = np.column_stack([Xz, Xz[lag[-3]], Xz[lag[3]]])
print("\nGFS · B1 lineal de bandas (oráculo) + 45 componentes del GFS 17×13 en t−3, t, t+3", flush=True)
res = {"bandas": [], "conjunto": [], "secuencial λ=300": [], "secuencial λ=3000": []}
for k in range(3):
    tr, va = fold_masks(d, k); fl = np.where(tr[:ntr])[0]; ev = np.where(va[:ntr] & np.isin(HR[:ntr], EVAL_HOURS))[0]
    gm = G3[fl].mean(0); _, _, vt = np.linalg.svd(G3[fl] - gm, full_matrices=False); pcs = lambda r_: (G3[r_] - gm) @ vt[:45].T
    def ajusta(S_tr, Y_tr, lam):
        mu, sd = S_tr.mean(0), S_tr.std(0) + 1e-9; Z = np.column_stack([(S_tr - mu) / sd, H[fl] * 3]); ym = Y_tr.mean(0)
        B = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (Y_tr - ym))
        return lambda S_, filas: np.column_stack([(S_ - mu) / sd, H[filas] * 3]) @ B + ym
    fb = ajusta(S_b[fl], Yf[fl], 100.0); pb = fb(S_b[ev], ev); res["bandas"].append(sc(pb, Yf[ev]))
    fc = ajusta(np.column_stack([S_b[fl], pcs(fl)]), Yf[fl], 100.0)
    res["conjunto"].append(sc(fc(np.column_stack([S_b[ev], pcs(ev)]), ev), Yf[ev]))
    rtr = Yf[fl] - fb(S_b[fl], fl)
    for lam in (300.0, 3000.0):
        fg = ajusta(pcs(fl), rtr, lam); res[f"secuencial λ={lam:g}"].append(sc(pb + fg(pcs(ev), ev), Yf[ev]))
for n_, r in res.items():
    r = np.array(r); print(f"  {n_:18s} {np.round(r, 4).tolist()} · media {r.mean():.4f} · Δ vs bandas {r.mean() - np.mean(res['bandas']):+.4f}", flush=True)

# ------------------------------------------------ fiabilidad de los componentes predichos (Fable B.1)
z = np.load(os.path.join(ARTIFACTS, "models", "_e1fis_final", "etapa1_fisbm_bandas.npz"))
Pm = {"a5": Pa, "b5": Pb, "x5": matriz_momento(5, "x"), "y5": matriz_momento(5, "y")}
Yo = Y4[OOF]
print("\nFIAB · componentes de fisbm: R² y pendiente verdad~predicción por variable (cortes 1/2/3)", flush=True)
for k_, P_ in Pm.items():
    ver = estado(P_, Yo).reshape(len(OOF), 98, 4); pre = z[f"oof_{k_}"].astype(np.float64).reshape(len(OOF), 98, 4)
    for vv, nv in enumerate(["RH", "T", "U", "V"]):
        r2s, ps = [], []
        for c in range(3):
            m = fid == c; t = ver[m][..., vv] - ver[m][..., vv].mean(0); p = pre[m][..., vv] - pre[m][..., vv].mean(0)
            r2s.append(1 - ((t - p) ** 2).sum() / (t ** 2).sum()); ps.append((t * p).sum() / max((p ** 2).sum(), 1e-12))
        print(f"  {k_} {nv:2s} R² {np.round(r2s, 3).tolist()} · pendiente {np.round(ps, 2).tolist()}", flush=True)
print("\nlisto", flush=True)
