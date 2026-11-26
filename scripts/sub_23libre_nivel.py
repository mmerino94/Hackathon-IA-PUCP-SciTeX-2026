"""Submission: 23 libre + B1 lineal + red B1 con nivel de ruido como entrada (k elegido por hora y variable con los
cortes 1-2) en lugar de r2 + r2_b7 (6 semillas) + B1 iterado; 00 UTC aparte. CV esperado ≈ 0.5110."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np, pandas as pd
from hackathon import registry
from hackathon.data import ARTIFACTS, FOLDS, P, REPO, VARS, fold_masks, load, oof_rows, test_rows
from hackathon.ensemble import blend, fit_weights, honest_stack
from hackathon.metrics import score
d = load(); OOF, TEST = oof_rows(d), test_rows(d)
Y = d.Y.reshape(d.n_tr, P, 4)[OOF]; t = d.times[OOF]; hr, hr_te = t.hour.values, d.times[TEST].hour.values
fid = np.zeros(len(OOF), int)
for k, (x, y) in enumerate(FOLDS): fid[(t >= x) & (t < y)] = k
base = "23_libre"
bo = np.load(f"{ARTIFACTS}/b1/base_{base}_oof.npy"); bt = np.load(f"{ARTIFACTS}/b1/base_{base}_test.npy")
Yf = d.Y.astype(np.float64).reshape(d.n_tr, -1); H = np.eye(24)[d.times.hour.values]
gr = lambda A: A.astype(np.float64).reshape(len(A), 14, 5, 7, 5, 4).mean((2, 4)).reshape(len(A), -1); co = gr(d.Y)
def ridge(tr, Fx, filas):
    mu, sd = co[tr].mean(0), co[tr].std(0) + 1e-9; Z = np.column_stack([(co[tr] - mu) / sd, H[tr] * 3]); ym = Yf[tr].mean(0)
    W = np.linalg.solve(Z.T @ Z + 100 * np.eye(Z.shape[1]), Z.T @ (Yf[tr] - ym))
    p = (np.column_stack([(Fx - mu) / sd, H[filas] * 3]) @ W + ym).reshape(-1, P, 4); p[..., 0] = np.clip(p[..., 0], 0, 100); return p.astype(np.float32)
lo = np.empty_like(bo)
for k in range(3):
    tr, va = fold_masks(d, k); tr = np.where(tr[: d.n_tr])[0]; mva = np.isin(OOF, np.where(va)[0]); lo[mva] = ridge(tr, gr(bo[mva]), OOF[mva])
lt = ridge(np.arange(d.n_tr), gr(bt), TEST)
dn = f"{ARTIFACTS}/models/b1_v5_gaussboot_niv_{base}"
KS = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
Ko = {k: np.load(f"{dn}/oof_k{k}.npy") for k in KS}; Kt = {k: np.load(f"{dn}/test_k{k}.npy") for k in KS}
elo, elt = np.empty_like(Ko[1.0]), np.empty_like(Kt[1.0]); elec = {}
for h in range(0, 24, 3):
    for v in range(4):
        m12 = (hr == h) & (fid < 2)
        kb = min(KS, key=lambda k_: ((Ko[k_][m12, :, v] - Y[m12, :, v]) ** 2).mean()); elec[h, v] = kb
        elo[hr == h, :, v] = Ko[kb][hr == h, :, v]; elt[hr_te == h, :, v] = Kt[kb][hr_te == h, :, v]
print("k por hora (RH,T,U,V):", {h: [elec[h, v] for v in range(4)] for h in range(0, 24, 3)})
otras = [registry.load_model(n)[:2] for n in (f"b1_gfs_r2_b7x6_{base}", f"b1_it_r2_iter_{base}", f"b1_it_r2_b7_iter_{base}")]
po = [bo, lo, elo] + [o for o, _ in otras]; pt = [bt, lt, elt] + [t_ for _, t_ in otras]
hon = np.empty_like(bo); te = np.empty_like(bt)
for horas in ([0], [3, 6, 9, 12, 15, 18, 21]):
    m, mt = np.isin(hr, horas), np.isin(hr_te, horas)
    hon[m] = honest_stack([p[m] for p in po], Y[m], fid[m]); te[mt] = blend([p[mt] for p in pt], fit_weights([p[m] for p in po], Y[m]))
print(f"CV honesto {score(hon, Y)[0]:.4f} · por corte {[round(score(hon[fid == k], Y[fid == k])[0], 4) for k in range(3)]}")
ss = pd.read_csv(os.path.join(REPO, "data", "sample_submission.csv"), usecols=["id"]); parts = ss["id"].str.split("_", expand=True)
tkey = pd.Series(np.arange(len(TEST)), index=d.times[TEST].strftime("%Y%m%d%H"))
ti = tkey.reindex(parts[0]).values.astype(int); px = parts[1].astype(int).values * 35 + parts[2].astype(int).values
out = pd.DataFrame({"id": ss["id"]})
for k, v in enumerate(VARS): out[v] = te[ti, px, k].round(3)
assert len(out) == 646800 and out[VARS].notna().all().all()
out.to_csv(os.path.join(REPO, "submissions", "ens_23_libre_nivel.csv"), index=False); print("ok submissions/ens_23_libre_nivel.csv")
