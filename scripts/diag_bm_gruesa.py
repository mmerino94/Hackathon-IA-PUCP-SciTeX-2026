"""28 nov · ¿la etapa 1 entrenada con bandas + contrastes (fisbm, fisbb) tiene mejor gran escala de 15/21 km que la de A5 (fisb)?
Combinación por variable con mixdp (ensamble + red de A'), α honesto por corte (como run_etapa1.py). Corre en Modal (CPU)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
from hackathon.data import ARTIFACTS, FOLDS, OFICIAL, fold_masks, load, oof_rows
d = load(); OOF = oof_rows(d); C = np.asarray(OFICIAL)
fid = np.zeros(len(OOF), int)
for k in range(3):
    fid[np.isin(OOF, np.where(fold_masks(d, k)[1])[0])] = k
pt = lambda p, y: 1 - (np.sqrt(((p - y) ** 2).reshape(-1, 4).mean(0)) / C).mean()
FIN = os.path.join(ARTIFACTS, "models", "_e1fis_final"); B1 = os.path.join(ARTIFACTS, "b1")
for b, suf in ((5, ""), (7, "_b7")):
    y = d.Y.astype(np.float64).reshape(d.n_tr, 70 // b, b, 35 // b, b, 4).mean((2, 4))[OOF]
    ref = np.load(os.path.join(B1, f"etapa1_mixdp{suf}.npz"))["oof"].astype(np.float64)
    A5 = np.load(os.path.join(B1, f"etapa1_mixfisb{suf}.npz"))["oof"].astype(np.float64)
    print(f"bloque {b}: mixdp {pt(ref, y):.5f} · A5 (mixfisb) {pt(A5, y):.5f} · cortes {[round(pt(A5[fid == k], y[fid == k]), 5) for k in range(3)]}", flush=True)
    for nom in ("fisbb", "fisbm", "fiszb", "fiszm"):
        red = np.load(os.path.join(FIN, f"etapa1_{nom}_bandas.npz"))[f"oof_{b}"].astype(np.float64)
        mix = np.empty_like(ref)
        for k in range(3):
            m = fid != k
            al = np.clip([((y[m][..., v] - ref[m][..., v]) * (red[m][..., v] - ref[m][..., v])).sum() / (((red[m][..., v] - ref[m][..., v]) ** 2).sum() + 1e-12) for v in range(4)], 0, 1)
            mix[fid == k] = ref[fid == k] + al * (red[fid == k] - ref[fid == k])
        print(f"  {nom}: red sola {pt(red, y):.5f} · combinada con mixdp {pt(mix, y):.5f} (Δ vs A5 {pt(mix, y) - pt(A5, y):+.5f}) · cortes "
              f"{[round(pt(mix[fid == k], y[fid == k]) - pt(A5[fid == k], y[fid == k]), 5) for k in range(3)]}", flush=True)
print("listo", flush=True)
