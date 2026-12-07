"""28 nov · gran escala nueva para B1: red de etapa 1 con bandas + contrastes (fisbm / fiszm, 8 semillas) combinada por
variable con mixdp (ensamble + red de A'), α honesto por corte para el OOF y α global para el test (como run_etapa1.py).
Guarda artifacts/models/_e1fis_final/etapa1_mix<nombre>{,_b7}.npz. Corre en Modal (CPU)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
from hackathon.data import ARTIFACTS, OFICIAL, fold_masks, load, oof_rows
d = load(); OOF = oof_rows(d); C = np.asarray(OFICIAL)
fid = np.zeros(len(OOF), int)
for k in range(3):
    fid[np.isin(OOF, np.where(fold_masks(d, k)[1])[0])] = k
pt = lambda p, y: 1 - (np.sqrt(((p - y) ** 2).reshape(-1, 4).mean(0)) / C).mean()
FIN = os.path.join(ARTIFACTS, "models", "_e1fis_final"); B1 = os.path.join(ARTIFACTS, "b1")
def alfa(y, ref, red, m):
    return np.clip([((y[m][..., v] - ref[m][..., v]) * (red[m][..., v] - ref[m][..., v])).sum() / (((red[m][..., v] - ref[m][..., v]) ** 2).sum() + 1e-12) for v in range(4)], 0, 1)
for nom in ("fisbm", "fiszm"):
    z = np.load(os.path.join(FIN, f"etapa1_{nom}_bandas.npz"))
    for b, suf in ((5, ""), (7, "_b7")):
        y = d.Y.astype(np.float64).reshape(d.n_tr, 70 // b, b, 35 // b, b, 4).mean((2, 4))[OOF]
        R = np.load(os.path.join(B1, f"etapa1_mixdp{suf}.npz")); ro, rt = R["oof"].astype(np.float64), R["test"].astype(np.float64)
        no, nt = z[f"oof_{b}"].astype(np.float64), z[f"test_{b}"].astype(np.float64)
        mix = np.empty_like(ro)
        for k in range(3):
            mix[fid == k] = ro[fid == k] + alfa(y, ro, no, fid != k) * (no[fid == k] - ro[fid == k])
        ag = alfa(y, ro, no, np.ones(len(OOF), bool)); mt = rt + ag * (nt - rt)
        mix[..., 0] = np.clip(mix[..., 0], 0, 100); mt[..., 0] = np.clip(mt[..., 0], 0, 100)
        np.savez(os.path.join(FIN, f"etapa1_mix{nom}{suf}.npz"), oof=mix.astype(np.float32), test=mt.astype(np.float32))
        np.savez(os.path.join(FIN, f"etapa1_{nom}{suf}.npz"), oof=no.astype(np.float32), test=nt.astype(np.float32))
        print(f"{nom} bloque {b}: combinada {pt(mix, y):.5f} · α {np.round(ag, 2).tolist()} → etapa1_mix{nom}{suf}.npz", flush=True)
print("listo", flush=True)
