"""Diagnósticos y pruebas baratas (CPU) propuestos por los expertos (26 nov 2026). Corre en Modal o local.

  B2  · stacking por escala: pesos convexos distintos para la gran escala (promedios de bloque) y para el detalle fino
  D1  · error por hora y variable de cada nivel de ruido ya entrenado + selección del ruido por hora (anidada)
  D2  · calibración de la etapa 1: pendiente de c sobre ĉ (Berkson ⇒ ≈ 1), Var(ĉ)/Var(c) y R², por hora y variable
  D3  · n efectivo del error espacial de la gran escala y correlación del error entre variables
  D6  · cobertura del GFS del test respecto del train y desacuerdo entre redes (test / validación)
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np

from hackathon import registry
from hackathon.data import ARTIFACTS, FOLDS, OFICIAL, P, fold_masks, load, oof_rows, test_rows
from hackathon.ensemble import honest_stack
from hackathon.metrics import bootstrap_diff, score

d = load(); OOF, TEST = oof_rows(d), test_rows(d)
Y = d.Y.reshape(d.n_tr, P, 4)[OOF]; t = d.times[OOF]; hr, hr_te = t.hour.values, d.times[TEST].hour.values
days = t.strftime("%Y-%m-%d").values; C = np.array(OFICIAL)
fid = np.zeros(len(OOF), int)
for k, (x, y) in enumerate(FOLDS):
    fid[(t >= x) & (t < y)] = k
G2 = [[0], [3, 6, 9, 12, 15, 18, 21]]
L = lambda n: registry.load_model(n)[0]


def gr(A, br=5):
    return A.astype(np.float64).reshape(len(A), 70 // br, br, 35 // br, br, 4).mean((2, 4))


def up(Gc, br=5):
    return np.repeat(np.repeat(Gc, br, 1), br, 2).reshape(len(Gc), P, 4)


def st(pz):
    o = np.empty_like(pz[0])
    for g in G2:
        m = np.isin(hr, g); o[m] = honest_stack([p[m] for p in pz], Y[m], fid[m])
    return o


def rep(nombre, new, ref):
    bd = bootstrap_diff(new.astype(np.float32), ref.astype(np.float32), Y, days, n_boot=1000)
    per = [round(score(new[fid == k], Y[fid == k])[0] - score(ref[fid == k], Y[fid == k])[0], 4) for k in range(3)]
    print(f"  {nombre:52s} CV {score(new, Y)[0]:.4f} · dif {bd['diff']:+.4f} IC90 {np.round(bd['ic90'], 4)} · por corte {per}", flush=True)


Yf = d.Y.astype(np.float64).reshape(d.n_tr, -1); H = np.eye(24)[d.times.hour.values]; co = gr(d.Y).reshape(d.n_tr, -1)


def lineal(bo):
    out = np.empty_like(bo); ec = gr(bo).reshape(len(bo), -1)
    for k in range(3):
        tr, va = fold_masks(d, k); tr = np.where(tr[: d.n_tr])[0]; mva = np.isin(OOF, np.where(va)[0])
        mu, sd = co[tr].mean(0), co[tr].std(0) + 1e-9; Z = np.column_stack([(co[tr] - mu) / sd, H[tr] * 3]); ym = Yf[tr].mean(0)
        W = np.linalg.solve(Z.T @ Z + 100 * np.eye(Z.shape[1]), Z.T @ (Yf[tr] - ym))
        p = (np.column_stack([(ec[mva] - mu) / sd, H[OOF[mva]] * 3]) @ W + ym).reshape(-1, P, 4); p[..., 0] = np.clip(p[..., 0], 0, 100)
        out[mva] = p
    return out


for base in ("liviano_enc", "23_libre"):
    bo = np.load(os.path.join(ARTIFACTS, "b1", f"base_{base}_oof.npy")); lin = lineal(bo)
    r2x6 = (L(f"b1_gfs_r2_{base}") + L(f"b1_gfs_r2_s345_{base}")) / 2
    r2b7x6 = (L(f"b1_gfs_r2_b7_{base}") + L(f"b1_gfs_r2_b7_s345_{base}")) / 2
    pz = [bo, lin, r2x6, r2b7x6, L(f"b1_it_r2_iter_{base}"), L(f"b1_it_r2_b7_iter_{base}")]
    ref = st(pz)
    print(f"\n==================== base {base} · referencia (lo subido): {score(ref, Y)[0]:.4f}", flush=True)

    print("B2 · stacking por escala (gran escala y detalle fino con pesos propios):", flush=True)
    for br in (5, 7):
        gruesas = [up(gr(p, br), br) for p in pz]; finas = [p - g for p, g in zip(pz, gruesas)]
        Yg = up(gr(Y, br), br)
        og = np.empty_like(Y, dtype=np.float64); of = np.empty_like(Y, dtype=np.float64)
        for g in G2:
            m = np.isin(hr, g)
            og[m] = honest_stack([p[m] for p in gruesas], Yg[m], fid[m])
            of[m] = honest_stack([p[m] + Yg[m] for p in finas], Y[m], fid[m]) - Yg[m]   # convexo sobre el detalle fino
        b2 = og + of; b2[..., 0] = np.clip(b2[..., 0], 0, 100)
        rep(f"B2 bloques {br}×{br}", b2, ref)

    print("D1 · ruido: error de cada red sola por hora (RMSE/c medio) y selección del ruido por hora (anidada):", flush=True)
    VAR = {0.5: "b1_gfs", 1.0: "b1_gfs_r1", 1.5: "b1_gfs_r15", 1.75: "b1_gfs_r175", 2.0: "b1_gfs_r2", 2.5: "b1_gfs_r25",
           3.0: "b1_gfs_r3", 4.0: "b1_gfs_r4", 6.0: "b1_gfs_r6"}
    R = {f: L(f"{n}_{base}") for f, n in VAR.items()}
    for f, p in R.items():
        print(f"    ruido {f:4.2f}: " + " ".join(f"{h:02d}h {(np.sqrt(((p[hr == h] - Y[hr == h]) ** 2).reshape(-1, 4).mean(0)) / C).mean():.3f}"
                                         for h in range(0, 24, 3)), flush=True)
    elegido = np.empty_like(R[2.0]); eleccion = {}
    for h in range(0, 24, 3):
        for v in range(4):
            m12 = (hr == h) & (fid < 2)
            mse = {f: ((p[m12, :, v] - Y[m12, :, v]) ** 2).mean() for f, p in R.items()}
            fb = min(mse, key=mse.get); eleccion[h, v] = fb
            elegido[hr == h, :, v] = R[fb][hr == h, :, v]
    print("    ruido elegido con cortes 1-2 (hora: RH,T,U,V):", {h: [eleccion[h, v] for v in range(4)] for h in range(0, 24, 3)}, flush=True)
    m3 = fid == 2
    print(f"    corte 3, red sola: ruido 2 fijo {score(R[2.0][m3], Y[m3])[0]:.4f} · ruido por hora {score(elegido[m3], Y[m3])[0]:.4f}", flush=True)
    pz2 = [bo, lin, elegido, r2b7x6, L(f"b1_it_r2_iter_{base}"), L(f"b1_it_r2_b7_iter_{base}")]
    rep("mezcla con el ruido elegido por hora en vez de r2", st(pz2), ref)

    if base == "liviano_enc":
        print("D2 · calibración de la etapa 1 (gran escala 15 km): pendiente de c sobre ĉ · Var(ĉ)/Var(c) · R²", flush=True)
        cg, cv = gr(bo), gr(Y)
        for h in range(0, 24, 3):
            fila = []
            for v in range(4):
                m = hr == h
                a_ = cg[m][..., v] - cg[m][..., v].mean(0); b_ = cv[m][..., v] - cv[m][..., v].mean(0)
                slope = (a_ * b_).sum() / (a_ * a_).sum(); vr = a_.var() / b_.var(); r2_ = np.corrcoef(a_.ravel(), b_.ravel())[0, 1] ** 2
                fila.append(f"{slope:.2f}/{vr:.2f}/{r2_:.2f}")
            print(f"    {h:02d} UTC  RH {fila[0]}  T {fila[1]}  U {fila[2]}  V {fila[3]}", flush=True)
        print("D3 · n efectivo del error de gran escala (por variable; cota iid ≈ 98 celdas) y correlación entre variables:", flush=True)
        e = (cg - cv).reshape(len(cg), -1, 4)
        for v, nm in enumerate(["RH", "T", "U", "V"]):
            ev = np.linalg.eigvalsh(np.cov(e[..., v].T)); ev = np.clip(ev, 0, None)
            print(f"    {nm}: n_eff = {ev.sum() ** 2 / (ev ** 2).sum():.1f}", flush=True)
        em = e.mean(1); print("    correlación del error medio entre variables (RH,T,U,V):\n", np.round(np.corrcoef(em.T), 2), flush=True)
        print("D6 · cobertura del GFS del test (fracción fuera del rango 0.5–99.5 % del train) y desacuerdo test/validación:", flush=True)
        Xtr, Xte = d.X[: d.n_tr].reshape(d.n_tr, -1, 4), d.X[d.n_tr:].reshape(-1, d.X.shape[1] * d.X.shape[2], 4)
        cob = [float(((Xte[..., v] < np.percentile(Xtr[..., v], 0.5)) | (Xte[..., v] > np.percentile(Xtr[..., v], 99.5))).mean()) for v in range(4)]
        print(f"    fuera de rango (RH,T,U,V): {np.round(cob, 3)} (por azar ≈ 0.01)", flush=True)
        a_o, b_o = registry.load_model(f"b1_gfs_r2_{base}"), registry.load_model(f"b1_gfs_r2_b7_{base}")
        for h in range(0, 24, 3):
            so = np.sqrt(((a_o[0][hr == h] - b_o[0][hr == h]) ** 2).reshape(-1, 4).mean(0))
            stt = np.sqrt(((a_o[1][hr_te == h] - b_o[1][hr_te == h]) ** 2).reshape(-1, 4).mean(0))
            print(f"    {h:02d} UTC desacuerdo r2 vs r2_b7, test/validación (RH,T,U,V): {np.round(stt / (so + 1e-9), 2)}", flush=True)
print("\nlisto", flush=True)
