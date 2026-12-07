"""2 dic · ronda 9 (Astra): prueba parcial de la base liviana con canales físicos del GFS, antes de reentrenar nada.

Pregunta: si las redes de la base liviana que ya tienen pareja con canales físicos entran en la base (unetfis_gru por
unet_optuna_6s y unetfis_cnn por unet_opt30_cnn_6s; 3 semillas contra 6), ¿cuánto cambia W70T a 3 km con los mismos cortes?
La base entra en W70 por dos rutas; se miden juntas y por separado:
  directa  la base es la primera pieza de la mezcla de cada mitad (blo / blt)
  escala   su gran escala entra en mixdp → mixfis{z, zm, b, bm} (bloques de 15 y 21 km) → B1 lineal, temporal y U-Net,
           y sus bandas entran en las bandas combinadas → B1 lineal de bandas y secuencial
Variantes de la base (el mismo ensamble encogido de scripts/b1_etapa1.py):
  S  sustitución (la de Astra; es la que decide)      A  adición (las dos redes físicas como piezas 7 y 8; solo informa)
Se recalcula exacto: la base, las mezclas de gran escala (α honesto por corte), todas las piezas lineales y los pesos de la
mezcla (honestos por corte). Las U-Net de B1 no guardan pesos por corte: su cambio se calcula con los pesos del ajuste
final (pesos_s*.pt) como f(gran escala nueva) − f(gran escala original) y se suma a su OOF. La base 23 libre (B') no cambia.

Compuerta fijada antes de correr (Astra, ronda 9). Para entrenar la base completa, la variante S con las dos rutas debe dar
Δ ≥ +0.0007 en W70T + 0.6 %RH, positivo en al menos 2 de 3 cortes, positivo en el corte más reciente y positivo con + 2.8.
Regla propia, también fijada antes: S compara 3 semillas contra 6; si S queda entre +0.0005 y +0.0007, se completan las
semillas 3–5 de las redes físicas y se repite. La variante A solo informa.

Corre en Modal (CPU): modal run scripts/modal_b1.py --script "eval_basefis_r9.py [test]"   (test: también el Δ en el test)
"""
import os
import sys
import time

r9_t0 = time.time()
R9_TEST = "test" in sys.argv[1:]
_s9 = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_pesos_mitades.py")).read()
exec(_s9.split("\nA3 = arma(")[0])

import torch

import run_b1 as rb
from hackathon.ensemble import blend, fit_weights
from hackathon.metrics import bootstrap_diff

torch.set_num_threads(8)
Yd = Y.astype(np.float64)
print(f"\n[r9] piezas originales listas · {time.time() - r9_t0:.0f} s", flush=True)

# ------------------------------------------------------------------ 1. la base liviana y sus variantes
R9_LIV = ["mos_full", "rrr_opt2", "unet_optuna_6s", "unet_v2", "unet_brrr_6s", "unet_opt30_cnn_6s"]
R9_PAR = {"unet_optuna_6s": "unetfis_gru", "unet_opt30_cnn_6s": "unetfis_cnn"}
R9_POOLS = {"ref": R9_LIV, "S": [R9_PAR.get(n_, n_) for n_ in R9_LIV], "A": R9_LIV + list(R9_PAR.values())}
R9_REG = {n_: registry.load_model(n_)[:2] for n_ in sorted(set(sum(R9_POOLS.values(), [])) | {"gfs_interp", "init00"})}


def r9_ensamble(pool, lam=0.5, solo_00=("gfs_interp", "init00")):
    """Copia de ensamble() de b1_etapa1.py: pesos convexos encogidos al promedio, 00 UTC aparte, OOF honesto por corte."""
    o = np.empty_like(Y); te = np.empty((len(TEST), P, 4), np.float32)
    for g in ([0], [3, 6, 9, 12, 15, 18, 21]):
        m, mt = np.isin(hr, g), np.isin(hr_te, g)
        nm = list(pool) + ([n for n in solo_00 if n not in pool] if 0 in g else [])
        Po, Pt = [R9_REG[n][0][m] for n in nm], [R9_REG[n][1][mt] for n in nm]

        def enc(W):
            U = ((W > 0.02).astype(float) if 0 in g else np.ones_like(W)); U /= U.sum(0, keepdims=True)
            return lam * W + (1 - lam) * U
        out = np.empty_like(Po[0])
        for k in range(3):
            mk = fid[m] == k
            out[mk] = blend([p[mk] for p in Po], enc(fit_weights([p[~mk] for p in Po], Y[m][~mk])))
        o[m] = out
        te[mt] = blend(Pt, enc(fit_weights(Po, Y[m])))
    return o, te


r9_g = lambda A, b: A.astype(np.float64).reshape(len(A), 70 // b, b, 35 // b, b, 4).mean((2, 4))
r9_yg = {b_: r9_g(d.Y, b_)[OOF] for b_ in (5, 7)}
r9_ct = lambda p: [round(score(p[fid == k], Y[fid == k])[0], 5) for k in range(3)]
r9_base = {v_: r9_ensamble(p_) for v_, p_ in R9_POOLS.items()}
print(f"[r9] base liviana reproducida: máx |dif| con base_liviano_enc_oof.npy = {np.abs(r9_base['ref'][0] - blo).max():.2e}", flush=True)
for v_ in R9_POOLS:
    o_ = r9_base[v_][0]
    print(f"  base {v_:3s}: CV a 3 km {score(o_, Y)[0]:.5f} · cortes {r9_ct(o_)} · gran escala 15 km {cvb(r9_g(o_, 5), r9_yg[5]):.5f} · "
          f"21 km {cvb(r9_g(o_, 7), r9_yg[7]):.5f}", flush=True)


def r9_bases(v):
    """Base nueva = base usada por la cadena + (ensamble de la variante − ensamble reproducido)."""
    bo = blo.astype(np.float64) + (r9_base[v][0].astype(np.float64) - r9_base["ref"][0].astype(np.float64))
    bt = blt.astype(np.float64) + (r9_base[v][1].astype(np.float64) - r9_base["ref"][1].astype(np.float64))
    bo[..., 0] = np.clip(bo[..., 0], 0, 100); bt[..., 0] = np.clip(bt[..., 0], 0, 100)
    return bo.astype(np.float32), bt.astype(np.float32)


R9_B = {v_: r9_bases(v_) for v_ in ("S", "A")}

# ------------------------------------------------------------------ 2. ruta de la gran escala: mixdp → mixfis*
r9_ld = lambda dir_, nom: {c: np.load(os.path.join(dir_, nom + ".npz"))[c].astype(np.float64) for c in ("oof", "test")}
R9_MIX = {"mixfisz": "fisz", "mixfisb": "fisb", "mixfiszm": "fiszm", "mixfisbm": "fisbm"}


def r9_alfa(y, ref, red, m):
    return np.clip([((y[m][..., v] - ref[m][..., v]) * (red[m][..., v] - ref[m][..., v])).sum()
                    / (((red[m][..., v] - ref[m][..., v]) ** 2).sum() + 1e-12) for v in range(4)], 0, 1)


def r9_comb(ro, rt, no, nt, y, clip):
    """ref + α·(red − ref), α por variable: honesto por corte en el OOF y global en el test (run_etapa1 / combinar_*)."""
    mix = np.empty_like(ro)
    for k in range(3):
        mix[fid == k] = ro[fid == k] + r9_alfa(y, ro, no, fid != k) * (no[fid == k] - ro[fid == k])
    ag = r9_alfa(y, ro, no, np.ones(len(ro), bool)); mt = rt + ag * (nt - rt)
    if clip:
        mix[..., 0] = np.clip(mix[..., 0], 0, 100); mt[..., 0] = np.clip(mt[..., 0], 0, 100)
    return mix, mt, ag


R9_E, R9_REFN, R9_OK = {}, {}, True
for b_, suf_ in ((5, ""), (7, "_b7")):
    R9_E["dp", b_] = r9_ld(B1, f"etapa1_dp{suf_}"); R9_E["mixdp", b_] = r9_ld(B1, f"etapa1_mixdp{suf_}")
    difs = {}
    for cand in ("etapa1_final_liviano_enc", "etapa1_liviano_enc"):
        R9_E[cand, b_] = r9_ld(B1, cand + suf_)
        rep_ = r9_comb(R9_E[cand, b_]["oof"], R9_E[cand, b_]["test"], R9_E["dp", b_]["oof"], R9_E["dp", b_]["test"], r9_yg[b_], False)
        difs[cand] = (float(np.abs(rep_[0] - R9_E["mixdp", b_]["oof"]).max()), float(np.abs(rep_[1] - R9_E["mixdp", b_]["test"]).max()), rep_)
    R9_REFN[b_] = min(difs, key=lambda c: difs[c][0]); dd_ = difs[R9_REFN[b_]]; R9_E["rep_mixdp", b_] = dd_[2]
    R9_OK &= dd_[0] < 1e-3
    print(f"[r9] mixdp bloque {b_}: referencia {R9_REFN[b_]} · máx |dif| OOF {dd_[0]:.2e} · test {dd_[1]:.2e} · α {np.round(dd_[2][2], 2).tolist()}"
          f" · dif. de la base con esa referencia {np.abs(r9_g(blo, b_) - R9_E[R9_REFN[b_], b_]['oof']).max():.2e}", flush=True)
    for mx_, red_ in R9_MIX.items():
        R9_E[red_, b_] = r9_ld(FIN, f"etapa1_{red_}{suf_}"); R9_E[mx_, b_] = r9_ld(B1, f"etapa1_{mx_}{suf_}")
        rep_ = r9_comb(R9_E["mixdp", b_]["oof"], R9_E["mixdp", b_]["test"], R9_E[red_, b_]["oof"], R9_E[red_, b_]["test"], r9_yg[b_], True)
        do_, dt_ = float(np.abs(rep_[0] - R9_E[mx_, b_]["oof"]).max()), float(np.abs(rep_[1] - R9_E[mx_, b_]["test"]).max())
        R9_E["rep_" + mx_, b_] = rep_; R9_OK &= do_ < 1e-3
        print(f"[r9] {mx_} bloque {b_}: máx |dif| OOF {do_:.2e} · test {dt_:.2e} · α {np.round(rep_[2], 2).tolist()} · "
              f"gran escala {cvb(R9_E[mx_, b_]['oof'], r9_yg[b_]):.5f}", flush=True)
assert R9_OK, "no se reproducen las mezclas de gran escala guardadas: revisar antes de seguir"


def r9_escalas(v):
    """Δ de la gran escala de mixdp y de las cuatro mezclas (bloques 5 y 7) cuando la base pasa a la variante v."""
    bo_x, bt_x = R9_B[v]; out = {}
    for b in (5, 7):
        ref = R9_E[R9_REFN[b], b]
        dpm = r9_comb(ref["oof"] + (r9_g(bo_x, b) - r9_g(blo, b)), ref["test"] + (r9_g(bt_x, b) - r9_g(blt, b)),
                      R9_E["dp", b]["oof"], R9_E["dp", b]["test"], r9_yg[b], False)
        out["mixdp", b] = (dpm[0] - R9_E["rep_mixdp", b][0], dpm[1] - R9_E["rep_mixdp", b][1])
        msg = f"  [{v}] bloque {b}: mixdp {cvb(R9_E['mixdp', b]['oof'], r9_yg[b]):.5f} → {cvb(R9_E['mixdp', b]['oof'] + out['mixdp', b][0], r9_yg[b]):.5f} (α {np.round(dpm[2], 2).tolist()})"
        for mx, red in R9_MIX.items():
            nu = r9_comb(dpm[0], dpm[1], R9_E[red, b]["oof"], R9_E[red, b]["test"], r9_yg[b], True)
            out[mx, b] = (nu[0] - R9_E["rep_" + mx, b][0], nu[1] - R9_E["rep_" + mx, b][1])
            msg += f" · {mx} {cvb(R9_E[mx, b]['oof'], r9_yg[b]):.5f} → {cvb(R9_E[mx, b]['oof'] + out[mx, b][0], r9_yg[b]):.5f}"
        print(msg, flush=True)
    return out


R9_ESC = {v_: r9_escalas(v_) for v_ in ("S", "A")}
print(f"[r9] gran escala nueva lista · {time.time() - r9_t0:.0f} s", flush=True)


# ------------------------------------------------------------------ 3. U-Net de B1: Δ con los pesos del ajuste final
def r9_unets():
    du = {v: {} for v in R9_ESC}; conj = [("oof", OOF)] + ([("test", TEST)] if R9_TEST else [])
    for b in (5, 7):
        sb = "_b7" if b == 7 else ""
        for con_b, grupos in ((False, [("b1fz", "mixfisz"), ("b1fb", "mixfisb")]), (True, [("b1fzn", "mixfiszm"), ("b1fbn", "mixfisbm")])):
            D = None
            for pr, cl in grupos:
                t1 = time.time(); nm = 0; bnd = {"oof": None, "test": None}
                E0 = {c: np.load(os.path.join(B1, f"etapa1_{cl}{sb}.npz"))[c].astype(np.float32) for c in ("oof", "test")}
                acc = {v: {c: np.zeros((len(f_), P, 4)) for c, f_ in (("oof", OOF), ("test", TEST))} for v in R9_ESC}
                for dn, sems in ((f"{pr}_r2{sb}", (0, 1, 2)), (f"{pr}_r2{sb}_s345", (3, 4, 5))):
                    for s in sems:
                        ck = torch.load(os.path.join(MD, dn, f"pesos_s{s}.pt"), map_location="cpu", weights_only=False)
                        cfg = dict(rb.CFG, **ck["cfg"])
                        assert cfg["bloque"] == b and bool(cfg.get("bandas_cg")) == con_b, (dn, cfg["bloque"], cfg.get("bandas_cg"))
                        if D is None:
                            D = rb.Datos(d, torch.device("cpu"), cfg)
                        assert int(ck["cin"]) == D.cin, (dn, ck["cin"], D.cin)
                        if con_b and bnd["oof"] is None:
                            zb = np.load(os.path.join(FIN, f"etapa1_{cfg['bandas_cg']}_bandas.npz"))
                            bnd = {c: tuple(zb[f"{c}_{q}"].astype(np.float32).reshape(-1, 14, 7, 4) for q in ("a5", "b5")) for c in ("oof", "test")}
                        net = rb.B1Net(cfg["width"], cfg["dropout"], cin=D.cin, gdim=D.G.shape[1])
                        net.load_state_dict(ck["state_dict"]); net.eval()
                        for j, (c, filas) in enumerate(conj):
                            f0 = rb.predecir(D, net, E0[c], filas, bnd_np=bnd[c]).astype(np.float64)
                            for v in R9_ESC:
                                En = (E0[c].astype(np.float64) + R9_ESC[v][cl, b][j]).astype(np.float32)
                                acc[v][c] += rb.predecir(D, net, En, filas, bnd_np=bnd[c]).astype(np.float64) - f0
                        nm += 1
                for v in R9_ESC:
                    du[v][pr, cl, b] = tuple((acc[v][c] / nm).astype(np.float32) for c in ("oof", "test"))
                rms = {v: np.round(np.sqrt((du[v][pr, cl, b][0].astype(np.float64) ** 2).reshape(-1, 4).mean(0)), 4).tolist() for v in R9_ESC}
                print(f"  U-Net {pr} sobre {cl}, bloque {b}: {nm} redes · RMS del cambio (RH, T, U, V) {rms} · {time.time() - t1:.0f} s", flush=True)
            del D
    return du


R9_DU = r9_unets()
print(f"[r9] U-Net de B1 listas · {time.time() - r9_t0:.0f} s", flush=True)


# ------------------------------------------------------------------ 4. piezas con la gran escala y las bandas nuevas
def r9_piezas(cl, pr, v, kw):
    E0 = r9_ld(B1, f"etapa1_{cl}")
    eo = (E0["oof"] + R9_ESC[v][cl, 5][0]).reshape(len(OOF), -1); et = (E0["test"] + R9_ESC[v][cl, 5][1]).reshape(len(TEST), -1)

    def mas(p, dl):
        q = [p[0] + dl[0], p[1] + dl[1]]
        for a_ in q:
            a_[..., 0] = np.clip(a_[..., 0], 0, 100)
        return q
    r_ = mas(par(f"{pr}_r2_{cl}", f"{pr}_r2_s345_{cl}"), R9_DU[v][pr, cl, 5])
    b_ = mas(par(f"{pr}_r2_b7_{cl}", f"{pr}_r2_b7_s345_{cl}"), R9_DU[v][pr, cl, 7])
    lo, lt = lineal(eo, et, CO, 100, **kw)
    Fo3 = np.column_stack([eo, eo[VO[-3]], eo[VO[3]]]); Ft3 = np.column_stack([et, et[VT[-3]], et[VT[3]]])
    l3o, l3t = lineal(Fo3, Ft3, F3, 300, **kw)
    return [lo, r_[0], b_[0], l3o], [lt, r_[1], b_[1], l3t]


def r9_bandas(v):
    """Piezas de bandas y secuencial con las bandas del ensamble tomadas de la base nueva."""
    global ens
    ens0 = ens; bo_x, bt_x = R9_B[v]
    ens = {k_: (banda(P_, bo_x), banda(P_, bt_x)) for k_, P_ in PM.items()}
    try:
        return pieza_bandas(N5), pieza_bandas(N3), secuencial(N5, EXTRAS, 300.0), secuencial(N3, EXTRAS, 300.0)
    finally:
        ens = ens0


def r9_arma(base, po, pt, con_b=False):
    global blo, blt
    g0 = (blo, blt); blo, blt = base
    try:
        return arma(po, pt, con_b)
    finally:
        blo, blt = g0


KW3, KW5 = {}, {"tau": 60.0, "lam_h": 3000.0}
chk = r9_ld(B1, "etapa1_mixfisz"); chk = lineal(chk["oof"].reshape(len(OOF), -1), chk["test"].reshape(len(TEST), -1), CO, 100, **KW3)[0]
print(f"[r9] control de piezas: máx |dif| del B1 lineal de mixfisz recalculado = {np.abs(chk - p3['G'][0][0]).max():.2e}", flush=True)
mix70 = lambda a_, b_: tuple(0.7 * a_[i].astype(np.float64) + 0.3 * b_[i].astype(np.float64) for i in range(2))
ORIG = (blo, blt)
R9_V = {"original": mix70(arma(po3, pt3), arma(po5, pt5, True))}
for v_ in ("S", "A"):
    t1_ = time.time()
    qb5x, qb3x, s5x, s3x = r9_bandas(v_)
    po3x, pt3x = junta(r9_piezas("mixfisz", "b1fz", v_, KW3), r9_piezas("mixfiszm", "b1fzn", v_, KW3), bq(qb3x), ([s3x[0]], [s3x[1]]))
    po5x, pt5x = junta(r9_piezas("mixfisb", "b1fb", v_, KW5), r9_piezas("mixfisbm", "b1fbn", v_, KW5), bq(qb5x), ([s5x[0]], [s5x[1]]))
    R9_V[f"{v_} directa"] = mix70(r9_arma(R9_B[v_], po3, pt3), r9_arma(R9_B[v_], po5, pt5, True))
    R9_V[f"{v_} escala"] = mix70(r9_arma(ORIG, po3x, pt3x), r9_arma(ORIG, po5x, pt5x, True))
    R9_V[f"{v_} ambas"] = mix70(r9_arma(R9_B[v_], po3x, pt3x), r9_arma(R9_B[v_], po5x, pt5x, True))
    print(f"[r9] variante {v_} armada · {time.time() - t1_:.0f} s", flush=True)


# ------------------------------------------------------------------ 5. evaluación (W70, W70T y con el nivel de RH)
def r9_t(Wo):
    """Sesgo de T por hora estimado con los otros dos cortes (como diag_cv_w70t.py)."""
    out = Wo.copy()
    for k in range(3):
        for h in range(0, 24, 3):
            out[(fid == k) & (hr == h), :, 1] -= (Wo[(fid != k) & (hr == h)][..., 1] - Yd[(fid != k) & (hr == h)][..., 1]).mean()
    return out


r9_rh = lambda Wo, c: np.concatenate([np.clip(Wo[..., :1] + c, 0, 100), Wo[..., 1:]], -1)
r9_sc = lambda p: score(p, Y)[0]
FIN_ = {n_: {"W70": w_[0], "W70T": r9_t(w_[0])} for n_, w_ in R9_V.items()}
for n_ in FIN_:
    FIN_[n_]["+0.6"] = r9_rh(FIN_[n_]["W70T"], 0.6); FIN_[n_]["+2.8"] = r9_rh(FIN_[n_]["W70T"], 2.8)
ref_ = FIN_["original"]
print(f"\n[r9] control: W70 original CV {r9_sc(ref_['W70']):.8f} (esperado 0.52507252) · cortes {r9_ct(ref_['W70'])}", flush=True)
print(f"     W70T {r9_sc(ref_['W70T']):.5f} · W70T + 0.6 {r9_sc(ref_['+0.6']):.5f} · W70T + 2.8 {r9_sc(ref_['+2.8']):.5f}", flush=True)
print("\nΔ frente al original (CV honesto, mismas filas):", flush=True)
RES = {}
for n_ in list(FIN_)[1:]:
    f_ = FIN_[n_]; dl = {q: r9_sc(f_[q]) - r9_sc(ref_[q]) for q in ("W70", "W70T", "+0.6", "+2.8")}
    pc = {q: [round(score(f_[q][fid == k], Y[fid == k])[0] - score(ref_[q][fid == k], Y[fid == k])[0], 5) for k in range(3)] for q in ("+0.6", "+2.8")}
    bd = bootstrap_diff(f_["+0.6"].astype(np.float32), ref_["+0.6"].astype(np.float32), Y, days, n_boot=2000)
    rv = (score(f_["+0.6"], Y)[1] - score(ref_["+0.6"], Y)[1]) / Cc
    RES[n_] = (dl, pc, bd)
    print(f"  {n_:10s} W70 {dl['W70']:+.5f} · W70T {dl['W70T']:+.5f} · W70T+0.6 {dl['+0.6']:+.5f} (cortes {pc['+0.6']}; IC90 "
          f"[{bd['ic90'][0]:+.5f}, {bd['ic90'][1]:+.5f}]; P(mejor) {bd['p_mejor']:.2f}) · W70T+2.8 {dl['+2.8']:+.5f} (cortes {pc['+2.8']})\n"
          f"             Δ RMSE / c por variable (RH, T, U, V): {np.round(rv, 5).tolist()}", flush=True)
print("\ndescomposición de Astra en W70T + 0.6 (reducción del ECM = 2·media(e·d) − media(d²), en unidades de c²):", flush=True)
e_ = (Yd - ref_["+0.6"]) / Cc
for n_ in ("S ambas", "A ambas"):
    dd_ = (FIN_[n_]["+0.6"] - ref_["+0.6"]) / Cc
    print(f"  {n_}: 2·media(e·d) {np.round(2 * (e_ * dd_).reshape(-1, 4).mean(0), 6).tolist()} · media(d²) {np.round((dd_ ** 2).reshape(-1, 4).mean(0), 6).tolist()}", flush=True)
print("\nΔ por hora UTC en W70T + 0.6:", flush=True)
for n_ in ("S ambas", "A ambas"):
    print(f"  {n_}: " + " · ".join(f"{h:02d} {score(FIN_[n_]['+0.6'][hr == h], Y[hr == h])[0] - score(ref_['+0.6'][hr == h], Y[hr == h])[0]:+.5f}" for h in range(0, 24, 3)), flush=True)

dl, pc, bd = RES["S ambas"]
c1, c2, c3, c4 = dl["+0.6"] >= 0.0007, sum(x > 0 for x in pc["+0.6"]) >= 2, pc["+0.6"][2] > 0, dl["+2.8"] > 0
print(f"\nCOMPUERTA (variante S, dos rutas): Δ ≥ +0.0007 {'sí' if c1 else 'no'} ({dl['+0.6']:+.5f}) · ≥ 2 de 3 cortes positivos "
      f"{'sí' if c2 else 'no'} · corte más reciente positivo {'sí' if c3 else 'no'} · positivo con +2.8 {'sí' if c4 else 'no'} → "
      f"{'PASA' if (c1 and c2 and c3 and c4) else 'NO PASA'}", flush=True)
if not (c1 and c2 and c3 and c4) and 0.0005 <= dl["+0.6"] < 0.0007:
    print("  zona intermedia (+0.0005 a +0.0007): completar las semillas 3–5 de las redes físicas y repetir", flush=True)
print(f"  variante A (solo informa): W70T + 0.6 {RES['A ambas'][0]['+0.6']:+.5f} · cortes {RES['A ambas'][1]['+0.6']}", flush=True)

sse = lambda p: ((p - Yd) ** 2).sum(1)      # (filas, 4): suma sobre píxeles
dest = os.path.join(MD, "_ultimo", "basefis_r9.npz"); os.makedirs(os.path.dirname(dest), exist_ok=True)
np.savez_compressed(dest, dias=days.astype(str), hora=hr, corte=fid, pixeles=P,
                    **{f"sse_{n_.replace(' ', '_')}_{q.replace('+', 'rh')}": sse(FIN_[n_][q]) for n_ in ("original", "S ambas", "A ambas") for q in ("+0.6", "+2.8")},
                    **{f"w70_{n_.replace(' ', '_')}_{c}": R9_V[n_][j].astype(np.float32) for n_ in ("original", "S ambas", "A ambas") for j, c in enumerate(("oof", "test"))})
print(f"  → {dest}\n\nlisto · {time.time() - r9_t0:.0f} s", flush=True)
