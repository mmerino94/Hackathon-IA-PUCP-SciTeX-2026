"""Optuna para la regresión de rango reducido (RRR) sobre los residuos WRF − MOS.

Busca: K (patrones), λ, n.º de componentes del GFS, ventana de horas del GFS, patrones conjuntos o por variable,
agrupar horas vecinas (±1 h) y features globales extra (γ y medias del dominio). Objetivo = promedio de los
cortes 1–2; el corte 3 solo se reporta. Las SVD y PCA se calculan una vez por corte y se reutilizan.
Al final ajusta la mejor configuración en los 3 cortes + test y la registra como "rrr_opt".
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import optuna

from hackathon import registry
from hackathon.data import ARTIFACTS, OFICIAL, P, REPO, fold_masks, load, oof_rows, shift_idx, test_rows
from hackathon.features import build_context
from hackathon.metrics import score

ap = argparse.ArgumentParser()
ap.add_argument("--trials", type=int, default=150)
a = ap.parse_args()

KMAX, PCMAX = 600, 300
LAGSETS = {"c": (-3, 0, 3), "m": (-6, -3, 0, 3), "l": (-12, -6, -3, 0, 3), "xl": (-24, -12, -6, -3, 0, 3)}
d = load()
ctx = build_context(d)
OOF, TEST = oof_rows(d), test_rows(d)
hours = d.times.hour.values
Yf = d.Y.reshape(d.n_tr, P, 4).astype(np.float64)
Xf = d.X.reshape(d.n, -1).astype(np.float64)
sc = np.tile(OFICIAL, P)
extra_all = np.column_stack([ctx.gamma * 1000, ctx.dmeans]).astype(np.float64)
lagged = {k: np.concatenate([Xf[shift_idx(d.times, h, d.n_tr)] for h in v], 1) for k, v in LAGSETS.items()}
# Estado del GFS a las 00 UTC del mismo día (arranque del WRF) y saltos de ciclo acumulados (06, 12, 18 UTC)
import pandas as pd


def _row_at(h):
    out = np.arange(d.n)
    for lo, hi in [(0, d.n_tr), (d.n_tr, d.n)]:
        ts = d.times[lo:hi]
        pos = pd.Series(np.arange(lo, hi), index=ts)
        look = pos.reindex(ts.normalize() + pd.Timedelta(hours=h)).to_numpy(dtype=np.float64, copy=True)
        miss = np.isnan(look); look[miss] = np.arange(lo, hi)[miss]
        out[lo:hi] = look.astype(int)
    return out


_r = {h: _row_at(h) for h in (0, 6, 12, 18)}
_dX = Xf - Xf[shift_idx(d.times, -1, d.n_tr)]
_J = np.zeros_like(Xf)
for _h in (6, 12, 18):
    _m = hours == _h
    _J[_m] = _dX[_m] - _dX[: d.n_tr][hours[: d.n_tr] == _h].mean(0)
_jc = np.zeros_like(Xf)
for _h in (6, 12, 18):
    _m = hours >= _h
    _jc[_m] += _J[_r[_h][_m]]
lagged["c00"] = np.concatenate([lagged["c"], Xf[_r[0]]], 1)
lagged["c00j"] = np.concatenate([lagged["c"], Xf[_r[0]], _jc], 1)
LAGSETS["c00"], LAGSETS["c00j"] = None, None

cache = {}


def prep(k: int):
    """SVD de los residuos (conjunta y por variable) y PCA del GFS para cada ventana, solo con el train del corte."""
    if k in cache:
        return cache[k]
    tr, va = fold_masks(d, k)
    tr_rows = np.where(tr)[0]
    pred_rows = OOF[np.isin(OOF, np.where(va)[0])] if k >= 0 else TEST
    B = np.load(os.path.join(ARTIFACTS, "mos", f"B_k{k}.npy"), mmap_mode="r")
    R = (Yf[tr_rows] - np.asarray(B[tr_rows], dtype=np.float64)).reshape(len(tr_rows), -1) / sc
    Rm = R.mean(0)
    Rc = R - Rm
    _, _, Vt = np.linalg.svd(Rc, full_matrices=False)
    Vj = Vt[:KMAX].copy()
    Aj = Rc @ Vj.T
    Vv, Av = [], []
    Rv = Rc.reshape(len(tr_rows), P, 4)
    for v in range(4):
        _, _, Vt_v = np.linalg.svd(Rv[..., v], full_matrices=False)
        Vv.append(Vt_v[:KMAX].copy()); Av.append(Rv[..., v] @ Vt_v[:KMAX].T)
    del R, Rc, Rv, Vt
    F = {}
    for name, L in lagged.items():
        mu, sd = L[tr_rows].mean(0), L[tr_rows].std(0) + 1e-9
        Z = (L - mu) / sd
        _, S, Wt = np.linalg.svd(Z[tr_rows], full_matrices=False)
        F[name] = (Z @ Wt[:PCMAX].T / S[:PCMAX] * np.sqrt(len(tr_rows)))
    em, es = extra_all[tr_rows].mean(0), extra_all[tr_rows].std(0) + 1e-9
    cache[k] = dict(tr_rows=tr_rows, pred_rows=pred_rows, Bp=np.asarray(B[pred_rows], dtype=np.float64), Rm=Rm,
                    Vj=Vj, Aj=Aj, Vv=Vv, Av=Av, F=F, extra=(extra_all - em) / es)
    return cache[k]


def predict(k: int, prm: dict) -> np.ndarray:
    c = prep(k)
    tr_rows, pred_rows = c["tr_rows"], c["pred_rows"]
    K, lam, npc, hw = prm["K"], prm["lam"], prm["npc"], prm["hw"]
    X = c["F"][prm["lags"]][:, :npc]
    if prm["extra"]:
        X = np.concatenate([X, c["extra"]], 1)
    D = prm.get("rff_D", 0)
    if D:   # Random Fourier Features: aproxima una ridge con kernel RBF (coeficientes no lineales en el GFS)
        rng = np.random.default_rng(123)
        W = rng.normal(0, 1.0 / (prm["rff_ls"] * np.sqrt(X.shape[1])), (X.shape[1], D))
        b = rng.uniform(0, 2 * np.pi, D)
        X = np.concatenate([X, np.sqrt(2.0 / D) * np.cos(X @ W + b) * prm.get("rff_w", 1.0)], 1)
    out = np.empty((len(pred_rows), P * 4))
    targets = [(c["Aj"][:, :K], c["Vj"][:K], None)] if prm["modo"] == "conjunto" else \
              [(c["Av"][v][:, :K], c["Vv"][v][:K], v) for v in range(4)]
    corr = np.zeros((len(pred_rows), P * 4))
    for A, V, var in targets:
        coef = np.zeros((len(pred_rows), A.shape[1]))
        for h in np.unique(hours[pred_rows]):
            dh = np.abs(((hours[tr_rows] - h) + 12) % 24 - 12)
            mt, mp = dh <= hw, hours[pred_rows] == h
            Xt = np.column_stack([np.ones(mt.sum()), X[tr_rows[mt]]])
            Xp = np.column_stack([np.ones(mp.sum()), X[pred_rows[mp]]])
            reg = lam * np.eye(Xt.shape[1]); reg[0, 0] = 0
            coef[mp] = Xp @ np.linalg.solve(Xt.T @ Xt + reg, Xt.T @ A[mt])
        if var is None:
            corr += coef @ V
        else:
            tmp = corr.reshape(len(pred_rows), P, 4)
            tmp[..., var] += coef @ V
    corr = (corr + c["Rm"]) * sc
    pr = c["Bp"] + corr.reshape(len(pred_rows), P, 4)
    pr[..., 0] = np.clip(pr[..., 0], 0, 100)
    return pr.astype(np.float32)


def fold_score(k: int, prm: dict) -> float:
    c = prep(k)
    return score(predict(k, prm), Yf[c["pred_rows"]])[0]


def suggest(t: optuna.Trial) -> dict:
    return {"K": t.suggest_int("K", 128, KMAX, log=True), "lam": t.suggest_float("lam", 100, 5e3, log=True),
            "npc": t.suggest_int("npc", 60, PCMAX, log=True), "lags": t.suggest_categorical("lags", list(LAGSETS)),
            "modo": t.suggest_categorical("modo", ["conjunto", "por_variable"]), "hw": t.suggest_categorical("hw", [0, 1]),
            "extra": t.suggest_categorical("extra", [False, True]),
            "rff_D": t.suggest_categorical("rff_D", [0]), "rff_ls": t.suggest_float("rff_ls", 0.3, 5, log=True),
            "rff_w": t.suggest_float("rff_w", 1, 100, log=True)}


def objective(t: optuna.Trial) -> float:
    prm = suggest(t)
    s = [fold_score(k, prm) for k in (0, 1)]
    t.set_user_attr("cortes", s)
    return float(np.mean(s))


study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0, multivariate=True, n_startup_trials=15))
_fixed = os.environ.get("RRR_FIXED")
if _fixed:   # variante fija: solo evalúa esta configuración (para diversidad en el ensamble)
    study.enqueue_trial(dict({"K": 228, "lam": 451.0, "npc": 126, "lags": "c", "modo": "conjunto", "hw": 0, "extra": True,
                              "rff_D": 0, "rff_ls": 1.0, "rff_w": 10.0}, **json.loads(_fixed)))
for _lg in (() if _fixed else ("c", "c00", "c00j")):   # mejor lineal (ronda 2) con y sin el estado de las 00 UTC y los saltos de ciclo
    study.enqueue_trial({"K": 228, "lam": 451.0, "npc": 126, "lags": _lg, "modo": "conjunto", "hw": 0, "extra": True,
                         "rff_D": 0, "rff_ls": 1.0, "rff_w": 10.0})
optuna.logging.set_verbosity(optuna.logging.WARNING)
study.optimize(objective, n_trials=a.trials, callbacks=[lambda s, t: print(
    f"ensayo {t.number}: {t.value:.4f} {t.params}", flush=True) if t.number % 10 == 0 or t.value == s.best_value else None])
best = study.best_trial
print("MEJOR (cortes 1–2):", round(best.value, 4), best.params, flush=True)
ref = study.trials[0]
oof = np.empty((len(OOF), P, 4), np.float32)
for k in (0, 1, 2):
    oof[np.isin(OOF, prep(k)["pred_rows"])] = predict(k, best.params)
cache.clear()
test = predict(-1, best.params)
json.dump({"mejor": best.params, "valor_cortes_1_2": best.value, "referencia_actual": ref.value,
           "n_ensayos": len(study.trials)}, open(os.path.join(REPO, "experiments", "optuna", "rrr_best.json"), "w"), indent=1)
registry.save(d, os.environ.get("RRR_NAME", "rrr_opt"), oof, test, {"familia": "rango_reducido", **best.params})
