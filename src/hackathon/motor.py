"""Motor de inferencia del producto: reproduce los modelos de la submission sin necesitar train.npz.

`exportar()` ajusta con TODO el train (igual que el ajuste final de la competencia) y guarda solo coeficientes:
  - estadísticas de las EOF del GFS (para el contexto),
  - MOS completo: ridge por píxel (W, media y desviación de las features),
  - regresión de rango reducido (rrr_opt2): PCA del GFS con rezagos, patrones espaciales y ridge por hora,
  - init00: ridge por píxel de las 00 UTC.
`Motor.predecir(X, times)` arma el contexto con esas estadísticas y devuelve las predicciones de cada pieza.
Las redes se agregan cuando existan sus pesos guardados (`run_nn.py --save-weights`).

Convenciones: X (n, 17, 13, 4) con RH %, T K, U, V m/s (fila 0 = norte); times en UTC; salida (n, P, 4) con
p = fila*35 + columna y fila 0 = sur, igual que en Kaggle.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from .data import GC, GR, OFICIAL, P, Data, interp_gfs, interp_matrix, shift_idx
from .features import Context, lapse_rate, static_features
from .mos import FULL_LAGS, _stats, mos_features

RRR_LAGS = {"c": (-3, 0, 3), "m": (-6, -3, 0, 3), "l": (-12, -6, -3, 0, 3), "xl": (-24, -12, -6, -3, 0, 3)}
N_PCS_CTX = 8


# ----------------------------------------------------------------------------------------------------------
# Contexto para datos nuevos (sin train): mismas features que build_context, con estadísticas guardadas
# ----------------------------------------------------------------------------------------------------------
def nuevo_data(X: np.ndarray, times: pd.DatetimeIndex, static: dict) -> Data:
    return Data(X=X.astype(np.float32), Y=np.zeros((0, 70, 35, 4), np.float32), times=pd.DatetimeIndex(times), n_tr=0,
                dem=static["dem"].astype(np.float64), glat=static["glat"], glon=static["glon"],
                wlat=static["wlat"], wlon=static["wlon"])


def contexto(d: Data, eof: dict) -> Context:
    W = interp_matrix(d)
    I = interp_gfs(d, W)
    S, names, raw = static_features(d.dem)
    gamma = lapse_rate(d)
    ang = 2 * np.pi * d.hours / 24
    harm = np.stack([np.sin(ang), np.cos(ang), np.sin(2 * ang), np.cos(2 * ang)], 1).astype(np.float32)
    Z = (d.X.reshape(d.n, -1).astype(np.float64) - eof["mu"]) / eof["sd"]
    pcs = (Z @ eof["Vt"].T).astype(np.float32)
    return Context(d=d, I=I, static=S, static_names=names, raw=raw, gamma=gamma.astype(np.float32), harm=harm,
                   pcs=pcs, dmeans=I.mean(1).astype(np.float32))


# ----------------------------------------------------------------------------------------------------------
# Exportación (requiere la data oficial; se corre una vez)
# ----------------------------------------------------------------------------------------------------------
def _neighbors(d: Data) -> np.ndarray:
    from .data import NC, NR
    dlat, dlon = d.glat[0] - d.glat[1], d.glon[1] - d.glon[0]
    nb = np.zeros((P, 16), int)
    for r in range(NR):
        i0 = int(np.clip(np.floor((d.glat[0] - d.wlat[r]) / dlat) - 1, 0, GR - 4))
        for c in range(NC):
            j0 = int(np.clip(np.floor((d.wlon[c] - d.glon[0]) / dlon) - 1, 0, GC - 4))
            nb[r * NC + c] = [(i0 + a) * GC + (j0 + b) for a in range(4) for b in range(4)]
    return nb


def _init00_design(ctx: Context, rows: np.ndarray, nb: np.ndarray, var: int) -> np.ndarray:
    X = ctx.d.X.reshape(ctx.d.n, GR * GC, 4)[rows].astype(np.float64)
    der = ctx.derived(rows)
    if var in (2, 3):
        parts = [X[:, nb, 2], X[:, nb, 3]]
    elif var == 1:
        g = np.broadcast_to(ctx.gamma[rows][:, None, None].astype(np.float64), (len(rows), P, 1))
        parts = [X[:, nb, 1], der["t_phys"][..., None], g]
    else:
        parts = [X[:, nb, 0], der["rh_phys"][..., None], der["t_phys"][..., None]]
    return np.concatenate(parts, -1)


def exportar(d: Data, ctx: Context, B_train: np.ndarray, carpeta: str, mos_lam: float, rrr: dict, init00_lams: dict) -> None:
    """d, ctx: data oficial completa (train + test). B_train: base MOS fuera de muestra en las filas de train
    (artifacts/mos/B_k-1.npy, la misma que usó la competencia para ajustar el rango reducido)."""
    os.makedirs(carpeta, exist_ok=True)
    tr = np.arange(d.n_tr)
    out = {}
    # EOF del contexto
    Xf = d.X.reshape(d.n, -1).astype(np.float64)
    mu, sd = Xf[: d.n_tr].mean(0), Xf[: d.n_tr].std(0) + 1e-9
    _, _, Vt = np.linalg.svd((Xf[: d.n_tr] - mu) / sd, full_matrices=False)
    out.update(eof_mu=mu, eof_sd=sd, eof_Vt=Vt[:N_PCS_CTX])
    # MOS completo, ajuste final (mismas ecuaciones que fit_mos)
    fmu, fsd = _stats(ctx, tr, "full")
    k = len(fmu) + 1
    Wm = np.zeros((P, k, 4))
    Yf = d.Y.reshape(d.n_tr, P, 4).astype(np.float64)
    for s in range(0, P, 245):
        pix = np.arange(s, min(P, s + 245))
        Ft = (mos_features(ctx, tr, pix, "full") - fmu) / fsd
        Ft = np.concatenate([Ft, np.ones(Ft.shape[:2] + (1,))], -1).transpose(1, 0, 2)
        Yt = Yf[:, pix].transpose(1, 0, 2)
        reg = mos_lam * np.eye(k); reg[-1, -1] = 0
        Wm[pix] = np.linalg.solve(Ft.transpose(0, 2, 1) @ Ft + reg, Ft.transpose(0, 2, 1) @ Yt)
    out.update(mos_mu=fmu, mos_sd=fsd, mos_W=Wm.astype(np.float32))
    # Rango reducido (rrr_opt2) sobre los residuos Y − B_train
    sc = np.tile(OFICIAL, P)
    R = (Yf - B_train[: d.n_tr].astype(np.float64)).reshape(d.n_tr, -1) / sc
    Rm = R.mean(0)
    _, _, VtR = np.linalg.svd(R - Rm, full_matrices=False)
    V = VtR[: rrr["K"]]
    A = (R - Rm) @ V.T
    lagged = np.concatenate([Xf[shift_idx(d.times, h, d.n_tr)] for h in RRR_LAGS[rrr["lags"]]], 1)
    lmu, lsd = lagged[tr].mean(0), lagged[tr].std(0) + 1e-9
    _, S, Wt = np.linalg.svd((lagged[tr] - lmu) / lsd, full_matrices=False)
    F = (lagged - lmu) / lsd @ Wt[: rrr["npc"]].T / S[: rrr["npc"]] * np.sqrt(d.n_tr)
    extra = np.column_stack([ctx.gamma * 1000, ctx.dmeans]).astype(np.float64)
    emu, esd = extra[tr].mean(0), extra[tr].std(0) + 1e-9
    if rrr["extra"]:
        F = np.concatenate([F, (extra - emu) / esd], 1)
    hours = d.hours
    betas = np.zeros((24, F.shape[1] + 1, rrr["K"]))
    for h in range(24):
        mt = hours[tr] == h
        Xt = np.column_stack([np.ones(mt.sum()), F[tr][mt]])
        reg = rrr["lam"] * np.eye(Xt.shape[1]); reg[0, 0] = 0
        betas[h] = np.linalg.solve(Xt.T @ Xt + reg, Xt.T @ A[mt])
    out.update(rrr_lmu=lmu, rrr_lsd=lsd, rrr_Wt=Wt[: rrr["npc"]].astype(np.float32), rrr_S=S[: rrr["npc"]],
               rrr_nfit=np.array(d.n_tr), rrr_emu=emu, rrr_esd=esd, rrr_V=V.astype(np.float32), rrr_Rm=Rm,
               rrr_betas=betas.astype(np.float32))
    # init00: ridge por píxel con las 00 UTC del train
    nb = _neighbors(d)
    r00 = tr[hours[tr] == 0]
    for v, name in enumerate(["RH", "T", "U", "V"]):
        Fv = _init00_design(ctx, r00, nb, v)
        y = Yf[r00, :, v]
        fm, fs = Fv.mean(0), Fv.std(0) + 1e-6
        Z = (Fv - fm) / fs
        my = y.mean(0)
        G = np.einsum("npk,npj->pkj", Z, Z)
        hh = np.einsum("npk,np->pk", Z, y - my)
        lam = init00_lams[name]
        Wv = np.linalg.solve(G + lam * len(Fv) / 100 * np.eye(Fv.shape[-1])[None], hh[..., None])[..., 0]
        out.update({f"i00_{name}_mu": fm, f"i00_{name}_sd": fs, f"i00_{name}_my": my, f"i00_{name}_W": Wv})
    out["i00_nb"] = nb
    np.savez_compressed(os.path.join(carpeta, "base.npz"), **out)
    static = dict(dem=d.dem, glat=d.glat, glon=d.glon, wlat=d.wlat, wlon=d.wlon)
    np.savez_compressed(os.path.join(carpeta, "static.npz"), **static)
    json.dump({"mos_lam": mos_lam, "rrr": rrr, "init00_lams": init00_lams, "n_train": int(d.n_tr)},
              open(os.path.join(carpeta, "base.json"), "w"), indent=1)


# ----------------------------------------------------------------------------------------------------------
# Inferencia
# ----------------------------------------------------------------------------------------------------------
class Motor:
    def __init__(self, carpeta: str):
        self.c = dict(np.load(os.path.join(carpeta, "base.npz")))
        self.static = dict(np.load(os.path.join(carpeta, "static.npz")))
        self.meta = json.load(open(os.path.join(carpeta, "base.json")))

    def contexto(self, X: np.ndarray, times) -> Context:
        d = nuevo_data(X, pd.DatetimeIndex(times), self.static)
        return contexto(d, {"mu": self.c["eof_mu"], "sd": self.c["eof_sd"], "Vt": self.c["eof_Vt"]})

    def mos(self, ctx: Context) -> np.ndarray:
        rows = np.arange(ctx.d.n)
        out = np.empty((len(rows), P, 4), np.float32)
        for s in range(0, P, 245):
            pix = np.arange(s, min(P, s + 245))
            Fp = (mos_features(ctx, rows, pix, "full") - self.c["mos_mu"]) / self.c["mos_sd"]
            Fp = np.concatenate([Fp, np.ones(Fp.shape[:2] + (1,))], -1)
            out[:, pix] = np.einsum("npk,pkv->npv", Fp, self.c["mos_W"][pix].astype(np.float64))
        out[..., 0] = np.clip(out[..., 0], 0, 100)
        return out

    def rrr(self, ctx: Context, B: np.ndarray) -> np.ndarray:
        c, prm, d = self.c, self.meta["rrr"], ctx.d
        Xf = d.X.reshape(d.n, -1).astype(np.float64)
        lagged = np.concatenate([Xf[shift_idx(d.times, h, 0)] for h in RRR_LAGS[prm["lags"]]], 1)
        F = (lagged - c["rrr_lmu"]) / c["rrr_lsd"] @ c["rrr_Wt"].T.astype(np.float64) / c["rrr_S"] * np.sqrt(c["rrr_nfit"])
        if prm["extra"]:
            extra = np.column_stack([ctx.gamma * 1000, ctx.dmeans]).astype(np.float64)
            F = np.concatenate([F, (extra - c["rrr_emu"]) / c["rrr_esd"]], 1)
        Xp = np.column_stack([np.ones(d.n), F])
        coef = np.einsum("nk,nkj->nj", Xp, c["rrr_betas"][d.hours].astype(np.float64))
        corr = (coef @ c["rrr_V"].astype(np.float64) + c["rrr_Rm"]) * np.tile(OFICIAL, P)
        out = B.astype(np.float64) + corr.reshape(d.n, P, 4)
        out[..., 0] = np.clip(out[..., 0], 0, 100)
        return out.astype(np.float32)

    def init00(self, ctx: Context) -> np.ndarray:
        """Predicción de arranque (vale solo a las 00 UTC; el resto de filas lleva el GFS interpolado)."""
        out = ctx.I.astype(np.float32).copy()
        rows = np.where(ctx.d.hours == 0)[0]
        if len(rows) == 0:
            return out
        for v, name in enumerate(["RH", "T", "U", "V"]):
            Fv = _init00_design(ctx, rows, self.c["i00_nb"], v)
            Z = (Fv - self.c[f"i00_{name}_mu"]) / self.c[f"i00_{name}_sd"]
            out[rows, :, v] = np.einsum("npk,pk->np", Z, self.c[f"i00_{name}_W"]) + self.c[f"i00_{name}_my"]
        out[rows, :, 0] = np.clip(out[rows, :, 0], 0, 100)
        return out

    def piezas_base(self, X: np.ndarray, times) -> dict:
        """Predicciones de las piezas que no son redes: gfs_interp, mos_full, rrr_opt2 (= base Brrr) e init00."""
        ctx = self.contexto(X, times)
        B = self.mos(ctx)
        return {"ctx": ctx, "gfs_interp": ctx.I.astype(np.float32), "mos_full": B, "rrr_opt2": self.rrr(ctx, B),
                "init00": self.init00(ctx)}


def predecir_redes(ctx: Context, bases: dict, carpeta: str, dev=None) -> dict:
    """Promedio de semillas de cada red guardada en carpeta/<nombre>/pesos_s*.pt.
    bases: {"": base MOS, "rrr": base MOS + rango reducido} para las filas de ctx."""
    import glob as _glob
    import torch
    from .nn import DownscaleNet, Tensors, get_device, predict
    dev = dev or get_device()
    out = {}
    for mdir in sorted(_glob.glob(os.path.join(carpeta, "*"))):
        files = sorted(_glob.glob(os.path.join(mdir, "pesos_s*.pt")))
        if not files:
            continue
        T, preds = None, []
        for f in files:
            ck = torch.load(f, map_location="cpu", weights_only=False)
            if T is None:
                T = Tensors(ctx, bases[ck.get("base", "")], np.array([], int), ck["cfg"], dev, stats=ck["stats"])
            model = DownscaleNet(ck["cfg"], T.c_fine, T.G.shape[1]).to(dev)
            model.load_state_dict(ck["state_dict"])
            with torch.no_grad():
                preds.append(predict(model, T, np.arange(ctx.d.n)))
        out[os.path.basename(mdir)] = np.mean(preds, 0).astype(np.float32)
    return out
