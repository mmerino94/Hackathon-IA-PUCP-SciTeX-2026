"""Modelo del producto Qasa: W70T sin B' + 0.6 %RH.

Es el modelo de la submission final de Kaggle `ens_W70T_sinBp_RH060.csv` (público 0.52739, CV honesto 0.52583). Todo sale
de pesos guardados y de los datos oficiales del train; nada se reentrena.

Uso:
    from hackathon.w70t import ModeloW70T
    m = ModeloW70T("modelo_w70t")         # carpeta con los pesos (docs/MODELO_PRODUCTO_W70T.md)
    r = m.predecir(X, tiempos)            # X (n, 17, 13, 4) GFS crudo (RH %, T K, U, V m/s), tiempos UTC horarios
    r["Y"]       → (m, 2450, 4) a 3 km (RH %, T K, U, V m/s); píxel p = fila·35 + columna, como en Kaggle
    r["tiempos"] → las m horas predichas: las de X a las 00, 03, …, 21 UTC (las únicas que el modelo conoce)

X debe traer las horas seguidas, con historia: la etapa 1 mira 12 h atrás y 6 h adelante, y la 00 UTC del mismo día.
Si falta una hora, se usa la más cercana (igual que en el entrenamiento). Las horas no pueden caer dentro del train
oficial (18 feb – 30 jun 2024): el contexto es «train oficial + horas nuevas».

Cadena (cada mitad es una mezcla convexa por variable, con 00 UTC aparte):
  1. base liviano: el motor de la app (motor/, motor/redes) → campo de 3 km Yb
  2. gran escala mixdp = (1 − α)·gruesa(Yb) + α·red de A' (etapa1_dp, 5 semillas), bloques de 15 y 21 km
  3. redes de etapa 1 con canales físicos (8 semillas cada una): fisz, fiszm (estandarización global) y fisb, fisbm
     (por celda y hora) → mixfis* = mixdp + α·(red − mixdp)
  4. U-Net de B1 (6 semillas por bloque) sobre cada mixfis*; b1fzn y b1fbn ven además las bandas de fiszm / fisbm
  5. B1 lineal y temporal (t − 3, t, t + 3) sobre cada mixfis*; B1 lineal de bandas y secuencial (bandas + contraste
     de valle) con las bandas combinadas de la base y de las redes fiszv / fisbv
  6. mitad A''' (global, B1 lineal G) y mitad A5 (por celda y hora, B1 lineal LH): 11 piezas cada una
  7. W70 = 0.7·A''' + 0.3·A5 → menos el sesgo de T por hora (W70T) → RH + 0.6 recortada a [0, 100]
Las piezas lineales del paso 5 se ajustan con la verdad del train oficial (no con predicciones), así que se rehacen
exactas al cargar el modelo (~1 min, ~2 GB de RAM) en vez de guardar ~1.5 GB de coeficientes.
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

from .data import NC, NR, P, REPO, Data, load, shift_idx
from .ensemble import blend
from .etapa1_red import predecir_pesos

sys.path.insert(0, os.path.join(REPO, "scripts"))
import etapa1_fisica as ef  # noqa: E402
import run_b1 as rb  # noqa: E402

HORAS = tuple(range(0, 24, 3))
GRUPOS = (("00utc", (0,)), ("resto", (3, 6, 9, 12, 15, 18, 21)))
# mitad → (gran escala con U-Net simple, gran escala con U-Net con bandas, red de bandas, variante del B1 lineal)
MITADES = {"A3": (("mixfisz", "fisz", "b1fz"), ("mixfiszm", "fiszm", "b1fzn"), "fiszv", "G"),
           "A5": (("mixfisb", "fisb", "b1fb"), ("mixfisbm", "fisbm", "b1fbn"), "fisbv", "LH")}
PIEZAS = ["base", "lineal", "unet5", "unet7", "temporal", "lineal_m", "unet5_m", "unet7_m", "temporal_m", "bandas", "secuencial"]
LAM, LAM_T, LAM_X, TAU, LAM_H = 100.0, 300.0, 300.0, 60.0, 3000.0


def gruesa(A, b):
    """(n, P | 70×35, 4) → promedios de bloques b×b (n, 70/b, 35/b, 4)."""
    return np.asarray(A, np.float64).reshape(len(A), NR // b, b, NC // b, b, 4).mean((2, 4))


def _rh(A):
    A[..., 0] = np.clip(A[..., 0], 0, 100)
    return A


# ------------------------------------------------------------------ contexto: train oficial + horas nuevas
_TRAIN = {}


def contexto(X, tiempos) -> Data:
    """Data con el train oficial (para normalizaciones y climatologías, como en el entrenamiento) y las horas nuevas
    en el lugar del test. Con el test oficial devuelve exactamente hackathon.data.load()."""
    if "d" not in _TRAIN:
        _TRAIN["d"] = load()
    b = _TRAIN["d"]; ttr = b.times[: b.n_tr]
    t = pd.DatetimeIndex(pd.to_datetime(tiempos))
    if t.has_duplicates or not t.is_monotonic_increasing:
        raise ValueError("los tiempos deben ser crecientes y sin repetidos")
    if t.isin(ttr).any():
        raise ValueError("hay horas dentro del train oficial; el modelo solo predice fuera de él")
    X = np.asarray(X, np.float32)
    if X.shape[1:] != (17, 13, 4) or len(X) != len(t):
        raise ValueError(f"X debe ser (n, 17, 13, 4) con n = len(tiempos); llegó {X.shape}")
    return Data(X=np.concatenate([b.X[: b.n_tr], X]), Y=b.Y, times=ttr.append(t), n_tr=b.n_tr, dem=b.dem,
                glat=b.glat, glon=b.glon, wlat=b.wlat, wlon=b.wlon)


# ------------------------------------------------------------------ base liviano (el motor de la app)
def base_liviano(X, tiempos, motor_dir=None, dev=None) -> np.ndarray:
    """El ensamble liviano del motor (lo mismo que scripts/b1_final.py base): (n, P, 4) para todas las horas de X."""
    from .motor import Motor, predecir_redes
    motor_dir = motor_dir or os.path.join(REPO, "motor")
    t = pd.DatetimeIndex(pd.to_datetime(tiempos))
    m = Motor(motor_dir); pz = m.piezas_base(np.asarray(X, np.float32), t)
    redes = predecir_redes(pz["ctx"], {"": pz["mos_full"], "rrr": pz["rrr_opt2"]}, os.path.join(motor_dir, "redes"), dev=dev)
    pesos = json.load(open(os.path.join(motor_dir, "ensamble.json")))
    todo = {**{k: v for k, v in pz.items() if k != "ctx"}, **redes}
    faltan = (set(pesos["general"]) | set(pesos["00utc"])) - set(todo)
    if faltan:
        raise FileNotFoundError(f"faltan pesos del motor: {sorted(faltan)}")
    h = t.hour.values; Y = np.zeros_like(pz["mos_full"], dtype=np.float64)
    for grupo, m_ in (("general", h != 0), ("00utc", h == 0)):     # igual que app/qasa/pronostico.combinar
        W = {n: np.asarray(w, dtype=np.float64) for n, w in pesos[grupo].items()}; tot = sum(W.values())
        for n, w in W.items():
            Y[m_] += todo[n][m_] * (w / tot)[None, None, :]
    return _rh(Y).astype(np.float32)


# ------------------------------------------------------------------ B1 lineal (ridge gran escala verdadera → 3 km)
def _ajusta(F, Yf, horas, tiempos, lam, tau=None, lam_h=None):
    """Como ajusta() de scripts/eval_b1lin.py con todas las filas del train: G (global), con tau peso por antigüedad
    exp(−edad/tau), con lam_h un mapa por hora UTC (filas h ± 1) contraído hacia el global."""
    w = np.ones(len(F))
    if tau:
        edad = ((tiempos.max() - tiempos) / np.timedelta64(1, "h")).values / 24.0
        w = np.exp(-edad / tau); w = w / w.mean()
    mu, sd = F.mean(0), F.std(0) + 1e-9
    Z = np.column_stack([(F - mu) / sd, np.eye(24)[horas] * 3]); ym = (w[:, None] * Yf).sum(0) / w.sum(); Zw = Z * w[:, None]
    W = np.linalg.solve(Z.T @ Zw + lam * np.eye(Z.shape[1]), Zw.T @ (Yf - ym))
    if not lam_h:
        return mu, sd, ym, {e: W for e in HORAS}
    Bh = {}
    for e in HORAS:
        m = np.isin(horas, [(e - 1) % 24, e, (e + 1) % 24])
        Bh[e] = W + np.linalg.solve(Z[m].T @ Zw[m] + lam_h * np.eye(Z.shape[1]), Zw[m].T @ (Yf[m] - ym - Z[m] @ W))
    return mu, sd, ym, Bh


def _predice(fit, F, horas):
    mu, sd, ym, Bh = fit
    Z = np.column_stack([(F - mu) / sd, np.eye(24)[horas] * 3]); out = np.empty((len(F), len(ym)))
    for e, B_ in Bh.items():
        m = horas == e
        out[m] = Z[m] @ B_ + ym
    return _rh(out.reshape(-1, P, 4)).astype(np.float32)


class _Lineales:
    """Ajustes con todo el train oficial (dependen solo de la verdad del train): se calculan una vez."""

    def __init__(self, d: Data):
        from etapa1_fisica import matriz_banda, matriz_valle
        n = d.n_tr; t = d.times[:n]; hr = t.hour.values
        Yf = d.Y.astype(np.float64).reshape(n, -1)
        CO = gruesa(d.Y, 5).reshape(n, -1)
        lag = {h: shift_idx(d.times, h, n)[:n] for h in (-3, 3)}
        F3 = np.column_stack([CO, CO[lag[-3]], CO[lag[3]]])
        dem = d.dem.astype(np.float64)
        self.PM = {"a5": matriz_banda(dem, 5, True), "b5": matriz_banda(dem, 5, False), "v5": matriz_valle(dem, 5)}
        CS = {k: self.banda(k, d.Y).reshape(n, -1) for k in self.PM}
        CB = np.column_stack([CS["a5"], CS["b5"]])
        lh = {"tau": TAU, "lam_h": LAM_H}
        self.fit = {"G": _ajusta(CO, Yf, hr, t, LAM), "G3": _ajusta(F3, Yf, hr, t, LAM_T),
                    "LH": _ajusta(CO, Yf, hr, t, LAM, **lh), "LH3": _ajusta(F3, Yf, hr, t, LAM_T, **lh),
                    "bandas": _ajusta(CB, Yf, hr, t, LAM, **lh)}
        # secuencial: residuo del mapa de bandas en las 8 horas evaluadas → contraste de valle (ridge λ_x)
        t8 = np.where(np.isin(hr, HORAS))[0]
        res = Yf[t8] - _predice(self.fit["bandas"], CB[t8], hr[t8]).reshape(len(t8), -1).astype(np.float64)
        CX = CS["v5"][t8]; mu, sd = CX.mean(0), CX.std(0) + 1e-9; Z = (CX - mu) / sd; rm = res.mean(0)
        self.sec = (mu, sd, rm, np.linalg.solve(Z.T @ Z + LAM_X * np.eye(Z.shape[1]), Z.T @ (res - rm)))

    def banda(self, k, A):
        return np.einsum("cp,npv->ncv", self.PM[k], np.asarray(A, np.float64).reshape(len(A), -1, 4))

    def secuencial(self, Fb, Fx, horas):
        mu, sd, rm, Bx = self.sec
        p = _predice(self.fit["bandas"], Fb, horas).reshape(len(Fb), -1).astype(np.float64) + ((Fx - mu) / sd) @ Bx + rm
        return _rh(p.reshape(-1, P, 4)).astype(np.float32)


def _vecinos(t, h):
    """Índice de t + h dentro de las horas predichas (si falta, la propia fila), como en el entrenamiento."""
    pos = pd.Series(np.arange(len(t)), index=t); v = pos.reindex(t + pd.Timedelta(hours=h)).values
    return np.where(np.isnan(v), np.arange(len(t)), v).astype(int)


# ------------------------------------------------------------------ modelo
class ModeloW70T:
    def __init__(self, carpeta: str, motor_dir: str | None = None, dev: str = "cpu"):
        self.c = carpeta; self.motor_dir = motor_dir; self.dev = torch.device(dev)
        self.par = json.load(open(os.path.join(carpeta, "w70t_parametros.json")))
        self._lin = None

    def _pesos(self, sub, patron):
        fs = sorted(glob.glob(os.path.join(self.c, sub, patron)))
        if not fs:
            raise FileNotFoundError(f"sin pesos {patron} en {os.path.join(self.c, sub)}")
        return fs

    def _red_e1(self, d, nombres, filas):
        """Promedio de las semillas de las redes de etapa 1 con canales físicos (salidas por malla: 5, 7, a5, b5, v5…)."""
        acc, n, D, clave = {}, 0, None, None
        for nombre in nombres:
            for f in self._pesos("etapa1_fis", f"etapa1_{nombre}_pesos_s*.pt"):
                ck = torch.load(f, map_location="cpu", weights_only=False); cfg = ck["cfg"]
                if json.dumps(cfg, sort_keys=True) != clave:
                    D, clave = ef.DatosF(d, self.dev, cfg), json.dumps(cfg, sort_keys=True)
                m = ef.RedF(D, cfg).to(self.dev); m.load_state_dict(ck["state_dict"]); m.eval()
                with torch.no_grad():
                    pr = ef.predecir(D, m, filas)
                for k, v in pr.items():
                    acc[k] = acc.get(k, 0.0) + v.astype(np.float64)
                n += 1
        del D
        return {k: v / n for k, v in acc.items()}

    def _unet(self, d, pr, E, filas, bnd):
        """Promedio de las 6 semillas (s0-2 y s3-5) de una U-Net de B1 sobre la gran escala E (bloque de su cfg)."""
        preds, D, clave = [], None, None
        for f in self._pesos("b1", f"{pr}/pesos_s*.pt") + self._pesos("b1", f"{pr}_s345/pesos_s*.pt"):
            ck = torch.load(f, map_location="cpu", weights_only=False); cfg = dict(rb.CFG, **ck["cfg"])
            assert bool(cfg.get("bandas_cg")) == (bnd is not None), (f, cfg.get("bandas_cg"))
            if json.dumps(cfg, sort_keys=True) != clave:
                D, clave = rb.Datos(d, self.dev, cfg), json.dumps(cfg, sort_keys=True)
            net = rb.B1Net(cfg["width"], cfg["dropout"], cin=D.cin, gdim=D.G.shape[1]).to(self.dev)
            net.load_state_dict(ck["state_dict"]); net.eval()
            with torch.no_grad():
                preds.append(rb.predecir(D, net, E[cfg["bloque"]].astype(np.float32), filas,
                                         bnd_np=bnd if cfg.get("bandas_cg") else None).astype(np.float64))
        return np.mean(preds, 0).astype(np.float32)

    def predecir(self, X, tiempos, base=None, detalle=False) -> dict:
        """X (n, 17, 13, 4) y tiempos (n) UTC; base opcional: el campo del motor (n, P, 4) si la app ya lo calculó."""
        par = self.par
        t_all = pd.DatetimeIndex(pd.to_datetime(tiempos))
        d = contexto(X, t_all)
        loc = np.where(np.isin(t_all.hour, HORAS))[0]                  # filas predichas dentro de X
        if not len(loc):
            raise ValueError("X no trae ninguna hora 00, 03, …, 21 UTC")
        filas = d.n_tr + loc; t = t_all[loc]; hr = t.hour.values
        Yb = (base_liviano(X, t_all, self.motor_dir, self.dev) if base is None else np.asarray(base, np.float32))[loc]
        if self._lin is None:
            self._lin = _Lineales(d)
        L = self._lin
        # 2) gran escala de A'
        dp = predecir_pesos(np.asarray(X, np.float32), t_all, os.path.join(self.c, "etapa1_dp"), "dp", dev=self.dev)
        mixdp = {}
        for b in (5, 7):
            w = par["mixdp"][str(b)]
            mixdp[b] = _rh(np.asarray(w["w_base"]) * gruesa(Yb, b) + np.asarray(w["w_red"]) * dp[b][loc].astype(np.float64))
        out = {"base": Yb, "mixdp": mixdp}
        mitades = {}
        for mitad, (simple, conb, nbandas, var) in MITADES.items():
            piezas = [Yb]; ext = {}
            for e1n, red, pr in (simple, conb):
                R = self._red_e1(d, [red], filas)
                E = {b: _rh(mixdp[b] + np.asarray(par["alfa"][e1n][str(b)]) * (R[b] - mixdp[b])) for b in (5, 7)}
                bnd = (R["a5"].astype(np.float32).reshape(-1, 14, 7, 4), R["b5"].astype(np.float32).reshape(-1, 14, 7, 4)) if "a5" in R else None
                u5 = self._unet(d, f"{pr}_r2", E, filas, bnd); u7 = self._unet(d, f"{pr}_r2_b7", E, filas, bnd)
                e5 = E[5].reshape(len(loc), -1)
                lin = _predice(L.fit[var], e5, hr)
                vt = {h: _vecinos(t, h) for h in (-3, 3)}
                tmp = _predice(L.fit[var + "3"], np.column_stack([e5, e5[vt[-3]], e5[vt[3]]]), hr)
                piezas += [lin, u5, u7, tmp]; ext[e1n] = E
            # bandas combinadas (base y red de bandas, pesos convexos por variable) → B1 lineal de bandas y secuencial
            RB = self._red_e1(d, [nbandas + "a", nbandas + "b"], filas); cb = {}
            for k in ("a5", "b5", "v5"):
                W = np.asarray(par["bandas"][nbandas][k])
                cb[k] = _rh(W[0][None, None] * L.banda(k, Yb) + W[1][None, None] * RB[k].reshape(len(loc), 98, 4))
            Fb = np.column_stack([cb["a5"].reshape(len(loc), -1), cb["b5"].reshape(len(loc), -1)])
            piezas += [_predice(L.fit["bandas"], Fb, hr), L.secuencial(Fb, cb["v5"].reshape(len(loc), -1), hr)]
            M = np.empty((len(loc), P, 4))
            for g, horas in GRUPOS:
                m = np.isin(hr, horas)
                if m.any():
                    M[m] = blend([p[m] for p in piezas], np.asarray(par["mezcla"][mitad][g]))
            mitades[mitad] = M
            if detalle:
                out[mitad] = {"piezas": dict(zip(PIEZAS, piezas)), "gran_escala": ext, "bandas": cb}
        out["mitades"] = mitades
        W70 = par["peso_A3"] * mitades["A3"] + (1 - par["peso_A3"]) * mitades["A5"]
        for h in HORAS:
            W70[hr == h, :, 1] -= par["sesgo_T"][str(h)]
        W70[..., 0] = np.clip(W70[..., 0] + par["rh_nivel"], 0, 100)
        out.update({"Y": W70.astype(np.float32), "tiempos": t})
        return out
