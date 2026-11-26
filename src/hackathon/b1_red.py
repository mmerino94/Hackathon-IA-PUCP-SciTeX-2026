"""B1 · la red de la etapa 2 (U‑Net "de marco perfecto") y su uso en el producto.

La red y el GFS a 3 km se definen aquí y los usan tanto el entrenamiento (scripts/run_b1.py) como el motor de la
app (hackathon.b1), para que el producto corra exactamente la misma arquitectura con la que se entrenaron los pesos.
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import NC, NR, P, shift_idx
from .nn import FiLMRes, get_device


def _interp_idx(g, w):
    o = np.argsort(g); f = np.interp(w, g[o], np.arange(len(g)))
    i0 = np.clip(np.floor(f).astype(int), 0, len(g) - 2)
    return o[i0], o[i0 + 1], (f - i0)


def gfs_3km(X: np.ndarray, st) -> np.ndarray:
    """GFS (n, 17, 13, 4) → bilineal a la grilla de 3 km (n, 70, 35, 4), unidades físicas."""
    a0, a1, ty = _interp_idx(st["glat"], st["wlat"]); b0, b1, tx = _interp_idx(st["glon"], st["wlon"])
    X = X.astype(np.float32); ty, tx = ty[None, :, None, None], tx[None, None, :, None]
    return ((1 - ty) * (1 - tx) * X[:, a0][:, :, b0] + (1 - ty) * tx * X[:, a0][:, :, b1]
            + ty * (1 - tx) * X[:, a1][:, :, b0] + ty * tx * X[:, a1][:, :, b1])


class B1Net(nn.Module):
    """U‑Net 72×36 → 36×18 → 18×9 con FiLM por la hora. Entrada: gran escala estandarizada e interpolada a 3 km
    (4 canales) + relieve (altura y altura relativa al bloque) + lat/lon. Salida: corrección sobre la gran escala."""

    def __init__(self, w: int, dr: float, cin: int = 8, gdim: int = 4):
        super().__init__()
        self.g = nn.Sequential(nn.Linear(gdim, 64), nn.GELU(), nn.Linear(64, 64))
        self.e1, self.e2, self.e3 = FiLMRes(cin, w, 64, dr), FiLMRes(w, 2 * w, 64, dr), FiLMRes(2 * w, 4 * w, 64, dr)
        self.mid = FiLMRes(4 * w, 4 * w, 64, dr)
        self.d2, self.d1 = FiLMRes(6 * w, 2 * w, 64, dr), FiLMRes(3 * w, w, 64, dr)
        self.head = nn.Conv2d(w, 4, 1)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)

    def forward(self, x, g):
        gg = self.g(g)
        x = F.pad(x, (0, 1, 1, 1))                                     # 70×35 → 72×36
        e1 = self.e1(x, gg)
        e2 = self.e2(F.avg_pool2d(e1, 2), gg)
        e3 = self.e3(F.avg_pool2d(e2, 2), gg)
        m = self.mid(e3, gg)
        d2 = self.d2(torch.cat([F.interpolate(m, scale_factor=2, mode="bilinear", align_corners=False), e2], 1), gg)
        d1 = self.d1(torch.cat([F.interpolate(d2, scale_factor=2, mode="bilinear", align_corners=False), e1], 1), gg)
        return self.head(d1)[:, :, 1:NR + 1, :NC]


# Variantes de entrenamiento que cambian la entrada de la red. El producto solo usa redes sin ellas (gran escala +
# relieve básico + GFS); si un día se guarda una red con alguna, hay que agregar aquí su entrada antes de usarla.
NO_SOPORTADAS = ("relieve", "refinador", "viento_dir", "solar", "estab", "nivel_entrada")
# Lo único que traen los pesos además de tensores: xi_mu y xi_sd (arreglos de numpy)
SEGUROS = [np._core.multiarray._reconstruct, np.ndarray, np.dtype, type(np.dtype(np.float32))]


def capas_fijas(static: dict, br: int) -> np.ndarray:
    """Relieve y posición (4, 70, 35), estandarizados como en el entrenamiento."""
    dem = static["dem"].astype(np.float64)
    rel = dem - np.repeat(np.repeat(dem.reshape(NR // br, br, NC // br, br).mean((1, 3)), br, 0), br, 1)
    la, lo = np.meshgrid(static["wlat"], static["wlon"], indexing="ij")
    return np.stack([(dem - dem.mean()) / dem.std(), rel / rel.std(), (la - la.mean()) / la.std(), (lo - lo.mean()) / lo.std()])


def armonicos(times: pd.DatetimeIndex) -> np.ndarray:
    h = pd.DatetimeIndex(times).hour.values
    return np.stack([np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24), np.sin(4 * np.pi * h / 24), np.cos(4 * np.pi * h / 24)], 1)


@torch.no_grad()
def predecir_red(carpeta: str, cg: np.ndarray, X: np.ndarray, times, static: dict, dev=None, bs: int = 64) -> np.ndarray:
    """Promedio de las semillas guardadas en carpeta/pesos_s*.pt (salida de run_b1.py --save-weights).
    cg: (n, 70/br, 35/br, 4) gran escala física de la etapa 1, una fila por hora de `times`; X: GFS (n, 17, 13, 4).
    Devuelve (n, P, 4) en unidades físicas, igual que predecir() de run_b1.py."""
    dev = dev or get_device()
    files = sorted(glob.glob(os.path.join(carpeta, "pesos_s*.pt")))
    if not files:
        raise FileNotFoundError(f"sin pesos en {carpeta}")
    times = pd.DatetimeIndex(times)
    n = len(times)
    assert cg.shape[0] == n and X.shape[0] == n
    preds, entrada = [], None
    for f in files:
        with torch.serialization.safe_globals(SEGUROS):   # solo tensores y arreglos: no ejecuta código del archivo
            ck = torch.load(f, map_location="cpu", weights_only=True)
        cfg = ck["cfg"]
        malas = [k for k in NO_SOPORTADAS if cfg.get(k)] + ([] if cfg.get("gfs") else ["sin gfs"])
        if malas:   # el tipo de ruido solo cambia el entrenamiento; estas variantes cambian la entrada
            raise ValueError(f"{f}: variante de B1 sin soporte en el producto: {malas}")
        br = cfg["bloque"]
        assert cg.shape[1:] == (NR // br, NC // br, 4), f"{f}: la gran escala no es de bloques {br}×{br}"
        if entrada is None:   # la entrada no depende de la semilla: se arma una vez
            mu = ck["mu"].to(dev); sd = ck["sd"].to(dev)                                    # (1, 4, 1, 1)
            S = torch.tensor(capas_fijas(static, br), dtype=torch.float32, device=dev)[None]
            G = torch.tensor(armonicos(times), dtype=torch.float32, device=dev)
            Xi = gfs_3km(X, static)
            Xi = torch.tensor(((Xi - ck["xi_mu"]) / ck["xi_sd"]).astype(np.float32), device=dev).permute(0, 3, 1, 2)
            lag = torch.tensor(np.stack([shift_idx(times, h, 0) for h in cfg["gfs_lags"]], 1), device=dev)
            C = torch.tensor(cg, dtype=torch.float32, device=dev).permute(0, 3, 1, 2)
            entrada = (mu, sd, S, G, Xi, lag, C)
        mu, sd, S, G, Xi, lag, C = entrada
        model = B1Net(cfg["width"], cfg["dropout"], cin=ck["cin"], gdim=ck["gdim"]).to(dev)
        model.load_state_dict(ck["state_dict"])
        model.eval()
        out = []
        for s in range(0, n, bs):
            ii = torch.arange(s, min(n, s + bs), device=dev)
            c = C[ii]
            base = F.interpolate(c, size=(NR, NC), mode="bilinear", align_corners=False)
            z = F.interpolate((c - mu) / sd, size=(NR, NC), mode="bilinear", align_corners=False)
            x = torch.cat([z, S.expand(len(ii), -1, -1, -1)] + [Xi[lag[ii, j]] for j in range(lag.shape[1])], 1)
            pred = base + model(x, G[ii]) * sd.view(1, 4, 1, 1)
            pred[:, 0] = pred[:, 0].clamp(0, 100)
            out.append(pred.permute(0, 2, 3, 1).reshape(len(ii), P, 4).cpu().numpy())
        preds.append(np.concatenate(out))
    return np.mean(preds, 0)
