"""Etapa 1 profunda del modelo del producto (A'): red que predice SOLO la gran escala del WRF desde el GFS.

Inferencia del producto. La red (`Red`) y las cuentas de `predecir` son las de scripts/run_etapa1.py de Manuel
(26 nov), con el que se entrenaron los pesos; aquí van solo las partes que necesita la app:

  GFS (n, 17, 13, 4) en orden temporal + tiempos → {5: (n, 14, 7, 4), 7: (n, 10, 5, 4)}

promedio de las semillas guardadas en <carpeta>/etapa1_dp_pesos_s*.pt, con las constantes del train en
<carpeta>/etapa1_dp_normalizacion.npz. Cada hora usa el GFS de 12 h antes a 6 h después (si falta una hora, la más
cercana, como en el entrenamiento) y el de las 00 UTC del mismo día.
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .data import NC, NR, shift_idx
from .nn import FiLMRes, get_device

BLOQUES = (5, 7)


class DatosInf:
    """Entradas de la red solo con el GFS: X (n, 17, 13, 4), tiempos, constantes del train y matrices de proyección."""

    def __init__(self, X, times, nz, cfg, M, dev="cpu"):
        self.dev, self.cfg = dev, cfg
        times = pd.DatetimeIndex(times)
        n = len(times); X = np.asarray(X, np.float64)
        self.X = torch.tensor(((X - nz["x_mu"]) / nz["x_sd"]).transpose(0, 3, 1, 2), dtype=torch.float32, device=dev)
        self.lag = {h: torch.as_tensor(shift_idx(times, h, n) if h else np.arange(n), device=dev) for h in cfg["lags"]}
        pos = pd.Series(np.arange(n), index=times); i0 = pos.reindex(times.normalize()).values
        self.i0 = torch.as_tensor(np.where(np.isnan(i0), np.arange(n), i0).astype(int), device=dev)
        h = times.hour.values
        G = np.concatenate([np.eye(24)[h], np.stack([np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)], 1)], 1)
        self.G = torch.tensor(G, dtype=torch.float32, device=dev)
        self.M, self.mu, self.sd, self.Gi = {}, {}, {}, {}
        for b in BLOQUES:
            self.M[b] = M[b].to(dev)
            self.mu[b] = torch.tensor(nz[f"mu{b}"], dtype=torch.float32, device=dev).view(1, 4, 1, 1)
            self.sd[b] = torch.tensor(nz[f"sd{b}"], dtype=torch.float32, device=dev).view(1, 4, 1, 1)
            gi = np.einsum("cg,ngv->ncv", M[b].double().cpu().numpy(), X.reshape(n, -1, 4)).reshape(n, NR // b, NC // b, 4)
            self.Gi[b] = torch.tensor(((gi - nz[f"mu{b}"]) / nz[f"sd{b}"]).transpose(0, 3, 1, 2), dtype=torch.float32, device=dev)
        self.cin = 4 * (len(cfg["lags"]) + int(cfg["init00"])); self.gdim = G.shape[1]

    def entrada(self, ii):
        xs = [self.X[self.lag[h][ii]] for h in self.cfg["lags"]]
        if self.cfg["init00"]:
            xs.append(self.X[self.i0[ii]])
        return torch.cat(xs, 1)


class Red(nn.Module):
    def __init__(self, D, cfg):
        super().__init__()
        w = cfg["width"]
        self.pos = nn.Parameter(torch.zeros(1, cfg["emb"], 17, 13))
        self.inp = nn.Conv2d(D.cin + cfg["emb"], w, 1)
        self.enc = nn.ModuleList([FiLMRes(w, w, D.gdim, cfg["dropout"]) for _ in range(cfg["depth"])])
        for b in BLOQUES:
            self.register_buffer(f"M{b}", D.M[b].clone())
        self.cel = nn.ParameterDict({str(b): nn.Parameter(torch.zeros(1, cfg["cemb"], NR // b, NC // b)) for b in BLOQUES})
        self.hin = nn.ModuleDict({str(b): nn.Conv2d(w + 4 + cfg["cemb"], w, 1) for b in BLOQUES})
        self.cab = nn.ModuleDict({str(b): nn.ModuleList([FiLMRes(w, w, D.gdim, cfg["dropout"]) for _ in range(cfg["cabeza"])])
                                  for b in BLOQUES})
        self.out = nn.ModuleDict({str(b): nn.Conv2d(w, 4, 1) for b in BLOQUES})
        for b in BLOQUES:
            nn.init.zeros_(self.out[str(b)].weight); nn.init.zeros_(self.out[str(b)].bias)

    def forward(self, x, g, gi):
        B = len(x)
        h = self.inp(torch.cat([x, self.pos.expand(B, -1, -1, -1)], 1))
        for blk in self.enc:
            h = blk(h, g)
        hf = h.flatten(2)                                             # (B, w, 221)
        res = {}
        for b in BLOQUES:
            z = (hf @ getattr(self, f"M{b}").T).view(B, -1, NR // b, NC // b)
            z = self.hin[str(b)](torch.cat([z, gi[b], self.cel[str(b)].expand(B, -1, -1, -1)], 1))
            for blk in self.cab[str(b)]:
                z = blk(z, g)
            res[b] = gi[b] + self.out[str(b)](z)                     # residuo sobre el GFS interpolado (estandarizado)
        return res


@torch.no_grad()
def predecir(D, model, filas):
    res = {b: [] for b in BLOQUES}
    for s in range(0, len(filas), 256):
        ii = torch.as_tensor(filas[s:s + 256], device=D.dev)
        out = model(D.entrada(ii), D.G[ii], {b: D.Gi[b][ii] for b in BLOQUES})
        for b in BLOQUES:
            p = out[b] * D.sd[b] + D.mu[b]; p[:, 0] = p[:, 0].clamp(0, 100)
            res[b].append(p.permute(0, 2, 3, 1).float().cpu().numpy())
    return {b: np.concatenate(v) for b, v in res.items()}


def predecir_pesos(X, times, carpeta, nombre: str = "dp", dev=None) -> dict:
    """GFS + tiempos → {5: (n, 14, 7, 4), 7: (n, 10, 5, 4)}: promedio de las semillas guardadas."""
    dev = dev or get_device()
    nz = np.load(os.path.join(carpeta, f"etapa1_{nombre}_normalizacion.npz"))
    archivos = sorted(glob.glob(os.path.join(carpeta, f"etapa1_{nombre}_pesos_s*.pt")))
    if not archivos:
        raise FileNotFoundError(f"sin pesos de la etapa 1 en {carpeta}")
    suma = None
    for f in archivos:
        ck = torch.load(f, map_location="cpu", weights_only=True)    # solo tensores y la configuración
        M = {b: ck["state_dict"][f"M{b}"] for b in BLOQUES}
        D = DatosInf(X, times, nz, ck["cfg"], M, dev)
        m = Red(D, ck["cfg"]).to(dev); m.load_state_dict(ck["state_dict"]); m.eval()
        pr = predecir(D, m, np.arange(len(times)))
        suma = pr if suma is None else {b: suma[b] + pr[b] for b in BLOQUES}
    return {b: suma[b] / len(archivos) for b in BLOQUES}
