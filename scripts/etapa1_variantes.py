"""Variantes estructurales de la etapa 1 (27 nov), fase 1: solo la gran escala, 3 cortes, comparadas con la red de A'.

  e1_base     la red de A' (misma configuración), con las mismas semillas → referencia contemporánea
  e1_fno      + una capa espectral tipo FNO (Fourier Neural Operator) después de cada bloque del tronco: mezcla global
              de todo el dominio del GFS en el espacio de frecuencias (con relleno para no suponer periodicidad)
  e1_dia      + el GFS del día completo de la corrida del WRF (00, 03, …, 21 UTC y 00–06 UTC del día siguiente),
              anclado al día y no a la hora t: cada hora ve la trayectoria entera del día (E1a de Terra)
  e1_fno_dia  ambas

No toca src/hackathon/etapa1_red.py (la red de la app): subclases aquí, y se reemplazan en run_etapa1 solo en este
proceso. El entrenamiento y la evaluación son los de scripts/etapa1_busqueda.py.

  GPU:  python scripts/etapa1_variantes.py --nombres e1_fno --seeds 0 1 2
  CPU:  python scripts/etapa1_variantes.py --evaluar      (combinaciones honestas con el ensamble y la red de A')
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import run_etapa1 as e1
from hackathon.data import ARTIFACTS, NC, NR, OFICIAL, fold_masks, load, oof_rows
from hackathon.etapa1_red import BLOQUES, Red

BASE = {"width": 96, "dropout": 0.25, "wd": 0.01, "epochs": 40, "ruido_x": 0.2}
DIA = [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30]
VARIANTES = {"e1_base": BASE, "e1_fno": {**BASE, "fno": [6, 5]}, "e1_dia": {**BASE, "dia": DIA},
             "e1_fno_dia": {**BASE, "fno": [6, 5], "dia": DIA},
             # versiones livianas (la FNO de 6×5 modos agrega ~4.4 M de parámetros y sobreajusta)
             "e1_fno3": {**BASE, "fno": [3, 3]}, "e1_dia4": {**BASE, "dia": [0, 6, 12, 18, 24]}}
OUT = os.path.join(ARTIFACTS, "models", "_e1var")


class Espectral(nn.Module):
    """Convolución espectral 2D (FNO): pesos complejos por modo de Fourier, con relleno para evitar la periodicidad."""

    def __init__(self, c: int, m1: int, m2: int, pad: int = 4):
        super().__init__()
        self.m1, self.m2, self.pad = m1, m2, pad
        esc = 1.0 / (c * c)
        self.w1 = nn.Parameter(esc * torch.randn(c, c, m1, m2, 2))
        self.w2 = nn.Parameter(esc * torch.randn(c, c, m1, m2, 2))

    def forward(self, x):
        B, C, H, W = x.shape
        xp = F.pad(x, (0, self.pad, 0, self.pad))
        Hp, Wp = H + self.pad, W + self.pad
        xf = torch.fft.rfft2(xp, norm="ortho")
        out = torch.zeros(B, C, Hp, Wp // 2 + 1, dtype=torch.cfloat, device=x.device)
        w1, w2 = torch.view_as_complex(self.w1), torch.view_as_complex(self.w2)
        out[:, :, : self.m1, : self.m2] = torch.einsum("bixy,ioxy->boxy", xf[:, :, : self.m1, : self.m2], w1)
        out[:, :, -self.m1:, : self.m2] = torch.einsum("bixy,ioxy->boxy", xf[:, :, -self.m1:, : self.m2], w2)
        return torch.fft.irfft2(out, s=(Hp, Wp), norm="ortho")[:, :, :H, :W]


class RedV(Red):
    def __init__(self, D, cfg):
        super().__init__(D, cfg)
        fno = cfg.get("fno")
        self.spec = nn.ModuleList([Espectral(cfg["width"], *fno) for _ in range(cfg["depth"])]) if fno else None

    def forward(self, x, g, gi):
        B = len(x)
        h = self.inp(torch.cat([x, self.pos.expand(B, -1, -1, -1)], 1))
        for i, blk in enumerate(self.enc):
            h = blk(h, g)
            if self.spec is not None:
                h = h + F.gelu(self.spec[i](h))
        hf = h.flatten(2)
        res = {}
        for b in BLOQUES:
            z = (hf @ getattr(self, f"M{b}").T).view(B, -1, NR // b, NC // b)
            z = self.hin[str(b)](torch.cat([z, gi[b], self.cel[str(b)].expand(B, -1, -1, -1)], 1))
            for blk in self.cab[str(b)]:
                z = blk(z, g)
            res[b] = gi[b] + self.out[str(b)](z)
        return res


def cercano_al_dia(times, h):
    """Índice de la hora más cercana a (día de t a las 00 UTC + h horas)."""
    tv = np.asarray(times.values, dtype="datetime64[ns]").astype(np.int64)
    orden = np.argsort(tv); s = tv[orden]
    tg = np.asarray((pd.DatetimeIndex(times).normalize() + pd.Timedelta(hours=h)).values, dtype="datetime64[ns]").astype(np.int64)
    j = np.clip(np.searchsorted(s, tg), 1, len(s) - 1)
    return orden[np.where(np.abs(s[j] - tg) < np.abs(s[j - 1] - tg), j, j - 1)]


class DatosV(e1.Datos):
    def __init__(self, d, dev, cfg):
        super().__init__(d, dev, cfg)
        self.dia = {h: torch.as_tensor(cercano_al_dia(d.times, h), device=dev) for h in cfg.get("dia", [])}
        self.cin += 4 * len(self.dia)

    def entrada(self, ii):
        x = super().entrada(ii)
        return torch.cat([x] + [self.X[self.dia[h][ii]] for h in self.dia], 1) if self.dia else x


def evaluar():
    from hackathon.ensemble import convex_weights
    d = load(); OOF = oof_rows(d)
    fid = np.zeros(len(OOF), int)
    for k in range(3):
        fid[np.isin(OOF, np.where(fold_masks(d, k)[1])[0])] = k
    pt = lambda p, y: 1 - (np.sqrt(((p - y) ** 2).reshape(-1, 4).mean(0)) / np.asarray(OFICIAL)).mean()
    for b, suf in ((5, ""), (7, "_b7")):
        y = e1.gruesa(d.Y.astype(np.float64), b)[OOF]
        ens = np.load(os.path.join(ARTIFACTS, "b1", f"etapa1_final_liviano_enc{suf}.npz"))["oof"].astype(np.float64)
        dp = np.load(os.path.join(ARTIFACTS, "b1", f"etapa1_dp{suf}.npz"))["oof"].astype(np.float64)

        def honesto(piezas):
            out = np.empty_like(piezas[0])
            for k in range(3):
                W = np.stack([convex_weights([p[fid != k] for p in piezas], y[fid != k], v) for v in range(4)], 1)
                out[fid == k] = sum(W[i][None, None, None, :] * p[fid == k] for i, p in enumerate(piezas))
            out[..., 0] = np.clip(out[..., 0], 0, 100)
            return out

        ref = honesto([ens, dp])
        print(f"\nbloque {b} · ensamble {pt(ens, y):.4f} · red de A' (5 semillas) {pt(dp, y):.4f} · ensamble + red de A' {pt(ref, y):.4f} "
              f"(cortes {[round(pt(ref[fid == k], y[fid == k]), 4) for k in range(3)]})", flush=True)
        for f in sorted(glob.glob(os.path.join(OUT, f"*_b{b}.npy"))):
            n = os.path.basename(f).replace(f"_b{b}.npy", ""); v = np.load(f).astype(np.float64)
            m2 = honesto([ens, v]); m3 = honesto([ens, dp, v])
            print(f"  {n:11s} sola {pt(v, y):.4f} · con el ensamble {pt(m2, y):.4f} · ensamble + red de A' + esta {pt(m3, y):.4f} "
                  f"(vs ensamble + red de A': {pt(m3, y) - pt(ref, y):+.4f}; cortes "
                  f"{[round(pt(m3[fid == k], y[fid == k]) - pt(ref[fid == k], y[fid == k]), 4) for k in range(3)]})", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nombres", nargs="+", default=[])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--evaluar", action="store_true")
    a = ap.parse_args()
    if a.evaluar:
        evaluar()
    else:
        e1.Datos, e1.Red = DatosV, RedV          # solo en este proceso
        import etapa1_busqueda as busq
        sys.argv = ["etapa1_busqueda.py", "--configs", json.dumps({n: VARIANTES[n] for n in a.nombres}),
                    "--seeds", *map(str, a.seeds), "--out", OUT]
        busq.main()
