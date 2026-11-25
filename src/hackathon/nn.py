"""Redes de downscaling residual.

DownscaleNet = U‑Net en la grilla fina (relieve + GFS interpolado + base MOS) con
  · un codificador del GFS completo 17×13 (contexto lejano: costa, Amazonía), convolucional o
    recurrente (ConvGRU sobre las últimas 24 h, la "memoria" del WRF),
  · modulación FiLM por variables globales (hora, γ dinámico, EOF, medias del dominio),
  · salida = B + corrección × c_k (empieza exactamente en el MOS: la cabeza se inicializa en cero),
  · pérdida = la métrica oficial: Σ_k RMSE_k / c_k.
"""
from __future__ import annotations

import copy
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import NC, NR, OFICIAL, P
from .features import Context


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _norm_stats(a: np.ndarray, axis) -> tuple[np.ndarray, np.ndarray]:
    return a.mean(axis=axis, dtype=np.float64), a.std(axis=axis, dtype=np.float64) + 1e-6


class Tensors:
    """Todos los insumos en el dispositivo, normalizados con estadísticas del corte de entrenamiento."""

    def __init__(self, ctx: Context, B: np.ndarray, tr_rows: np.ndarray, cfg: dict, dev: torch.device,
                 stats: dict | None = None):
        """`stats`: estadísticas de normalización guardadas con los pesos (inferencia en el producto, sin train)."""
        d = ctx.d
        self.dev, self.cfg = dev, cfg
        tr = np.sort(tr_rows)
        sub = tr[:: max(1, len(tr) // 600)]
        st = stats or {}
        mu_i, sd_i = (st["mu_i"], st["sd_i"]) if stats else _norm_stats(ctx.I[sub], (0, 1))
        f32 = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=dev)
        grid4 = lambda a: a.reshape(a.shape[0], NR, NC, 4).transpose(0, 3, 1, 2)
        self.I = f32(grid4((ctx.I - mu_i) / sd_i))
        self.Bp = f32(grid4(B))
        self.Bn = f32(grid4((B - mu_i) / sd_i))
        der = []
        for s in range(0, d.n, 500):
            rows = np.arange(s, min(d.n, s + 500))
            x = ctx.derived(rows)
            der.append(np.stack([x["rh_phys"], x["upslope"], x["spd"], x["t_phys"]], 1))
        D = np.concatenate(der).astype(np.float32)                      # (n, 4, P)
        mu_d, sd_d = (st["mu_d"], st["sd_d"]) if stats else _norm_stats(D[sub], (0, 2))
        self.D = f32(((D - mu_d[None, :, None]) / sd_d[None, :, None]).reshape(d.n, 4, NR, NC))
        self.S = f32(ctx.static)[None]
        self.rot = None
        if cfg.get("rot_valle"):
            # Eje local del valle (hacia donde sube): el viento se expresa a lo largo y a través del valle
            from .features import add_solar
            if ctx.solar is None:
                add_solar(ctx)
            ax = ctx.solar["ax_x"].reshape(NR, NC); ay = ctx.solar["ax_y"].reshape(NR, NC)
            self.rot = f32(np.stack([ax, ay])[None])                       # (1, 2, 70, 35)
            u, v = ctx.I[..., 2].reshape(d.n, NR, NC), ctx.I[..., 3].reshape(d.n, NR, NC)
            along, across = u * ax + v * ay, -u * ay + v * ax
            sw = float(np.sqrt(ctx.I[sub][..., 2:].var()))
            self.Wrot = f32(np.stack([along, across], 1) / sw)               # (n, 2, 70, 35)
        mu_c, sd_c = (st["mu_c"], st["sd_c"]) if stats else _norm_stats(d.X[sub], (0, 1, 2))
        self.Xc = f32(((d.X - mu_c) / sd_c).transpose(0, 3, 1, 2))      # (n, 4, 17, 13), fila 0 = norte
        G = np.concatenate([ctx.harm, ctx.gamma[:, None] * 1000, ctx.pcs, ctx.dmeans], 1)
        mu_g, sd_g = (st["mu_g"], st["sd_g"]) if stats else _norm_stats(G[sub], 0)
        self.G = f32((G - mu_g) / sd_g)
        self.H = f32(ctx.harm)
        self.hour = torch.as_tensor(d.hours, device=dev)
        self.stats = {"mu_i": mu_i, "sd_i": sd_i, "mu_d": mu_d, "sd_d": sd_d, "mu_c": mu_c, "sd_c": sd_c,
                      "mu_g": mu_g, "sd_g": sd_g}
        Yall = np.zeros((d.n, P, 4), np.float32)
        Yall[: d.n_tr] = d.Y.reshape(d.n_tr, P, 4)
        self.Y = f32(grid4(Yall))                                         # filas de test en 0 salvo pseudo-etiquetas
        self.roww = torch.ones(d.n, device=dev)                           # peso por fila (pseudo-etiquetas < 1)
        hist = 24 if cfg.get("run_align") else cfg.get("gru_hist", 0)
        lags = set(cfg["lags_fine"]) | set(cfg.get("lags_coarse", [])) | set(range(-hist + 1, 1)) \
            | set(range(0, cfg.get("gru_fut", 0) + 1))
        self.lag = {h: torch.as_tensor(ctx.lag(h) if h else np.arange(d.n), device=dev) for h in lags}
        self.C = torch.as_tensor(OFICIAL, dtype=torch.float32, device=dev).view(1, 4, 1, 1)
        # Grilla fina con relleno (72×36) expresada en coordenadas del GFS para grid_sample
        dlat, dlon = np.diff(d.wlat).mean(), np.diff(d.wlon).mean()
        lat = d.wlat[0] + dlat * np.arange(-1, NR + 1)
        lon = d.wlon[0] + dlon * np.arange(0, NC + 1)
        LAT, LON = np.meshgrid(lat, lon, indexing="ij")
        gx = (LON - d.glon[0]) / (d.glon[-1] - d.glon[0]) * 2 - 1
        gy = (LAT - d.glat[0]) / (d.glat[-1] - d.glat[0]) * 2 - 1
        self.grid = f32(np.stack([gx, gy], -1)[None])

    def set_pseudo(self, rows: np.ndarray, targets: np.ndarray, weight: float) -> None:
        """Reemplaza la etiqueta de `rows` por `targets` (len(rows), P, 4) y les da peso `weight` en la pérdida."""
        ii = torch.as_tensor(rows, device=self.dev)
        t = targets.reshape(len(rows), NR, NC, 4).transpose(0, 3, 1, 2)
        self.Y[ii] = torch.as_tensor(np.ascontiguousarray(t), dtype=torch.float32, device=self.dev)
        self.roww[ii] = weight

    @property
    def c_fine(self) -> int:
        return 4 * len(self.cfg["lags_fine"]) + 4 + 4 + self.S.shape[1] + (2 if self.rot is not None else 0)

    def to_phys(self, out: torch.Tensor) -> torch.Tensor:
        """Salida de la red → corrección en unidades físicas. Con rot_valle, U y V salen a lo largo/través del valle."""
        if self.rot is None:
            return out * self.C
        sw = 0.5 * (self.C[0, 2] + self.C[0, 3])
        a, c = out[:, 2:3] * sw, out[:, 3:4] * sw
        ax, ay = self.rot[:, 0:1], self.rot[:, 1:2]
        du, dv = a * ax - c * ay, a * ay + c * ax
        return torch.cat([out[:, 0:2] * self.C[:, 0:2], du, dv], 1)

    def batch(self, idx: np.ndarray, noise: float = 0.0):
        ii = torch.as_tensor(idx, device=self.dev)
        cfg = self.cfg
        dyn = torch.cat([self.I[self.lag[h][ii]] for h in cfg["lags_fine"]], 1)
        if noise > 0:
            dyn = dyn + noise * torch.randn_like(dyn)
        parts = [dyn, self.Bn[ii], self.D[ii], self.S.expand(len(idx), -1, -1, -1)]
        if self.rot is not None:
            parts.append(self.Wrot[ii])
        fine = torch.cat(parts, 1)
        fine = F.pad(fine, (0, 1, 1, 1), mode="replicate")
        mask = None
        if cfg["coarse"] == "gru":
            run = cfg.get("run_align", False)
            steps = list(range(-23 if run else -cfg["gru_hist"] + 1, cfg["gru_fut"] + 1))
            seq = []
            for h in steps:
                j = self.lag[h][ii]
                hh = self.H[j][:, :2, None, None].expand(-1, -1, self.Xc.shape[2], self.Xc.shape[3])
                seq.append(torch.cat([self.Xc[j], hh], 1))
            coarse = torch.stack(seq, 1)                                  # (B, T, 6, 17, 13)
            if run:   # el WRF arranca a las 00 UTC: la memoria empieza ahí (pasos anteriores se ignoran)
                lead = self.hour[ii]
                mask = torch.stack([torch.as_tensor(h, device=self.dev) >= -lead for h in steps], 1)   # (B, T)
        else:
            coarse = torch.cat([self.Xc[self.lag[h][ii]] for h in cfg["lags_coarse"]], 1)
        if noise > 0:
            coarse = coarse + noise * torch.randn_like(coarse)
        if mask is not None:
            coarse = (coarse, mask)
        return fine, coarse, self.G[ii], self.Bp[ii]


class FiLMRes(nn.Module):
    def __init__(self, cin: int, cout: int, gdim: int, drop: float):
        super().__init__()
        self.c1, self.n1 = nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout)
        self.c2, self.n2 = nn.Conv2d(cout, cout, 3, padding=1), nn.GroupNorm(8, cout)
        self.film = nn.Linear(gdim, 2 * cout)
        nn.init.zeros_(self.film.weight); nn.init.zeros_(self.film.bias)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()
        self.drop = nn.Dropout2d(drop)

    def forward(self, x, g):
        h = F.gelu(self.n1(self.c1(x)))
        h = self.n2(self.c2(h))
        a, b = self.film(g).chunk(2, 1)
        h = h * (1 + a[:, :, None, None]) + b[:, :, None, None]
        return self.drop(F.gelu(h)) + self.skip(x)


class CoarseCNN(nn.Module):
    def __init__(self, cin: int, cw: int):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(cin, cw, 3, padding=1), nn.GELU(), nn.Conv2d(cw, cw, 3, padding=1),
                                 nn.GELU(), nn.Conv2d(cw, cw, 3, padding=1), nn.GELU())

    def forward(self, x):
        return self.net(x)


class ConvGRU(nn.Module):
    """ConvGRU en la grilla gruesa: recorre las últimas horas del GFS y resume su evolución."""

    def __init__(self, cin: int, ch: int):
        super().__init__()
        self.ch = ch
        self.inp = nn.Conv2d(cin, ch, 3, padding=1)
        self.gates = nn.Conv2d(2 * ch, 2 * ch, 3, padding=1)
        self.cand = nn.Conv2d(2 * ch, ch, 3, padding=1)

    def forward(self, seq):                                           # (B, T, C, H, W) o ((B, T, C, H, W), máscara (B, T))
        mask = None
        if isinstance(seq, tuple):
            seq, mask = seq
        B, T, _, H, W = seq.shape
        h = torch.zeros(B, self.ch, H, W, device=seq.device)
        for t in range(T):
            x = F.gelu(self.inp(seq[:, t]))
            z, r = torch.sigmoid(self.gates(torch.cat([x, h], 1))).chunk(2, 1)
            c = torch.tanh(self.cand(torch.cat([x, r * h], 1)))
            hn = (1 - z) * h + z * c
            h = hn if mask is None else torch.where(mask[:, t, None, None, None], hn, h)
        return h


class DownscaleNet(nn.Module):
    def __init__(self, cfg: dict, c_fine: int, gdim: int):
        super().__init__()
        w, cw, dr = cfg["width"], cfg["coarse_width"], cfg["dropout"]
        if cfg["coarse"] == "gru":
            self.coarse = ConvGRU(6, cw)
        else:
            self.coarse = CoarseCNN(4 * len(cfg["lags_coarse"]), cw)
        self.gmlp = nn.Sequential(nn.Linear(gdim, 64), nn.GELU(), nn.Linear(64, 64))
        k_pix = cfg.get("pix_emb", 0)
        # Mapa aprendible por píxel (Rasp & Lerch 2018): k canales libres de 72×36 que la red ajusta como
        # "identidad" de cada lugar; el weight decay de AdamW lo mantiene pequeño
        self.pix = nn.Parameter(torch.zeros(1, k_pix, NR + 2, NC + 1)) if k_pix else None
        self.e1 = FiLMRes(c_fine + cw + k_pix, w, 64, dr)
        self.e2 = FiLMRes(w, 2 * w, 64, dr)
        self.e3 = FiLMRes(2 * w, 4 * w, 64, dr)
        self.mid = FiLMRes(4 * w, 4 * w, 64, dr)
        n_attn = cfg.get("attn", 0)
        if n_attn:
            # Transformer en el centro de la U-Net: relaciona zonas lejanas del mapa (valle con valle, costa con sierra)
            self.pos = nn.Parameter(torch.zeros(1, (NR + 2) // 4 * ((NC + 1) // 4), 4 * w))
            layer = nn.TransformerEncoderLayer(d_model=4 * w, nhead=8, dim_feedforward=8 * w, dropout=dr,
                                               batch_first=True, norm_first=True, activation="gelu")
            self.attn = nn.TransformerEncoder(layer, n_attn)
        else:
            self.attn = None
        self.d2 = FiLMRes(6 * w, 2 * w, 64, dr)
        self.d1 = FiLMRes(3 * w, w, 64, dr)
        self.head = nn.Conv2d(w, 4, 1)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)

    def forward(self, fine, coarse, g, grid):
        c = self.coarse(coarse)
        c = F.grid_sample(c, grid.expand(fine.shape[0], -1, -1, -1), align_corners=True)
        gg = self.gmlp(g)
        parts = [fine, c] if self.pix is None else [fine, c, self.pix.expand(fine.shape[0], -1, -1, -1)]
        e1 = self.e1(torch.cat(parts, 1), gg)
        e2 = self.e2(F.avg_pool2d(e1, 2), gg)
        e3 = self.e3(F.avg_pool2d(e2, 2), gg)
        m = self.mid(e3, gg)
        if self.attn is not None:
            B_, C_, H_, W_ = m.shape
            tok = m.flatten(2).transpose(1, 2)                            # (B, H·W, C)
            m = m + self.attn(tok + self.pos).transpose(1, 2).reshape(B_, C_, H_, W_)
        d2 = self.d2(torch.cat([F.interpolate(m, scale_factor=2, mode="bilinear", align_corners=False), e2], 1), gg)
        d1 = self.d1(torch.cat([F.interpolate(d2, scale_factor=2, mode="bilinear", align_corners=False), e1], 1), gg)
        return self.head(d1)[:, :, 1:NR + 1, :NC]                     # recorta el relleno → (B, 4, 70, 35)


def metric_loss(pred, y, C, w=None):
    if w is None:
        mse = ((pred - y) ** 2).mean(dim=(0, 2, 3))
    else:   # pesos por muestra (p. ej. más peso a las horas 00, 03, …, 21 UTC que evalúa Kaggle)
        mse = (w[:, None, None, None] * (pred - y) ** 2).mean(dim=(2, 3)).sum(0) / w.sum()
    return (torch.sqrt(mse + 1e-8) / C.view(-1)).mean()


@torch.no_grad()
def predict(model: nn.Module, T: Tensors, rows: np.ndarray, bs: int = 64) -> np.ndarray:
    model.eval()
    out = []
    for s in range(0, len(rows), bs):
        fine, coarse, g, Bp = T.batch(rows[s:s + bs])
        pred = Bp + T.to_phys(model(fine, coarse, g, T.grid))
        pred[:, 0] = pred[:, 0].clamp(0, 100)
        out.append(pred.permute(0, 2, 3, 1).reshape(len(pred), P, 4).float().cpu().numpy())
    return np.concatenate(out)


def train(T: Tensors, cfg: dict, tr_rows: np.ndarray, seed: int = 0, epochs: int | None = None,
          report=None, eval_rows: np.ndarray | None = None, verbose: bool = True) -> nn.Module:
    """Entrena con épocas fijas (sin early stopping) y devuelve el modelo EMA.
    `report(epoch, preds)` se llama al final de cada época si se pasan eval_rows (para la poda de Optuna)."""
    torch.manual_seed(seed); np.random.seed(seed)
    epochs = epochs or cfg["epochs"]
    model = DownscaleNet(cfg, T.c_fine, T.G.shape[1]).to(T.dev)
    ema = copy.deepcopy(model).eval()
    for p_ in ema.parameters():
        p_.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    bs = cfg["batch"]
    steps = epochs * math.ceil(len(tr_rows) / bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=steps, pct_start=0.15)
    rng = np.random.default_rng(seed)
    decay = cfg.get("ema", 0.995)
    step = 0
    mse_ema = None
    vmask = torch.tensor([0.0, 0.0, 1.0, 1.0], device=T.dev)          # especialista de viento: solo U y V
    for ep in range(epochs):
        model.train()
        t0 = time.time()
        perm = rng.permutation(tr_rows)
        tot = 0.0
        for s in range(0, len(perm), bs):
            idx = perm[s:s + bs]
            fine, coarse, g, Bp = T.batch(idx, noise=cfg.get("noise", 0.0))
            pred = Bp + T.to_phys(model(fine, coarse, g, T.grid))
            ii = torch.as_tensor(idx, device=T.dev)
            ew = cfg.get("eval_weight", 1.0)
            w = T.roww[ii] * (torch.where(T.hour[ii] % 3 == 0, ew, 1.0).float() if ew != 1.0 else 1.0)
            w = None if bool((w == 1).all()) else w
            if cfg.get("loss") == "global" or cfg.get("solo_viento"):
                yy = T.Y[ii]
                if w is None:
                    mse_b = ((pred - yy) ** 2).mean(dim=(0, 2, 3))
                else:
                    mse_b = (w[:, None, None, None] * (pred - yy) ** 2).mean(dim=(2, 3)).sum(0) / w.sum()
                with torch.no_grad():
                    mse_ema = mse_b.detach() if mse_ema is None else 0.99 * mse_ema + 0.01 * mse_b.detach()
                if cfg.get("loss") == "global":
                    # gradiente del score global: ∂/∂MSE_k ∝ 1/(c_k·RMSE_k); factor 1/2 para igualar la escala anterior
                    wk = 1.0 / (2 * T.C.view(-1) * torch.sqrt(mse_ema + 1e-8))
                    terms = wk * mse_b
                else:
                    terms = torch.sqrt(mse_b + 1e-8) / T.C.view(-1)
                vm = vmask if cfg.get("solo_viento") else torch.ones(4, device=T.dev)
                loss = (terms * vm).sum() / vm.sum()
            else:
                loss = metric_loss(pred, T.Y[ii], T.C, w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            d_ = min(decay, (1 + step) / (10 + step))
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(d_).add_(pm.detach(), alpha=1 - d_)
            tot += loss.item() * len(idx)
        if verbose:
            print(f"    época {ep + 1:02d}/{epochs} · pérdida {tot / len(perm):.4f} · {time.time() - t0:.0f}s", flush=True)
        if report is not None and eval_rows is not None:
            report(ep, predict(ema, T, eval_rows))
    return ema


BASE_CFG = dict(lags_fine=[-3, -2, -1, 0, 1, 2, 3], lags_coarse=[-6, -3, -2, -1, 0, 1, 2, 3], coarse="cnn",
                gru_hist=24, gru_fut=3, width=48, coarse_width=32, dropout=0.05, lr=2e-3, wd=1e-4, batch=32,
                epochs=30, noise=0.03, ema=0.995)
