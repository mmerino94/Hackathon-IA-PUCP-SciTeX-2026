"""B1 · etapa 2 no lineal: U‑Net "de marco perfecto" que baja la gran escala del WRF (promedios en bloques 5×5 ≈ 15 km)
al detalle de 3 km.

Se entrena con la gran escala VERDADERA del WRF (más ruido del tamaño del error de la etapa 1) y se aplica a la gran
escala del pronóstico del ensamble (etapa 1). La versión lineal (ridge) mezclada ~50/50 con el ensamble dio +0.003
en CV y +0.0025 en el público; esta prueba si una red reproduce mejor el detalle fino.

Entrada de la etapa 1: artifacts/b1/etapa1_<base>.npz con
  oof  (filas OOF, 14, 7, 4)  gran escala 5×5 del OOF honesto del ensamble
  test (filas test, 14, 7, 4) gran escala 5×5 de la predicción del ensamble en el test

Uso:
  python scripts/run_b1.py --name b1_unet --etapa1 artifacts/b1/etapa1_23_libre.npz artifacts/b1/etapa1_liviano_enc.npz --seeds 0 1 2
  python scripts/run_b1.py --name b1_unet_r0 --etapa1 ... --cfg '{"ruido": 0.0}'
Salida: artifacts/models/<name>_<base>/{oof,test}.npy (CV de la red sola; la mezcla con el ensamble se mide aparte).
"""
import argparse
import copy
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from hackathon import registry
from hackathon.data import ARTIFACTS, NC, NR, OFICIAL, P, REPO, fold_masks, load, oof_rows, shift_idx, test_rows
from hackathon.metrics import score
from hackathon.nn import FiLMRes, get_device, metric_loss

# bloque: lado del bloque de la gran escala (5 → grilla 14×7 ≈ 15 km; 7 → 10×5 ≈ 21 km)
# gfs: además de la gran escala, la red ve el GFS interpolado a 3 km en las horas gfs_lags (4 canales por hora)
# ruido_tipo: "gauss" (normal con el desvío del error de la etapa 1) o "bootstrap" (errores REALES de la etapa 1, tomados
#   al azar del OOF de otros cortes: conservan su estructura espacial y entre variables)
# relieve: 5 capas más del terreno (pendientes ∂z/∂y, ∂z/∂x y posición topográfica a 3, 9 y 21 px)
# refinador: la red recibe el pronóstico COMPLETO de 3 km de la base (no solo su gran escala) y aprende a corregirlo;
#   se entrena con el WRF real + errores bootstrap a 3 km. Necesita artifacts/b1/base_<base>_{oof,test}.npy
CFG = dict(width=32, dropout=0.1, lr=2e-3, wd=1e-4, batch=32, epochs=30, ema=0.995, ruido=0.5, bloque=5, gfs=False,
           gfs_lags=[-3, 0, 3], ruido_tipo="gauss", relieve=False, refinador=False, pesos_var=None)
# pesos_var: pesos de cada variable en la pérdida (p. ej. [0, 0, 1, 1] = especialista en viento)


def gruesa(A: np.ndarray, br: int = 5) -> np.ndarray:
    """(n, 70, 35, 4) o (n, P, 4) → (n, 70/br, 35/br, 4)"""
    return A.reshape(len(A), NR // br, br, NC // br, br, 4).mean((2, 4))


def _interp_idx(g, w):
    o = np.argsort(g); f = np.interp(w, g[o], np.arange(len(g)))
    i0 = np.clip(np.floor(f).astype(int), 0, len(g) - 2)
    return o[i0], o[i0 + 1], (f - i0)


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


class Datos:
    def __init__(self, d, dev, cfg):
        self.dev = dev; br = cfg["bloque"]; self.gfs = cfg["gfs"]
        self.Y = torch.tensor(d.Y, dtype=torch.float32, device=dev).permute(0, 3, 1, 2).contiguous()   # (n_tr, 4, 70, 35)
        self.Cg = torch.tensor(gruesa(d.Y.astype(np.float64), br), dtype=torch.float32, device=dev).permute(0, 3, 1, 2)  # (n_tr, 4, gr, gc)
        self.mu = self.Cg.mean((0, 2, 3), keepdim=True); self.sd = self.Cg.std((0, 2, 3), keepdim=True) + 1e-6
        st = np.load(os.path.join(REPO, "motor", "static.npz"))
        dem = st["dem"].astype(np.float64)
        rel = dem - np.repeat(np.repeat(dem.reshape(NR // br, br, NC // br, br).mean((1, 3)), br, 0), br, 1)
        la, lo = np.meshgrid(st["wlat"], st["wlon"], indexing="ij")
        capas = [(dem - dem.mean()) / dem.std(), rel / rel.std(), (la - la.mean()) / la.std(), (lo - lo.mean()) / lo.std()]
        if cfg["relieve"]:
            from scipy.ndimage import uniform_filter
            gy, gx = np.gradient(dem)
            capas += [gy / gy.std(), gx / gx.std()]
            for w_ in (3, 9, 21):
                tpi = dem - uniform_filter(dem, size=w_, mode="nearest"); capas.append(tpi / (tpi.std() + 1e-9))
        S = np.stack(capas)
        self.S = torch.tensor(S, dtype=torch.float32, device=dev)[None]
        h = d.times.hour.values
        G = np.stack([np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24), np.sin(4 * np.pi * h / 24), np.cos(4 * np.pi * h / 24)], 1)
        self.G = torch.tensor(G, dtype=torch.float32, device=dev)
        self.C = torch.tensor(OFICIAL, dtype=torch.float32, device=dev)
        self.cin = 4 + S.shape[0]
        if self.gfs:   # GFS (n, 17, 13, 4) → bilineal a la grilla de 3 km (n, 4, 70, 35), estandarizado con train
            a0, a1, ty = _interp_idx(st["glat"], st["wlat"]); b0, b1, tx = _interp_idx(st["glon"], st["wlon"])
            X = d.X.astype(np.float32); ty, tx = ty[None, :, None, None], tx[None, None, :, None]
            Xi = ((1 - ty) * (1 - tx) * X[:, a0][:, :, b0] + (1 - ty) * tx * X[:, a0][:, :, b1]
                  + ty * (1 - tx) * X[:, a1][:, :, b0] + ty * tx * X[:, a1][:, :, b1])
            m_, s_ = Xi[: d.n_tr].mean((0, 1, 2)), Xi[: d.n_tr].std((0, 1, 2)) + 1e-6
            self.Xi = torch.tensor(((Xi - m_) / s_).astype(np.float32), device=dev).permute(0, 3, 1, 2).contiguous()
            self.lag = torch.tensor(np.stack([shift_idx(d.times, h, d.n_tr) for h in cfg["gfs_lags"]], 1), device=dev)
            self.cin += 4 * self.lag.shape[1]

    def entrada(self, cg, ii):
        """cg: (B, 4, gr, gc) gran escala física, o (B, 4, 70, 35) campo completo (refinador); ii: filas globales
        → (x (B, cin, 70, 35), base física (B, 4, 70, 35))."""
        if cg.shape[-2:] == (NR, NC):
            base, z = cg, (cg - self.mu) / self.sd
        else:
            base = F.interpolate(cg, size=(NR, NC), mode="bilinear", align_corners=False)
            z = F.interpolate((cg - self.mu) / self.sd, size=(NR, NC), mode="bilinear", align_corners=False)
        partes = [z, self.S.expand(len(cg), -1, -1, -1)]
        if self.gfs:
            partes += [self.Xi[self.lag[ii, j]] for j in range(self.lag.shape[1])]
        return torch.cat(partes, 1), base

    def fisico(self, out, base):
        return base + out * self.sd.view(1, 4, 1, 1)


def entrenar(D: Datos, cfg, filas, err_sd, pool, seed, verbose):
    torch.manual_seed(seed); np.random.seed(seed)
    model = B1Net(cfg["width"], cfg["dropout"], cin=D.cin).to(D.dev)
    ema = copy.deepcopy(model).eval()
    for p_ in ema.parameters():
        p_.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    bs = cfg["batch"]; steps = cfg["epochs"] * math.ceil(len(filas) / bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=steps, pct_start=0.15)
    rng = np.random.default_rng(seed); step = 0
    for ep in range(cfg["epochs"]):
        model.train(); t0 = time.time(); tot = 0.0
        perm = rng.permutation(filas)
        for s in range(0, len(perm), bs):
            ii = torch.as_tensor(perm[s:s + bs], device=D.dev)
            cg = D.Y[ii] if cfg["refinador"] else D.Cg[ii]
            if cfg["ruido"] > 0:      # entrada "degradada" como la que entrega la etapa 1
                if cfg["ruido_tipo"] == "bootstrap":
                    cg = cg + cfg["ruido"] * pool[torch.randint(0, len(pool), (len(ii),), device=D.dev)]
                else:
                    cg = cg + cfg["ruido"] * err_sd * torch.randn_like(cg)
            x, base = D.entrada(cg, ii)
            pred = D.fisico(model(x, D.G[ii]), base)
            if cfg["pesos_var"] is None:
                loss = metric_loss(pred, D.Y[ii], D.C)
            else:
                pv = torch.tensor(cfg["pesos_var"], dtype=torch.float32, device=D.dev)
                terms = torch.sqrt(((pred - D.Y[ii]) ** 2).mean(dim=(0, 2, 3)) + 1e-8) / D.C.view(-1)
                loss = (terms * pv).sum() / pv.sum()
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            dd = min(cfg["ema"], (1 + step) / (10 + step))
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(dd).add_(pm.detach(), alpha=1 - dd)
            tot += loss.item() * len(ii)
        if verbose:
            print(f"    época {ep + 1:02d}/{cfg['epochs']} · pérdida {tot / len(perm):.4f} · {time.time() - t0:.0f}s", flush=True)
    return ema


@torch.no_grad()
def predecir(D: Datos, model, cg_np, filas_g, bs=64):
    out = []
    for s in range(0, len(cg_np), bs):
        cg = torch.tensor(cg_np[s:s + bs], dtype=torch.float32, device=D.dev).permute(0, 3, 1, 2)
        ii = torch.as_tensor(filas_g[s:s + bs], device=D.dev)
        x, base = D.entrada(cg, ii)
        pred = D.fisico(model(x, D.G[ii]), base)
        pred[:, 0] = pred[:, 0].clamp(0, 100)
        out.append(pred.permute(0, 2, 3, 1).reshape(len(pred), P, 4).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--etapa1", required=True, nargs="+", help="uno o más archivos; el mismo modelo predice para cada base")
    ap.add_argument("--cfg", default="{}")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, -1])
    ap.add_argument("--save-weights", action="store_true")
    a = ap.parse_args()
    cfg = dict(CFG, **json.loads(a.cfg)); dev = get_device()
    print(f"[{a.name}] dispositivo={dev} cfg={cfg}", flush=True)
    t0 = time.time()
    d = load(); OOF, TEST = oof_rows(d), test_rows(d)
    br = cfg["bloque"]; GR, GC = NR // br, NC // br
    E1 = {os.path.basename(f).replace("etapa1_", "").replace(".npz", "").replace(f"_b{br}", ""): np.load(f) for f in a.etapa1}
    for e1 in E1.values():
        assert e1["oof"].shape == (len(OOF), GR, GC, 4) and e1["test"].shape == (len(TEST), GR, GC, 4), "etapa 1 con otro tamaño de bloque"
    if cfg["refinador"]:   # entrada = pronóstico completo de 3 km de cada base
        E1 = {b: {"oof": np.load(os.path.join(os.path.dirname(a.etapa1[0]), f"base_{b}_oof.npy")).reshape(-1, NR, NC, 4),
                  "test": np.load(os.path.join(os.path.dirname(a.etapa1[0]), f"base_{b}_test.npy")).reshape(-1, NR, NC, 4)}
              for b in E1}
    e1 = next(iter(E1.values()))           # ruido: errores de la primera base
    D = Datos(d, dev, cfg)
    Yo = d.Y.reshape(d.n_tr, P, 4)[OOF]
    verdad_g = d.Y.astype(np.float64)[OOF] if cfg["refinador"] else gruesa(d.Y.astype(np.float64), br)[OOF]
    errores = (e1["oof"] - verdad_g).astype(np.float32)                         # (n_oof, h, w, 4)
    oof = {b: np.full((len(OOF), P, 4), np.nan, np.float32) for b in E1}; test = {}
    for k in a.folds:
        tr, va = fold_masks(d, k); filas = np.where(tr[: d.n_tr])[0]
        if k >= 0:
            mva = np.isin(OOF, np.where(va)[0]); otras = ~mva
        else:
            mva = None; otras = np.ones(len(OOF), bool)
        # escala del error de la etapa 1 (solo con filas OOF fuera de este corte) → ruido de entrenamiento
        es = errores[otras].std(0)                                               # (h, w, 4)
        err_sd = torch.tensor(es, dtype=torch.float32, device=dev).permute(2, 0, 1)[None]
        pool = torch.tensor(errores[otras], dtype=torch.float32, device=dev).permute(0, 3, 1, 2).contiguous()
        preds = {b: [] for b in E1}
        for s in a.seeds:
            t1 = time.time()
            model = entrenar(D, cfg, filas, err_sd, pool, s, verbose=(s == a.seeds[0]))
            msg = ""
            for b, eb in E1.items():
                if k >= 0:
                    preds[b].append(predecir(D, model, eb["oof"][mva], OOF[mva]))
                    msg += f" · {b} {score(preds[b][-1], Yo[mva])[0]:.4f}"
                else:
                    preds[b].append(predecir(D, model, eb["test"], TEST))
            if k < 0 and a.save_weights:
                torch.save({"state_dict": {n_: v.cpu() for n_, v in model.state_dict().items()}, "cfg": cfg, "seed": s,
                            "mu": D.mu.cpu(), "sd": D.sd.cpu()}, os.path.join(registry.model_dir(a.name), f"pesos_s{s}.pt"))
            print(f"  corte {k} semilla {s}: {time.time() - t1:.0f}s{msg}", flush=True)
        for b in E1:
            pm = np.mean(preds[b], 0)
            if k >= 0:
                oof[b][mva] = pm; print(f"  corte {k} {b} (promedio de {len(preds[b])} semillas): {score(pm, Yo[mva])[0]:.4f}", flush=True)
            else:
                test[b] = pm
    for b in E1:
        if b in test and not np.isnan(oof[b]).any():
            registry.save(d, f"{a.name}_{b}", oof[b], test[b], {"familia": "b1", "cfg": cfg, "semillas": a.seeds, "etapa1": b,
                                                              "minutos": round((time.time() - t0) / 60, 1)})
    print(f"[{a.name}] listo en {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
