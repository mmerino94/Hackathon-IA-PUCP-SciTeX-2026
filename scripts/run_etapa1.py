"""Etapa 1 profunda (26 nov): red que predice SOLO la gran escala del WRF desde el GFS.

Objetivo: medias de bloques 5×5 (→ 14×7) y 7×7 (→ 10×5), las dos grillas que usa B1. Promediar 25 o 49 píxeles quita
el detalle fino (difícil de predecir), así que la red aprende una señal más limpia que las redes entrenadas a 3 km.

Red: GFS estandarizado en varias horas (lags) + GFS de las 00 UTC del día (inicio de la corrida del WRF) + mapa
aprendible de posición → bloques FiLMRes en la grilla 17×13 (FiLM por hora) → proyección lineal fija a cada grilla
gruesa (interpolación bilineal + media de bloque) → cabeza por tamaño de bloque (con mapa aprendible por celda) que
predice el residuo sobre el GFS interpolado. Pérdida: la métrica (RMSE_k / c_k) en ambas grillas.

La red (`Red`) y la inferencia del producto (`predecir_pesos`) están en src/hackathon/etapa1_red.py, el mismo módulo
que usa la app; este script solo entrena y evalúa.

Salidas en --out (por defecto artifacts/b1):
  etapa1_<nombre>.npz, etapa1_<nombre>_b7.npz          (oof de los 3 cortes + test del ajuste final)
  etapa1_mix<nombre>.npz, etapa1_mix<nombre>_b7.npz    (combinación por variable con la etapa 1 de --mezclar)
  etapa1_<nombre>_pesos_s<semilla>.pt                  (ajuste final; el producto los lee de artifacts/models/etapa1_dp/)
Uso (modelo del producto A', público 0.51938; corrió en Kaggle con GPU T4, scripts/kaggle_etapa1_profunda.py):
  python scripts/run_etapa1.py --nombre dp --seeds 0 1 2 3 4 \
      --cfg '{"width": 96, "dropout": 0.25, "wd": 0.01, "epochs": 40, "ruido_x": 0.2}'
  (--mezclar por defecto: artifacts/b1/etapa1_final_liviano_enc.npz y su _b7, la gran escala del ensamble liviano)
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
import pandas as pd
import torch

from hackathon.data import ARTIFACTS, NC, NR, OFICIAL, fold_masks, interp_matrix, load, oof_rows, shift_idx, test_rows
from hackathon.etapa1_red import BLOQUES, Red, predecir   # la misma red que usa la app
from hackathon.nn import get_device

CFG = dict(width=64, depth=4, emb=8, cemb=8, cabeza=2, dropout=0.1, lr=2e-3, wd=1e-3, batch=64, epochs=80, ema=0.995,
           lags=[-12, -9, -6, -3, -2, -1, 0, 1, 2, 3, 6], init00=True, ruido_x=0.0)


def gruesa(A, b):
    return A.reshape(len(A), NR // b, b, NC // b, b, 4).mean((2, 4))


def puntaje(p, y):
    """Métrica de la competencia evaluada sobre la grilla gruesa (solo para comparar etapas 1 entre sí)."""
    r = np.sqrt(((p.astype(np.float64) - y) ** 2).reshape(-1, 4).mean(0))
    return 1 - (r / OFICIAL).mean()


class Datos:
    def __init__(self, d, dev, cfg):
        self.dev, self.cfg = dev, cfg
        X = d.X.astype(np.float64)
        xm, xs = X[: d.n_tr].mean((0, 1, 2)), X[: d.n_tr].std((0, 1, 2))
        self.X = torch.tensor(((X - xm) / xs).transpose(0, 3, 1, 2), dtype=torch.float32, device=dev)   # (n, 4, 17, 13)
        self.lag = {h: torch.as_tensor(shift_idx(d.times, h, d.n_tr) if h else np.arange(d.n), device=dev) for h in cfg["lags"]}
        t = d.times; pos = pd.Series(np.arange(d.n), index=t)
        i0 = pos.reindex(t.normalize()).values                       # 00 UTC del mismo día (si falta, la propia hora)
        self.i0 = torch.as_tensor(np.where(np.isnan(i0), np.arange(d.n), i0).astype(int), device=dev)
        h = t.hour.values
        G = np.concatenate([np.eye(24)[h], np.stack([np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)], 1)], 1)
        self.G = torch.tensor(G, dtype=torch.float32, device=dev)
        W = interp_matrix(d)                                          # (P, 221)
        Xi = np.einsum("pg,ngv->npv", W, X.reshape(d.n, -1, 4)).reshape(d.n, NR, NC, 4)
        self.M, self.Yc, self.Gi, self.mu, self.sd = {}, {}, {}, {}, {}
        for b in BLOQUES:
            gr, gc = NR // b, NC // b
            self.M[b] = torch.tensor(W.reshape(gr, b, gc, b, -1).mean((1, 3)).reshape(gr * gc, -1), dtype=torch.float32, device=dev)
            yc = gruesa(d.Y.astype(np.float64), b)
            mu, sd = yc.mean((0, 1, 2)), yc.std((0, 1, 2))
            self.mu[b] = torch.tensor(mu, dtype=torch.float32, device=dev).view(1, 4, 1, 1)
            self.sd[b] = torch.tensor(sd, dtype=torch.float32, device=dev).view(1, 4, 1, 1)
            self.Yc[b] = torch.tensor(yc.transpose(0, 3, 1, 2), dtype=torch.float32, device=dev)
            self.Gi[b] = torch.tensor(((gruesa(Xi, b) - mu) / sd).transpose(0, 3, 1, 2), dtype=torch.float32, device=dev)
        self.cin = 4 * (len(cfg["lags"]) + int(cfg["init00"]))
        self.gdim = G.shape[1]

    def entrada(self, ii):
        xs = [self.X[self.lag[h][ii]] for h in self.cfg["lags"]]
        if self.cfg["init00"]:
            xs.append(self.X[self.i0[ii]])
        return torch.cat(xs, 1)


def guardar_normalizacion(d, ruta):
    """Constantes que la inferencia necesita y que salen del train: media/desv. del GFS y de la gran escala del WRF."""
    X = d.X.astype(np.float64)[: d.n_tr]
    z = {"x_mu": X.mean((0, 1, 2)), "x_sd": X.std((0, 1, 2))}
    for b in BLOQUES:
        yc = gruesa(d.Y.astype(np.float64), b)
        z[f"mu{b}"], z[f"sd{b}"] = yc.mean((0, 1, 2)), yc.std((0, 1, 2))
    np.savez(ruta, **z)


def adelante(D, model, ii, ruido=0.0):
    x = D.entrada(ii)
    if ruido:
        x = x + ruido * torch.randn_like(x)
    out = model(x, D.G[ii], {b: D.Gi[b][ii] for b in BLOQUES})
    return {b: out[b] * D.sd[b] + D.mu[b] for b in BLOQUES}


def entrenar(D, cfg, filas, seed, verbose=False):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model = Red(D, cfg).to(D.dev)
    ema = copy.deepcopy(model).eval()
    for p_ in ema.parameters():
        p_.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    steps = cfg["epochs"] * math.ceil(len(filas) / cfg["batch"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=steps, pct_start=0.15)
    C = torch.tensor(OFICIAL, dtype=torch.float32, device=D.dev)
    step = 0
    for ep in range(cfg["epochs"]):
        model.train(); tot = 0.0
        perm = rng.permutation(filas)
        for s in range(0, len(perm), cfg["batch"]):
            ii = torch.as_tensor(perm[s:s + cfg["batch"]], device=D.dev)
            out = adelante(D, model, ii, cfg["ruido_x"])
            loss = sum((torch.sqrt(((out[b] - D.Yc[b][ii]) ** 2).mean((0, 2, 3)) + 1e-8) / C).mean() for b in BLOQUES) / len(BLOQUES)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            dcy = min(cfg["ema"], (1 + step) / (10 + step))
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(dcy).add_(pm.detach(), alpha=1 - dcy)
            tot += loss.item() * len(ii)
        if verbose and (ep + 1) % 10 == 0:
            print(f"    época {ep + 1}/{cfg['epochs']} · pérdida {tot / len(perm):.4f}", flush=True)
    return ema


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nombre", default="dp")
    ap.add_argument("--cfg", default="{}")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, -1])
    ap.add_argument("--mezclar", nargs=2, default=[os.path.join(ARTIFACTS, "b1", "etapa1_final_liviano_enc.npz"),
                                                    os.path.join(ARTIFACTS, "b1", "etapa1_final_liviano_enc_b7.npz")])
    ap.add_argument("--out", default=os.path.join(ARTIFACTS, "b1"))
    a = ap.parse_args()
    cfg = dict(CFG, **json.loads(a.cfg)); dev = get_device()
    if os.environ.get("SCITEX_EPOCAS"):
        cfg["epochs"] = int(os.environ["SCITEX_EPOCAS"])   # solo la prueba rápida del notebook; sin la variable no cambia nada
    print(f"[etapa1 {a.nombre}] dispositivo={dev} cfg={cfg}", flush=True)
    t0 = time.time()
    d = load(); OOF, TEST = oof_rows(d), test_rows(d)
    D = Datos(d, dev, cfg)
    REF = {b: np.load(f) for b, f in zip(BLOQUES, a.mezclar)}
    Yv = {b: gruesa(d.Y.astype(np.float64), b)[OOF] for b in BLOQUES}
    Gv = {b: (D.Gi[b][torch.as_tensor(OOF, device=dev)] * D.sd[b] + D.mu[b]).permute(0, 2, 3, 1).cpu().numpy() for b in BLOQUES}
    oof = {b: np.full((len(OOF), NR // b, NC // b, 4), np.nan, np.float32) for b in BLOQUES}; test = {}
    for k in a.folds:
        tr, va = fold_masks(d, k); filas = np.where(tr[: d.n_tr])[0]
        objetivo = OOF[np.isin(OOF, np.where(va)[0])] if k >= 0 else TEST
        preds = {b: [] for b in BLOQUES}
        for s in a.seeds:
            t1 = time.time()
            m = entrenar(D, cfg, filas, s, verbose=(s == a.seeds[0] and k == a.folds[0]))
            pr = predecir(D, m, objetivo)
            for b in BLOQUES:
                preds[b].append(pr[b])
            if k < 0:   # ajuste final: pesos guardados (producto, regla 3)
                os.makedirs(a.out, exist_ok=True)
                torch.save({"state_dict": {n_: v.cpu() for n_, v in m.state_dict().items()}, "cfg": cfg, "seed": s},
                           os.path.join(a.out, f"etapa1_{a.nombre}_pesos_s{s}.pt"))
            print(f"  corte {k} semilla {s}: {time.time() - t1:.0f}s", flush=True)
        if k >= 0:
            mva = np.isin(OOF, np.where(va)[0])
            for b in BLOQUES:
                oof[b][mva] = np.mean(preds[b], 0)
                r_, n_, y_ = REF[b]["oof"][mva].astype(np.float64), oof[b][mva].astype(np.float64), Yv[b][mva]
                mz = max(puntaje(r_ + al * (n_ - r_), y_) for al in np.linspace(0, 1, 11))   # optimista: α del mismo corte
                print(f"  corte {k} bloque {b}: red {puntaje(n_, y_):.4f} · etapa 1 actual {puntaje(r_, y_):.4f} · "
                      f"mezcla (α del mismo corte) {mz:.4f} · GFS interpolado {puntaje(Gv[b][mva], y_):.4f}", flush=True)
        else:
            test = {b: np.mean(preds[b], 0) for b in BLOQUES}
    listos = all(not np.isnan(oof[b]).any() for b in BLOQUES)
    os.makedirs(a.out, exist_ok=True)
    for b in BLOQUES:
        suf = "" if b == 5 else f"_b{b}"
        if listos:
            ref, red, y = REF[b]["oof"].astype(np.float64), oof[b].astype(np.float64), Yv[b]
            # combinación por variable: α honesto por corte (ajustado con los otros cortes) para el oof; α global para el test
            fid = np.zeros(len(OOF), int)
            for k in range(3):
                fid[np.isin(OOF, np.where(fold_masks(d, k)[1])[0])] = k
            alfa = lambda m: np.clip([((y[m][..., v] - ref[m][..., v]) * (red[m][..., v] - ref[m][..., v])).sum()
                                      / (((red[m][..., v] - ref[m][..., v]) ** 2).sum() + 1e-12) for v in range(4)], 0, 1)
            mix = np.empty_like(ref)
            for k in range(3):
                mix[fid == k] = ref[fid == k] + alfa(fid != k) * (red[fid == k] - ref[fid == k])
            ag = alfa(np.ones(len(OOF), bool))
            print(f"  TOTAL bloque {b}: red {puntaje(red, y):.4f} · etapa 1 actual {puntaje(ref, y):.4f} · "
                  f"combinación honesta {puntaje(mix, y):.4f} · α por variable {np.round(ag, 2)} · por corte "
                  f"{[round(puntaje(mix[fid == k], y[fid == k]) - puntaje(ref[fid == k], y[fid == k]), 4) for k in range(3)]}", flush=True)
            if test:
                np.savez(os.path.join(a.out, f"etapa1_{a.nombre}{suf}.npz"), oof=oof[b], test=test[b].astype(np.float32))
                mt = REF[b]["test"].astype(np.float64) + ag * (test[b] - REF[b]["test"])
                np.savez(os.path.join(a.out, f"etapa1_mix{a.nombre}{suf}.npz"), oof=mix.astype(np.float32), test=mt.astype(np.float32))
                print(f"  guardado: etapa1_{a.nombre}{suf}.npz y etapa1_mix{a.nombre}{suf}.npz", flush=True)
        if not test or not listos:
            np.save(os.path.join(a.out, f"etapa1val_{a.nombre}{suf}_oof.npy"), oof[b])
    print(f"[etapa1 {a.nombre}] listo en {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
