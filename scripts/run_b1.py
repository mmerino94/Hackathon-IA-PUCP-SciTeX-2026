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
import pandas as pd
import torch
import torch.nn.functional as F

from hackathon import registry
from hackathon.b1_red import B1Net, gfs_3km
from hackathon.data import ARTIFACTS, NC, NR, OFICIAL, P, REPO, fold_masks, load, oof_rows, shift_idx, test_rows
from hackathon.metrics import score
from hackathon.nn import get_device, metric_loss

# bloque: lado del bloque de la gran escala (5 → grilla 14×7 ≈ 15 km; 7 → 10×5 ≈ 21 km)
# gfs: además de la gran escala, la red ve el GFS interpolado a 3 km en las horas gfs_lags (4 canales por hora)
# ruido_tipo: "gauss" (normal con el desvío del error de la etapa 1) o "bootstrap" (errores REALES de la etapa 1, tomados
#   al azar del OOF de otros cortes: conservan su estructura espacial y entre variables)
# relieve: 5 capas más del terreno (pendientes ∂z/∂y, ∂z/∂x y posición topográfica a 3, 9 y 21 px)
# refinador: la red recibe el pronóstico COMPLETO de 3 km de la base (no solo su gran escala) y aprende a corregirlo;
#   se entrena con el WRF real + errores bootstrap a 3 km. Necesita artifacts/b1/base_<base>_{oof,test}.npy
CFG = dict(width=32, dropout=0.1, lr=2e-3, wd=1e-4, batch=32, epochs=30, ema=0.995, ruido=0.5, bloque=5, gfs=False,
           gfs_lags=[-3, 0, 3], ruido_tipo="gauss", relieve=False, refinador=False, pesos_var=None,
           viento_dir=False, solar=False, estab=False,
           sigma_hora=False, nivel_entrada=False, nivel_kmax=2.5, niveles_pred=[0.5, 0.75, 1.0, 1.25, 1.5, 2.0], gfs_fis=False, rec_tau=0.0,
           temporal_cg=False, rho_t=0.5, bandas_cg="", horas_train=None)
# horas_train (29 nov, noche): especialista por franja horaria; cada corte entrena solo con las filas de esas horas UTC
#   (p. ej. noche 2–13, día 14–22) y predice todas las filas (al armar la pieza se usan solo sus horas)
# rec_tau (28 nov): peso por antigüedad en la pérdida, w = exp(−edad/τ) con la edad en días respecto de la última fila de
#   entrenamiento (0 = sin peso; scripts/diag_reciente.py)
# temporal_cg (28 nov, ronda 5; Fable, Terra, Hydrogen): la red ve además la gran escala en t−3 y t+3 (8 canales).
#   En train, verdad gruesa + ruido correlacionado con el de t (ρ = rho_t); al predecir, la etapa 1 en las horas vecinas
# bandas_cg (28 nov, ronda 5, Fable B.1 paso 4): nombre de la etapa 1 con bandas (p. ej. "fisbm"). La red ve además un campo
#   a 3 km en el que cada píxel toma el valor de su banda de altura (sobre / bajo la mediana del DEM de su bloque de 15 km)
#   (4 canales). En train, bandas verdaderas + ruido k·σ (σ = desvío del error OOF de esas bandas); al predecir, las predichas
# gfs_fis (28 nov): con gfs, además 14 canales físicos del GFS (gradientes de T y RH, divergencia, vorticidad, deformación,
#   rapidez, advección de T y de humedad, déficit de presión de vapor, presión de vapor, laplaciano de T), calculados en la
#   grilla del GFS e interpolados a 3 km, en las mismas horas gfs_lags (scripts/etapa1_fisica.py: canales_gfs)
# Corrección de B1 propuesta por los expertos (error de medición):
# sigma_hora: el ruido usa el desvío del error de la etapa 1 de CADA hora (casi 0 a las 00 UTC, máximo a las 21),
#   interpolado para las horas intermedias (22–23 copian las 21)
# ruido_tipo "berkson" / "berkson_boot": entrada simulada como la etapa 1 real (error de Berkson, más suave que la
#   verdad): x = μ + λ(c − μ) + √λ·s·z con λ = 1 − s²/Var(c) ⇒ E[c | x] = x; "_boot" toma z de errores reales estandarizados
#   ("gauss_boot": error clásico con z de errores reales)
# nivel_entrada: la red recibe s/√Var(c) (4 canales; FFDNet). En entrenamiento k ~ U(0, nivel_kmax); en predicción se
#   guardan salidas para cada k de niveles_pred (oof_k*.npy / test_k*.npy) para elegir k por hora sin reentrenar
# viento_dir: capas que dependen de la dirección del viento del GFS en cada hora (Wind‑Topo, MicroMet, Winstral):
#   forzamiento orográfico V·∇z a 3 escalas, pendiente en la dirección del viento, desvío por el terreno, viento
#   "primera aproximación" rotado y escalado, abrigo/exposición a barlovento (Sx a 6, 15 y 30 km) y viento a lo
#   largo/a través del eje del valle; más curvatura y eje del valle (fijos)
# solar: coseno del cenit, insolación, insolación acumulada en el día, horas desde el amanecer y desde la puesta,
#   declinación (escalares por hora → FiLM)
# estab: gradiente vertical de T, RH y viento entre celdas del GFS, su dispersión, estabilidad (N²) y tendencia en 3 h
#   (escalares → FiLM) + número de Froude por píxel
# pesos_var: pesos de cada variable en la pérdida (p. ej. [0, 0, 1, 1] = especialista en viento)


def gruesa(A: np.ndarray, br: int = 5) -> np.ndarray:
    """(n, 70, 35, 4) o (n, P, 4) → (n, 70/br, 35/br, 4)"""
    return A.reshape(len(A), NR // br, br, NC // br, br, 4).mean((2, 4))


_a_3km = gfs_3km   # cualquier campo (n, 17, 13, c) en la grilla del GFS → bilineal a 3 km (n, 70, 35, c)


def _sx(dem, ndir=16, dists=(2, 5, 10), dx=3000.0):
    """Ángulo máximo del horizonte hacia la dirección k a 2, 5 y 10 px (Winstral): > 0 = abrigado por terreno más alto."""
    out = np.zeros((ndir, len(dists), NR, NC), np.float32)
    rr, cc = np.meshgrid(np.arange(NR), np.arange(NC), indexing="ij")
    for k in range(ndir):
        a = 2 * np.pi * k / ndir
        best = np.full((len(dists), NR, NC), -np.inf)
        for s_ in range(1, max(dists) + 1):
            r2 = np.rint(rr + s_ * np.sin(a)).astype(int); c2 = np.rint(cc + s_ * np.cos(a)).astype(int)
            ok = (r2 >= 0) & (r2 < NR) & (c2 >= 0) & (c2 < NC)
            ang = np.full((NR, NC), -np.inf); ang[ok] = np.arctan((dem[r2[ok], c2[ok]] - dem[ok]) / (s_ * dx))
            for j, D_ in enumerate(dists):
                if s_ <= D_:
                    best[j] = np.maximum(best[j], ang)
        best[~np.isfinite(best)] = 0.0
        out[k] = best
    return out


def _solar(times, lat=-9.3, lon=-77.6):
    """Escalares solares por hora (cielo despejado, sin relieve)."""
    doy = times.dayofyear.values; hutc = times.hour.values.astype(float)
    decl = np.deg2rad(23.44) * np.sin(2 * np.pi * (284 + doy) / 365); phi = np.deg2rad(lat)
    cosz = lambda h_utc: np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.cos(np.deg2rad(15 * (h_utc + lon / 15 - 12)))
    cz = cosz(hutc); t_sol = (hutc + lon / 15) % 24
    acc = np.zeros(len(times))
    for s_ in np.arange(0, 24, 1 / 6):                      # insolación acumulada desde la medianoche solar
        acc += np.where(s_ <= t_sol, np.clip(cosz(s_ - lon / 15), 0, None), 0) / 6
    h0 = np.degrees(np.arccos(np.clip(-np.tan(phi) * np.tan(decl), -1, 1))) / 15
    sale, pone = 12 - h0, 12 + h0
    desde_sale = np.where((t_sol >= sale) & (t_sol <= pone), t_sol - sale, 0.0)
    desde_pone = np.where(t_sol > pone, t_sol - pone, np.where(t_sol < sale, t_sol + 24 - pone, 0.0))
    return np.stack([cz, np.clip(cz, 0, None), acc, desde_sale, desde_pone, np.sin(decl)], 1)


def _estab(d, st, dem):
    """Por hora: pendientes T–z, RH–z y viento–z entre celdas del GFS dentro del dominio (z = DEM medio de la celda),
    dispersión de T y RH, log N² y tendencia de 3 h del gradiente de T. Devuelve (escalares (n, 7), N (n,))."""
    gi = np.abs(st["glat"][None, :] - st["wlat"][:, None]).argmin(1); gj = np.abs(st["glon"][None, :] - st["wlon"][:, None]).argmin(1)
    cel = {}
    for r in range(NR):
        for c in range(NC):
            cel.setdefault((gi[r], gj[c]), []).append(dem[r, c])
    cells = [(k, np.mean(v)) for k, v in cel.items() if len(v) >= 20]
    I = np.array([k[0] for k, _ in cells]); J = np.array([k[1] for k, _ in cells]); z = np.array([zz for _, zz in cells]) / 1000.0
    X = d.X.astype(np.float64); Zc = np.column_stack([np.ones_like(z), z]); pinv = np.linalg.pinv(Zc)
    f = []
    for v in (1, 0):
        vals = X[:, I, J, v]; coef = vals @ pinv.T; f += [coef[:, 1], (vals - coef @ Zc.T).std(1)]
    ws = np.sqrt(X[:, I, J, 2] ** 2 + X[:, I, J, 3] ** 2); f.append((ws @ pinv.T)[:, 1])
    dthdz = 9.8 + f[0]                                      # K/km: dθ/dz ≈ dT/dz + g/cp
    N2 = 9.81 / 290.0 * np.clip(dthdz, 0.5, None) / 1000.0
    f.append(np.log(N2)); f.append(f[0] - f[0][shift_idx(d.times, -3, d.n_tr)])
    return np.stack(f, 1), np.sqrt(N2)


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
        self.viento_dir, self.estab = cfg["viento_dir"], cfg["estab"]
        extra_g = []
        if cfg["solar"]:
            extra_g.append(_solar(d.times))
        if self.estab:
            fe, Nb = _estab(d, st, dem); extra_g.append(fe)
        if extra_g:
            E = np.concatenate(extra_g, 1); E = (E - E[: d.n_tr].mean(0)) / (E[: d.n_tr].std(0) + 1e-9)
            G = np.concatenate([G, E], 1)
        self.G = torch.tensor(G, dtype=torch.float32, device=dev)
        self.C = torch.tensor(OFICIAL, dtype=torch.float32, device=dev)
        Xi = gfs_3km(d.X, st) if (self.gfs or self.viento_dir or self.estab) else None
        if self.viento_dir or self.estab:
            from scipy.ndimage import gaussian_filter, uniform_filter, maximum_filter, minimum_filter
            T_ = lambda a: torch.tensor(np.asarray(a, np.float32), device=dev)
            self.UV = T_(Xi[..., 2:4]).permute(0, 3, 1, 2).contiguous()           # viento GFS a 3 km (m/s)
            grads = []
            for w_ in (1, 3, 9):
                zz = dem if w_ == 1 else uniform_filter(dem, size=w_, mode="nearest")
                gy, gx = np.gradient(zz, 3000.0); grads.append((gx, gy))
            self.gx = T_(np.stack([g[0] for g in grads])); self.gy = T_(np.stack([g[1] for g in grads]))
            gx1, gy1 = grads[0]; self.smax = float(np.sqrt(gx1 ** 2 + gy1 ** 2).max())
            self.pha = T_(np.arctan2(gy1, gx1))
            lap = gaussian_filter(dem, 1.0, mode="nearest"); lap = np.gradient(np.gradient(lap, axis=0), axis=0) + np.gradient(np.gradient(lap, axis=1), axis=1)
            Oc = -0.5 * lap / (np.abs(lap).max() + 1e-9)                          # MicroMet: curvatura en [−0.5, 0.5]
            sm = gaussian_filter(dem, 3.0, mode="nearest"); hy, hx = np.gradient(sm)
            hxx = np.gradient(hx, axis=1); hyy = np.gradient(hy, axis=0); hxy = np.gradient(hx, axis=0)
            phv = 0.5 * np.arctan2(2 * hxy, hxx - hyy) + np.pi / 2                 # eje del valle (⊥ a la curvatura máxima)
            self.Oc, self.phv = T_(Oc), T_(phv)
            self.Sx = T_(_sx(dem))                                                  # (16, 3, 70, 35)
            relieve = maximum_filter(dem, size=5, mode="nearest") - minimum_filter(dem, size=5, mode="nearest")
            self.H = T_(np.clip(relieve, 100.0, None))
            if self.estab:
                self.Nb = T_(Nb)
            if self.viento_dir:
                capas += [Oc / (Oc.std() + 1e-9), np.cos(2 * phv), np.sin(2 * phv)]
                S = np.stack(capas); self.S = torch.tensor(S, dtype=torch.float32, device=dev)[None]
            muestra = torch.as_tensor(np.random.default_rng(0).choice(d.n_tr, 512, replace=False), device=dev)
            dm = self._dinamicas(muestra, normalizar=False)
            self.mu_dyn = dm.mean((0, 2, 3), keepdim=True); self.sd_dyn = dm.std((0, 2, 3), keepdim=True) + 1e-6
        self.cin = 4 + S.shape[0] + (self._n_dyn() if (self.viento_dir or self.estab) else 0)
        self.hora = torch.as_tensor(d.times.hour.values, device=dev).long()
        self.t_h = torch.as_tensor(((d.times - d.times[0]) / np.timedelta64(1, "h")).values.astype(np.float64), device=dev)
        self.nivel = cfg["nivel_entrada"]
        self.temporal = bool(cfg.get("temporal_cg"))
        self.bandas = bool(cfg.get("bandas_cg"))
        if self.bandas:
            from etapa1_fisica import matriz_banda
            Pa_, Pb_ = matriz_banda(d.dem.astype(np.float64), 5, True), matriz_banda(d.dem.astype(np.float64), 5, False)
            Yr = d.Y.astype(np.float64).reshape(d.n_tr, -1, 4)
            ca_, cb_ = (np.einsum("cp,npv->ncv", P_, Yr).reshape(d.n_tr, 14, 7, 4) for P_ in (Pa_, Pb_))
            T4 = lambda a_: torch.tensor(a_.transpose(0, 3, 1, 2), dtype=torch.float32, device=dev)
            self.Ca, self.Cb = T4(ca_), T4(cb_)
            self.alta = torch.tensor((Pa_ > 0).any(0).reshape(NR, NC), device=dev)
            self.cin += 4
        if self.temporal:
            self.cin += 8
            self.lag3 = {h: torch.as_tensor(shift_idx(d.times, h, d.n_tr), device=dev) for h in (-3, 3)}
        if self.nivel:
            self.cin += 4
        if self.gfs:   # GFS → estandarizado con train, en las horas gfs_lags
            m_, s_ = Xi[: d.n_tr].mean((0, 1, 2)), Xi[: d.n_tr].std((0, 1, 2)) + 1e-6
            self.xi_mu, self.xi_sd = m_.astype(np.float32), s_.astype(np.float32)      # se guardan con los pesos (producto)
            self.Xi = torch.tensor(((Xi - m_) / s_).astype(np.float32), device=dev).permute(0, 3, 1, 2).contiguous()
            self.lag = torch.tensor(np.stack([shift_idx(d.times, h, d.n_tr) for h in cfg["gfs_lags"]], 1), device=dev)
            self.cin += 4 * self.lag.shape[1]
            self.fis3 = None
            if cfg.get("gfs_fis"):
                from etapa1_fisica import canales_gfs
                Fg = canales_gfs(d.X.astype(np.float64), st["glat"].astype(np.float64), st["glon"].astype(np.float64), ext=True)
                F3 = _a_3km(Fg.transpose(0, 2, 3, 1), st)                               # (n, 70, 35, 14)
                fm, fs = F3[: d.n_tr].mean((0, 1, 2)), F3[: d.n_tr].std((0, 1, 2)) + 1e-6
                self.fis_mu, self.fis_sd = fm.astype(np.float32), fs.astype(np.float32)
                self.fis3 = torch.tensor(((F3 - fm) / fs).astype(np.float32), device=dev).permute(0, 3, 1, 2).contiguous()
                del F3
                self.cin += self.fis3.shape[1] * self.lag.shape[1]

    def _n_dyn(self):
        return (12 if self.viento_dir else 0) + (1 if self.estab else 0)

    def _dinamicas(self, ii, normalizar=True):
        """Capas que dependen del viento del GFS en la hora de cada fila (B, n_dyn, 70, 35)."""
        uv = self.UV[ii]; u, v = uv[:, 0], uv[:, 1]; sp = torch.sqrt(u * u + v * v) + 0.1
        partes = []
        if self.viento_dir:
            partes += [u * self.gx[j] + v * self.gy[j] for j in range(3)]           # forzamiento orográfico V·∇z
            om = 0.5 * (u * self.gx[0] + v * self.gy[0]) / sp / self.smax           # pendiente en la dirección del viento
            phw = torch.atan2(v, u); tdef = -0.5 * om * torch.sin(2 * (self.pha - phw))
            W = 1 + 0.5 * om + 0.5 * self.Oc
            partes += [om, tdef, W * (u * torch.cos(tdef) - v * torch.sin(tdef)), W * (u * torch.sin(tdef) + v * torch.cos(tdef))]
            k = torch.remainder(torch.round(torch.remainder(torch.atan2(-v, -u), 2 * np.pi) / (2 * np.pi / 16)), 16).long()
            src = self.Sx.unsqueeze(0).expand(len(u), -1, -1, -1, -1)
            sx = torch.gather(src, 1, k[:, None, None].expand(-1, 1, 3, -1, -1)).squeeze(1)
            partes += [sx[:, j] for j in range(3)]
            partes += [u * torch.cos(self.phv) + v * torch.sin(self.phv), -u * torch.sin(self.phv) + v * torch.cos(self.phv)]
        if self.estab:
            fr = sp / (self.Nb[ii][:, None, None] * self.H[None])
            partes.append(torch.clamp(torch.log(fr), -4, 4))
        out = torch.stack(partes, 1)
        return (out - self.mu_dyn) / self.sd_dyn if normalizar else out

    def campo_bandas(self, ca, cb):
        """(B, 4, 14, 7) alta y baja → (B, 4, 70, 35) estandarizado: cada píxel toma el valor de su banda."""
        up = lambda a_: a_.repeat_interleave(5, 2).repeat_interleave(5, 3)
        return (torch.where(self.alta[None, None], up(ca), up(cb)) - self.mu) / self.sd

    def entrada(self, cg, ii, nivel=None, vec=None, bnd=None):
        """cg: (B, 4, gr, gc) gran escala física, o (B, 4, 70, 35) campo completo (refinador); ii: filas globales
        → (x (B, cin, 70, 35), base física (B, 4, 70, 35))."""
        if cg.shape[-2:] == (NR, NC):
            base, z = cg, (cg - self.mu) / self.sd
        else:
            base = F.interpolate(cg, size=(NR, NC), mode="bilinear", align_corners=False)
            z = F.interpolate((cg - self.mu) / self.sd, size=(NR, NC), mode="bilinear", align_corners=False)
        partes = [z, self.S.expand(len(cg), -1, -1, -1)]
        if self.bandas:
            partes.append(self.campo_bandas(*bnd))
        if self.temporal:   # gran escala en t−3 y t+3, estandarizada e interpolada como la de t
            partes += [F.interpolate((v_ - self.mu) / self.sd, size=(NR, NC), mode="bilinear", align_corners=False) for v_ in vec]
        if self.gfs:
            partes += [self.Xi[self.lag[ii, j]] for j in range(self.lag.shape[1])]
            if self.fis3 is not None:
                partes += [self.fis3[self.lag[ii, j]] for j in range(self.lag.shape[1])]
        if self.viento_dir or self.estab:
            partes.append(self._dinamicas(ii))
        if self.nivel:
            partes.append(nivel if nivel.shape[-2:] == (NR, NC) else F.interpolate(nivel, size=(NR, NC), mode="bilinear", align_corners=False))
        return torch.cat(partes, 1), base

    def fisico(self, out, base):
        return base + out * self.sd.view(1, 4, 1, 1)


def contexto_ruido(D: Datos, cfg, errores, horas_err, otras, filas):
    """Escalas del error de la etapa 1 (solo filas OOF fuera del corte) y momentos de la verdad gruesa en train."""
    dev = D.dev
    T_ = lambda a: torch.tensor(np.asarray(a, np.float32), device=dev)
    e = errores[otras]; he = horas_err[otras]
    glob = e.std(0)                                                          # (h, w, 4)
    tab = np.repeat(glob[None], 24, 0)
    if cfg["sigma_hora"]:
        sh = {h: e[he == h].std(0) for h in range(0, 24, 3)}
        for h in range(24):
            h0 = 3 * (h // 3)
            if h % 3 == 0:
                tab[h] = sh[h]
            elif h0 == 21:
                tab[h] = sh[21]
            else:
                w_ = (h - h0) / 3; tab[h] = (1 - w_) * sh[h0] + w_ * sh[h0 + 3]
    sd_tab = T_(tab).permute(0, 3, 1, 2).contiguous()                       # (24, 4, h, w)
    c = (D.Y if cfg["refinador"] else D.Cg)[torch.as_tensor(filas, device=dev)]
    R = {"err_sd": T_(glob).permute(2, 0, 1)[None], "sd_tab": sd_tab,
         "pool_raw": T_(e).permute(0, 3, 1, 2).contiguous(),
         "pool_std": (T_(e).permute(0, 3, 1, 2) / (sd_tab[torch.as_tensor(he, device=dev).long()] + 1e-6)).contiguous(),
         "muc": c.mean(0, keepdim=True), "varc": c.var(0, keepdim=True) + 1e-6}
    return R


def degradar(D: Datos, cfg, c, ii, R, k=None):
    """Entrada degradada como la de la etapa 1 → (entrada, mapa de nivel o None)."""
    tipo = cfg["ruido_tipo"]
    if not (cfg["ruido"] > 0 or cfg["nivel_entrada"]):
        return c, None
    if tipo == "bootstrap" and not (cfg["sigma_hora"] or cfg["nivel_entrada"]):     # comportamiento anterior
        return c + cfg["ruido"] * R["pool_raw"][torch.randint(0, len(R["pool_raw"]), (len(ii),), device=D.dev)], None
    sbase = R["sd_tab"][D.hora[ii]]
    if k is None:
        k = (torch.rand(len(ii), 1, 1, 1, device=D.dev) * cfg["nivel_kmax"]) if cfg["nivel_entrada"] else cfg["ruido"]
    s = k * sbase
    if tipo.endswith("boot") or tipo == "bootstrap":
        z = R["pool_std"][torch.randint(0, len(R["pool_std"]), (len(ii),), device=D.dev)]
        z = z * (torch.randint(0, 2, (len(ii), 1, 1, 1), device=D.dev) * 2 - 1)
    else:
        z = torch.randn_like(c)
    if tipo.startswith("berkson"):
        s2 = torch.minimum(s * s, 0.95 * R["varc"]); lam = 1 - s2 / R["varc"]
        x = R["muc"] + lam * (c - R["muc"]) + torch.sqrt(lam * s2) * z
        s_ef = torch.sqrt(s2)
    else:
        x = c + s * z; s_ef = s
    return x, (s_ef / torch.sqrt(R["varc"]) if cfg["nivel_entrada"] else None)


def degradar_temporal(D: Datos, cfg, ii, R):
    """Gran escala verdadera en t, t−3 y t+3 con ruido gaussiano k·σ(hora); el de las vecinas correlacionado con el de t."""
    rho = float(cfg.get("rho_t", 0.5)); k = cfg["ruido"]
    z0 = torch.randn_like(D.Cg[ii]); x = D.Cg[ii] + k * R["sd_tab"][D.hora[ii]] * z0; vec = []
    for h in (-3, 3):
        jj = D.lag3[h][ii]
        z = math.sqrt(rho) * z0 + math.sqrt(1 - rho) * torch.randn_like(z0)
        vec.append(D.Cg[jj] + k * R["sd_tab"][D.hora[jj]] * z)
    return x, None, vec


def entrenar(D: Datos, cfg, filas, R, seed, verbose):
    torch.manual_seed(seed); np.random.seed(seed)
    model = B1Net(cfg["width"], cfg["dropout"], cin=D.cin, gdim=D.G.shape[1]).to(D.dev)
    ema = copy.deepcopy(model).eval()
    for p_ in ema.parameters():
        p_.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    bs = cfg["batch"]; steps = cfg["epochs"] * math.ceil(len(filas) / bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=steps, pct_start=0.15)
    rng = np.random.default_rng(seed); step = 0
    wfila = None
    if cfg["rec_tau"]:
        ff = torch.as_tensor(filas, device=D.dev); edad = (D.t_h[ff].max() - D.t_h[ff]) / 24.0
        w = torch.exp(-edad / float(cfg["rec_tau"])); w = w / w.mean()
        wfila = torch.zeros(len(D.t_h), device=D.dev, dtype=torch.float32); wfila[ff] = w.float()
    for ep in range(cfg["epochs"]):
        model.train(); t0 = time.time(); tot = 0.0
        perm = rng.permutation(filas)
        for s in range(0, len(perm), bs):
            ii = torch.as_tensor(perm[s:s + bs], device=D.dev)
            if D.temporal:
                cg, nivel, vec = degradar_temporal(D, cfg, ii, R)
            else:
                cg, nivel = degradar(D, cfg, D.Y[ii] if cfg["refinador"] else D.Cg[ii], ii, R); vec = None
            bnd = None
            if D.bandas:
                k_ = cfg["ruido"]
                bnd = (D.Ca[ii] + k_ * R["sd_ba"] * torch.randn_like(D.Ca[ii]), D.Cb[ii] + k_ * R["sd_bb"] * torch.randn_like(D.Cb[ii]))
            x, base = D.entrada(cg, ii, nivel, vec, bnd)
            pred = D.fisico(model(x, D.G[ii]), base)
            if cfg["pesos_var"] is None:
                loss = metric_loss(pred, D.Y[ii], D.C, None if wfila is None else wfila[ii])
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
def predecir(D: Datos, model, cg_np, filas_g, bs=64, R=None, k=None, cfg=None, vec_np=None, bnd_np=None):
    out = []
    for s in range(0, len(cg_np), bs):
        cg = torch.tensor(cg_np[s:s + bs], dtype=torch.float32, device=D.dev).permute(0, 3, 1, 2)
        ii = torch.as_tensor(filas_g[s:s + bs], device=D.dev)
        nivel = None
        if D.nivel:   # la entrada (la etapa 1 real) va intacta; solo se informa el nivel de error esperado k·σ(hora)
            sv = k * R["sd_tab"][D.hora[ii]]
            if cfg["ruido_tipo"].startswith("berkson"):
                sv = torch.sqrt(torch.minimum(sv * sv, 0.95 * R["varc"]))
            nivel = sv / torch.sqrt(R["varc"])
        vec = None
        if vec_np is not None:
            vec = [torch.tensor(v_[s:s + bs], dtype=torch.float32, device=D.dev).permute(0, 3, 1, 2) for v_ in vec_np]
        bnd = None
        if bnd_np is not None:
            bnd = tuple(torch.tensor(b_[s:s + bs], dtype=torch.float32, device=D.dev).permute(0, 3, 1, 2) for b_ in bnd_np)
        x, base = D.entrada(cg, ii, nivel, vec, bnd)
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
    if os.environ.get("SCITEX_EPOCAS"):
        cfg["epochs"] = int(os.environ["SCITEX_EPOCAS"])   # solo la prueba rápida del notebook; sin la variable no cambia nada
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
    horas_oof = d.times[OOF].hour.values
    KS = cfg["niveles_pred"] if cfg["nivel_entrada"] else [None]
    oofk = {(b, kk): np.full((len(OOF), P, 4), np.nan, np.float32) for b in E1 for kk in KS}; testk = {}
    def vecinas(times):   # índice de t−3 y t+3 dentro del mismo arreglo (si falta, la propia fila)
        s_ = pd.Series(np.arange(len(times)), index=times); o_ = {}
        for h in (-3, 3):
            v_ = s_.reindex(times + pd.Timedelta(hours=h)).values
            o_[h] = np.where(np.isnan(v_), np.arange(len(times)), v_).astype(int)
        return o_
    VO, VT = vecinas(d.times[OOF]), vecinas(d.times[TEST])
    if D.bandas:
        zb = np.load(os.path.join(ARTIFACTS, "models", "_e1fis_final", f"etapa1_{cfg['bandas_cg']}_bandas.npz"))
        BO = (zb["oof_a5"].astype(np.float32), zb["oof_b5"].astype(np.float32)); BT = (zb["test_a5"].astype(np.float32), zb["test_b5"].astype(np.float32))
        ver_a = D.Ca[torch.as_tensor(OOF, device=dev)].permute(0, 2, 3, 1).cpu().numpy(); ver_b = D.Cb[torch.as_tensor(OOF, device=dev)].permute(0, 2, 3, 1).cpu().numpy()
        err_ba, err_bb = BO[0] - ver_a, BO[1] - ver_b
    bo_ = lambda m: (BO[0][m], BO[1][m]) if D.bandas else None
    vo = lambda eb, m: [eb["oof"][VO[h][m]] for h in (-3, 3)] if D.temporal else None
    vt = lambda eb: [eb["test"][VT[h]] for h in (-3, 3)] if D.temporal else None
    for k in a.folds:
        tr, va = fold_masks(d, k); filas = np.where(tr[: d.n_tr])[0]
        if cfg.get("horas_train"):
            filas = filas[np.isin(d.times[filas].hour, cfg["horas_train"])]
        if k >= 0:
            mva = np.isin(OOF, np.where(va)[0]); otras = ~mva
        else:
            mva = None; otras = np.ones(len(OOF), bool)
        # escala del error de la etapa 1 (solo con filas OOF fuera de este corte) → ruido de entrenamiento
        R = contexto_ruido(D, cfg, errores, horas_oof, otras, filas)
        if D.bandas:   # desvío del error de las bandas predichas, solo con filas OOF fuera de este corte
            R["sd_ba"] = torch.tensor(err_ba[otras].std(0).transpose(2, 0, 1)[None], dtype=torch.float32, device=dev)
            R["sd_bb"] = torch.tensor(err_bb[otras].std(0).transpose(2, 0, 1)[None], dtype=torch.float32, device=dev)
        preds = {(b, kk): [] for b in E1 for kk in KS}
        for s in a.seeds:
            t1 = time.time()
            model = entrenar(D, cfg, filas, R, s, verbose=(s == a.seeds[0]))
            msg = ""
            for b, eb in E1.items():
                for kk in KS:
                    if k >= 0:
                        preds[b, kk].append(predecir(D, model, eb["oof"][mva], OOF[mva], R=R, k=kk, cfg=cfg, vec_np=vo(eb, mva), bnd_np=bo_(mva)))
                        if kk in (None, 1.0):
                            msg += f" · {b} {score(preds[b, kk][-1], Yo[mva])[0]:.4f}"
                    else:
                        preds[b, kk].append(predecir(D, model, eb["test"], TEST, R=R, k=kk, cfg=cfg, vec_np=vt(eb), bnd_np=(BT if D.bandas else None)))
            if k < 0 and a.save_weights:
                torch.save({"state_dict": {n_: v.cpu() for n_, v in model.state_dict().items()}, "cfg": cfg, "seed": s,
                            "mu": D.mu.cpu(), "sd": D.sd.cpu(), "cin": D.cin, "gdim": int(D.G.shape[1]),
                            "xi_mu": getattr(D, "xi_mu", None), "xi_sd": getattr(D, "xi_sd", None)},
                           os.path.join(registry.model_dir(a.name), f"pesos_s{s}.pt"))
            print(f"  corte {k} semilla {s}: {time.time() - t1:.0f}s{msg}", flush=True)
        for (b, kk), lst in preds.items():
            pm = np.mean(lst, 0)
            if k >= 0:
                oofk[b, kk][mva] = pm
                if kk in (None, 1.0):
                    print(f"  corte {k} {b} (promedio de {len(lst)} semillas): {score(pm, Yo[mva])[0]:.4f}", flush=True)
            else:
                testk[b, kk] = pm
    kdef = None if KS == [None] else 1.0
    oof = {b: oofk[b, kdef] for b in E1}; test = {b: testk[b, kdef] for b in E1 if (b, kdef) in testk}
    if KS != [None]:   # salidas con cada nivel k (para elegir k por hora sin reentrenar)
        for (b, kk), arr in oofk.items():
            if (b, kk) not in testk:
                continue
            dd_ = registry.model_dir(f"{a.name}_{b}")
            if not np.isnan(arr).any():
                np.save(os.path.join(dd_, f"oof_k{kk}.npy"), arr)
            if not np.isnan(arr).any() or a.folds == [-1]:     # en el reentreno final, solo el test de cada nivel
                np.save(os.path.join(dd_, f"test_k{kk}.npy"), testk[b, kk].astype(np.float32))
    if a.folds == [-1]:   # reentreno final: guarda la predicción del test hecha con estos pesos
        for b in E1:
            np.save(os.path.join(registry.model_dir(f"{a.name}_{b}"), "test_final.npy"), test[b].astype(np.float32))
            print(f"  test final guardado: {a.name}_{b}", flush=True)
    for b in E1:
        if b in test and not np.isnan(oof[b]).any():
            registry.save(d, f"{a.name}_{b}", oof[b], test[b], {"familia": "b1", "cfg": cfg, "semillas": a.seeds, "etapa1": b,
                                                              "minutos": round((time.time() - t0) / 60, 1)})
    print(f"[{a.name}] listo en {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
