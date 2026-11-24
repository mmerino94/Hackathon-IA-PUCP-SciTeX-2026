"""Features: kernels sobre el relieve (contornos, curvatura, posición topográfica, abrigo al viento,
orientación de crestas) y variables físicas derivadas del GFS (gradiente térmico dinámico, presión
de vapor, humedad recalculada a la altura fina, viento contra la ladera).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from .data import NC, NR, P, Data, interp_gfs, interp_matrix, shift_idx

DX = 3000.0  # metros por celda WRF


def _std(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.float64)
    return (a - a.mean()) / (a.std() + 1e-12)


def gabor_kernel(theta: float, lam: float = 8.0, sigma: float = 3.0, size: int = 13) -> np.ndarray:
    h = size // 2
    y, x = np.mgrid[-h:h + 1, -h:h + 1].astype(np.float64)
    xr = x * np.cos(theta) + y * np.sin(theta)
    yr = -x * np.sin(theta) + y * np.cos(theta)
    g = np.exp(-(xr ** 2 + yr ** 2) / (2 * sigma ** 2))
    return g * np.exp(1j * 2 * np.pi * xr / lam)


def winstral_sx(z: np.ndarray, direction: tuple[int, int], dmax: int = 10) -> np.ndarray:
    """Índice de abrigo de Winstral: máximo ángulo hacia el terreno en la dirección `direction`
    (dr, dc) hasta dmax celdas. Positivo = protegido por terreno más alto en esa dirección."""
    dr, dc = direction
    step = DX * np.hypot(dr, dc)
    best = np.full(z.shape, -np.pi / 2)
    for s in range(1, dmax + 1):
        sh = np.full(z.shape, np.nan)
        r0, r1 = max(0, -dr * s), min(NR, NR - dr * s)
        c0, c1 = max(0, -dc * s), min(NC, NC - dc * s)
        sh[r0:r1, c0:c1] = z[r0 + dr * s:r1 + dr * s, c0 + dc * s:c1 + dc * s]
        ang = np.arctan((sh - z) / (s * step))
        best = np.where(np.isnan(ang), best, np.maximum(best, ang))
    best[best == -np.pi / 2] = 0.0
    return best


# 8 direcciones (fila +1 = norte, columna +1 = este): N, NE, E, SE, S, SO, O, NO
DIRS8 = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]


def static_features(dem: np.ndarray) -> tuple[np.ndarray, list[str], dict]:
    """Canales estáticos estandarizados (C, 70, 35) y campos físicos crudos que usan otras features."""
    z = dem.astype(np.float64)
    gy = ndimage.sobel(z, axis=0, mode="nearest") / (8 * DX)   # dz/dy (norte)
    gx = ndimage.sobel(z, axis=1, mode="nearest") / (8 * DX)   # dz/dx (este)
    slope = np.hypot(gx, gy)
    north = -gy / (slope + 1e-9)    # componente norte de la dirección hacia la que mira la ladera
    east = -gx / (slope + 1e-9)
    chans, names = [z, slope, north * np.minimum(slope / 0.05, 1), east * np.minimum(slope / 0.05, 1)], \
        ["dem", "pendiente", "orient_norte", "orient_este"]
    for s in (1, 2, 4):
        chans.append(ndimage.gaussian_laplace(z, s, mode="nearest")); names.append(f"laplaciano_s{s}")
    for s in (1.5, 3, 6, 12):
        chans.append(z - ndimage.gaussian_filter(z, s, mode="nearest")); names.append(f"tpi_s{s}")
    sx = []
    for k, dname in zip(DIRS8, ["N", "NE", "E", "SE", "S", "SO", "O", "NO"]):
        sx.append(winstral_sx(z, k)); chans.append(sx[-1]); names.append(f"sx_{dname}")
    for th, tname in zip(np.deg2rad([0, 45, 90, 135]), ["0", "45", "90", "135"]):
        chans.append(np.abs(ndimage.convolve(z, gabor_kernel(th).real, mode="nearest")
                            + 1j * ndimage.convolve(z, gabor_kernel(th).imag, mode="nearest")))
        names.append(f"gabor_{tname}")
    z_eff = ndimage.gaussian_filter(z, 4, mode="nearest")      # elevación "vista" por el GFS (~27 km)
    chans.append(z - z_eff); names.append("dz_vs_gfs")
    rr, cc = np.mgrid[0:NR, 0:NC]
    chans += [rr / (NR - 1), cc / (NC - 1)]; names += ["fila", "columna"]
    S = np.stack([_std(c) for c in chans]).astype(np.float32)
    raw = {"gx": gx, "gy": gy, "dz": z - z_eff, "sx": np.stack(sx)}
    return S, names, raw


def es_hpa(t_c: np.ndarray) -> np.ndarray:
    """Presión de vapor de saturación (Magnus, hPa)."""
    return 6.112 * np.exp(17.62 * t_c / (243.12 + t_c))


def lapse_rate(d: Data) -> np.ndarray:
    """Gradiente térmico dinámico por hora (K/m): regresión de la T del GFS contra la altura media
    de cada celda GFS dentro del dominio WRF. Captura inversiones nocturnas."""
    cells, zs = [], []
    for i, la in enumerate(d.glat):
        for j, lo in enumerate(d.glon):
            mr = np.abs(d.wlat - la) <= 0.125
            mc = np.abs(d.wlon - lo) <= 0.125
            if mr.sum() * mc.sum() >= 10:
                cells.append((i, j)); zs.append(d.dem[np.ix_(mr, mc)].mean())
    zs = np.array(zs); zc = zs - zs.mean()
    T = np.stack([d.X[:, i, j, 1] for i, j in cells], 1).astype(np.float64)
    g = ((T - T.mean(1, keepdims=True)) @ zc) / (zc @ zc)
    return np.clip(g, -0.012, 0.012)


@dataclass
class Context:
    """Todo lo que los modelos necesitan, para train y test en una sola línea de tiempo."""
    d: Data
    I: np.ndarray                      # (n, P, 4) GFS interpolado
    static: np.ndarray                 # (C, 70, 35)
    static_names: list
    raw: dict
    gamma: np.ndarray                  # (n,) K/m
    harm: np.ndarray                   # (n, 4) armónicos de la hora
    pcs: np.ndarray                    # (n, K) componentes principales del GFS completo
    dmeans: np.ndarray                 # (n, 4) promedio del dominio de cada variable
    lags: dict = field(default_factory=dict)

    def lag(self, h: int) -> np.ndarray:
        if h not in self.lags:
            self.lags[h] = shift_idx(self.d.times, h, self.d.n_tr)
        return self.lags[h]

    def gather(self, rows: np.ndarray, pix: np.ndarray, h: int = 0) -> np.ndarray:
        """GFS interpolado en t+h para filas y píxeles dados: (r, p, 4)."""
        src = self.lag(h)[rows] if h else rows
        return self.I[src[:, None], pix[None, :]]

    def derived(self, rows: np.ndarray, pix: np.ndarray | None = None) -> dict:
        """Variables físicas derivadas en la hora t para filas y píxeles dados."""
        pix = np.arange(P) if pix is None else pix
        I = self.gather(rows, pix)                                 # (r, p, 4)
        dz = self.raw["dz"].ravel()[pix]
        gx, gy = self.raw["gx"].ravel()[pix], self.raw["gy"].ravel()[pix]
        tc = I[..., 1] - 273.15
        e = np.clip(I[..., 0], 1, 100) / 100 * es_hpa(tc)
        t_phys = tc + self.gamma[rows][:, None] * dz[None]
        rh_phys = np.clip(100 * e / es_hpa(t_phys), 0, 100)
        u, v = I[..., 2], I[..., 3]
        spd = np.hypot(u, v)
        upslope = u * gx[None] + v * gy[None]
        # abrigo en la dirección de donde viene el viento (interpolando entre las 8 direcciones)
        ang = (np.degrees(np.arctan2(-u, -v)) % 360) / 45.0        # 0 = viene del norte
        k0 = np.floor(ang).astype(int) % 8; w = ang - np.floor(ang)
        sx = self.raw["sx"].reshape(8, -1)[:, pix]                 # (8, p)
        pidx = np.arange(sx.shape[1])[None].repeat(len(rows), 0)
        sx_w = (1 - w) * sx[k0, pidx] + w * sx[(k0 + 1) % 8, pidx]
        return {"t_phys": t_phys + 273.15, "rh_phys": rh_phys, "e": e, "spd": spd,
                "upslope": upslope, "sx_viento": sx_w}


def build_context(d: Data, n_pcs: int = 8) -> Context:
    W = interp_matrix(d)
    I = interp_gfs(d, W)
    S, names, raw = static_features(d.dem)
    gamma = lapse_rate(d)
    ang = 2 * np.pi * d.hours / 24
    harm = np.stack([np.sin(ang), np.cos(ang), np.sin(2 * ang), np.cos(2 * ang)], 1).astype(np.float32)
    # Componentes principales (EOF) del GFS completo, estimadas solo con horas de train
    Xf = d.X.reshape(d.n, -1).astype(np.float64)
    mu, sd = Xf[: d.n_tr].mean(0), Xf[: d.n_tr].std(0) + 1e-9
    Z = (Xf - mu) / sd
    _, _, Vt = np.linalg.svd(Z[: d.n_tr], full_matrices=False)
    pcs = (Z @ Vt[:n_pcs].T).astype(np.float32)
    dmeans = I.mean(1).astype(np.float32)
    return Context(d=d, I=I, static=S, static_names=names, raw=raw, gamma=gamma.astype(np.float32),
                   harm=harm, pcs=pcs, dmeans=dmeans)
