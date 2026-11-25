"""Features: kernels sobre el relieve (contornos, curvatura, posición topográfica, abrigo al viento,
orientación de crestas) y variables físicas derivadas del GFS (gradiente térmico dinámico, presión
de vapor, humedad recalculada a la altura fina, viento contra la ladera).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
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
    solar: dict | None = None          # geometría solar y del valle (opcional, ver add_solar)
    forcing: dict | None = None        # estado del GFS al arranque del WRF y saltos de ciclo (opcional, ver add_forcing)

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


def add_solar(ctx: Context, lat0: float = -9.25, lon0: float = -77.5, sigma_valle: float = 2.0) -> Context:
    """Agrega al contexto la geometría solar por hora y la de cada ladera y valle.

    - Por hora: coseno del ángulo cenital y azimut del sol (centro del dominio), en t y en t−1, t−2, t−3 h.
    - Por píxel: pendiente y orientación de la ladera; eje del valle (Hessiano del relieve suavizado),
      orientado hacia donde sube el valle, y su anisotropía (qué tan "valle" es).
    Con eso pair_features calcula el sol que recibe cada ladera (calentamiento → vientos de valle).
    """
    d = ctx.d
    phi = np.deg2rad(lat0)

    def sun(times):
        doy = times.dayofyear.values
        hutc = times.hour.values + times.minute.values / 60
        dec = np.deg2rad(23.44) * np.sin(2 * np.pi * (284 + doy) / 365)
        H = np.deg2rad(15 * (hutc + lon0 / 15 - 12))
        cz = np.sin(phi) * np.sin(dec) + np.cos(phi) * np.cos(dec) * np.cos(H)
        az = np.arctan2(-np.sin(H), np.tan(dec) * np.cos(phi) - np.sin(phi) * np.cos(H))
        return cz, az

    cz, az = [], []
    for back in range(4):
        c, a = sun(d.times - pd.Timedelta(hours=back))
        cz.append(c); az.append(a)
    gx, gy = ctx.raw["gx"], ctx.raw["gy"]
    beta = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, -gy)                     # hacia dónde mira la ladera (desde el norte, horario)
    zs = ndimage.gaussian_filter(d.dem.astype(np.float64), sigma_valle, mode="nearest")
    zyy = ndimage.gaussian_filter(d.dem.astype(np.float64), sigma_valle, order=(2, 0), mode="nearest")
    zxx = ndimage.gaussian_filter(d.dem.astype(np.float64), sigma_valle, order=(0, 2), mode="nearest")
    zxy = ndimage.gaussian_filter(d.dem.astype(np.float64), sigma_valle, order=(1, 1), mode="nearest")
    # Eje del valle = autovector de la menor curvatura en valor absoluto (a lo largo del valle)
    tr, det = zxx + zyy, zxx * zyy - zxy ** 2
    disc = np.sqrt(np.maximum(tr ** 2 / 4 - det, 0))
    l1, l2 = tr / 2 + disc, tr / 2 - disc
    lam_axis = np.where(np.abs(l1) < np.abs(l2), l1, l2)
    ax_x, ax_y = zxy, lam_axis - zxx                   # (x = este, y = norte): (A − λI)v = 0
    bad = np.hypot(ax_x, ax_y) < 1e-12
    ax_x, ax_y = np.where(bad, lam_axis - zyy, ax_x), np.where(bad, zxy, ax_y)
    nrm = np.hypot(ax_x, ax_y) + 1e-12
    ax_x, ax_y = ax_x / nrm, ax_y / nrm
    gsy = ndimage.sobel(zs, axis=0, mode="nearest"); gsx = ndimage.sobel(zs, axis=1, mode="nearest")
    sgn = np.where(ax_x * gsx + ax_y * gsy >= 0, 1.0, -1.0)   # apunta hacia donde sube el valle
    ax_x, ax_y = ax_x * sgn, ax_y * sgn
    anis = np.abs(l1 - l2) / (np.abs(l1) + np.abs(l2) + 1e-12)
    ctx.solar = {"cz": np.stack(cz, 1).astype(np.float32), "az": np.stack(az, 1).astype(np.float32),
                 "beta": beta.ravel(), "aspect": aspect.ravel(), "ax_x": ax_x.ravel(), "ax_y": ax_y.ravel(),
                 "anis": anis.ravel()}
    return ctx


def solar_pairs(ctx: Context, r: np.ndarray, p: np.ndarray, I: np.ndarray) -> np.ndarray:
    """Features solares y de valle para pares (fila, píxel): (N, 7)."""
    s = ctx.solar
    beta, asp = s["beta"][p], s["aspect"][p]
    inc = []
    for back in range(4):
        cz, az = s["cz"][r, back], s["az"][r, back]
        sz = np.sqrt(np.clip(1 - cz ** 2, 0, 1))
        ci = cz * np.cos(beta) + sz * np.sin(beta) * np.cos(az - asp)
        inc.append(np.where(cz > 0, np.clip(ci, 0, None), 0.0))
    inc_t = inc[0]
    inc_3h = np.mean(inc, 0)                                   # calentamiento acumulado de la ladera
    flat = np.clip(s["cz"][r, 0], 0, None)
    u, v = I[:, 2], I[:, 3]
    along = u * s["ax_x"][p] + v * s["ax_y"][p]                # viento GFS a lo largo del valle (+ = valle arriba)
    return np.stack([inc_t, inc_3h, inc_t - flat, inc_3h - np.mean([np.clip(s["cz"][r, b], 0, None) for b in range(4)], 0),
                     along, s["anis"][p] * along, s["anis"][p]], 1)


SOLAR_NAMES = ["sol_ladera", "sol_ladera_3h", "sol_ladera_vs_plano", "sol_ladera_vs_plano_3h",
               "valle_viento_eje", "valle_viento_eje_x_anis", "valle_anisotropia"]


def add_forcing(ctx: Context) -> Context:
    """Agrega el GFS interpolado a las 00 UTC del mismo día (arranque del WRF) y la suma de los saltos de ciclo
    del GFS (06, 12 y 18 UTC, menos la tendencia típica de esa hora) acumulados desde las 00 UTC."""
    d = ctx.d
    n, n_tr, t, hours = d.n, d.n_tr, d.times, d.hours
    I = ctx.I.astype(np.float64)

    def row_at(h: int) -> np.ndarray:
        out = np.arange(n)
        for lo, hi in [(0, n_tr), (n_tr, n)]:
            ts = t[lo:hi]
            pos = pd.Series(np.arange(lo, hi), index=ts)
            look = pos.reindex(ts.normalize() + pd.Timedelta(hours=h)).to_numpy(dtype=np.float64, copy=True)
            miss = np.isnan(look)
            look[miss] = np.arange(lo, hi)[miss]
            out[lo:hi] = look.astype(int)
        return out

    r = {h: row_at(h) for h in (0, 6, 12, 18)}
    dX = I - I[shift_idx(t, -1, n_tr)]
    J = np.zeros_like(I)
    for h in (6, 12, 18):
        m = hours == h
        J[m] = dX[m] - dX[:n_tr][hours[:n_tr] == h].mean(0)
    jcum = np.zeros_like(I)
    for h in (6, 12, 18):
        m = hours >= h
        jcum[m] += J[r[h][m]]
    ctx.forcing = {"x00": I[r[0]].astype(np.float32), "jcum": jcum.astype(np.float32)}
    return ctx
