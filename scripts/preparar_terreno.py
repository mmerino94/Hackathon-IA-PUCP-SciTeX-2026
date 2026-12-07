"""Prepara el terreno a 90 m que usa el mapa fino de Qasa (app/qasa/fino.py).

Entrada: los mosaicos Copernicus GLO-30 (ESA, 30 m, gratis en AWS Open Data) que cubren la zona del reto:
    Copernicus_DSM_COG_10_S09_00_W078_00_DEM.tif, …_S10_…, …_S11_…
Salida (en app/assets/, se sube a Git):
    qasa_terreno.png   altura en metros, PNG de 16 bits, 3 segundos de arco (~90 m), fila 0 = norte
    qasa_terreno.json  límites de la imagen y fuente
    qasa_hoyas.png     hondonadas casi planas sobre 3,500 m, donde el aire frío se junta de noche (rayado)

Uso:  python scripts/preparar_terreno.py --tif <carpeta con los .tif>

La franja oeste de la zona (al oeste de 78° O, en la costa) no está en estos mosaicos: se rellena con la altura de
la grilla de 3 km del reto, que ahí basta (no hiela al nivel del mar).
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates, uniform_filter, gaussian_filter

Image.MAX_IMAGE_PIXELS = None
RAIZ = pathlib.Path(__file__).resolve().parents[1]
ASSETS = RAIZ / "app" / "assets"
PASO = 1 / 1200          # 3 segundos de arco


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tif", required=True, help="carpeta con los mosaicos Copernicus")
    a = ap.parse_args()
    st = np.load(RAIZ / "data" / "static.npz")
    wl, wo, dem3 = st["wrf_lats"].astype(float), st["wrf_lons"].astype(float), st["dem"].astype(float)
    dl, dn = abs(wl[1] - wl[0]), abs(wo[1] - wo[0])
    N, S = wl.max() + dl / 2, wl.min() - dl / 2
    W, E = wo.min() - dn / 2, wo.max() + dn / 2
    filas, cols = int(round((N - S) / PASO)), int(round((E - W) / PASO))
    lat = N - (np.arange(filas) + 0.5) * PASO
    lon = W + (np.arange(cols) + 0.5) * PASO
    LA, LO = np.meshgrid(lat, lon, indexing="ij")

    # relleno con la grilla de 3 km (para la costa al oeste de 78° O)
    if wl[0] > wl[-1]:
        ri = (wl[0] - LA) / dl
    else:
        ri = (LA - wl[0]) / dl
    z = map_coordinates(dem3, [ri, (LO - wo[0]) / dn], order=1, mode="nearest")

    # mosaicos de 1° × 1° a 30 m: se promedian bloques de 3 × 3 (→ 90 m) y se copian a su lugar
    for sur in (9, 10, 11):
        f = pathlib.Path(a.tif) / f"Copernicus_DSM_COG_10_S{sur:02d}_00_W078_00_DEM.tif"
        if not f.exists():
            f = next(pathlib.Path(a.tif).glob(f"*S{sur:02d}_00_W078*.tif"))
        t = np.array(Image.open(f), dtype=np.float32)            # 3600 × 3600, fila 0 = -(sur-1)°
        t = t.reshape(1200, 3, 1200, 3).mean((1, 3))
        norte, oeste = -(sur - 1), -78.0
        r = np.round((norte - LA) / PASO - 0.5).astype(int)
        c = np.round((LO - oeste) / PASO - 0.5).astype(int)
        ok = (r >= 0) & (r < 1200) & (c >= 0) & (c < 1200)
        z[ok] = t[r[ok], c[ok]]
        print(f.name, "→", int(ok.sum()), "puntos")

    # hondonadas: más bajas que su entorno (~1.2 km), casi planas, en altura de pastoreo
    tpi = z - uniform_filter(z, 13)
    gy, gx = np.gradient(z, 90.0, 90.0)
    pendiente = np.degrees(np.arctan(np.hypot(gx, gy)))
    hoya = gaussian_filter(((tpi < -25) & (pendiente < 8) & (z > 3500)).astype(float), 1) > 0.5

    Image.fromarray(np.clip(z, 0, 65535).astype(np.uint16)).save(ASSETS / "qasa_terreno.png", optimize=True)
    rayas = ((np.add.outer(np.arange(filas), np.arange(cols)) // 3) % 3 == 0)
    rgba = np.zeros((filas, cols, 4), np.uint8)
    borde = hoya & ~(uniform_filter(hoya.astype(float), 3) > 0.99)
    rgba[hoya & rayas] = (12, 35, 64, 200)
    rgba[borde] = (12, 35, 64, 255)
    Image.fromarray(rgba, "RGBA").save(ASSETS / "qasa_hoyas.png", optimize=True)
    meta = {"norte": N, "sur": S, "oeste": W, "este": E, "paso_grados": PASO, "filas": filas, "columnas": cols,
            "fuente": "Copernicus GLO-30 (ESA), promediado a ~90 m; costa al oeste de 78° O con la grilla de 3 km del reto",
            "hoyas": "hondonadas: altura 25 m bajo el promedio de ~1.2 km, pendiente < 8°, sobre 3,500 m"}
    (ASSETS / "qasa_terreno.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    print("terreno", z.shape, f"{z.min():.0f}–{z.max():.0f} m · hondonadas:", int(hoya.sum()), "puntos")


if __name__ == "__main__":
    main()
