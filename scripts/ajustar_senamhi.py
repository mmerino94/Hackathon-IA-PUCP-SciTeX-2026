"""Ajusta la corrección del SENAMHI que usa Qasa (app/qasa/senamhi.py) y deja motor/senamhi.json.

Corre el motor de la app en modo «fecha pasada» sobre periodos con datos de estaciones y ajusta, por estación,

    mínima real = a + c · mínima del motor + e · HR media de la noche

Validación honesta: cada periodo se predice con la corrección ajustada en los demás (deja-un-periodo-fuera).
Los coeficientes finales usan todos los periodos y el desvío s sale de los errores fuera de muestra (RMSE).
En el JSON solo van coeficientes y métricas: los datos del SENAMHI nunca entran al repo.

Solo para el producto: el SENAMHI y el GFS de Open-Meteo no entran a Kaggle ni al entrenamiento.
El GFS de fechas pasadas trae los primeros pasos de cada corrida, así que esto mide la bajada de escala y la
corrección, no el error de pronosticar a 2–3 días.

Uso:   python scripts/ajustar_senamhi.py --crudos <carpeta con senamhi_<ESTACION>_*.csv>
       python scripts/ajustar_senamhi.py --crudos <carpeta> --sin-hr       # solo a + c·mínima

El GFS de cada periodo se baja una sola vez a artifacts/senamhi/ (fuera de git). Si cambia el motor (B1, otros
pesos), basta con volver a correrlo: el motor se recalcula y la descarga se reusa.
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import json
import os
import sys
import time
from unittest import mock

import numpy as np
import pandas as pd

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(RAIZ, "app"))
from qasa import senamhi  # noqa: E402
from qasa.heladas import pixel  # noqa: E402

PERIODOS = {   # nombre: (desde, hasta). Se cuentan las noches posteriores a `desde`: ese día da historia a las redes
    "lluvias2024": ("2024-02-17", "2024-05-13"),
    "seca2024": ("2024-05-13", "2024-08-31"),
    "dic2024": ("2024-11-29", "2024-12-31"),
    "nov2025-ene2026": ("2025-10-31", "2026-01-31"),
}
ESTACIONES = {   # clave en el nombre del archivo: (nombre, lat, lon, altitud en m). Metadatos públicos del SENAMHI
    "PACHACOTO": ("Pachacoto (Cátac)", -9.85243, -77.40607, 3733),
    "RECUAY": ("Recuay", -9.72919, -77.45365, 3431),
    "CHIQUIAN": ("Chiquián", -10.14763, -77.15949, 3414),
    "CAJAMARQUILLA": ("Cajamarquilla", -9.63204, -77.74136, 3286),
    "PISCOBAMBA_II": ("Piscobamba", -8.87045, -77.35072, 3278),
    "CHAVIN": ("Chavín de Huántar", -9.58598, -77.17529, 3140),
}
MIN_NOCHES = 10     # noches de un periodo para que cuente en la validación
S_MIN = 0.5         # piso del desvío del error (°C), para no dar probabilidades de 0 o 1 con pocos datos
CACHE = os.path.join(RAIZ, "artifacts", "senamhi")


# ---------------------------------------------------------------------------------------------------------
# Observaciones (fuera del repo)
# ---------------------------------------------------------------------------------------------------------
def leer_obs(carpeta: str, estacion: str) -> pd.Series:
    """Mínima nocturna observada por fecha local, juntando los archivos senamhi_<estacion>_*.csv.
    Horarias (fecha AAAA/MM/DD): mínimo de 00 a 08 h con al menos 7 horas. Diarias (AAAA-MM-DD): la columna MIN.
    Si una fecha se repite (borde de mes en las tablas diarias), queda la última."""
    out = {}
    for ruta in sorted(glob.glob(os.path.join(carpeta, f"senamhi_{estacion}_*.csv"))):
        with open(ruta, encoding="utf-8") as f:
            filas = list(csv.reader(l for l in f if not l.startswith("#")))
        if filas and "/" in filas[0][0]:
            por = collections.defaultdict(list)
            for r in filas:
                t = _num(r[2])
                if t is not None and int(r[1][:2]) <= 8:
                    por[pd.Timestamp(r[0].replace("/", "-"))].append(t)
            out.update({k: min(v) for k, v in por.items() if len(v) >= 7})
        else:
            for r in filas:
                t = _num(r[2])
                if t is not None:
                    out[pd.Timestamp(r[0])] = t
    return pd.Series(out, dtype=np.float64).sort_index()


def _num(x: str) -> float | None:
    try:
        return float(x)
    except ValueError:
        return None


# ---------------------------------------------------------------------------------------------------------
# Motor en fechas pasadas
# ---------------------------------------------------------------------------------------------------------
def gfs_periodo(desde: str, hasta: str, carpeta: str = CACHE):
    """GFS de Open-Meteo para el periodo; se baja una vez y se reusa (no cambia con el motor)."""
    from qasa import pronostico
    ruta = os.path.join(carpeta, f"gfs_{desde}_{hasta}.npz")
    if os.path.exists(ruta):
        z = np.load(ruta)
        return z["X"], z["times"]
    X, t = pronostico.descargar_gfs(desde=desde, hasta=hasta)
    os.makedirs(carpeta, exist_ok=True)
    np.savez_compressed(ruta, X=X, times=t)
    return X, t


def correr_motor(desde: str, hasta: str) -> tuple[pd.DataFrame, str]:
    """Corre pronosticar() tal como la app, con el GFS guardado, y devuelve las noches de cada estación.
    El resultado se guarda con la huella del motor: si el motor no cambió, la siguiente corrida no lo recalcula."""
    ruta = os.path.join(CACHE, f"noches_{desde}_{hasta}_{senamhi.huella_motor()}.csv")
    if os.path.exists(ruta):
        df = pd.read_csv(ruta, parse_dates=["fecha"])
        if set(ESTACIONES) <= set(df.estacion):
            return df.drop(columns="modo"), str(df["modo"].iloc[0])
    df, modo = _noches_motor(desde, hasta)
    os.makedirs(CACHE, exist_ok=True)
    df.assign(modo=modo).to_csv(ruta, index=False)
    return df, modo


def _noches_motor(desde: str, hasta: str) -> tuple[pd.DataFrame, str]:
    from qasa import pronostico
    gfs = gfs_periodo(desde, hasta)
    with mock.patch.object(pronostico, "descargar_gfs", lambda **_: gfs):
        r = pronostico.pronosticar(desde=desde, hasta=hasta)
    fechas, T, H = senamhi.tmin_noches(r["Y"], r["times"])
    filas = []
    for clave, (_, lat, lon, _) in ESTACIONES.items():
        p = pixel(r["static"], lat, lon)
        for i, D in enumerate(fechas):
            if D > pd.Timestamp(desde):
                filas.append({"estacion": clave, "fecha": D, "tmin": T[i, p], "hr": H[i, p]})
    return pd.DataFrame(filas), r["modo"]


# ---------------------------------------------------------------------------------------------------------
# Ajuste y validación
# ---------------------------------------------------------------------------------------------------------
def ajustar(df: pd.DataFrame, con_hr: bool) -> list[float]:
    X = np.column_stack([np.ones(len(df)), df["tmin"]] + ([df["hr"]] if con_hr else []))
    return [float(c) for c in np.linalg.lstsq(X, df["obs"].to_numpy(), rcond=None)[0]]


def validar(df: pd.DataFrame, con_hr: bool) -> pd.DataFrame | None:
    """Deja-un-periodo-fuera: predicción corregida, desvío y climatología aprendidos sin ese periodo.
    None si la estación no tiene al menos dos periodos con MIN_NOCHES noches."""
    cuenta = df.groupby("periodo").size()
    validos = cuenta[cuenta >= MIN_NOCHES].index
    if len(validos) < 2:
        return None
    partes = []
    for p in validos:
        tr, te = df[df.periodo != p], df[df.periodo == p].copy()
        coef = ajustar(tr, con_hr)
        res = tr["obs"].to_numpy() - senamhi.corregir(coef, tr["tmin"], tr["hr"])
        te["pred"] = senamhi.corregir(coef, te["tmin"], te["hr"])
        te["s"] = max(float(np.std(res)), S_MIN)
        te["clim"] = float((tr["obs"] < 0).mean())
        partes.append(te)
    return pd.concat(partes)


def metricas(v: pd.DataFrame) -> dict:
    """Aciertos, falsas alarmas, error y Brier de la mínima corregida (fuera de muestra) y, para comparar, del motor."""
    ho = (v["obs"] < 0).to_numpy()
    p0 = senamhi.prob(v["pred"].to_numpy(), v["s"].to_numpy(), 0.0)   # cada fila con el s de su pliegue
    brier = float(np.mean((p0 - ho) ** 2))
    brier_clim = float(np.mean((v["clim"].to_numpy() - ho) ** 2))

    def avisos(pred: np.ndarray) -> dict:
        hp = pred < 0
        return {"avisadas": int(hp.sum()),
                "aciertos": round(float((ho & hp).sum() / ho.sum()), 3) if ho.sum() else None,
                "falsas_alarmas": round(float((hp & ~ho).sum() / hp.sum()), 3) if hp.sum() else None,
                "error_medio": round(float(np.mean(np.abs(pred - v["obs"].to_numpy()))), 2),
                "sesgo": round(float(np.mean(pred - v["obs"].to_numpy())), 2)}

    return {"noches": int(len(v)), "heladas": int(ho.sum()),
            "motor": avisos(v["tmin"].to_numpy()),
            "corregido": {**avisos(v["pred"].to_numpy()), "brier": round(brier, 4),
                          "brier_climatologia": round(brier_clim, 4),
                          "bss": round(1 - brier / brier_clim, 3) if brier_clim > 0 else None}}


def resumen(clave: str, m: dict) -> str:
    def fmt(x):
        return "—" if x is None else f"{x:.0%}"
    mo, co = m["motor"], m["corregido"]
    return (f"  {clave:14s} {m['noches']:4d} noches · {m['heladas']:3d} heladas · "
            f"motor: avisa {mo['avisadas']:3d}, acierta {fmt(mo['aciertos']):>4s}, error {mo['error_medio']:.1f} °C · "
            f"corregido: avisa {co['avisadas']:3d}, acierta {fmt(co['aciertos']):>4s}, falsas {fmt(co['falsas_alarmas']):>4s}, "
            f"error {co['error_medio']:.1f} °C, BSS {co['bss'] if co['bss'] is not None else '—'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--crudos", required=True, help="carpeta con los CSV del SENAMHI (fuera del repo)")
    ap.add_argument("--sin-hr", action="store_true", help="ajusta solo a + c·mínima, sin la HR de la noche")
    ap.add_argument("--salida", default=str(senamhi.RUTA))
    a = ap.parse_args()
    con_hr = not a.sin_hr

    obs = {e: leer_obs(a.crudos, e) for e in ESTACIONES}
    faltan = [e for e, s in obs.items() if s.empty]
    if faltan:
        sys.exit(f"No hay datos en {a.crudos} para: {', '.join(faltan)}")

    tablas, modos = [], set()
    for nombre, (desde, hasta) in PERIODOS.items():
        t0 = time.time()
        df, modo = correr_motor(desde, hasta)
        modos.add(modo)
        tablas.append(df.assign(periodo=nombre))
        print(f"{nombre}: {df.fecha.nunique()} noches · modo {modo} · {time.time() - t0:.0f} s", flush=True)
    if len(modos) > 1:
        sys.exit(f"El motor corrió en modos distintos según el periodo: {modos}")
    modo = modos.pop()
    pred = pd.concat(tablas)

    estaciones, validadas = {}, []
    print(f"\nModo del motor: {modo}. Forma: {'a + c·tmin + e·HR' if con_hr else 'a + c·tmin'}. "
          "Validación: deja-un-periodo-fuera.")
    for clave, (nombre, lat, lon, alt) in ESTACIONES.items():
        df = pred[pred.estacion == clave].join(obs[clave].rename("obs"), on="fecha", how="inner").dropna()
        v = validar(df, con_hr)
        if v is None:
            print(f"  {clave:14s} se omite: necesita dos periodos con {MIN_NOCHES} noches "
                  f"(tiene {df.groupby('periodo').size().to_dict()})")
            continue
        m = metricas(v)
        coef = ajustar(df, con_hr)
        # Raíz del error cuadrático medio fuera de muestra: incluye el sesgo que queda al cambiar de época
        s = max(float(np.sqrt(np.mean((v["obs"] - v["pred"]) ** 2))), S_MIN)
        estaciones[clave] = {"nombre": nombre, "lat": lat, "lon": lon, "altitud_m": alt,
                             "coef": [round(c, 5) for c in coef], "s": round(s, 3),
                             "noches_por_periodo": {k: int(n) for k, n in df.groupby("periodo").size().items()},
                             "validacion": m}
        validadas.append(v)
        print(resumen(clave, m))
    if not estaciones:
        sys.exit("Ninguna estación tiene datos suficientes; no se escribe nada.")
    todas = metricas(pd.concat(validadas))
    print(resumen("todas", todas))

    salida = {
        "descripcion": "Corrección de la mínima nocturna con estaciones del SENAMHI (app/qasa/senamhi.py). "
                       "Solo coeficientes y validación; sin datos originales del SENAMHI.",
        "generado": time.strftime("%Y-%m-%d %H:%M"),
        "motor": {"modo": modo, "huella": senamhi.huella_motor()},
        "forma": "a + c*tmin + e*hr" if con_hr else "a + c*tmin",
        "noche": "motor: mínima de 03, 06, 09 y 12 UTC y HR media de esas horas; "
                 "estación: mínima de 00 a 08 h local (horarias) o la MIN del día (diarias)",
        "validacion": "deja-un-periodo-fuera; s = raíz del error cuadrático medio fuera de muestra (mínimo 0.5 °C)",
        "periodos": {n: {"desde": d, "hasta": h} for n, (d, h) in PERIODOS.items()},
        "estaciones": estaciones,
        "todas": todas,
    }
    with open(a.salida, "w", encoding="utf-8") as f:
        json.dump(salida, f, ensure_ascii=False, indent=1)
    print(f"\nGuardado {os.path.relpath(a.salida, RAIZ)} ({len(estaciones)} estaciones)")


if __name__ == "__main__":
    main()
