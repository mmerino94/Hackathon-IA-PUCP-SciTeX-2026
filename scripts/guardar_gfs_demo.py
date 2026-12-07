"""Guarda en app/demo/ el GFS de una fecha de demostración, para que la demo no dependa de Open-Meteo.

El archivo histórico de Open-Meteo a veces tarda más de un minuto por consulta y la app corta a los 60 s.
La app (app/qasa/pronostico.py) lee app/demo/gfs_<desde>_<hasta>.npz si existe; si no, lo baja.

    python scripts/guardar_gfs_demo.py --desde 2024-07-17            # 17 al 20 de julio (lo que pide la app)
"""
from __future__ import annotations

import argparse
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "app"))

from gfs_forecast import get_gfs_forecast  # noqa: E402
from qasa.pronostico import DEMOS  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--desde", required=True, help="fecha de la demostración (AAAA-MM-DD), la misma de ?date=")
    ap.add_argument("--dias", type=int, default=3, help="días después de --desde; la app pide 3")
    a = ap.parse_args()
    hasta = (date.fromisoformat(a.desde) + timedelta(days=a.dias)).isoformat()
    X, t = get_gfs_forecast(start_date=a.desde, end_date=hasta)
    DEMOS.mkdir(parents=True, exist_ok=True)
    ruta = DEMOS / f"gfs_{a.desde}_{hasta}.npz"
    np.savez_compressed(ruta, X=X.astype(np.float32), times=np.asarray(t, dtype=str))
    print(f"Guardado {ruta.relative_to(RAIZ)}: {len(t)} horas, {t[0]} a {t[-1]}")


if __name__ == "__main__":
    main()
