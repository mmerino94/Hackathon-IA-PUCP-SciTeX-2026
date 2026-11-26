"""B1 en el motor del producto: lleva la salida del ensamble liviano al modelo A' (etapa 1 profunda + B1, submission
ens_etapa1dp_simple, público 0.51938), con los pesos guardados (scripts/b1_final_dp.py de Manuel, 26 nov).

    base (ensamble liviano, motor/ensamble.json) ──┐
    red de etapa 1 (GFS → gran escala 5×5 y 7×7) ──┴─ mezcla «etapa1» por bloque y variable = mix5, mix7
    b1_lineal: ridge de mix5 → 3 km (el mismo B1 lineal de final-2)
    dp_r2, dp_r2_b7: redes B1 (6 semillas cada una) sobre mix5 y mix7
    final = mezcla «final» (base, b1_lineal, dp_r2, dp_r2_b7), pesos por variable y 00 UTC aparte

Archivos en motor/b1/ (scripts/exportar_b1.py los arma y verifica contra la submission):
    mezcla.json                                   pesos de las dos mezclas
    lineal.npz                                    coeficientes del B1 lineal (mu, sd, ym, W)
    etapa1/etapa1_dp_{normalizacion.npz,pesos_s*.pt}   red de etapa 1 (fuera de git, como motor/redes/)
    redes/<nombre>/pesos_s*.pt                    las redes B1 (fuera de git)

Este módulo solo usa numpy; torch se importa al correr las redes (hackathon.b1_red y hackathon.etapa1_red).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import NC, NR, P

REDES = {"dp_r2": 5, "dp_r2_b7": 7}                 # nombre → lado del bloque de su entrada
FINAL = ["base", "b1_lineal", "dp_r2", "dp_r2_b7"]
ETAPA1 = ["base", "red"]                             # gran escala de la base y la de la red de etapa 1
LAM_LINEAL = 100.0


def gruesa(A: np.ndarray, br: int, dtype=np.float32) -> np.ndarray:
    """(n, P, 4) o (n, 70, 35, 4) → gran escala en bloques br×br (n, 70/br, 35/br, 4)."""
    return A.astype(np.float64).reshape(len(A), NR // br, br, NC // br, br, 4).mean((2, 4)).astype(dtype)


def _diseno_lineal(g5: np.ndarray, horas: np.ndarray, mu=None, sd=None):
    co = g5.reshape(len(g5), -1).astype(np.float64)
    if mu is None:
        mu, sd = co.mean(0), co.std(0) + 1e-9
    return np.column_stack([(co - mu) / sd, np.eye(24)[horas] * 3]), mu, sd


def ajustar_lineal(Y: np.ndarray, horas: np.ndarray, lam: float = LAM_LINEAL) -> dict:
    """B1 lineal: ridge de la gran escala 5×5 VERDADERA (más la hora) → campo de 3 km. Mismas cuentas que
    ridge_fit() de scripts/b1_final.py con todo el train (el mismo b1_lineal_final.npz de final-2 y de A')."""
    Z, mu, sd = _diseno_lineal(gruesa(Y, 5), horas)
    Yf = Y.astype(np.float64).reshape(len(Y), -1)
    ym = Yf.mean(0)
    W = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (Yf - ym))
    return {"mu": mu, "sd": sd, "ym": ym, "W": W}


def lineal(coef: dict, g5: np.ndarray, horas: np.ndarray) -> np.ndarray:
    """B1 lineal aplicado a una gran escala 5×5 (n, 14, 7, 4) → (n, P, 4)."""
    Z, _, _ = _diseno_lineal(g5, horas, coef["mu"], coef["sd"])
    p = (Z @ coef["W"] + coef["ym"]).reshape(-1, P, 4)
    p[..., 0] = np.clip(p[..., 0], 0, 100)
    return p.astype(np.float32)


def mezclar_etapa1(base: np.ndarray, red: dict, pesos: dict) -> dict:
    """Gran escala combinada por bloque y variable: w_base · gruesa(base) + w_red · red (float64, RH en [0, 100])."""
    out = {}
    for br in REDES.values():
        w = pesos[f"b{br}"]
        m = np.asarray(w["base"]) * gruesa(base, br, np.float64) + np.asarray(w["red"]) * red[br]
        m[..., 0] = np.clip(m[..., 0], 0, 100)
        out[br] = m
    return out


def mezclar(piezas: list[np.ndarray], pesos: dict, nombres: list[str], horas: np.ndarray) -> np.ndarray:
    """Combinación convexa por variable con los pesos de pesos["00utc"] a las 00 UTC y pesos["resto"] en las demás
    horas. Misma aritmética que blend() de hackathon.ensemble."""
    out = np.empty(piezas[0].shape, np.float32)
    for grupo, m in (("00utc", horas == 0), ("resto", horas != 0)):
        if not m.any():
            continue
        W = np.array([pesos[grupo][n] for n in nombres], dtype=np.float64)
        out[m] = sum(p[m] * W[i][None, None, :] for i, p in enumerate(piezas)).astype(np.float32)
    out[..., 0] = np.clip(out[..., 0], 0, 100)
    return out


def faltan(carpeta: Path) -> list[str]:
    """Archivos de motor/b1/ que faltan para correr el B1 (vacío = está completo)."""
    carpeta = Path(carpeta)
    req = ["mezcla.json", "lineal.npz", "etapa1/etapa1_dp_normalizacion.npz"]
    out = [f for f in req if not (carpeta / f).is_file()]
    if not list((carpeta / "etapa1").glob("etapa1_dp_pesos_s*.pt")):
        out.append("etapa1/etapa1_dp_pesos_s*.pt")
    out += [f"redes/{n}/pesos_s*.pt" for n in REDES if not list((carpeta / "redes" / n).glob("pesos_s*.pt"))]
    return out


class MotorB1:
    def __init__(self, carpeta: Path):
        self.carpeta = Path(carpeta)
        self.mezcla = json.loads((self.carpeta / "mezcla.json").read_text(encoding="utf-8"))
        self.coef = dict(np.load(self.carpeta / "lineal.npz"))
        assert self.mezcla["etapa1"]["piezas"] == ETAPA1 and self.mezcla["final"]["piezas"] == FINAL

    def aplicar(self, base: np.ndarray, X: np.ndarray, times, static: dict, dev=None) -> tuple[np.ndarray, dict]:
        """base: salida del ensamble liviano (n, P, 4) para las horas `times` con su GFS X (n, 17, 13, 4), en orden
        temporal. Devuelve (pronóstico final (n, P, 4), piezas intermedias)."""
        from .b1_red import predecir_red
        from .etapa1_red import predecir_pesos
        horas = pd.DatetimeIndex(times).hour.values
        red = predecir_pesos(X, times, str(self.carpeta / "etapa1"), "dp", dev)
        mix = mezclar_etapa1(base, red, self.mezcla["etapa1"]["pesos"])
        pz = {"base": base.astype(np.float32), "b1_lineal": lineal(self.coef, mix[5], horas), "red_etapa1": red, "mix": mix}
        for n, br in REDES.items():
            pz[n] = predecir_red(str(self.carpeta / "redes" / n), mix[br].astype(np.float32), X, times, static, dev)
        return mezclar([pz[n] for n in FINAL], self.mezcla["final"]["pesos"], FINAL, horas), pz
