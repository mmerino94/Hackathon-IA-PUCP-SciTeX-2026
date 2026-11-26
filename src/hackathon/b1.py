"""B1 en el motor del producto: lleva la salida del ensamble liviano (etapa 1) al modelo de la submission final-2
(liviano + B1, público 0.51542), con los pesos guardados del reentreno final (scripts/b1_final.py).

    base (ensamble liviano, motor/ensamble.json)
      ├─ b1_lineal: ridge de la gran escala 5×5 de la base → 3 km
      ├─ fin_r2, fin_r2_b7: redes B1 sobre la gran escala 5×5 y 7×7 de la base
      └─ mezcla «iter» (base, b1_lineal, fin_r2, fin_r2_b7)
           └─ fin_it_r2, fin_it_r2_b7: las mismas redes, reentrenadas sobre la gran escala de la mezcla «iter»
    final = mezcla «final» (base, b1_lineal, fin_r2, fin_r2_b7, fin_it_r2, fin_it_r2_b7)

Las mezclas tienen pesos por variable, aparte a las 00 UTC (como el ensamble). Archivos en motor/b1/
(scripts/exportar_b1.py los arma y verifica contra la submission):
    mezcla.json                    pesos de las dos mezclas
    lineal.npz                     coeficientes del B1 lineal (mu, sd, ym, W)
    redes/<nombre>/pesos_s*.pt     las 4 redes (fuera de git, como motor/redes/)

Este módulo solo usa numpy; torch se importa al correr las redes (hackathon.b1_red).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import NC, NR, P

REDES = {"fin_r2": 5, "fin_r2_b7": 7, "fin_it_r2": 5, "fin_it_r2_b7": 7}     # nombre → lado del bloque
ITER = ["base", "b1_lineal", "fin_r2", "fin_r2_b7"]
FINAL = ["base", "b1_lineal", "fin_r2", "fin_r2_b7", "fin_it_r2", "fin_it_r2_b7"]
LAM_LINEAL = 100.0


def gruesa(A: np.ndarray, br: int) -> np.ndarray:
    """(n, P, 4) o (n, 70, 35, 4) → gran escala en bloques br×br (n, 70/br, 35/br, 4), en float32 como la etapa 1."""
    return A.astype(np.float64).reshape(len(A), NR // br, br, NC // br, br, 4).mean((2, 4)).astype(np.float32)


def _diseno_lineal(gr: np.ndarray, horas: np.ndarray, mu=None, sd=None):
    co = gr.reshape(len(gr), -1).astype(np.float64)
    if mu is None:
        mu, sd = co.mean(0), co.std(0) + 1e-9
    return np.column_stack([(co - mu) / sd, np.eye(24)[horas] * 3]), mu, sd


def ajustar_lineal(Y: np.ndarray, horas: np.ndarray, lam: float = LAM_LINEAL) -> dict:
    """B1 lineal: ridge de la gran escala 5×5 VERDADERA (más la hora) → campo de 3 km. Mismas cuentas que
    ridge_fit() de scripts/b1_final.py con todo el train."""
    Z, mu, sd = _diseno_lineal(gruesa(Y, 5), horas)
    Yf = Y.astype(np.float64).reshape(len(Y), -1)
    ym = Yf.mean(0)
    W = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (Yf - ym))
    return {"mu": mu, "sd": sd, "ym": ym, "W": W}


def lineal(coef: dict, base: np.ndarray, horas: np.ndarray) -> np.ndarray:
    """B1 lineal aplicado a la gran escala de la base (n, P, 4)."""
    Z, _, _ = _diseno_lineal(gruesa(base, 5), horas, coef["mu"], coef["sd"])
    p = (Z @ coef["W"] + coef["ym"]).reshape(-1, P, 4)
    p[..., 0] = np.clip(p[..., 0], 0, 100)
    return p.astype(np.float32)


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


def convexa_exacta(A: np.ndarray, t: np.ndarray) -> np.ndarray:
    """w ≥ 0 con Σw = 1 que resuelve A w ≈ t cuando t ES una combinación convexa de las columnas de A (salvo el
    redondeo a float32). Mínimos cuadrados con la suma fija; las piezas con peso ~0 se sacan y se vuelve a resolver."""
    k = A.shape[1]
    act = list(range(k))
    while True:
        r, otras = act[0], act[1:]
        sol = np.linalg.lstsq(A[:, otras] - A[:, [r]], t - A[:, r], rcond=None)[0] if otras else np.zeros(0)
        w = np.zeros(k); w[otras] = sol; w[r] = 1 - sol.sum()
        fuera = [i for i in act if w[i] < 1e-6]
        if not fuera or len(act) == 1:
            return w
        act.remove(min(fuera, key=lambda i: w[i]))


def recuperar_pesos(piezas: list[list[np.ndarray]], objetivos: list[np.ndarray], horas: np.ndarray, nombres: list[str]):
    """piezas[b][i]: gran escala de la pieza i con el bloque b; objetivos[b]: gran escala guardada de la mezcla."""
    pesos, res = {}, {}
    for grupo, m in (("00utc", horas == 0), ("resto", horas != 0)):
        W = np.zeros((len(nombres), 4))
        for v in range(4):
            A = np.concatenate([np.stack([p[m][..., v].ravel() for p in pz], 1) for pz in piezas]).astype(np.float64)
            t = np.concatenate([o[m][..., v].ravel() for o in objetivos]).astype(np.float64)
            W[:, v] = convexa_exacta(A, t)
            res.setdefault(grupo, []).append(float(np.abs(A @ W[:, v] - t).max()))
        pesos[grupo] = {n: W[i].tolist() for i, n in enumerate(nombres)}
    return pesos, res


def faltan(carpeta: Path) -> list[str]:
    """Archivos de motor/b1/ que faltan para correr el B1 (vacío = está completo)."""
    carpeta = Path(carpeta)
    req = [carpeta / "mezcla.json", carpeta / "lineal.npz"]
    out = [str(f.relative_to(carpeta)) for f in req if not f.is_file()]
    out += [f"redes/{n}/pesos_s*.pt" for n in REDES if not list((carpeta / "redes" / n).glob("pesos_s*.pt"))]
    return out


class MotorB1:
    def __init__(self, carpeta: Path):
        self.carpeta = Path(carpeta)
        self.mezcla = json.loads((self.carpeta / "mezcla.json").read_text(encoding="utf-8"))
        self.coef = dict(np.load(self.carpeta / "lineal.npz"))
        assert self.mezcla["iter"]["piezas"] == ITER and self.mezcla["final"]["piezas"] == FINAL

    def red(self, nombre: str, etapa1: np.ndarray, X: np.ndarray, times, static: dict, dev=None) -> np.ndarray:
        from .b1_red import predecir_red
        return predecir_red(str(self.carpeta / "redes" / nombre), gruesa(etapa1, REDES[nombre]), X, times, static, dev)

    def aplicar(self, base: np.ndarray, X: np.ndarray, times, static: dict, dev=None) -> tuple[np.ndarray, dict]:
        """base: salida del ensamble liviano (n, P, 4) para las horas `times` con su GFS X (n, 17, 13, 4).
        Devuelve (pronóstico final (n, P, 4), piezas intermedias)."""
        horas = pd.DatetimeIndex(times).hour.values
        pz = {"base": base.astype(np.float32), "b1_lineal": lineal(self.coef, base, horas)}
        for n in ("fin_r2", "fin_r2_b7"):
            pz[n] = self.red(n, pz["base"], X, times, static, dev)
        pz["iter"] = mezclar([pz[n] for n in ITER], self.mezcla["iter"]["pesos"], ITER, horas)
        for n in ("fin_it_r2", "fin_it_r2_b7"):
            pz[n] = self.red(n, pz["iter"], X, times, static, dev)
        return mezclar([pz[n] for n in FINAL], self.mezcla["final"]["pesos"], FINAL, horas), pz
