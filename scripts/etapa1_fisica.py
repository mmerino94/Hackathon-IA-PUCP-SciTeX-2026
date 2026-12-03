"""Lote del 28 nov (propuestas de Terra, Hydrogen y Opus): etapa 1 con canales físicos, pérdida alineada y cabezas
auxiliares. Fase 1: solo la gran escala, 3 cortes × 3 semillas, comparada con la red de A' (misma configuración).

  f_base    la red de A' reimplementada aquí (control: debe dar lo mismo que e1_base del 27 nov)
  f_alin    pérdida alineada con la final (Opus): pesos por variable √f (1.12, 0.99, 0.94, 0.95) y peso 0 a las 00 UTC
  f_fis     + canales físicos del GFS en el tronco 17×13, en t−3, t y t+3 (Hydrogen, Terra): ∂T/∂x, ∂T/∂y,
            divergencia, vorticidad, deformación (2), rapidez, advección de T y déficit de presión de vapor
  f_rel     + canales viento × relieve en las cabezas de bloque, en t−3, t y t+3 (Opus): media de w_oro = U·∂z/∂x +
            V·∂z/∂y con el DEM de 3 km, media de |w_oro| y el viento a lo largo y a través del eje del relieve del bloque
  f_aux     + cabezas auxiliares solo en el entrenamiento (Hydrogen, Terra): bloques de 5×5 desplazados 2 píxeles
            y bloques sinópticos de 14×7 píxeles (malla 5×5); peso 0.3
  f_todo    todo lo anterior
  f_viento  especialista en viento (Terra): todo lo anterior salvo la pérdida alineada, entrenando solo U y V

No toca src/hackathon/etapa1_red.py (la red de la app). Usa el entrenamiento y la evaluación de
scripts/etapa1_busqueda.py, reemplazando Datos, entrenar y predecir de run_etapa1 solo en este proceso.

  GPU:    python scripts/etapa1_fisica.py --nombres f_fis --seeds 0 1 2
  prueba: python scripts/etapa1_fisica.py --prueba        (formas y una época corta, en CPU)
"""
import argparse
import copy
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import run_etapa1 as e1
from hackathon.data import ARTIFACTS, NC, NR, OFICIAL, interp_matrix, load
from hackathon.nn import FiLMRes, get_device

BASE = {"width": 96, "dropout": 0.25, "wd": 0.01, "epochs": 40, "ruido_x": 0.2}
H_EXT = {"fis": True, "fis_ext": True, "ruido_fis": 0.0}
GRUPOS = {"cin": [2, 3, 4, 5, 6], "ter": [0, 1, 13], "hum": [8, 9, 10, 11], "adv": [7, 12]}
M_BASE = {**BASE, **H_EXT, "ruido_suave": 3.0}
VARIANTES = {
    "f_base": BASE,
    "f_alin": {**BASE, "alin": True, "sin00": True},
    "f_fis": {**BASE, "fis": True},
    "f_rel": {**BASE, "rel": True},
    "f_aux": {**BASE, "aux": True},
    "f_todo": {**BASE, "alin": True, "sin00": True, "fis": True, "rel": True, "aux": True},
    "f_viento": {**BASE, "sin00": True, "fis": True, "rel": True, "aux": True, "pesos_var": [0, 0, 1, 1]},
    # ronda 2 (alrededor de f_fis, la única que mejoró): más canales, más horas, 00 UTC, ruido de los canales, auxiliares
    "g_ext": {**BASE, "fis": True, "fis_ext": True},
    "g_l5": {**BASE, "fis": True, "fis_lags": [-6, -3, 0, 3, 6]},
    "g_00": {**BASE, "fis": True, "fis00": True},
    "g_aux": {**BASE, "fis": True, "aux": True},
    "g_r0": {**BASE, "fis": True, "ruido_fis": 0.0},
    "g_r05": {**BASE, "fis": True, "ruido_fis": 0.5},
    "g_s3_7": {**BASE, "fis": True},                       # f_fis con las semillas 3-7 (→ 8 semillas)
    "g_ext_l5_00": {**BASE, "fis": True, "fis_ext": True, "fis_lags": [-6, -3, 0, 3, 6], "fis00": True},
    # ronda 3: lo que sumó en la ronda 2 (canales extra + sin ruido en los canales físicos)
    "h_ext_r0": {**BASE, "fis": True, "fis_ext": True, "ruido_fis": 0.0},
    # ronda 4: hiperparámetros alrededor de h_ext_r0 (la entrada cambió; el óptimo de A' puede no ser el mismo)
    "i_d35": {**BASE, "fis": True, "fis_ext": True, "ruido_fis": 0.0, "dropout": 0.35},
    "i_rx3": {**BASE, "fis": True, "fis_ext": True, "ruido_fis": 0.0, "ruido_x": 0.3},
    "i_rx1": {**BASE, "fis": True, "fis_ext": True, "ruido_fis": 0.0, "ruido_x": 0.1},
    "i_e60": {**BASE, "fis": True, "fis_ext": True, "ruido_fis": 0.0, "epochs": 60},
    "i_w128": {**BASE, "fis": True, "fis_ext": True, "ruido_fis": 0.0, "width": 128},
    "i_wd03": {**BASE, "fis": True, "fis_ext": True, "ruido_fis": 0.0, "wd": 0.03},
    "j_rx1_wd03": {**BASE, "fis": True, "fis_ext": True, "ruido_fis": 0.0, "ruido_x": 0.1, "wd": 0.03},
    # ronda 6 (5 semillas): ruido espacialmente suave en los canales crudos y ablación por grupos de canales físicos.
    # Índices de canales_gfs: 0 ∂T/∂x, 1 ∂T/∂y, 2 div, 3 vort, 4-5 deformación, 6 rapidez, 7 advección de T, 8 déficit de
    # presión de vapor, 9 ∂RH/∂x, 10 ∂RH/∂y, 11 e, 12 advección de e, 13 ∇²T
    "k_ref5": {**BASE, **H_EXT},
    "k_rx0": {**BASE, **H_EXT, "ruido_x": 0.0},
    "k_suave15": {**BASE, **H_EXT, "ruido_suave": 1.5},
    "k_suave3": {**BASE, **H_EXT, "ruido_suave": 3.0},
    "k_suave3_r4": {**BASE, **H_EXT, "ruido_suave": 3.0, "ruido_x": 0.4},
    **{f"k_sin_{g}": {**BASE, **H_EXT, "fis_canales": [i for i in range(14) if i not in idx]} for g, idx in GRUPOS.items()},
    **{f"k_solo_{g}": {**BASE, **H_EXT, "fis_canales": idx} for g, idx in GRUPOS.items()},
    # ronda 7 (29 nov): propuestas de los expertos sobre la configuración de A''' (canales físicos + ruido suave σ = 3)
    "m_ref": M_BASE,
    "m_anom": {**M_BASE, "fis_anom": True},
    "m_akcrudo": {**M_BASE, "extras": ["akcrudo"]},
    "m_inc00": {**M_BASE, "extras": ["inc00"]},
    "m_sesgo": {**M_BASE, "sesgo": True},
    "m_fat": {**M_BASE, "extras": ["fat"]},
    "m_euler": {**M_BASE, "extras": ["euler"]},
    "m_helm": {**M_BASE, "extras": ["helm"]},
    "m_reg": {**M_BASE, "regimen": True},
    "m_corr": {**M_BASE, "extras": ["corr"]},
    "m_ow": {**M_BASE, "extras": ["ow"]},
    "m_2esc": {**M_BASE, "extras": ["2esc"]},
    "m_rtemp": {**M_BASE, "ruido_rho": 0.7},
    "m_tta": {**M_BASE, "tta": 0.15},
    "m_geo": {**M_BASE, "extras": ["geo"]},
    # ronda 8 (29 nov): confirmación con semillas nuevas (10-14) de la estandarización por celda y hora
    "c_ref": M_BASE,
    "c_anom": {**M_BASE, "fis_anom": True},
    "c_anom_v": {**M_BASE, "fis_anom": True, "fis_anom_idx": [2, 3, 4, 5, 6]},   # solo los cinemáticos del viento
    # ronda 9 (27 nov): en el test (jul-ago) los canales de humedad por celda y hora se salen de rango (e: media -1.48,
    # 3.8 % fuera de ±3; scripts/diag_desplazamiento.py). Versiones sin humedad por celda y hora (humedad global)
    "c_anom_sh": {**M_BASE, "fis_anom": True, "fis_anom_idx": [0, 1, 2, 3, 4, 5, 6, 7, 13]},
    "c_anom_sh2": {**M_BASE, "fis_anom": True, "fis_anom_idx": [0, 1, 2, 3, 4, 5]},   # sin humedad, rapidez ni advección
    # ronda 10 (28 nov, meta 0.53): peso por antigüedad en la pérdida, w = exp(−edad/τ) con la edad en días respecto de la
    # última fila de entrenamiento (scripts/diag_reciente.py: en modelos lineales τ = 60 suma +0.0037 en la gran escala)
    **{f"r5_t{t}": {**M_BASE, "fis_anom": True, "fis_anom_idx": [0, 1, 2, 3, 4, 5], "rec_tau": float(t)} for t in (30, 45, 60, 90)},
    **{f"r3_t{t}": {**M_BASE, "rec_tau": float(t)} for t in (45, 60, 90)},
    # ronda 5 (28 nov, Fable B.1): la etapa 1 predice además la media de la mitad alta y la mitad baja (por el DEM) de cada
    # bloque de 15 km (oráculo del B1 lineal: 0.7128 → 0.7470; scripts/diag_ronda5.py)
    "bnd5": {**M_BASE, "fis_anom": True, "fis_anom_idx": [0, 1, 2, 3, 4, 5], "bandas": True},
    "bnd3": {**M_BASE, "bandas": True},
    # + contrastes lineales este-oeste y norte-sur dentro de cada bloque de 15 km (Terra, MWR); oráculo del B1 lineal con
    # bandas + contrastes verdaderos: 0.7778 (scripts/diag_estados.py)
    "bm5": {**M_BASE, "fis_anom": True, "fis_anom_idx": [0, 1, 2, 3, 4, 5], "bandas": True, "momentos": True},
    "bm3": {**M_BASE, "bandas": True, "momentos": True},
    # + terciles de altura (3) y 2 alturas × 2 laderas este/oeste (4) como tareas auxiliares (oráculos 0.762 y 0.771)
    "bmx5": {**M_BASE, "fis_anom": True, "fis_anom_idx": [0, 1, 2, 3, 4, 5], "bandas": True, "momentos": True,
             "terciles": True, "laderas": True},
    "bmx3": {**M_BASE, "bandas": True, "momentos": True, "terciles": True, "laderas": True},
    # TAS-L (Terra B3, ronda 5): además de la pérdida gruesa, la del campo de 3 km que da el B1 lineal de bandas CONGELADO
    # (ridge λ = 100 con bandas verdaderas del train del corte) aplicado a las bandas predichas; peso tas
    "bmt5": {**M_BASE, "fis_anom": True, "fis_anom_idx": [0, 1, 2, 3, 4, 5], "bandas": True, "momentos": True, "tas": 0.25},
    "bmt3": {**M_BASE, "bandas": True, "momentos": True, "tas": 0.25},
    # ronda 6 (Terra VCS): + contraste valle/ladera D_V de cada bloque de 15 km (pesos suaves por índice de depresión;
    # oráculo del B1 lineal bandas + D_V 0.7553 contra 0.7470 de bandas, scripts/diag_ronda6.py)
    "bmv5": {**M_BASE, "fis_anom": True, "fis_anom_idx": [0, 1, 2, 3, 4, 5], "bandas": True, "momentos": True, "valle": True},
    "bmv3": {**M_BASE, "bandas": True, "momentos": True, "valle": True},
    # ronda 11 (28 nov, noche): «más datos sin más datos» y geometría solar, sobre bm5 (control q_ref, mismas semillas)
    #   q_ts   objetivos suavizados en el tiempo: anomalía (respecto de la media por celda y hora) promediada en t−1, t, t+1
    #   q_mix  mixup entre ejemplos de la misma hora UTC (λ ~ Beta(0.4, 0.4), en la mitad de los lotes)
    #   q_bag  cada semilla entrena con un remuestreo de DÍAS con reemplazo (bagging por bloques de un día)
    #   q_ev   las horas que evalúa Kaggle (00, 03, …, 21 UTC) pesan 3 veces en la pérdida
    #   q_sol  geometría solar exacta (cenit, insolación, horas desde la salida y la puesta, declinación) en el FiLM
    "q_ref": {**M_BASE, "fis_anom": True, "fis_anom_idx": [0, 1, 2, 3, 4, 5], "bandas": True, "momentos": True},
    # ronda 12 (28 nov, tarde): en el público, la familia por celda y hora (A5) no traslada lo que gana en CV (mitad A5 sola
    # 0.52286 contra 0.52486 de la mitad global, con +0.005 de CV a su favor). Hipótesis: la climatología fija de feb–jun queda
    # corrida en jul–ago. Aquí la media por celda y hora sale de los N días ANTERIORES del propio GFS (sin etiquetas), contraída
    # hacia la fija con a = n/(n + 3); σ' fijo del train. Mismo cálculo en train, validación, test y producto.
    "bmw5": {**M_BASE, "fis_anom": True, "fis_anom_idx": [0, 1, 2, 3, 4, 5], "bandas": True, "momentos": True, "anom_movil": 21},
    # ronda 13 (28 nov, noche): la familia global (bm3) es la que traslada al público (~85 %); peso ×3 a las horas evaluadas
    "bm3_ev": {**M_BASE, "bandas": True, "momentos": True, "peso_eval": 3.0},
    # 29 nov (noche), tercera familia: como bmv5 (A5), pero los 6 canales cinemáticos se estandarizan por HORA del día, con
    # μ y σ comunes a todas las celdas (ni global como la familia A3, ni por celda y hora como A5)
    "bmvh": {**M_BASE, "fis_anom": True, "fis_anom_idx": [0, 1, 2, 3, 4, 5], "fis_anom_modo": "hora", "bandas": True,
             "momentos": True, "valle": True},
    # 1 dic (ronda 8, Hydrogen P3): familia «por escena». Los canales físicos se estandarizan dentro de cada instante (media
    # y desvío espaciales de la escena 17 × 13): bmve = solo los 6 cinemáticos (como A4 y A5); bmve14 = los 14 (su propuesta).
    # Control con las mismas semillas: bmv3 (la receta de la familia global).
    "bmve": {**M_BASE, "fis_anom": True, "fis_anom_idx": [0, 1, 2, 3, 4, 5], "fis_anom_modo": "escena", "bandas": True,
             "momentos": True, "valle": True},
    "bmve14": {**M_BASE, "fis_anom": True, "fis_anom_modo": "escena", "bandas": True, "momentos": True, "valle": True},
    "bmve_ref": {**M_BASE, "bandas": True, "momentos": True, "valle": True},   # = bmv3, control pareado del cribado
    # 1 dic (ronda 8, Fable 1.5): curva de aprendizaje de la familia global (bmv3) con el 50 % y el 75 % de los días de
    # entrenamiento; dos sorteos (a, b). Las épocas suben en proporción para dar el mismo número de pasos que con el 100 %.
    **{f"lc{int(f * 100)}{t}": {**M_BASE, "bandas": True, "momentos": True, "valle": True, "frac_dias": f, "frac_sorteo": i,
                                "epochs": int(round(40 / f))} for f in (0.5, 0.75) for i, t in enumerate("ab")},
    "q_ts": {**M_BASE, "fis_anom": True, "fis_anom_idx": [0, 1, 2, 3, 4, 5], "bandas": True, "momentos": True, "suav_t": True},
    "q_mix": {**M_BASE, "fis_anom": True, "fis_anom_idx": [0, 1, 2, 3, 4, 5], "bandas": True, "momentos": True, "mixup": 0.4},
    "q_bag": {**M_BASE, "fis_anom": True, "fis_anom_idx": [0, 1, 2, 3, 4, 5], "bandas": True, "momentos": True, "bag": True},
    "q_ev": {**M_BASE, "fis_anom": True, "fis_anom_idx": [0, 1, 2, 3, 4, 5], "bandas": True, "momentos": True, "peso_eval": 3.0},
    "q_sol": {**M_BASE, "fis_anom": True, "fis_anom_idx": [0, 1, 2, 3, 4, 5], "bandas": True, "momentos": True, "solar": True},
    "r5_ref": {**M_BASE, "fis_anom": True, "fis_anom_idx": [0, 1, 2, 3, 4, 5]},   # controles con las mismas semillas
    "r3_ref": M_BASE,
}
OUT = os.path.join(ARTIFACTS, "models", "_e1fis")
W_ALIN = [1.12, 0.992, 0.938, 0.950]
LAGS_REL = (-3, 0, 3)
# mallas: clave → (fila0, col0, alto del bloque, ancho del bloque, filas, columnas) sobre la grilla WRF 70×35
MALLAS = {5: (0, 0, 5, 5, 14, 7), 7: (0, 0, 7, 7, 10, 5)}
MALLAS_AUX = {"s5": (2, 2, 5, 5, 13, 6), "g": (0, 0, 14, 7, 5, 5)}
# bandas de altura (ronda 5): ("banda", lado del bloque, True = píxeles sobre la mediana del DEM del bloque)
MALLAS_BANDAS = {"a5": ("banda", 5, True), "b5": ("banda", 5, False)}
# contrastes lineales dentro de cada bloque (base ortonormal de suma cero): x = este-oeste, y = norte-sur
MALLAS_MOM = {"x5": ("mom", 5, "x"), "y5": ("mom", 5, "y")}
# grupos dentro de cada bloque de 15 km: terciles de altura y 2 alturas × 2 laderas (cara este / oeste según ∂z/∂x)
MALLAS_TERC = {f"t{i}": ("grupo", 5, "terc", i) for i in range(3)}
MALLAS_LAD = {f"l{i}": ("grupo", 5, "lad", i) for i in range(4)}
MALLAS_VALLE = {"v5": ("valle", 5)}
EXTRA_PRIN = {**MALLAS_BANDAS, **MALLAS_MOM, **MALLAS_TERC, **MALLAS_LAD, **MALLAS_VALLE}


def matriz_valle(dem, b=5, sig=2.0, piso=50.0, suav=0.5):
    """(n_bloques, 70·35): contraste D_V = media ponderada del valle − media ponderada de la ladera en cada bloque b×b.
    v = (G_σ·z − z)/(escala local + piso); pesos w_V = sigmoid((v − mediana del bloque)/suav), w_R = 1 − w_V (Terra VCS)."""
    from scipy.ndimage import gaussian_filter, uniform_filter
    dep = gaussian_filter(dem, sig, mode="reflect") - dem
    esc = np.sqrt(np.maximum(uniform_filter(dem ** 2, 9, mode="reflect") - uniform_filter(dem, 9, mode="reflect") ** 2, 0))
    v = (dep / (esc + piso)).ravel(); nr, nc = dem.shape; idx = np.arange(nr * nc).reshape(nr, nc)
    Pm = np.zeros(((nr // b) * (nc // b), nr * nc))
    for j in range(nr // b):
        for i in range(nc // b):
            px = idx[j * b:(j + 1) * b, i * b:(i + 1) * b].ravel(); vb = v[px]
            a = 1 / (1 + np.exp(-(vb - np.median(vb)) / suav))
            Pm[j * (nc // b) + i, px] = a / a.sum() - (1 - a) / (1 - a).sum()
    return Pm


def matriz_grupo(dem, b, tipo, k):
    """(n_bloques, 70·35): media de un grupo de píxeles de cada bloque b×b (si el grupo queda vacío, media del bloque)."""
    nr, nc = dem.shape; Pm = np.zeros(((nr // b) * (nc // b), nr * nc)); idx = np.arange(nr * nc).reshape(nr, nc)
    gx = np.gradient(dem, axis=1)
    for j in range(nr // b):
        for i in range(nc // b):
            z = dem[j * b:(j + 1) * b, i * b:(i + 1) * b]; g = gx[j * b:(j + 1) * b, i * b:(i + 1) * b]
            if tipo == "terc":
                q1, q2 = np.quantile(z, 1 / 3), np.quantile(z, 2 / 3)
                sel = [z <= q1, (z > q1) & (z <= q2), z > q2][k]
            else:
                alta = z >= np.median(z)
                sel = [alta & (g >= 0), alta & (g < 0), ~alta & (g >= 0), ~alta & (g < 0)][k]
            if not sel.any():
                sel = np.ones_like(z, bool)
            px = idx[j * b:(j + 1) * b, i * b:(i + 1) * b][sel]
            Pm[j * (nc // b) + i, px] = 1.0 / len(px)
    return Pm


def matriz_momento(b, eje, nr=70, nc=35):
    """(n_bloques, nr·nc): contraste lineal normalizado dentro de cada bloque b×b (fila 0 = sur)."""
    ii, jj = np.meshgrid(np.arange(b) - (b - 1) / 2, np.arange(b) - (b - 1) / 2, indexing="ij")
    w = (jj if eje == "x" else ii); w = w / np.sqrt((w ** 2).sum())
    Pm = np.zeros(((nr // b) * (nc // b), nr * nc)); idx = np.arange(nr * nc).reshape(nr, nc)
    for j in range(nr // b):
        for i in range(nc // b):
            Pm[j * (nc // b) + i, idx[j * b:(j + 1) * b, i * b:(i + 1) * b].ravel()] = w.ravel()
    return Pm


def matriz_banda(dem, b, alta):
    """(n_bloques, 70·35): media de los píxeles de cada bloque b×b sobre (alta) o bajo la mediana de su altura."""
    nr, nc = dem.shape; Pm = np.zeros(((nr // b) * (nc // b), nr * nc)); idx = np.arange(nr * nc).reshape(nr, nc)
    for j in range(nr // b):
        for i in range(nc // b):
            z = dem[j * b:(j + 1) * b, i * b:(i + 1) * b]; sel = z >= np.median(z); sel = sel if alta else ~sel
            px = idx[j * b:(j + 1) * b, i * b:(i + 1) * b][sel]
            Pm[j * (nc // b) + i, px] = 1.0 / len(px)
    return Pm


def forma_malla(m):
    return (NR // m[1], NC // m[1]) if m[0] in ("banda", "mom", "grupo", "valle") else (m[4], m[5])
PRINCIPALES = (5, 7)


def recorte(A, m):
    """A (..., 70, 35) → (..., filas, alto, columnas, ancho) del recorte de la malla m."""
    r0, c0, bh, bw, gr, gc = m
    return A[..., r0:r0 + gr * bh, c0:c0 + gc * bw].reshape(*A.shape[:-2], gr, bh, gc, bw)


def media_malla(A, m):
    """A (n, 70, 35, ...) → (n, filas, columnas, ...): medias de bloque."""
    A = np.moveaxis(A, (1, 2), (-2, -1))
    out = recorte(A, m).mean((-3, -1))
    return np.moveaxis(out, (-2, -1), (1, 2))


def es_hpa(T):
    tc = T - 273.15
    return 6.112 * np.exp(17.67 * tc / (tc + 243.5))


def canales_gfs(X, glat, glon, ext=False):
    """X (n, 17, 13, 4) físico [RH, T, U, V] → (n, 9 o 14, 17, 13): derivadas en metros (y al norte, x al este)."""
    rh, T, U, V = (X[..., i] for i in range(4))
    ym = glat * 111e3; xm = glon * 111e3; cl = np.cos(np.deg2rad(glat))[None, :, None]
    dy = lambda F: np.gradient(F, ym, axis=1)
    dx = lambda F: np.gradient(F, xm, axis=2) / cl
    tx, ty, ux, uy, vx, vy = dx(T), dy(T), dx(U), dy(U), dx(V), dy(V)
    es = es_hpa(T); e = np.clip(rh, 0, 100) / 100 * es
    c = [tx, ty, ux + vy, vx - uy, ux - vy, vx + uy, np.hypot(U, V), -(U * tx + V * ty), es - e]
    if ext:   # gradiente de RH, presión de vapor, advección de humedad y laplaciano de T
        ex, ey = dx(e), dy(e)
        c += [dx(rh), dy(rh), e, -(U * ex + V * ey), dx(tx) + dy(ty)]
    return np.stack(c, 1)


def canales_relieve(Ui, Vi, gx, gy, m):
    """Ui, Vi (n, 70, 35) viento del GFS interpolado; gx, gy (70, 35) pendiente del DEM → (n, 4, filas, columnas)."""
    gxc, gyc = recorte(gx, m), recorte(gy, m)
    jxx, jyy, jxy = (gxc * gxc).mean((1, 3)), (gyc * gyc).mean((1, 3)), (gxc * gyc).mean((1, 3))
    th = 0.5 * np.arctan2(2 * jxy, jxx - jyy) + np.pi / 2          # eje del valle (perpendicular a la pendiente media)
    c, s = np.cos(th)[None, :, None, :, None], np.sin(th)[None, :, None, :, None]
    U, V = recorte(Ui, m), recorte(Vi, m)
    w = U * gxc[None] + V * gyc[None]
    return np.stack([w.mean((2, 4)), np.abs(w).mean((2, 4)), (U * c + V * s).mean((2, 4)), (-U * s + V * c).mean((2, 4))], 1)


# ---------------------------------------------------------------------------------------------------------------------
# Ronda 7 (29 nov): propuestas de Opus, Hydrogen y Terra (PROPUESTA_*_29NOV.md). Grupos de canales extra (sin ruido)
def _derivadas(glat, glon):
    ym = glat * 111e3; xm = glon * 111e3; cl = np.cos(np.deg2rad(glat))[None, :, None]
    return (lambda F: np.gradient(F, xm, axis=2) / cl), (lambda F: np.gradient(F, ym, axis=1))


def _estd_global(F, ntr, tope=6.0):
    mu = F[:ntr].mean((0, 2, 3), keepdims=True); sd = F[:ntr].std((0, 2, 3), keepdims=True)
    return np.clip((F - mu) / np.where(sd > 1e-9, sd, 1.0), -tope, tope)


def estd_celda_hora(F, horas, ntr, mezcla=0.5, centrar=True, tope=5.0):
    """(Opus 1a, Terra AK) estandarización por canal, celda y hora del día con el train; σ contraído hacia el promedio
    de las celdas: σ' = √(mezcla·σ² + (1 − mezcla)·σ̄²)."""
    out = np.empty_like(F); Ftr, htr = F[:ntr], horas[:ntr]
    mu_g = Ftr.mean((0, 2, 3), keepdims=True)[0]; sd_g = Ftr.std((0, 2, 3), keepdims=True)[0] + 1e-9
    for h in range(24):
        m, mt = horas == h, htr == h
        if not m.any():
            continue
        if mt.sum() < 5:
            out[m] = np.clip((F[m] - (mu_g if centrar else 0)) / sd_g, -tope, tope); continue
        mu = Ftr[mt].mean(0) if centrar else 0.0
        s2 = Ftr[mt].var(0) if centrar else (Ftr[mt] ** 2).mean(0)
        sg = np.maximum(np.sqrt(mezcla * s2 + (1 - mezcla) * s2.mean((1, 2), keepdims=True)), 1e-6)
        out[m] = np.clip((F[m] - mu) / sg, -tope, tope)
    return out


def estd_hora(F, horas, ntr, tope=5.0):
    """29 nov (tercera familia): estandarización por canal y hora del día con el train; μ y σ comunes a todas las celdas."""
    out = np.empty_like(F); Ftr, htr = F[:ntr], horas[:ntr]
    mu_g = Ftr.mean((0, 2, 3), keepdims=True)[0]; sd_g = Ftr.std((0, 2, 3), keepdims=True)[0] + 1e-9
    for h in range(24):
        m, mt = horas == h, htr == h
        if not m.any():
            continue
        if mt.sum() < 5:
            out[m] = np.clip((F[m] - mu_g) / sd_g, -tope, tope); continue
        mu = Ftr[mt].mean((0, 2, 3), keepdims=True)[0]; sd = Ftr[mt].std((0, 2, 3), keepdims=True)[0] + 1e-9
        out[m] = np.clip((F[m] - mu) / sd, -tope, tope)
    return out


def estd_escena(F, tope=5.0):
    """1 dic (Hydrogen P3, ronda 7): estandarización por canal DENTRO de cada instante: se resta la media espacial de la
    escena (17 × 13) y se divide por su desvío espacial. No usa ninguna estadística del train: deriva estacional nula."""
    mu = F.mean((2, 3), keepdims=True); sd = F.std((2, 3), keepdims=True)
    return np.clip((F - mu) / np.where(sd > 1e-9, sd, 1.0), -tope, tope)


def estd_celda_hora_movil(F, times, ntr, N=21, k=3.0, mezcla=0.5, tope=5.0):
    """Como estd_celda_hora, pero la media por celda y hora sale de los N días calendario ANTERIORES (misma hora UTC, solo
    el GFS, sin el día actual), contraída hacia la climatología fija del train con a = n/(n + k). σ' fijo del train."""
    out = np.empty_like(F); horas = times.hour.values; htr = horas[:ntr]; Ftr = F[:ntr]
    dia = ((times.normalize() - times[0].normalize()) / np.timedelta64(1, "D")).values.astype(np.int64)
    mu_g = Ftr.mean((0, 2, 3), keepdims=True)[0]; sd_g = Ftr.std((0, 2, 3), keepdims=True)[0] + 1e-9
    for h in range(24):
        m = np.where(horas == h)[0]; mt = htr == h
        if not len(m):
            continue
        if mt.sum() < 5:
            out[m] = np.clip((F[m] - mu_g) / sd_g, -tope, tope); continue
        mu0 = Ftr[mt].mean(0); s2 = Ftr[mt].var(0)
        sg = np.maximum(np.sqrt(mezcla * s2 + (1 - mezcla) * s2.mean((1, 2), keepdims=True)), 1e-6)
        orden = m[np.argsort(dia[m], kind="stable")]; dh = dia[orden]; Fh = F[orden].astype(np.float64)
        cs = np.concatenate([np.zeros((1,) + Fh.shape[1:]), np.cumsum(Fh, 0)])
        lo = np.searchsorted(dh, dh - N, side="left"); hi = np.searchsorted(dh, dh, side="left")   # días [d − N, d − 1]
        n = (hi - lo).astype(np.float64)
        suma = cs[hi] - cs[lo]; mu_v = suma / np.maximum(n, 1)[:, None, None, None]
        a = (n / (n + k))[:, None, None, None]
        mu = (1 - a) * mu0[None] + a * mu_v
        out[orden] = np.clip((F[orden] - mu) / sg[None], -tope, tope)
    return out


def canales_fat(X, lag3, glat, glon, euler=False, tau=3 * 3600.0):
    """(Hydrogen P1, Terra FAT1) innovación a lo largo de la retro-trayectoria de 3 h con el viento del GFS:
    φ(t, p) − φ(t−3, p − V̄·τ), φ ∈ {T, e, U, V, div, vort}, más desplazamiento (filas, columnas) y máscara de validez.
    euler=True: control con desplazamiento cero (tendencia euleriana en el mismo punto)."""
    dx, dy = _derivadas(glat, glon)
    rh, T, U, V = (X[..., i] for i in range(4))
    e = np.clip(rh, 0, 100) / 100 * es_hpa(T)
    campos = np.stack([T, e, U, V, dx(U) + dy(V), dx(V) - dy(U)], 1)                  # (n, 6, 17, 13)
    n, _, H, W = campos.shape
    rr, cc = np.meshgrid(np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing="ij")
    if euler:
        r_up = np.broadcast_to(rr, (n, H, W)).copy(); c_up = np.broadcast_to(cc, (n, H, W)).copy()
    else:
        Ub, Vb = 0.5 * (U + U[lag3]), 0.5 * (V + V[lag3])
        m_fila = (glat[1] - glat[0]) * 111e3                                          # metros hacia el norte por fila
        m_col = ((glon[1] - glon[0]) * 111e3 * np.cos(np.deg2rad(glat)))[None, :, None]
        r_up = rr + (-Vb * tau) / m_fila; c_up = cc + (-Ub * tau) / m_col
    ok = (r_up >= 0) & (r_up <= H - 1) & (c_up >= 0) & (c_up <= W - 1)
    r_up, c_up = np.clip(r_up, 0, H - 1), np.clip(c_up, 0, W - 1)
    r0 = np.clip(np.floor(r_up).astype(int), 0, H - 2); c0 = np.clip(np.floor(c_up).astype(int), 0, W - 2)
    fr, fc = r_up - r0, c_up - c0; ti = np.arange(n)[:, None, None]
    pasado = campos[lag3]
    def muestra(A):
        return ((1 - fr) * (1 - fc) * A[ti, r0, c0] + (1 - fr) * fc * A[ti, r0, c0 + 1]
                + fr * (1 - fc) * A[ti, r0 + 1, c0] + fr * fc * A[ti, r0 + 1, c0 + 1])
    arriba = np.stack([muestra(pasado[:, j]) for j in range(campos.shape[1])], 1)
    return np.concatenate([campos - arriba, np.stack([r_up - rr, c_up - cc], 1), ok[:, None].astype(np.float64)], 1)


def canales_helmholtz(X, glat, glon):
    """(Opus 3a) viento rotacional y divergente: ∇²χ = div, ∇²ψ = vort con χ = ψ = 0 en el borde (operador fijo)."""
    dx, dy = _derivadas(glat, glon)
    U, V = X[..., 2], X[..., 3]; H, W = U.shape[1:]
    dyv = abs(glat[1] - glat[0]) * 111e3; dxv = abs(glon[1] - glon[0]) * 111e3 * np.cos(np.deg2rad(glat.mean()))
    idx = -np.ones((H, W), int); idx[1:-1, 1:-1] = np.arange((H - 2) * (W - 2)).reshape(H - 2, W - 2)
    A = np.zeros(((H - 2) * (W - 2),) * 2)
    for j in range(1, H - 1):
        for i in range(1, W - 1):
            k = idx[j, i]; A[k, k] = -2 / dxv ** 2 - 2 / dyv ** 2
            for jj, ii, w in ((j, i - 1, 1 / dxv ** 2), (j, i + 1, 1 / dxv ** 2), (j - 1, i, 1 / dyv ** 2), (j + 1, i, 1 / dyv ** 2)):
                if idx[jj, ii] >= 0:
                    A[k, idx[jj, ii]] = w
    Ai = np.linalg.inv(A)
    def poisson(f):
        p_ = np.zeros_like(f); p_[:, 1:-1, 1:-1] = (f[:, 1:-1, 1:-1].reshape(len(f), -1) @ Ai.T).reshape(len(f), H - 2, W - 2)
        return p_
    chi, psi = poisson(dx(U) + dy(V)), poisson(dx(V) - dy(U))
    return np.stack([-dy(psi), dx(psi), dx(chi), dy(chi)], 1)


def canales_corriente(X, glat, glon):
    """(Hydrogen P1b) coordenadas naturales: aceleración a lo largo del flujo, cizalla transversal y curvatura."""
    dx, dy = _derivadas(glat, glon)
    U, V = X[..., 2], X[..., 3]; sp = np.sqrt(U * U + V * V + 1e-6)
    sx, sy = U / sp, V / sp; nx, ny = -sy, sx
    gx, gy = dx(sp), dy(sp); ux, uy, vx, vy = dx(U), dy(U), dx(V), dy(V)
    curv = (U * U * vx - V * V * uy + U * V * (vy - ux)) / (U * U + V * V + 0.5) ** 1.5
    return np.stack([sx * gx + sy * gy, nx * gx + ny * gy, curv], 1)


def construir_grupo(nombre, X, d, horas, ntr, lag_np, i0_np, D):
    """Devuelve (canales estandarizados (n, C, 17, 13), horas relativas en que entran)."""
    L3 = [-3, 0, 3]
    if nombre == "akcrudo":        # (Terra AK1, Opus 1a-suma) anomalías por celda y hora: 4 crudas + 4 cinemáticas
        base = np.concatenate([X.transpose(0, 3, 1, 2), canales_gfs(X, d.glat, d.glon)[:, 2:6]], 1)
        return estd_celda_hora(base, horas, ntr), L3
    if nombre == "inc00":          # (Opus 1b) incrementos desde las 00 UTC del día: 4 crudas + 5 cinemáticas, solo en t
        base = np.concatenate([X.transpose(0, 3, 1, 2), canales_gfs(X, d.glat, d.glon)[:, 2:7]], 1)
        dlt = base - base[i0_np]; out = np.zeros_like(dlt)
        for h in range(24):
            m, mt = horas == h, (horas == h) & (np.arange(len(horas)) < ntr)
            if not m.any():
                continue
            s_ = np.sqrt((dlt[mt] ** 2).mean((0, 2, 3), keepdims=True))[0] if mt.any() else np.ones((dlt.shape[1], 1, 1))
            out[m] = np.clip(dlt[m] / np.where(s_ > 1e-9, s_, 1.0), -6, 6)
        return out, [0]
    if nombre in ("fat", "euler"):  # (Hydrogen P1, Terra FAT1) y su control euleriano, solo en t
        return _estd_global(canales_fat(X, lag_np[-3], d.glat, d.glon, euler=(nombre == "euler")), ntr), [0]
    if nombre == "helm":
        return _estd_global(canales_helmholtz(X, d.glat, d.glon), ntr), L3
    if nombre == "corr":
        return _estd_global(canales_corriente(X, d.glat, d.glon), ntr), L3
    if nombre == "ow":             # Okubo-Weiss = deformación² − vorticidad²
        k = canales_gfs(X, d.glat, d.glon)
        return _estd_global((k[:, 4] ** 2 + k[:, 5] ** 2 - k[:, 3] ** 2)[:, None], ntr), L3
    if nombre == "2esc":           # cinemáticos del viento suavizado (σ = 1 celda)
        from scipy.ndimage import gaussian_filter
        Xs = X.copy()
        for v in (2, 3):
            Xs[..., v] = gaussian_filter(X[..., v], sigma=(0, 1, 1), mode="nearest")
        return _estd_global(canales_gfs(Xs, d.glat, d.glon)[:, 2:6], ntr), L3
    if nombre == "geo":            # (Hydrogen P2b) huella del dominio WRF en la grilla GFS y T media a las 12 UTC del train
        f5 = D.M[5].sum(0).cpu().numpy().reshape(17, 13); f7 = D.M[7].sum(0).cpu().numpy().reshape(17, 13)
        t12 = X[:ntr][horas[:ntr] == 12][..., 1].mean(0)
        st_ = np.stack([f5, f7, t12]); st_ = (st_ - st_.mean((1, 2), keepdims=True)) / (st_.std((1, 2), keepdims=True) + 1e-9)
        return np.broadcast_to(st_[None], (len(X),) + st_.shape).astype(np.float32), [0]
    raise ValueError(nombre)


def solar(times, lat=-9.3, lon=-77.6):
    """Escalares solares por hora (cielo despejado, sin relieve): cos del cenit, insolación, insolación acumulada en el
    día, horas desde la salida y desde la puesta del sol, y seno de la declinación. Solo dependen de la fecha y la hora."""
    doy = times.dayofyear.values; hutc = times.hour.values.astype(float)
    decl = np.deg2rad(23.44) * np.sin(2 * np.pi * (284 + doy) / 365); phi = np.deg2rad(lat)
    cosz = lambda h_utc: np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.cos(np.deg2rad(15 * (h_utc + lon / 15 - 12)))
    cz = cosz(hutc); t_sol = (hutc + lon / 15) % 24
    acc = np.zeros(len(times))
    for s_ in np.arange(0, 24, 1 / 6):
        acc += np.where(s_ <= t_sol, np.clip(cosz(s_ - lon / 15), 0, None), 0) / 6
    h0 = np.degrees(np.arccos(np.clip(-np.tan(phi) * np.tan(decl), -1, 1))) / 15
    sale, pone = 12 - h0, 12 + h0
    desde_sale = np.where((t_sol >= sale) & (t_sol <= pone), t_sol - sale, 0.0)
    desde_pone = np.where(t_sol > pone, t_sol - pone, np.where(t_sol < sale, t_sol + 24 - pone, 0.0))
    return np.stack([cz, np.clip(cz, 0, None), acc, desde_sale, desde_pone, np.sin(decl)], 1)


def regimen(X, glat, glon):
    """(Opus 3b, variante segura) 5 escalares del flujo medio del dominio en t: Ū, V̄, rapidez, divergencia, vorticidad."""
    k = canales_gfs(X, glat, glon)
    return np.stack([X[..., 2].mean((1, 2)), X[..., 3].mean((1, 2)), k[:, 6].mean((1, 2)), k[:, 2].mean((1, 2)),
                     k[:, 3].mean((1, 2))], 1)


class DatosF(e1.Datos):
    def __init__(self, d, dev, cfg):
        super().__init__(d, dev, cfg)
        self.hora = torch.as_tensor(d.times.hour.values, device=dev)
        # horas desde la primera fila (para el peso por antigüedad, rec_tau) y peso por fila de la pérdida (1 = sin peso)
        self.t_h = torch.as_tensor(((d.times - d.times[0]) / np.timedelta64(1, "h")).values.astype(np.float64), device=dev)
        self.wfila = None
        self.mallas = dict(MALLAS, **(MALLAS_AUX if cfg.get("aux") else {}), **(MALLAS_BANDAS if cfg.get("bandas") else {}), **(MALLAS_MOM if cfg.get("momentos") else {}),
                           **(MALLAS_TERC if cfg.get("terciles") else {}), **(MALLAS_LAD if cfg.get("laderas") else {}),
                           **(MALLAS_VALLE if cfg.get("valle") else {}))
        self.forma = {k: forma_malla(m) for k, m in self.mallas.items()}
        X = d.X.astype(np.float64); n = d.n; ntr = d.n_tr
        W = interp_matrix(d).astype(np.float32)
        Xi = np.einsum("pg,ngv->npv", W, X.reshape(n, -1, 4).astype(np.float32)).reshape(n, NR, NC, 4)
        W3 = W.reshape(NR, NC, -1)
        Yt = d.Y.astype(np.float64)
        for k, m in self.mallas.items():
            if k in PRINCIPALES:
                continue                                              # ya las armó run_etapa1.Datos
            gr, gc = forma_malla(m)
            if m[0] in ("banda", "mom", "grupo", "valle"):
                if m[0] == "valle":
                    Pm = matriz_valle(d.dem.astype(np.float64), m[1])
                elif m[0] == "grupo":
                    Pm = matriz_grupo(d.dem.astype(np.float64), m[1], m[2], m[3])
                else:
                    Pm = matriz_banda(d.dem.astype(np.float64), m[1], m[2]) if m[0] == "banda" else matriz_momento(m[1], m[2])
                self.M[k] = torch.tensor(Pm @ W.astype(np.float64), dtype=torch.float32, device=dev)
                yc = np.einsum("cp,npv->ncv", Pm, Yt.reshape(len(Yt), -1, 4)).reshape(len(Yt), gr, gc, 4)
                xb = np.einsum("cp,npv->ncv", Pm, Xi.reshape(n, -1, 4).astype(np.float64)).reshape(n, gr, gc, 4)
                mu, sd = yc.mean((0, 1, 2)), yc.std((0, 1, 2))
                self.mu[k] = torch.tensor(mu, dtype=torch.float32, device=dev).view(1, 4, 1, 1)
                self.sd[k] = torch.tensor(sd, dtype=torch.float32, device=dev).view(1, 4, 1, 1)
                self.Yc[k] = torch.tensor(yc.transpose(0, 3, 1, 2), dtype=torch.float32, device=dev)
                self.Gi[k] = torch.tensor(((xb - mu) / sd).transpose(0, 3, 1, 2), dtype=torch.float32, device=dev)
                continue
            self.M[k] = torch.tensor(np.moveaxis(recorte(np.moveaxis(W3, 2, 0), m).mean((2, 4)), 0, 2).reshape(gr * gc, -1),
                                     dtype=torch.float32, device=dev)
            yc = media_malla(Yt, m); mu, sd = yc.mean((0, 1, 2)), yc.std((0, 1, 2))
            self.mu[k] = torch.tensor(mu, dtype=torch.float32, device=dev).view(1, 4, 1, 1)
            self.sd[k] = torch.tensor(sd, dtype=torch.float32, device=dev).view(1, 4, 1, 1)
            self.Yc[k] = torch.tensor(yc.transpose(0, 3, 1, 2), dtype=torch.float32, device=dev)
            self.Gi[k] = torch.tensor(((media_malla(Xi.astype(np.float64), m) - mu) / sd).transpose(0, 3, 1, 2),
                                      dtype=torch.float32, device=dev)
        self.fis, self.nfis = None, 0
        if cfg.get("tas"):
            self.Yfull = torch.tensor(d.Y.reshape(d.n_tr, -1, 4), dtype=torch.float32, device=dev)   # (n_tr, 2450, 4)
            self._tas_clave = None
        self.lags_fis = list(cfg.get("fis_lags", [-3, 0, 3])); self.fis00 = bool(cfg.get("fis00"))
        self.ruido_fis = float(cfg.get("ruido_fis", 1.0)); self.ruido_suave = float(cfg.get("ruido_suave", 0.0))
        if cfg.get("fis"):
            Fz = canales_gfs(X, d.glat, d.glon, bool(cfg.get("fis_ext")))
            if cfg.get("fis_canales") is not None:
                Fz = Fz[:, cfg["fis_canales"]]
            if cfg.get("fis_anom"):      # (Opus 1a-reemplazo) estandarización por celda y hora
                # anom_hasta (prueba de edad, 27 nov): μ y σ' solo con las filas de train anteriores a esa fecha
                n_an = int((d.times[:ntr] < cfg["anom_hasta"]).sum()) if cfg.get("anom_hasta") else ntr
                if cfg.get("fis_anom_modo") == "hora":   # tercera familia (29 nov): por hora, común a todas las celdas
                    Fs = estd_hora(Fz, d.times.hour.values, n_an)
                elif cfg.get("fis_anom_modo") == "escena":   # 1 dic (Hydrogen P3): dentro de cada instante, sin el train
                    Fs = estd_escena(Fz)
                else:
                    Fs = estd_celda_hora(Fz, d.times.hour.values, n_an)
                if cfg.get("anom_movil"):   # ronda 12: media de los N días anteriores del GFS en vez de la climatología fija
                    Fs = estd_celda_hora_movil(Fz, d.times, n_an, N=int(cfg["anom_movil"]))
                if cfg.get("fis_anom_idx") is not None:   # solo esos canales por celda y hora; el resto, global
                    mu, sd = Fz[:ntr].mean((0, 2, 3), keepdims=True), Fz[:ntr].std((0, 2, 3), keepdims=True) + 1e-9
                    Fg = (Fz - mu) / sd; idx = cfg["fis_anom_idx"]; Fg[:, idx] = Fs[:, idx]; Fs = Fg
            else:
                mu, sd = Fz[:ntr].mean((0, 2, 3), keepdims=True), Fz[:ntr].std((0, 2, 3), keepdims=True) + 1e-9
                Fs = (Fz - mu) / sd
            self.fis = torch.tensor(Fs, dtype=torch.float32, device=dev)
            self.nfis = Fz.shape[1] * (len(self.lags_fis) + int(self.fis00))
            self.cin += self.nfis
        self.R, self.nrel = None, 0
        if cfg.get("rel"):
            gy = np.gradient(d.dem, d.wlat * 111e3, axis=0)
            gx = np.gradient(d.dem, d.wlon * 111e3, axis=1) / np.cos(np.deg2rad(d.wlat))[:, None]
            self.R = {}
            for k, m in self.mallas.items():
                R = canales_relieve(Xi[..., 2].astype(np.float64), Xi[..., 3].astype(np.float64), gx, gy, m)
                mu, sd = R[:ntr].mean((0, 2, 3), keepdims=True), R[:ntr].std((0, 2, 3), keepdims=True) + 1e-9
                self.R[k] = torch.tensor((R - mu) / sd, dtype=torch.float32, device=dev)
            self.nrel = 4 * len(LAGS_REL)
        del Xi
        self.extras = []
        horas = d.times.hour.values; lag_np = {h: self.lag[h].cpu().numpy() for h in self.lag}; i0_np = self.i0.cpu().numpy()
        for nombre in cfg.get("extras", []):
            F_, lags_ = construir_grupo(nombre, X, d, horas, ntr, lag_np, i0_np, self)
            self.extras.append((torch.tensor(np.ascontiguousarray(F_), dtype=torch.float32, device=dev), lags_))
            self.nfis += F_.shape[1] * len(lags_); self.cin += F_.shape[1] * len(lags_)
        if cfg.get("regimen"):
            Rg = regimen(X, d.glat, d.glon); Rg = (Rg - Rg[:ntr].mean(0)) / (Rg[:ntr].std(0) + 1e-9)
            self.G = torch.cat([self.G, torch.tensor(Rg, dtype=torch.float32, device=dev)], 1); self.gdim = self.G.shape[1]
        self.tta = float(cfg.get("tta", 0.0)); self.ruido_rho = float(cfg.get("ruido_rho", 0.0))
        if cfg.get("solar"):
            Sg = solar(d.times); Sg = (Sg - Sg[:ntr].mean(0)) / (Sg[:ntr].std(0) + 1e-9)
            self.G = torch.cat([self.G, torch.tensor(Sg, dtype=torch.float32, device=dev)], 1); self.gdim = self.G.shape[1]
        self.dia_np = np.asarray(d.times.strftime("%Y%m%d").astype(int))
        self.Yobj, self._obj_clave = None, None
        if cfg.get("suav_t"):   # vecinos t−1 y t+1 de la misma corrida del WRF (horas 1 a 23; la hora 0 es el reinicio)
            import pandas as pd
            tt = d.times[:ntr]; pos = pd.Series(np.arange(ntr), index=tt); hh = tt.hour.values
            self.vec1 = {}
            for h in (-1, 1):
                v = pos.reindex(tt + pd.Timedelta(hours=h)).values
                ok = ~np.isnan(v) & (hh >= 1) & (hh + h >= 1) & (hh + h <= 23)
                self.vec1[h] = torch.as_tensor(np.where(ok, np.nan_to_num(v), -1).astype(np.int64), device=dev)

    def entrada(self, ii):
        x = super().entrada(ii)
        partes = [x]
        if self.fis is not None:
            partes += [self.fis[self.lag[h][ii]] for h in self.lags_fis] + ([self.fis[self.i0[ii]]] if self.fis00 else [])
        for F_, lags_ in self.extras:
            partes += [F_[self.lag[h][ii]] for h in lags_]
        return torch.cat(partes, 1) if len(partes) > 1 else x

    def relieve(self, ii, claves):
        if self.R is None:
            return None
        return {k: torch.cat([self.R[k][self.lag[h][ii]] for h in LAGS_REL], 1) for k in claves}


class RedF(nn.Module):
    """La red de A' (etapa1_red.Red) con mallas genéricas, canales de relieve opcionales en las cabezas y cabezas auxiliares."""

    def __init__(self, D, cfg):
        super().__init__()
        w = cfg["width"]; self.claves = list(D.mallas)
        self.pos = nn.Parameter(torch.zeros(1, cfg["emb"], 17, 13))
        self.inp = nn.Conv2d(D.cin + cfg["emb"], w, 1)
        self.enc = nn.ModuleList([FiLMRes(w, w, D.gdim, cfg["dropout"]) for _ in range(cfg["depth"])])
        for k in self.claves:
            self.register_buffer(f"M{k}", D.M[k].clone())
        self.cel = nn.ParameterDict({str(k): nn.Parameter(torch.zeros(1, cfg["cemb"], *D.forma[k])) for k in self.claves})
        self.hin = nn.ModuleDict({str(k): nn.Conv2d(w + 4 + cfg["cemb"] + D.nrel, w, 1) for k in self.claves})
        self.cab = nn.ModuleDict({str(k): nn.ModuleList([FiLMRes(w, w, D.gdim, cfg["dropout"]) for _ in range(cfg["cabeza"])])
                                  for k in self.claves})
        self.out = nn.ModuleDict({str(k): nn.Conv2d(w, 4, 1) for k in self.claves})
        for k in self.claves:
            nn.init.zeros_(self.out[str(k)].weight); nn.init.zeros_(self.out[str(k)].bias)
        self.forma = dict(D.forma)
        self.sesgo = bool(cfg.get("sesgo"))      # (Opus 1c) sesgo estático (variable, celda, hora) sumado a la línea base
        if self.sesgo:
            for k in self.claves:
                self.register_buffer(f"S{k}", torch.zeros(24, 4, *D.forma[k]))

    def forward(self, x, g, gi, rel, claves):
        B = len(x)
        h = self.inp(torch.cat([x, self.pos.expand(B, -1, -1, -1)], 1))
        for blk in self.enc:
            h = blk(h, g)
        hf = h.flatten(2)
        res = {}
        for k in claves:
            z = (hf @ getattr(self, f"M{k}").T).view(B, -1, *self.forma[k])
            ent = [z, gi[k], self.cel[str(k)].expand(B, -1, -1, -1)] + ([rel[k]] if rel is not None else [])
            z = self.hin[str(k)](torch.cat(ent, 1))
            for blk in self.cab[str(k)]:
                z = blk(z, g)
            res[k] = gi[k] + self.out[str(k)](z)
            if self.sesgo:
                res[k] = res[k] + (g[:, :24] @ getattr(self, f"S{k}").flatten(1)).view(B, 4, *self.forma[k])
        return res


def adelante(D, model, ii, claves, ruido=0.0, mix=None):
    x = D.entrada(ii)
    if mix is not None:   # mixup: combinación convexa con otro ejemplo de la misma hora (entrada, línea base y FiLM)
        jj, lam = mix
        x = lam[:, None, None, None] * x + (1 - lam[:, None, None, None]) * D.entrada(jj)
    if ruido:
        if D.ruido_suave:   # ruido suave (gaussiano, escala en celdas del GFS) en los canales crudos; los físicos aparte
            nc = x.shape[1] - D.nfis
            z = torch.zeros_like(x)
            sp = tuple(x.shape[2:])
            if D.ruido_rho:   # mismo campo de ruido (en parte) en todas las horas de cada variable
                zc = ruido_suave((len(x), 4) + sp, D.ruido_suave, x.device).repeat(1, nc // 4, 1, 1)
                zi = ruido_suave((len(x), nc) + sp, D.ruido_suave, x.device)
                z[:, :nc] = ruido * (math.sqrt(D.ruido_rho) * zc + math.sqrt(1 - D.ruido_rho) * zi)
            else:
                z[:, :nc] = ruido * ruido_suave((len(x), nc) + sp, D.ruido_suave, x.device)
            if D.nfis and D.ruido_fis:
                z[:, nc:] = ruido * D.ruido_fis * torch.randn_like(x[:, nc:])
        else:
            z = ruido * torch.randn_like(x)
            if D.nfis and D.ruido_fis != 1.0:
                z[:, -D.nfis:] *= D.ruido_fis
        x = x + z
    if mix is not None:
        jj, lam = mix; l4 = lam[:, None, None, None]
        g = lam[:, None] * D.G[ii] + (1 - lam[:, None]) * D.G[jj]
        gi = {k: l4 * D.Gi[k][ii] + (1 - l4) * D.Gi[k][jj] for k in claves}
    else:
        g, gi = D.G[ii], {k: D.Gi[k][ii] for k in claves}
    out = model(x, g, gi, D.relieve(ii, claves), claves)
    return {k: out[k] * D.sd[k] + D.mu[k] for k in claves}


def ruido_suave(forma, sig, dev):
    """Ruido normal suavizado con un núcleo gaussiano separable (σ en celdas), reescalado a desvío 1."""
    z = torch.randn(forma, device=dev)
    r = int(math.ceil(3 * sig)); t = torch.arange(-r, r + 1, device=dev, dtype=torch.float32)
    k = torch.exp(-0.5 * (t / sig) ** 2); k = k / k.sum(); c = forma[1]
    z = F.pad(z, (r, r, r, r), mode="replicate")
    z = F.conv2d(z, k.view(1, 1, -1, 1).expand(c, 1, -1, 1).contiguous(), groups=c)
    z = F.conv2d(z, k.view(1, 1, 1, -1).expand(c, 1, 1, -1).contiguous(), groups=c)
    return z / z.std()


def perdida(out, D, ii, cfg, C, wv, mix=None):
    wh = (D.hora[ii] != 0).float() if cfg.get("sin00") else torch.ones(len(ii), device=D.dev)
    if D.wfila is not None:
        wh = wh * D.wfila[ii]
    Yt = D.Yobj if D.Yobj is not None else D.Yc
    def obj(k):
        if mix is None:
            return Yt[k][ii]
        jj, lam = mix; l4 = lam[:, None, None, None]
        return l4 * Yt[k][ii] + (1 - l4) * Yt[k][jj]
    def una(k):
        e2 = ((out[k] - obj(k)) ** 2).mean((2, 3))                    # (B, 4)
        mse = (wh[:, None] * e2).sum(0) / wh.sum().clamp_min(1.0)
        return (wv * torch.sqrt(mse + 1e-8) / C).sum() / wv.sum()
    prin = [k for k in out if k in PRINCIPALES or k in EXTRA_PRIN]
    lp = sum(una(k) for k in prin) / len(prin)
    aux = [k for k in out if k not in prin]
    return lp + (0.3 * sum(una(k) for k in aux) / len(aux) if aux else 0.0)


def objetivos_suaves(D, filas):
    """Objetivos de entrenamiento suavizados en el tiempo: la anomalía respecto de la media por celda y hora (con las filas
    de entrenamiento del corte) se promedia en t−1, t y t+1 de la misma corrida. Solo cambia las filas de `filas`."""
    ff = torch.as_tensor(np.unique(filas), device=D.dev); hh = D.hora[ff]
    en = torch.zeros(len(D.t_h), dtype=torch.bool, device=D.dev); en[ff] = True
    out = {}
    for k in D.mallas:
        Y = D.Yc[k]; clim = torch.zeros((24,) + tuple(Y.shape[1:]), device=D.dev)
        for h in range(24):
            if (hh == h).any():
                clim[h] = Y[ff][hh == h].mean(0)
        a = Y[ff] - clim[hh]; suma = a.clone(); cnt = torch.ones(len(ff), device=D.dev)
        A = torch.zeros_like(Y); A[ff] = a
        for d_ in (-1, 1):
            j = D.vec1[d_][ff]; ok = (j >= 0) & en[j.clamp_min(0)]
            suma = suma + torch.where(ok[:, None, None, None], A[j.clamp_min(0)], torch.zeros_like(a)); cnt = cnt + ok.float()
        Ys = Y.clone(); Ys[ff] = clim[hh] + suma / cnt[:, None, None, None]
        out[k] = Ys
    return out


def mapa_tas(D, filas, lam=100.0):
    """B1 lineal de bandas (como eval_bandas_final.py: bandas a5, b5 verdaderas estandarizadas + hora one-hot × 3 → 3 km),
    ajustado con las filas de entrenamiento del corte; devuelve tensores para aplicarlo dentro de la pérdida."""
    ff = torch.as_tensor(filas, device=D.dev)
    F = torch.cat([D.Yc[k][ff].permute(0, 2, 3, 1).reshape(len(filas), -1) for k in ("a5", "b5")], 1).double().cpu().numpy()
    Hh = D.G[ff][:, :24].double().cpu().numpy() * 3; Yr = D.Yfull[ff].reshape(len(filas), -1).double().cpu().numpy()
    mu, sd = F.mean(0), F.std(0) + 1e-9; ym = Yr.mean(0)
    Z = np.column_stack([(F - mu) / sd, Hh])
    W = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (Yr - ym))
    T = lambda a: torch.tensor(a, dtype=torch.float32, device=D.dev)
    return {"mu": T(mu), "sd": T(sd), "W": T(W), "ym": T(ym)}


def perdida_tas(out, D, ii, C):
    m = D._tas
    F = torch.cat([out[k].permute(0, 2, 3, 1).reshape(len(ii), -1) for k in ("a5", "b5")], 1)
    Z = torch.cat([(F - m["mu"]) / m["sd"], D.G[ii][:, :24] * 3], 1)
    pred = (Z @ m["W"] + m["ym"]).view(len(ii), -1, 4)
    mse = ((pred - D.Yfull[ii]) ** 2).mean((0, 1))
    return (torch.sqrt(mse + 1e-8) / C).mean()


def entrenar(D, cfg, filas, seed, verbose=False):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model = RedF(D, cfg).to(D.dev)
    if cfg.get("tas"):   # el mapa depende solo de las filas del corte: se ajusta una vez por corte
        clave = (len(filas), int(filas[0]), int(filas[-1]))
        if D._tas_clave != clave:
            D._tas = mapa_tas(D, filas); D._tas_clave = clave
    D.Yobj = None
    if cfg.get("suav_t"):   # depende solo de las filas del corte: se calcula una vez por corte
        clave = (len(filas), int(filas[0]), int(filas[-1]))
        if D._obj_clave != clave:
            D._obj_cache = objetivos_suaves(D, filas); D._obj_clave = clave
        D.Yobj = D._obj_cache
    if cfg.get("frac_dias"):   # 1 dic (Fable, ronda 8): curva de aprendizaje. Se entrena con esa fracción de los días, quitando
        # bloques de 5 días seguidos al azar (no los más antiguos). El sorteo es el mismo para todas las semillas y está
        # anidado: el 50 % está contenido en el 75 %. frac_sorteo cambia el sorteo.
        dias = D.dia_np[filas]; ud = np.unique(dias); bl = np.arange(len(ud)) // 5; nb_ = int(bl.max()) + 1
        orden = np.random.default_rng(1234 + int(cfg.get("frac_sorteo", 0))).permutation(nb_)
        quedan = orden[: max(1, int(round(float(cfg["frac_dias"]) * nb_)))]
        filas = filas[np.isin(bl[np.searchsorted(ud, dias)], quedan)]
        if verbose:
            print(f"   frac_dias {cfg['frac_dias']}: {len(np.unique(D.dia_np[filas]))} de {len(ud)} días", flush=True)
    if cfg.get("bag"):      # remuestreo de días con reemplazo (un remuestreo distinto por semilla)
        dias = D.dia_np[filas]; ud = np.unique(dias)
        filas = np.concatenate([filas[dias == u] for u in rng.choice(ud, len(ud), replace=True)])
    D.wfila = None
    if cfg.get("peso_eval"):   # más peso a las horas que evalúa Kaggle (00, 03, …, 21 UTC)
        ff = torch.as_tensor(np.unique(filas), device=D.dev)
        w = 1.0 + (float(cfg["peso_eval"]) - 1.0) * (D.hora[ff] % 3 == 0).float(); w = w / w.mean()
        D.wfila = torch.zeros(len(D.t_h), device=D.dev, dtype=torch.float32); D.wfila[ff] = w
    por_hora = None
    if cfg.get("mixup"):
        ff = torch.as_tensor(filas, device=D.dev); hh_ = D.hora[ff]
        por_hora = {h: ff[hh_ == h] for h in range(24) if (hh_ == h).any()}
        beta = torch.distributions.Beta(float(cfg["mixup"]), float(cfg["mixup"]))
    if cfg.get("rec_tau"):   # peso por antigüedad respecto de la última fila de entrenamiento (media 1 en el entrenamiento)
        ff = torch.as_tensor(filas, device=D.dev); edad = (D.t_h[ff].max() - D.t_h[ff]) / 24.0
        w = torch.exp(-edad / float(cfg["rec_tau"])); w = w / w.mean()
        D.wfila = torch.zeros(len(D.t_h), device=D.dev, dtype=torch.float32); D.wfila[ff] = w.float()
    if cfg.get("sesgo"):
        with torch.no_grad():
            ff = torch.as_tensor(filas, device=D.dev); hh = D.hora[ff]
            for k in D.mallas:
                dif = (D.Yc[k][ff] - D.mu[k]) / D.sd[k] - D.Gi[k][ff]
                S_ = getattr(model, f"S{k}")
                for h in range(24):
                    if (hh == h).any():
                        S_[h] = dif[hh == h].mean(0)
    ema = copy.deepcopy(model).eval()
    for p_ in ema.parameters():
        p_.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    steps = cfg["epochs"] * math.ceil(len(filas) / cfg["batch"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=steps, pct_start=0.15)
    C = torch.tensor(OFICIAL, dtype=torch.float32, device=D.dev)
    wv = torch.tensor(cfg.get("pesos_var", [1.0, 1.0, 1.0, 1.0]), dtype=torch.float32, device=D.dev)
    if cfg.get("alin"):
        wv = wv * torch.tensor(W_ALIN, dtype=torch.float32, device=D.dev)
    claves = list(D.mallas); step = 0
    for ep in range(cfg["epochs"]):
        model.train(); tot = 0.0
        perm = rng.permutation(filas)
        for s in range(0, len(perm), cfg["batch"]):
            ii = torch.as_tensor(perm[s:s + cfg["batch"]], device=D.dev)
            mix = None
            if por_hora is not None and rng.random() < 0.5:
                jj = ii.clone(); hi = D.hora[ii]
                for h in torch.unique(hi).tolist():
                    m_ = hi == h; lst = por_hora[h]
                    jj[m_] = lst[torch.randint(0, len(lst), (int(m_.sum()),), device=D.dev)]
                mix = (jj, beta.sample((len(ii),)).to(D.dev))
            out_ = adelante(D, model, ii, claves, cfg["ruido_x"], mix)
            loss = perdida(out_, D, ii, cfg, C, wv, mix)
            if cfg.get("tas"):
                loss = loss + cfg["tas"] * perdida_tas(out_, D, ii, C)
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


@torch.no_grad()
def predecir(D, model, filas):
    PRIN = tuple(PRINCIPALES) + tuple(k for k in D.mallas if k in EXTRA_PRIN)
    res = {b: [] for b in PRIN}
    for s in range(0, len(filas), 256):
        ii = torch.as_tensor(filas[s:s + 256], device=D.dev)
        if not getattr(D, "tta", 0.0):
            out = adelante(D, model, ii, PRIN)
        else:             # (Opus 6.1) promedio sobre 8 perturbaciones suaves antitéticas de los canales crudos
            torch.manual_seed(1234 + s)
            x = D.entrada(ii); nc = x.shape[1] - D.nfis; acc = None; K = 8
            gi = {k: D.Gi[k][ii] for k in PRINCIPALES}; rel = D.relieve(ii, PRINCIPALES)
            for _ in range(K // 2):
                zt = D.tta * ruido_suave((len(x), nc) + tuple(x.shape[2:]), D.ruido_suave or 3.0, x.device)
                for sg in (1.0, -1.0):
                    x2 = x.clone(); x2[:, :nc] += sg * zt
                    o = model(x2, D.G[ii], gi, rel, PRINCIPALES)
                    acc = o if acc is None else {k: acc[k] + o[k] for k in o}
            out = {k: (acc[k] / K) * D.sd[k] + D.mu[k] for k in PRINCIPALES}
        for b in PRIN:
            p = out[b].clone(); p[:, 0] = p[:, 0].clamp(0, 100)
            res[b].append(p.permute(0, 2, 3, 1).float().cpu().numpy())
    return {b: np.concatenate(v) for b, v in res.items()}


NOMBRES_PRUEBA = []


def prueba():
    d = load(); dev = get_device()
    filas = np.arange(200, 700)
    for n in (NOMBRES_PRUEBA or ["m_ref"]):
        cfg = dict(e1.CFG, **{**VARIANTES[n], "epochs": 1})
        t0 = time.time(); D = DatosF(d, dev, cfg)
        m = entrenar(D, cfg, filas, 0)
        pr = predecir(D, m, np.arange(len(filas)))
        print(f"{n}: cin {D.cin} · nrel {D.nrel} · mallas {D.forma} · salida {[pr[b].shape for b in PRINCIPALES]} · "
              f"finitas {all(np.isfinite(pr[b]).all() for b in PRINCIPALES)} · {time.time() - t0:.0f}s", flush=True)
        if D.R is not None:
            print("   relieve (train, malla 5): media", np.round(D.R[5][:d.n_tr].mean((0, 2, 3)).cpu().numpy(), 3),
                  "· desv", np.round(D.R[5][:d.n_tr].std((0, 2, 3)).cpu().numpy(), 3), flush=True)
    print("prueba ok", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nombres", nargs="+", default=[])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--prueba", action="store_true")
    ap.add_argument("--final", default="", help="variante: run_etapa1 completo (3 cortes + ajuste final con test y pesos)")
    ap.add_argument("--nombre", default="fisx")
    a = ap.parse_args()
    if a.prueba:
        NOMBRES_PRUEBA[:] = a.nombres
        prueba()
    elif a.final:
        # gran escala nueva = gran escala de A' (ensamble + red de A') combinada por variable con esta red
        e1.Datos, e1.entrenar, e1.predecir = DatosF, entrenar, predecir
        B1d = os.path.join(ARTIFACTS, "b1")
        sys.argv = ["run_etapa1.py", "--nombre", a.nombre, "--cfg", json.dumps(VARIANTES[a.final]), "--seeds", *map(str, a.seeds),
                    "--mezclar", os.path.join(B1d, "etapa1_mixdp.npz"), os.path.join(B1d, "etapa1_mixdp_b7.npz"),
                    "--out", os.path.join(ARTIFACTS, "models", "_e1fis_final")]
        e1.main()
    else:
        e1.Datos, e1.entrenar, e1.predecir = DatosF, entrenar, predecir      # solo en este proceso
        import etapa1_busqueda as busq
        sys.argv = ["etapa1_busqueda.py", "--configs", json.dumps({n: VARIANTES[n] for n in a.nombres}),
                    "--seeds", *map(str, a.seeds), "--out", OUT]
        busq.main()
