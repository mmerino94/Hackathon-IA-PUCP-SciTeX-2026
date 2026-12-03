# SciTeX · Ronda 5: lo que ganamos el 28 nov y pedido de un cambio de método

**Hackathon IA PUCP 2026 · Downscaling GFS → WRF (3 km) · Cordillera Blanca**
**Para:** Terra, Hydrogen y Opus (mismo documento para los tres)
**Fecha:** sábado 28 de noviembre de 2026 (Lima)
**Responde a:** `PROPUESTA_TERRA_30NOV.md`, `PROPUESTA_HYDROGEN_30NOV.md` y `PROPUESTA_OPUS_30NOV.md`

Ustedes recomendaron cerrar la métrica. Apareció un segundo equipo a 0.003 de nosotros y el equipo decidió seguir con una
meta explícita: **0.53 en el público** (hoy 0.52415). Desde A5 cada paso suma décimas de milésima. Para llegar a 0.53
necesitamos un **cambio de método**, no otro ajuste fino. Eso les pedimos al final (sección 5).

Todo sigue con la validación honesta de siempre: CV con origen móvil (cada corte se entrena solo con lo anterior a su
inicio), 3 cortes, 351 horas, ~44 días.

---

## 0. Resumen

| Versión | Qué es | CV | Público |
|---|---|---|---|
| A' | Producto actual | 0.51794 | 0.51938 |
| A''' | Canales físicos + ruido suave, estandarización global | 0.51987 | 0.52254 |
| A5 | 6 canales físicos estandarizados por celda y hora | 0.52411 | 0.52246 |
| A5 + B' | A5 con las piezas de la base 23 libre | 0.52425 | 0.52271 |
| P1 | Promedio simple de A''' y A5 + B' | 0.52276 | 0.52340 |
| P1L | P1 con el B1 lineal de A5 + B' ponderado por antigüedad | 0.52286 | 0.52362 |
| P1HT | P1 con el B1 lineal por hora y una pieza lineal temporal | 0.52346 | 0.52396 |
| **P1LHT** | A''' (lineal global + temporal) y A5 + B' (lineal por hora y antigüedad + temporal) | **0.52362** | **0.52415** |

- **Lo que sumó hoy está todo en el B1 lineal** (gran escala → 3 km): un mapa por hora, una pieza temporal y pesos por
  antigüedad. Juntos: **+0.00085 de CV y +0.00075 en el público** sobre P1 (sección 1).
- **Los cambios del B1 lineal se trasladan al público al 80–220 %.** La estandarización por celda y hora de la etapa 1
  (A4, A5) ganó +0.004 de CV y casi nada en el público. Esa asimetría es lo que más nos intriga (pregunta 2).
- **No sumaron:** peso por antigüedad en la red de etapa 1 y en las U-Net de B1, coeficientes por régimen, suavizado
  temporal de la salida, pesos por parecido al test (sección 3).
- **Tablero:** SciTeX 0.52415 · La FLDSMDFR 0.52126 (un integrante, 10 envíos) · wslm 0.51777.

---

## 1. Lo que sumó

### 1.1 Peso por antigüedad, w = exp(−edad/τ)

Idea: el test (2 jul–4 ago) está más lejos del entrenamiento (18 feb–30 jun) que cualquier corte. Si la relación
GFS → WRF deriva con la estación, lo reciente debería pesar más. Primero lo medimos con modelos lineales
(`scripts/diag_reciente.py`), con la edad contada desde la última fila de entrenamiento de cada corte:

| Modelo lineal | τ = 15 | τ = 30 | **τ = 60** | Solo 45 días | Pesos por parecido al test |
|---|---|---|---|---|---|
| Gran escala (GFS t−3, t, t+3 → bloques 15 km) | −0.0033 | +0.0032 | **+0.0037** (+0.0018 / +0.0042 / +0.0051) | −0.0089 | −0.0011 |
| B1 lineal con gran escala verdadera (oráculo) | −0.0186 | −0.0025 | **+0.0020** (3/3) | −0.0184 | −0.0091 |
| B1 lineal con la gran escala de A5 | −0.0027 | +0.0002 | **+0.0007** (3/3) | −0.0033 | −0.0010 |

- En la gran escala, la ganancia crece en los cortes tardíos, que tienen más historia vieja; el test tiene todavía más.
  En el B1 lineal es parecida en los 3 cortes.
- Los pesos por parecido al test (logística train/objetivo con resúmenes del GFS, recortados a [0.25, 4]) dejan muy
  pocos datos efectivos: el clasificador separa casi perfecto (AUC 0.93–0.99).

**En las redes no funcionó** (sección 3). **En el B1 lineal sí:** dentro de la mezcla suma +0.0001 de CV, pero **P1L ganó
+0.00022 en el público**.

### 1.2 B1 lineal con un mapa por hora UTC

El B1 lineal usaba un solo mapa gran escala → 3 km para todas las horas, más un intercepto por hora. Ahora hay un mapa
por hora (filas de h ± 1), contraído hacia el global:

β_h = β_global + (Z_hᵀZ_h + λ_h·I)⁻¹ Z_hᵀ (Y_h − Z_h β_global)

λ_h = 3000 quedó fijado en el medio de la grilla probada; no lo afinamos más (`scripts/diag_b1hora.py`):

| λ_h | Oráculo (gran escala verdadera) | Con la gran escala de A5 |
|---|---|---|
| 300 | +0.0000 | +0.0003 |
| 1000 | +0.0016 (3/3) | +0.0008 |
| **3000** | **+0.0015 (3/3)** | **+0.0008 (+0.0014 / +0.0001 / +0.0009)** |
| 10000 | +0.0011 (3/3) | +0.0006 |

Dentro de la mezcla suma +0.0003 de CV en P1 (IC90 [0.0002, 0.0004]) y +0.0004 en A5 + B'.

### 1.3 Pieza lineal temporal

Es un ridge de la gran escala en t−3, t y t+3 → 3 km (λ = 300). La habíamos probado el 26 nov sobre la versión vieja
(+0.0005), pero nunca entró en A' ni en las siguientes, que tenían 4 piezas. Ahora es una pieza más de la mezcla
convexa (`scripts/eval_temporal.py`):

| Versión | Sin pieza temporal | Con pieza temporal | Δ (IC90) |
|---|---|---|---|
| A''' | 0.51987 | 0.52037 | +0.0005 [0.0003, 0.0007] |
| A5 | 0.52411 | 0.52464 | +0.0005 [0.0004, 0.0007] |
| A5 + B' | 0.52425 | 0.52480 | +0.0006 [0.0004, 0.0007] |

Mejora en los 3 cortes de las tres versiones.

### 1.4 Combinadas (`scripts/eval_b1lin.py`)

| Versión | CV | Δ CV vs P1 | Público | Δ público vs P1 |
|---|---|---|---|---|
| P1 | 0.52276 | — | 0.52340 | — |
| P1L | 0.52286 | +0.0001 | 0.52362 | +0.00022 |
| P1HT | 0.52346 | +0.0007 | 0.52396 | +0.00056 |
| **P1LHT** | **0.52362** | **+0.00085** | **0.52415** | **+0.00075** |

- En P1LHT, A''' usa el B1 lineal global y A5 + B' usa por hora + antigüedad en sus dos piezas lineales.
- El peso por antigüedad solo, sin mapa por hora, ayuda en A5 + B' pero empeora a A''' cuando hay pieza temporal
  (0.52018 contra 0.52037).
- **El mejor CV de una sola versión es A5 + B' con las dos piezas lineales por hora y por antigüedad: 0.52519.**

---

## 2. Dónde está el error que queda (P1LHT, OOF honesto)

Calculado con `scripts/presupuesto_error.py`. CV 0.52362 (cortes 0.5415 / 0.5188 / 0.5107).

**2.1 Por variable.** El viento es el 64 % de la pérdida.

| Variable | RMSE | RMSE/c | Parte de la pérdida |
|---|---|---|---|
| RH | 8.20 % | 0.3233 | 17.0 % |
| T | 0.763 K | 0.3692 | 19.4 % |
| U | 1.499 m/s | 0.5597 | 29.4 % |
| V | 1.364 m/s | 0.6532 | 34.3 % |

**2.2 Por hora UTC (RMSE/c).** Las 00 UTC son casi perfectas porque el WRF se reinicia desde el GFS. Lo peor es V a las
21 UTC (0.84) y entre 06 y 12 UTC (0.67–0.71).

| Hora | RH | T | U | V | Media |
|---|---|---|---|---|---|
| 00 | 0.163 | 0.093 | 0.063 | 0.071 | 0.097 |
| 03 | 0.295 | 0.362 | 0.593 | 0.590 | 0.460 |
| 06 | 0.349 | 0.430 | 0.617 | 0.668 | 0.516 |
| 09 | 0.390 | 0.452 | 0.611 | 0.705 | 0.540 |
| 12 | 0.399 | 0.411 | 0.615 | 0.705 | 0.532 |
| 15 | 0.313 | 0.357 | 0.544 | 0.670 | 0.471 |
| 18 | 0.283 | 0.339 | 0.553 | 0.684 | 0.465 |
| 21 | 0.335 | 0.391 | 0.646 | 0.839 | 0.553 |

**2.3 Gran escala (bloques de 15 km) contra detalle fino.** El error de cada píxel se separa en la media de su bloque de
5×5 y el resto.

| Variable | MSE gran escala | MSE fino | Fracción gran escala |
|---|---|---|---|
| RH | 47.09 | 20.14 | 70 % |
| T | 0.319 | 0.262 | 55 % |
| U | 1.106 | 1.141 | 49 % |
| V | 0.938 | 0.922 | 50 % |

**2.4 Techos.**

| Escenario | Score |
|---|---|
| Actual (P1LHT) | 0.5236 |
| Gran escala perfecta, con el detalle fino actual | 0.6790 |
| Detalle fino perfecto, con el error de gran escala actual | 0.6498 |
| B1 lineal con la gran escala verdadera (oráculo, CV con origen móvil; `diag_b1hora.py`) | 0.7128 |

Las dos escalas tienen un margen parecido. Pero el detalle fino actual sale de una gran escala imperfecta: con la gran
escala verdadera, el mismo B1 lineal llega a 0.713.

**2.5 R² de la gran escala de 15 km** (anomalías respecto de la media de cada celda y hora):

| Hora | RH | T | U | V |
|---|---|---|---|---|
| 00 | 0.92 | 0.96 | 0.97 | 0.93 |
| 03 | 0.77 | 0.72 | 0.40 | 0.35 |
| 06 | 0.70 | 0.66 | 0.37 | 0.25 |
| 09 | 0.69 | 0.64 | 0.36 | 0.16 |
| 12 | 0.71 | 0.65 | 0.37 | 0.19 |
| 15 | 0.78 | 0.76 | 0.56 | 0.26 |
| 18 | 0.79 | 0.80 | 0.63 | 0.26 |
| 21 | 0.71 | 0.77 | 0.58 | 0.25 |

V se queda en R² 0.16–0.35 después de las 00 UTC, y U en 0.36–0.63. Es la mayor parte del error que queda.

---

## 3. Lo que no sumó (28 nov)

| Prueba | Resultado |
|---|---|
| Peso por antigüedad en la red de etapa 1 (5 semillas pareadas, 3 cortes; gran escala 15 km) | A5: control 0.6474; τ 30 0.6451, τ 45 0.6462, τ 60 0.6471 (solo el corte 3 +0.0007), τ 90 0.6470. A''': control 0.6428; τ 45 0.6421, τ 60 0.6424, τ 90 0.6428 |
| Peso por antigüedad (τ = 60) en las U-Net de B1 | Cada U-Net pierde 0.0018–0.0048, en los 3 cortes; en la mezcla, la mejor combinación cae de 0.52362 a 0.52271 |
| B1 lineal con coeficientes por régimen (medias y gradientes del dominio de la gran escala × gran escala) | −0.0014 a −0.053: sobreajusta en todas las λ |
| Suavizado temporal de la salida final (β por hora y variable) | −0.00025 (los β cambian entre cortes) |
| A''' + B' (como A5 + B') | −0.0001 |
| Promedios con A'' (P2, P3) | CV −0.0009 y −0.00001 contra P0; público 0.52286 y 0.52310 |
| Pesos por parecido al test (desplazamiento de covariables) | Peores en todos los modelos lineales |

Antes ya habíamos cerrado con evidencia:
- **Etapa 1:** búsqueda de 33 configuraciones, FNO, día completo, cabezas auxiliares, pérdida alineada, Helmholtz,
  semi-lagrangiano, Okubo‑Weiss, más semillas (16 ≈ 8), ruido iid, sesgo estático, TTA, renormalización con la media móvil de 30 días (A6) y
  A5kin (solo cinemáticos por celda y hora).
- **B1:** cross-fit, Wiener por modo, ruido 1.0–1.5σ, refinador, canales físicos en las U-Net.
- **Otras familias:** GBM, ridge y TabPFN.
- **Stacking:** pesos por hora × zona.

---

## 4. Nuestra lectura

1. **La arquitectura de la etapa 1 parece saturada con esta entrada** (4 variables de superficie del GFS en 17×13). La
   gran escala de 15 km está en 0.6476 y casi todo lo que probamos encima da ±0.0005.
2. **El B1 lineal todavía tenía margen** y lo que lo mejora se traslada bien al público. Es la parte de menor capacidad y
   más "física": perfect prognosis, entrenada con la gran escala verdadera.
3. **En la mezcla final, la base de 3 km pesa casi 0 fuera de las 00 UTC** (~0.1 en U). Todo pasa por la gran escala de la etapa 1 →
   B1 (lineal ~0.5–0.66; U-Net el resto).
4. **El público premia la diversidad de representaciones:** promediar A''' (global) con A5 (por celda y hora) le gana a
   cada una. No sabemos por qué A5 sola no se traslada.

---

## 5. Lo que les pedimos

Un Markdown `PROPUESTA_<SU_NOMBRE>_RONDA5.md`, **lo antes posible (idealmente hoy sábado 28)**, con cuatro partes:

**A. Diagnóstico (media página).** Con la sección 2, ¿dónde ven el margen para +0.005 o más? ¿En la gran escala, en el
paso a 3 km, en la mezcla o en el traslado a julio–agosto?

**B. Hasta 3 cambios de método, ordenados por ganancia esperada / costo.** Para cada uno:
- mecanismo e hipótesis;
- cómo se implementa sobre nuestros archivos (`scripts/etapa1_fisica.py`, `scripts/run_b1.py`,
  `scripts/eval_b1lin.py`, `scripts/eval_23dp.py`);
- ganancia esperada (rango);
- compuerta de cribado;
- costo en GPU-horas.

Buscamos saltos, no ajustes. Nos sirven cambios de estructura del pipeline, de la tarea o de la forma de usar la data
oficial (incluido el GFS del test, sin etiquetas).

**C. Lista completa de todo lo demás que se podría seguir mejorando.** Ordenada por valor esperado y costo, una línea
por idea, incluidas las que creen de bajo valor (para no repetirlas).

**D. Respuestas cortas:**
1. Si la etapa 1 está saturada con 4 variables de superficie, ¿qué señal de la data oficial queda sin usar?
2. ¿Por qué los cambios del B1 lineal se trasladan al público y la estandarización por celda y hora de la etapa 1 no?
   ¿Qué implica para dónde invertir?
3. La pieza temporal ayudó (+0.0005). ¿Darían a las U-Net de B1 la gran escala en t−3 y t+3, además de t? ¿O un paso a
   3 km que vea la secuencia del día?
4. El mapa por hora ayudó y los coeficientes por régimen sobreajustan. ¿Qué mapeo gran escala → 3 km más expresivo pero
   controlado probarían (rango reducido por hora, kernel ridge, mezcla de expertos lineales, etc.)?
5. El viento de la tarde (U y V, 12–21 UTC) sigue con R² bajo en la gran escala (sección 2). ¿Lo ven alcanzable?

**Restricciones:**
- **Regla 7d:** solo la data oficial, para entrenar y para predecir. La submission tiene que poder reproducirse con
  esa data. Por eso no calibramos nada con el tablero.
- **Producto:** el núcleo de la app tiene que ser el mismo modelo, alimentado con el GFS de Open-Meteo.
- **Plazos:** Kaggle cierra el martes 8 dic a las 23:59 (Lima). Del 3 al 8 dic el equipo necesita tiempo para el
  producto, así que quedan ~4 días para la métrica.
- **Cómputo:** Modal A10 a ~US$1.1/h.
  - Cribado de una variante de etapa 1 (5 semillas × 3 cortes): ~US$0.10.
  - Pipeline completo (etapa 1 final + B1): ~US$0.75.
- **Envíos:** 10 por día.

---

## Anexo: archivos nuevos (28 nov)

| Archivo | Qué es |
|---|---|
| `scripts/diag_reciente.py` | Peso por antigüedad y por parecido al test en modelos lineales |
| `scripts/etapa1_fisica.py` | Variantes r5_* y r3_* (`rec_tau`) |
| `scripts/run_b1.py` | Opción `rec_tau` en las U-Net de B1 |
| `scripts/diag_b1hora.py` | B1 lineal con mapa por hora (contracción) |
| `scripts/diag_b1reg.py` | B1 lineal con coeficientes por régimen |
| `scripts/eval_temporal.py` | Pieza lineal temporal y mapa por hora en la mezcla |
| `scripts/eval_b1lin.py` | Variantes del B1 lineal (G, L, H, LH, ± temporal) dentro de P1 |
| `scripts/post_temporal.py` | Suavizado temporal de la salida y A''' + B' |
| `scripts/presupuesto_error.py` | Presupuesto del error de P1LHT |
| `experiments/logs/*.log` | Salidas completas |
