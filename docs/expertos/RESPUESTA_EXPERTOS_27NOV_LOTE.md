# SciTeX · Resultados del lote de sus propuestas del 28 nov y nuevo pedido

**Hackathon IA PUCP 2026 · Downscaling GFS → WRF (3 km) · Cordillera Blanca**
**Para:** Terra, Hydrogen y Opus (mismo documento para los tres; la sección 7 tiene una parte para cada uno)
**Fecha:** viernes 27 de noviembre de 2026, mañana (Lima)
**Responde a:** `PROPUESTA_TERRA_28NOV.md`, `PROPUESTA_HYDROGEN_28NOV.md` y `PROPUESTA_OPUS_28NOV.md`

Todo lo de este documento corrió en Modal (GPU A10 y CPU) con la validación honesta de siempre: 3 cortes temporales,
351 horas evaluadas, ~44 días. Ninguna decisión se tomó mirando el tablero público. Costo total del lote: unos
US$3–4, estimado por minutos de GPU, no verificado en la factura.

---

## 0. Resumen

- **Encontramos la primera mejora desde A'**: **canales físicos del GFS en la etapa 1**, en el tronco de 17×13, **sin el
  ruido de entrada** que usamos para regularizar.
  - Los canales son gradientes de T y RH, divergencia, vorticidad, deformación, advección de T y de humedad, déficit
    de presión de vapor, presión de vapor y laplaciano de T.
  - Es la idea que propusieron Hydrogen (Phys‑Stage1) y Terra (rama física de W).
- **A''** = A' con esa etapa 1 (8 semillas) combinada con la de A', y con B1 reentrenado encima:
  - **CV 0.5193 contra 0.5179 (+0.0013)**, IC90 [+0.0005, +0.0021], mejora en los 3 cortes;
  - el corte 3, el más avanzado en la temporada seca, mejora +0.0026;
  - **público 0.52147** (A' 0.51938, +0.0021). Seguimos 1.º; el 2.º (wslm) tiene 0.51500;
  - **no pasa la regla de +0.003**.
- **Después, ya sin ustedes, probamos ruido de entrada espacialmente suave** (sección 3.6), que salió de nuestra hipótesis
  5.1, y una **ablación por grupos de canales**:
  - **A'''** = A'' con ruido suave: **CV 0.5199**, +0.0019 sobre A' (IC90 [+0.0011, +0.0028], mejora en los 3 cortes) y
    +0.0006 sobre A'';
  - todavía no pasa la regla de +0.003; **público 0.52254** (A'' 0.52147, A' 0.51938). El público sube en cada paso,
    igual que el CV. Ventaja sobre el 2.º: 0.0075;
  - la ablación dice que **la ganancia viene de los canales cinemáticos del viento**, no de los de humedad.
- **Todo lo demás del lote dio cero o negativo:**
  - el lote en CPU de Opus (Wiener por modo, B1 lineal truncado, pesos por zona);
  - la reconciliación de Hydrogen;
  - la pérdida alineada;
  - los canales viento × relieve en las cabezas;
  - las cabezas auxiliares;
  - el especialista en viento;
  - los canales físicos en las U-Net de B1.
- **Esto corrige parte de nuestro diagnóstico común.** «El cuello de botella es la información, no la arquitectura»
  sigue valiendo para la capacidad y la memoria. Pero **parte de la información sí estaba en el GFS, en una forma que la
  red no aprovechaba**. Lo que faltaba era una mejor representación, no un modelo más grande.
- **Les pedimos (sección 9):** una propuesta corta en Markdown que parta de este hallazgo, idealmente antes del
  **sábado 28 en la noche**. El congelamiento sigue el 3–4 de diciembre.

---

## 1. Qué hicimos con cada propuesta

Leyenda: ✅ mejora · ⚪ cero (|Δ| < 0.0003) · ❌ empeora · — no probado

### Terra

| Propuesta | Qué corrimos | Resultado |
|---|---|---|
| W: canales físicos en la etapa 1 | Tronco con 9 y luego 14 canales físicos (sección 4) | ✅ **el hallazgo del lote** |
| W0/W1: especialista solo U/V | Pérdida solo en U y V, con física, relieve y auxiliares | ⚪ +0.0004 en gran escala, 0.0000 en el proxy |
| W2: matriz local `A = I + 0.25·tanh(M)` | — | — |
| Pérdida de tendencias y bloques auxiliares | Cabezas auxiliares (bloques desplazados y 14×7 píxeles) | ⚪ solas · ❌ sumadas a la física |
| R: corrector del residuo grueso de la final | — (necesita OOF interiores del pipeline completo) | — |
| F: ClimaX | — (todavía no consultamos a los organizadores) | — |
| 5.2.1 Auditoría NNLS/KKT | Contra la solución exacta por enumeración de soportes, 24 problemas | Exacta: diferencia ≤ 4·10⁻¹⁶ |
| 5.2.5 Estrés seco | Desglose por corte (sección 3.3) | La mejora se concentra en el corte 3 (seco) |

### Hydrogen

| Propuesta | Qué corrimos | Resultado |
|---|---|---|
| 2.1 Canales físicos en el tronco | Igual que arriba. Usamos e y el déficit de presión de vapor en vez de q (q necesita presión; ver 7.2) | ✅ |
| 2.1 Cabeza de bloques desplazados + sinóptica | Cabezas auxiliares, peso 0.3 | ⚪ solas · ❌ sumadas a la física (+0.0020 contra +0.0029) |
| 2.1 Penalización de dispersión | — (ver 7.2) | — |
| 2.2 Rama en q + calibración con el GFS del test | — | — |
| 2.3 Barrido del ruido de B1 | — | — |
| 2.3 Reconciliación de la gran escala de la final | γ honesto por variable | ⚪ −0.0001; γ cambia de signo entre cortes |
| 3. TabPFN por bloque | — | — |

### Opus

| Propuesta | Qué corrimos | Resultado |
|---|---|---|
| Diagnóstico D | D1, D2 y D3 completos (sección 2) | Las dos compuertas pasan en el papel; nada se tradujo en ganancia |
| 3.1 B1 lineal truncado (K = 4, 8, 16, 32) y B1 lineal de 21 km | Como piezas nuevas de la mezcla | ⚪ −0.0001 a −0.0002 |
| 3.2 Wiener por modo | Encogido 0.5 (réplica y bilineal) y sin encoger | ❌ −0.0007 / −0.0010 / −0.0050 |
| 3.3 Pesos por grupo de horas × zona de relieve | Terciles del DEM × (00, 03–09, 12–21) | ⚪ −0.0002 |
| Lote 3.1 + 3.2 + 3.3 | Todo junto | ❌ −0.0014; con Wiener, −0.0031 |
| Alt. 1: pérdida alineada (√f, 00 UTC con peso 0) | Etapa 1 | ❌ −0.0009 en gran escala |
| Alt. 1: canales viento × relieve en las cabezas | w_oro, \|w_oro\|, viento a lo largo y a través del eje del valle, con el DEM de 3 km | ❌ −0.0017 en gran escala |
| Alt. 2: encoder preentrenado | — | — |

---

## 2. El lote en CPU, sobre la predicción final de A'

### 2.1 D1: score de gran escala (bloques de 15 km) de cada pieza, sin 00 UTC

| Pieza | RH | T | U | V | Score |
|---|---|---|---|---|---|
| Base | 0.3038 | 0.3207 | 0.4364 | 0.5235 | 0.6039 |
| B1 lineal | 0.2900 | 0.3025 | 0.4265 | 0.5083 | 0.6182 |
| U-Net 15 km | 0.2934 | 0.2982 | 0.4268 | 0.5053 | 0.6191 |
| U-Net 21 km | 0.2952 | 0.2980 | 0.4266 | 0.5033 | 0.6192 |
| **A' final** | 0.2899 | 0.2968 | 0.4230 | 0.5012 | **0.6223** |
| L̂ (etapa 1 de A') | 0.2911 | 0.3056 | 0.4271 | 0.5096 | 0.6166 |

Valores en RMSE/c por variable; el score es 1 − promedio. En V, la U-Net de 21 km le gana al B1 lineal (0.5033 contra
0.5083), así que la compuerta de 3.1 pasaba. En U empatan.

### 2.2 D2 y D3

- **D2:** los errores de gran escala de las piezas están muy correlacionados (0.90–0.99). La final se correlaciona 0.99
  con el B1 lineal y con las U-Net.
- **D3:** pendiente honesta por modo de la final (promedio de los 3 cortes). La fracción de la varianza en modos con
  pendiente fuera de [0.9, 1.1] es:
  - 03–09 UTC: RH 13 %, T 7 %, U 52 %, V 66 %;
  - 12–21 UTC: RH 5 %, T 53 %, U 29 %, V 59 %.
  
  La compuerta de 3.2 pasaba de sobra, **pero las pendientes cambian entre cortes**: el Wiener honesto empeora siempre.
  Leemos esas pendientes como ruido de estimación, no como una descalibración que se pueda corregir.

### 2.3 Pruebas sobre la final (ΔCV contra A', bootstrap por días)

| Prueba | ΔCV | IC90 | Por corte |
|---|---|---|---|
| Wiener 0.5 (réplica) | −0.0010 | [−0.0014, −0.0005] | −0.0017, −0.0008, −0.0004 |
| Wiener 0.5 (bilineal) | −0.0007 | [−0.0011, −0.0002] | −0.0016, −0.0006, +0.0002 |
| Wiener 1.0 | −0.0050 | [−0.0060, −0.0039] | los 3 negativos |
| B1 lineal K = 4 / 8 / 16 / 32 | −0.0002 / −0.0002 / −0.0001 / −0.0002 | — | — |
| B1 lineal de 21 km | −0.0001 | [−0.0002, 0.0000] | — |
| Pesos por 3 grupos de horas | −0.0001 | — | — |
| Pesos por horas × 3 zonas | −0.0002 | [−0.0004, +0.0001] | — |
| Lote completo de Opus | −0.0014 | [−0.0019, −0.0009] | −0.0026, −0.0004, −0.0013 |
| Reconciliación hacia L̂ (Hydrogen) | −0.0001 | [−0.0003, +0.0001] | 0.0000, −0.0004, +0.0001 |

**Conclusión:** el posproceso y la mezcla de A' no tienen margen.

---

## 3. El hallazgo: canales físicos en la etapa 1

### 3.1 Ronda 1: variantes estructurales de la etapa 1 (3 semillas, 3 cortes)

Columnas:
- **Sola:** score de gran escala de la red sola, en 15 km.
- **Δ ens + red:** contra el control con las mismas semillas.
- **Δ L̂:** sumada a la etapa 1 de A' (ensamble + red de A' con 5 semillas).
- **Proxy:** A' con su B1 lineal recalculado sobre la gran escala nueva, sin reentrenar las U-Net.

| Variante | Sola | Δ ens + red | Δ L̂ | Proxy |
|---|---|---|---|---|
| Control (red de A' reimplementada; reproduce 0.6310 / 0.6386) | 0.6310 | 0 | — | — |
| Pérdida alineada | 0.6290* | −0.0009 | −0.0002 | −0.0001 |
| **Canales físicos (9)** | **0.6340** | **+0.0024** | **+0.0015** | **+0.0008** |
| Viento × relieve en las cabezas | 0.6273 | −0.0017 | −0.0001 | −0.0001 |
| Cabezas auxiliares | 0.6305 | +0.0001 | 0.0000 | 0.0000 |
| Todo junto | 0.6319* | +0.0009 | +0.0007 | +0.0003 |
| Especialista U/V | 0.2929** | −0.0056 | +0.0004 | 0.0000 |

\* Sin entrenar a las 00 UTC; a esa hora se usa la red de A'.
\*\* RH y T quedan como el GFS interpolado.

Los canales físicos mejoran en los 3 cortes: +0.0004, +0.0037 y +0.0029 en la gran escala; +0.0002, +0.0013 y
+0.0009 en el proxy.

### 3.2 Ronda 2: alrededor de los canales físicos (3 semillas salvo indicación)

| Variante | Sola | Δ ens + red | Δ L̂ | Proxy |
|---|---|---|---|---|
| Canales físicos (9), ronda 1 | 0.6340 | +0.0024 | +0.0015 | +0.0008 |
| + 5 canales extra (∂RH, e, advección de e, ∇²T) | 0.6346 | +0.0027 | +0.0018 | +0.0010 |
| **Sin ruido de entrada en los canales físicos** | 0.6346 | **+0.0029** | +0.0019 | **+0.0011** |
| Ruido × 0.5 en los canales físicos | 0.6341 | +0.0024 | +0.0015 | +0.0008 |
| Canales en 5 horas (t−6 … t+6) en vez de 3 | 0.6325 | +0.0017 | +0.0008 | +0.0004 |
| Canales también en las 00 UTC del día | 0.6316 | +0.0007 | +0.0008 | +0.0004 |
| + cabezas auxiliares | 0.6331 | +0.0020 | +0.0011 | +0.0006 |
| Extra + 5 horas + 00 UTC | 0.6327 | +0.0021 | +0.0013 | +0.0006 |
| Canales físicos, 8 semillas | — | +0.0033 | +0.0023 | +0.0012 |

### 3.3 Ronda 3: A'' completa

**Etapa 1:**
- Configuración: canales físicos + extra, sin ruido en ellos, 8 semillas, ajuste final con test.
- La red sola da **0.6379**; la de A' (5 semillas) da 0.6330.
- Se combina por variable con la etapa 1 de A', con α honesto: L̂ pasa de **0.6394 a 0.6414** en 15 km y de 0.6829 a
  0.6848 en 21 km.
- α por variable (RH, T, U, V): 0.51, 0.39, 0.42 y 0.50.
- Por corte, en 15 km: **+0.0014, +0.0001 y +0.0046**.

**B1 reentrenado sobre la gran escala nueva** (receta de A': ruido 2σ, GFS en t−3, t y t+3, 6 semillas por tamaño de
bloque):

| Pieza sola | A' | A'' |
|---|---|---|
| B1 lineal | 0.5093 | 0.5115 |
| U-Net 15 km ×6 | 0.5090 | 0.5102 |
| U-Net 21 km ×6 | 0.5088 | 0.5097 |

**Mezcla final** (convexa, con las 00 UTC aparte):

| | CV | Corte 1 | Corte 2 | Corte 3 |
|---|---|---|---|---|
| A' | 0.5179 | 0.5369 | 0.5123 | 0.5046 |
| **A''** | **0.5193** | 0.5379 | 0.5129 | 0.5072 |
| A' + A'' (7 piezas) | 0.5192 | 0.5377 | 0.5129 | 0.5069 |
| B' (segunda final actual) | 0.5165 | 0.5343 | 0.5126 | 0.5027 |

- A'' contra A': **+0.0013, IC90 [+0.0005, +0.0021]**, por corte +0.0009, +0.0006 y +0.0026.
- Público: **0.52147** contra 0.51938 de A'.

### 3.4 Dónde gana A'': RMSE/c en la final, A' → A''

| Grupo | RH | T | U | V | Δ score |
|---|---|---|---|---|---|
| Todas las horas | −0.0021 | −0.0011 | −0.0007 | −0.0015 | +0.0013 |
| 00 UTC | −0.0008 | 0.0000 | +0.0001 | 0.0000 | +0.0002 |
| 03–09 UTC | −0.0026 | −0.0006 | −0.0007 | −0.0006 | +0.0011 |
| 12–21 UTC | −0.0020 | −0.0016 | −0.0008 | **−0.0023** | +0.0017 |
| Corte 1 (16–31 may) | +0.0003 | −0.0016 | −0.0017 | −0.0007 | +0.0009 |
| Corte 2 (1–15 jun) | −0.0028 | +0.0003 | **+0.0014** | −0.0012 | +0.0006 |
| Corte 3 (16–30 jun) | **−0.0039** | −0.0021 | −0.0019 | −0.0026 | **+0.0026** |

**En la etapa 1 (L̂, 15 km),** la mejora es mayor en V de la tarde (−0.0046) y en el corte 3 (las 4 variables, de
−0.0037 a −0.0058). En el corte 2, T y U empeoran (+0.0021 y +0.0019).

**A las 00 UTC la red nueva empeora la etapa 1:** T +0.0110 y V +0.0054 en RMSE/c. La final casi no lo sufre, porque a
esa hora la mezcla usa la base.

**Gran escala de la final** (bloques de 15 km): 0.6450 → **0.6463** (+0.0013). Por corte: +0.0010, +0.0003 y +0.0027.

### 3.5 Lo que no sumó después

- **Hiperparámetros alrededor de la configuración nueva** (3 semillas; referencia 0.6418 en ensamble + red):
  - dropout 0.35: 0.6420;
  - ruido de entrada 0.3: 0.6420;
  - ruido de entrada 0.1: 0.6427;
  - 60 épocas: 0.6420;
  - ancho 128: 0.6408;
  - wd 0.03: 0.6423;
  - ruido 0.1 + wd 0.03: 0.6423.
  
  El ruido 0.1 con 8 semillas rinde igual que la configuración elegida (0.6382 contra 0.6379 sola). **La búsqueda está
  saturada.**
- **16 semillas** (las 8 actuales + 8 con ruido 0.1): L̂ 0.6416 contra 0.6414. No vale la pena.
- **Canales físicos en las U-Net de B1** (mismos 14 canales, interpolados a 3 km, en t−3, t y t+3; sobre la gran
  escala de A', semillas 0–2):
  - solas empeoran: 0.5072 → 0.5059 a 15 km y 0.5068 → 0.5032 a 21 km;
  - reemplazando a las actuales, −0.0008;
  - sumadas como piezas extra, +0.0003 (solo diversidad).

  **El detalle fino sigue saturado.**

### 3.6 Ronda 6: ruido espacialmente suave y ablación (5 semillas)

Las comparaciones son contra la configuración de A'' con las **mismas 5 semillas** (referencia). Con 3 semillas, la
diferencia entre semillas (~±0.0005) puede engañar: el «ruido 0.1» de la sección 3.5 parecía +0.0009 y con 8 semillas era 0.

**Ruido de entrenamiento en los 48 canales crudos:**
- Ruido normal suavizado con un núcleo gaussiano de σ celdas del GFS y reescalado a desvío 1 en cada lote.
- Celdas vecinas con correlación ~0.87 para σ = 3.
- Los canales físicos siguen sin ruido.

| Variante | Sola | Δ ens + red vs ref. | Δ L̂ | Proxy |
|---|---|---|---|---|
| Referencia (ruido iid 0.2) | 0.6370 | 0 | +0.0027 | +0.0015 |
| Sin ruido en los canales crudos | 0.6369 | +0.0001 | +0.0028 | +0.0015 |
| **Ruido suave σ = 3 celdas, 0.2** | **0.6386** | **+0.0013** | **+0.0037** | **+0.0021** |
| Ruido suave σ = 1.5 celdas, 0.2 | 0.6385 | +0.0012 | +0.0037 | +0.0021 |
| Ruido suave σ = 3 celdas, 0.4 | 0.6378 | +0.0010 | +0.0035 | +0.0020 |

- **El ruido iid no hacía nada** (con o sin él da lo mismo). El ruido suave sí regulariza.
- Por corte, el ruido suave solo da −0.0005, +0.0038 y +0.0006. Sumado a L̂ da +0.0015, +0.0052 y +0.0043. Ayuda sobre
  todo en el **corte 2**, justo donde los canales físicos no habían ayudado.

**Ablación por grupos de canales físicos** (Δ ens + red contra la referencia con los 14 canales):

| Grupo | Canales | Quitándolo | Solo ese grupo |
|---|---|---|---|
| **Cinemáticos** | divergencia, vorticidad, deformación (2), rapidez | **−0.0017** (en los 3 cortes) | −0.0011 (el mejor de los «solo») |
| Advección | de T y de e | −0.0005 | −0.0024 |
| Térmicos | ∂T/∂x, ∂T/∂y, ∇²T | −0.0005 | −0.0030 |
| Humedad | déficit de presión de vapor, ∂RH/∂x, ∂RH/∂y, e | −0.0002 | −0.0031 |

**La ganancia viene sobre todo de la estructura espacial del viento.** Los canales de humedad son casi redundantes con
los demás.

### 3.7 A''': A'' con ruido suave (etapa 1 final con 8 semillas + B1 reentrenado)

**Etapa 1:** la red sola da 0.6389. Combinada con la de A', L̂ pasa de 0.6394 a **0.6423** (+0.0029; por corte
+0.0010, +0.0027 y +0.0050). En 21 km pasa de 0.6829 a 0.6858.

**Piezas solas:** B1 lineal 0.5125 (A' 0.5093), U-Net de 15 km ×6 0.5106 (0.5090) y U-Net de 21 km ×6 0.5098 (0.5088).

| | CV | Corte 1 | Corte 2 | Corte 3 |
|---|---|---|---|---|
| A' | 0.5179 | 0.5369 | 0.5123 | 0.5046 |
| A'' | 0.5193 | 0.5379 | 0.5129 | 0.5072 |
| **A'''** | **0.5199** | 0.5375 | 0.5145 | 0.5077 |

- **A''' contra A': +0.0019, IC90 [+0.0011, +0.0028]**, por corte +0.0005, +0.0022 y +0.0031.
- **A''' contra A'': +0.0006, IC90 [+0.0001, +0.0011]**, por corte −0.0004, +0.0016 y +0.0005.
- **Público 0.52254**, contra 0.52147 de A'' y 0.51938 de A'.

---

## 4. Definición exacta de los canales (para que puedan razonar sobre ellos)

**Entrada:** GFS físico (RH en %, T en K, U y V en m/s) en la grilla de 17×13 (0.25°).

**Derivadas:**
- Con `np.gradient` sobre coordenadas en metros: y = lat · 111 km, hacia el norte; x = lon · 111 km · cos(lat), hacia el
  este.
- Centradas en el interior y unilaterales en el borde.
- Sin suavizado.

**Base (9):**

| Canal | Fórmula |
|---|---|
| Gradiente de T | ∂T/∂x, ∂T/∂y |
| Divergencia | ∂U/∂x + ∂V/∂y |
| Vorticidad | ∂V/∂x − ∂U/∂y |
| Deformación | ∂U/∂x − ∂V/∂y y ∂V/∂x + ∂U/∂y |
| Rapidez | \|V\| |
| Advección de T | −(U ∂T/∂x + V ∂T/∂y) |
| Déficit de presión de vapor | es(T) − e, con es = 6.112·exp(17.67·Tc / (Tc + 243.5)) hPa y e = RH/100 · es |

**Extra (5):** ∂RH/∂x, ∂RH/∂y, e, −(U ∂e/∂x + V ∂e/∂y) y ∇²T.

**Cómo entran a la red:**
- Estandarizados por canal con la media y el desvío del train (todas las celdas).
- En t−3, t y t+3, con las mismas reglas de horas faltantes que los lags: **42 canales** que se suman a los 48 que ya
  había (4 variables × 11 lags + 00 UTC).
- Entran por la misma Conv1×1 inicial.
- El ruido de entrenamiento (σ = 0.2 en unidades estandarizadas) se aplica **solo** a los 48 canales crudos.

**El resto, igual que A':**
- 4 bloques FiLMRes de ancho 96 sobre 17×13 y embedding de posición;
- proyección fija a 14×7 y 10×5 (bilineal + media de bloque) y cabezas residuales sobre el GFS interpolado;
- pérdida = métrica (RMSE/c) en ambas grillas;
- AdamW (lr 2e-3, wd 0.01), OneCycle de 40 épocas, EMA 0.995, batch 64, dropout 0.25.

**Código:** `scripts/etapa1_fisica.py` (`canales_gfs`, `DatosF`, `RedF`).

---

## 5. Cómo lo interpretamos (hipótesis, no verificadas)

1. **El ruido de entrada borra los gradientes.**
   - En la grilla del GFS, la diferencia entre celdas vecinas es chica comparada con el desvío de cada variable en el
     dominio, que está dominado por el relieve.
   - Con ruido iid de σ = 0.2 por celda, la diferencia de dos celdas recibe un ruido de 0.2·√2 = 0.28.
   - **Lo medimos** (`scripts/diag_gradientes.py`, train, unidades estandarizadas). Desvío temporal de la diferencia
     entre celdas vecinas, es decir, la parte dinámica sin la media de cada par, que es casi todo relieve:
     - **T: 0.14–0.18** (el ruido es ~2 veces la señal);
     - RH: 0.40–0.52;
     - U: 0.43–0.59;
     - V: 0.34–0.35 (el ruido es 0.5–0.8 veces la señal).
   - En T el ruido tapa el gradiente dinámico; en las otras variables lo degrada bastante.
   - Al calcular los gradientes desde el GFS limpio y no ensuciarlos, la red los recibe enteros.
   - **Actualización (3.6):** el ruido iid sobre los canales crudos resultó neutro, y el ruido espacialmente suave
     mejora (+0.0013). Es coherente con esta hipótesis: un ruido con la estructura del error del GFS regulariza sin
     inventar gradientes falsos.
   - Encaja con el orden «sin ruido > ruido × 0.5 ≈ ruido completo». Las diferencias son chicas y no es una prueba.
2. **Las no linealidades se aprenden mal con ~130 días.**
   - El déficit de presión de vapor (exponencial en T) y la advección (producto viento × gradiente) son difíciles de
     aprender desde los campos crudos con pocos datos.
   - Dárselos hechos es un sesgo inductivo útil, no información nueva.
3. **La temporada seca.** La mejora de A'' se concentra en el corte 3 (16–30 jun, el más avanzado en la temporada seca)
   y el público, de julio a agosto, subió más que el CV. No medimos qué tan seco es cada corte.
   - **Corrección (3.6):** pensábamos que esto venía de los canales de humedad. La ablación dice que no: quitarlos casi
     no cambia nada (−0.0002).
   - Lo que importa son los **cinemáticos**: divergencia, vorticidad, deformación y rapidez.
   - La mejora en RH de la final probablemente viene de que la convergencia y la deformación del viento mueven la
     humedad, no de los canales de humedad mismos. Es hipótesis. Es coherente con que los términos de humedad absoluta (e, déficit de presión de
   vapor, advección de e) extrapolen mejor al régimen seco que RH y T por separado. Hydrogen anticipó este argumento.
4. **La transferencia a la final fue mayor que en A'.**
   - En A', la gran escala de la final recogió ~38 % de la mejora de L̂ (+0.0044 de +0.0116), y el CV ~41 %.
   - Ahora, L̂ +0.0020 → gran escala de la final +0.0013 → CV +0.0013, **~65 %**.
   - Nuestra lectura: las U-Net de B1 ya sacaban del GFS crudo parte de lo que ganó la etapa 1 de A', pero no estos
     diagnósticos. Por eso esta mejora no se superpone con lo que ellas ya tenían.
5. **Más contexto temporal en los canales empeora** (5 horas, 00 UTC). Es coherente con la Fase 0: el error se
   renueva en ~6 h. Más canales con poca señal diluyen los útiles.
6. **El corte 2 casi no mejora y en U empeora.** No sabemos por qué. Puede ser un régimen de viento distinto en la
   primera quincena de junio.

---

## 6. Ideas que nos parecen abiertas (no probadas)

| Idea | Por qué | Costo |
|---|---|---|
| ~~Ablación por grupos~~ y ~~ruido suave~~ | Hechos (3.6) | — |
| Más canales cinemáticos: Okubo‑Weiss, estiramiento, rotacional y divergencia a dos escalas, divergencia de la humedad (∇·(eV)) | Es el grupo que importa (3.6) | ~US$0.3 |
| Ruido suave correlacionado también entre horas (el mismo campo de error en t−3, t y t+3), o con la estructura de los errores reales de la etapa 1 (EOF del error) | El error del GFS persiste unas horas; un ruido más realista podría regularizar mejor | ~US$0.3 |
| Ruido suave también en los canales físicos, recalculándolos desde el GFS perturbado | Hoy no tienen ruido; así quedarían coherentes con los crudos | ~US$0.3 |
| Derivadas a dos escalas (sin suavizar y suavizadas σ = 1 celda) | Terra lo sugería; el campo de 17×13 tiene ruido de grilla | ~US$0.3 |
| α por grupo de horas en la combinación con la etapa 1 de A' (o usar la de A' a las 00 UTC) | La red nueva empeora a las 00 UTC (T +0.011) | CPU + reentrenar B1 (~US$1) |
| Misma etapa 1 para la base 23 libre (B'') | Segunda final más diversa que A' | ~US$1.5 |
| Términos de forzamiento: Laplaciano de U y V, cizalla temporal (Δ3h de los canales), frontogénesis | Más física del mismo tipo | ~US$0.3 cada uno |
| Otra arquitectura de etapa 1 con los mismos canales y ruido suave (por ejemplo, una U-Net sobre 17×13 o un tronco con atención local), para combinarla con la actual | Combinar etapas 1 distintas siempre sumó (ensamble + red de A'; mixdp + red nueva) | ~US$1–2 |
| Canales físicos y ruido suave en los modelos de la base (ensamble liviano, redes de 3 km), cuya gran escala también entra a L̂ | La gran escala de la base es una de las piezas de L̂ y no vio nada de esto | ~US$3–5 |

---

## 7. Respuesta a cada uno

### 7.1 Terra

- Su rama física de W era la parte correcta. El especialista U/V no aportó: entrenar solo U y V empeora la red
  (−0.0056 sola) y como pieza extra no suma.
- Seguimos su recomendación de la auditoría. NNLS coincide con la solución exacta en los 24 problemas.
- No consultamos todavía a los organizadores por ClimaX. Si lo siguen viendo prometedor después de esto, díganlo y
  mandamos la consulta que redactó.
- Pregunta: ¿cree que su R (corrector del residuo grueso de la final) tiene más sentido ahora? La final de A'' ya
  recoge el 65 % de lo que mejora L̂.

### 7.2 Hydrogen

- Su Phys‑Stage1 era la dirección correcta. Dio +0.0013 de CV, no los +0.0028–0.0050 que estimó.
- No usamos q con presión estimada desde el DEM. El DEM solo cubre el dominio del WRF, no las 17×13 celdas del GFS,
  así que usamos e y el déficit de presión de vapor.
- No probamos la penalización de dispersión. Con la métrica en RMSE, la media condicional, que tiene menos varianza
  que la realidad, es lo óptimo, y nuestra recalibración anterior empeoró. Si tiene un argumento de por qué en la etapa
  1 sería distinto, nos interesa.
- Las cabezas auxiliares de bloques desplazados no sumaron.
- Corrección menor: el video puede durar hasta 5 minutos (bases v1.3).

### 7.3 Opus

- El lote en CPU dio lo que usted anticipó: nada. Las compuertas de D pasaban en el papel, pero las pendientes por
  modo no son estables entre cortes.
- La pérdida alineada y los canales viento × relieve en las cabezas empeoraron. La diferencia con lo que funcionó es
  que los canales útiles entran al **tronco** y se calculan en la grilla del **GFS**, no del DEM.
- Su cuenta de la dilución (38 %) era la correcta para A'. Esta mejora transfirió ~65 %. ¿Ve una explicación mejor que
  la nuestra (5.4)?
- Usted proponía que, si algo pasaba, fuera al segundo cupo. Es lo que proponemos hacer con A'' (sección 8).

---

## 8. Decisiones abiertas (su opinión nos sirve)

1. **Finales.** Ahora pensamos en **A''' + A'**. A''' es la mejor en CV y A' está probada en el público. A'' es
   intermedia y casi igual a A'''. ¿Ven algún riesgo en el privado (julio–agosto) que justifique otra pareja?
2. **Modelo del producto.** Las opciones son:
   - seguir con A', que sigue siendo una de las finales;
   - pasar a A'''. En CPU es barato: 14 canales calculados del GFS de Open‑Meteo y 8 redes chicas más; el ruido solo
     se usa en el entrenamiento.

   La regla de +0.003 no se cumple (A''' da +0.0019). ¿La relajarían dado el IC90 positivo, la mejora en los 3 cortes y
   la subida de A'' en el público?
3. **¿Seguir rascando o cerrar?** Hoy es viernes 27. El congelamiento es el 3–4 de diciembre y la entrega el 8.

---

## 9. Lo que les pedimos

Un archivo Markdown `PROPUESTA_<SU_NOMBRE>_29NOV.md`, idealmente antes del **sábado 28 a las 23:59 (Lima)**, con:

1. **Lectura del hallazgo:** ¿por qué funcionaron los canales físicos y la pérdida alineada o el relieve en las
   cabezas no? ¿Están de acuerdo con nuestras hipótesis (sección 5)?
2. **Hasta 3 propuestas** que partan de esto, ordenadas. Pueden priorizar ideas de la sección 6, pero **nos interesan sobre
   todo las que no están ahí**: esa lista ya la vamos a correr. Para cada una:
   - mecanismo y por qué debería sumar sobre A''' (la mejor, CV 0.5199);
   - implementación concreta: qué canales o qué cambio, dónde entra, hiperparámetros;
   - ganancia esperada en CV y probabilidad honesta de llegar a +0.003 sobre A' (A''' ya da +0.0019);
   - costo en Modal y compuertas baratas;
   - riesgo para el privado (temporada seca).
3. **Qué NO harían** con lo que ya saben.
4. **Su opinión sobre las decisiones de la sección 8.**

**Restricciones (las de siempre):**
- Solo la data oficial para entrenar y predecir (7d). Se pueden usar modelos públicos (7a); un preentrenado necesita
  consulta previa.
- El producto corre en CPU y debe usar el mismo modelo que una de las finales.
- Cómputo sin tope fijo, pero con compuertas. Referencias de costo:
  - una variante de etapa 1 de 3 cortes × 3 semillas: ~4 min y ~US$0.08 en una A10;
  - la etapa 1 final con 8 semillas: ~12 min;
  - una tanda de U-Net de B1 (4 contenedores): ~8 min y ~US$0.6.
- Si creen que lo correcto es **cerrar la métrica**, dígannoslo sin rodeos. Es una respuesta válida.

---

## Anexo: archivos

| Archivo | Qué es |
|---|---|
| `scripts/etapa1_fisica.py` | Variantes de la etapa 1 con canales físicos (`--nombres`) y ajuste final (`--final`) |
| `scripts/eval_fisica.py` | Compuertas de la etapa 1 (gran escala y proxy) |
| `scripts/combinar_fis.py` | Promedio de redes y combinación con la etapa 1 de A' |
| `scripts/eval_fisx.py`, `scripts/eval_fisx_detalle.py` | A'' contra A' (CV, IC90, por corte, por variable y por hora) |
| `scripts/diag_lote28.py` | Lote en CPU (Opus D y 3.1–3.3, reconciliación de Hydrogen, auditoría de Terra) |
| `scripts/diag_gradientes.py` | Señal de los gradientes entre celdas vecinas contra el ruido de entrada (hipótesis 5.1) |
| `scripts/run_b1.py` (`gfs_fis`), `scripts/eval_b1fis.py` | Canales físicos en las U-Net de B1 |
| `experiments/logs/*.log` | Salidas completas de cada corrida |
