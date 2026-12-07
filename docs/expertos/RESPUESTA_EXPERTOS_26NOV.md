# Respuesta a los expertos · Qué pasó con sus propuestas y qué aprendimos
**Equipo SciTeX · Hackathon IA PUCP 2026 · Downscaling GFS → WRF (3 km) en la Cordillera Blanca**
**Fecha:** 26 de noviembre de 2026 (Lima)

Este documento responde a los tres planes que recibimos el 25 de noviembre por la noche. Los tres se basaron en `CONTEXTO_PARA_EXPERTO.md` (25 nov, 9:30 p. m.):

| Aquí lo llamamos | Documento |
|---|---|
| **Experto A** | «Arquitectura avanzada y ecosistema metodológico para superar el techo de emulación WRF (3 km)» |
| **Experto B** | «Plan para mejorar la métrica» (marco de error de medición, diagnósticos D1–D6) |
| **Experto C** | «Plan maestro de investigación y optimización de la métrica», v2.0 (B2, oráculos, CoarseNet) |

Las secciones 0 a 5 y 7 a 8 son comunes a los tres. La sección 6 tiene una respuesta para cada uno.

---

## Índice

0. Resumen
1. Qué cambió desde que nos escribieron
2. Qué pasó con cada propuesta
3. El hallazgo: la etapa 1 profunda
4. Lo que probamos después y no sumó
5. Lecciones
6. Respuesta a cada experto
7. Estado actual y restricciones
8. Preguntas para ustedes
- Anexo A. Tablas completas
- Anexo B. La red de etapa 1
- Anexo C. Nombres que usamos

---

## 0. Resumen

- **Nuevo récord:** público **0.51938** (antes 0.51599) y CV **0.5179** (antes 0.5131).
  - Frente a la versión anterior del producto, la mejora es **+0.0049**, con IC 90 % [0.0032, 0.0066] por bootstrap de días y Diebold-Mariano p = 0.0004 (44 días).
  - Mejora en los 3 cortes: +0.0032, +0.0043 y +0.0070.
  - Pasa los protocolos de aceptación de los tres.
- **De dónde vino:** de la **etapa 1**, no de B1. Entrenamos una red que predice *solo* la gran escala (medias de bloques de 15 y 21 km) desde el GFS y la combinamos con la gran escala del ensamble. La gran escala mejoró **+0.0116**; luego reentrenamos B1 sobre ella.
- **La idea estaba en sus documentos**, pero no como prioridad:
  - Experto C: **C01 (CoarseNet residual)**, prioridad P1 detrás de B2.
  - Experto A: **1.3 (ConvGRU sobre los bloques 14×7 y 10×5)**, prioridad P3.
  - Experto B: «etapa 1 no lineal a escala de bloque», entre las ideas de **bajo valor**.
- **Lo que priorizaron para B1 dio entre −0.0064 y +0.0006, y nada llegó al público:** ruido realista, Berkson, nivel de ruido como entrada estilo FFDNet, σ por hora, B2 y calibración.
- **El diagnóstico que apuntó al lugar correcto fue el D2 del Experto B.** La gran escala del ensamble tenía un R² muy bajo, por ejemplo 0.15–0.19 en V por la tarde. El remedio que proponía, calibrar con a + b·ĉ, empeoró. El problema era señal faltante, no mala calibración.
- **Después de este salto la métrica volvió a su techo:**
  - búsqueda de 33 configuraciones de la red: +0.0005 a +0.001 en la gran escala;
  - combinar redes parecidas: +0.0017 en la gran escala;
  - otras familias (ridge y LightGBM): restan.
- **Finales propuestas:**
  - **A'** (`ens_etapa1dp_simple`, el modelo del producto; público 0.51938);
  - **B'** (`ens_23dp`, la misma receta sobre otra base; público 0.51937).
- **Les pedimos una opinión** sobre lo que queda (sección 8), sobre todo el viento de la tarde en la gran escala, que sigue con R² ≈ 0.2.

---

## 1. Qué cambió desde que nos escribieron

| | 25 nov, 9:30 p. m. (lo que leyeron) | 26 nov |
|---|---|---|
| Mejor público | 0.51599 (`23_libre` + B1 iterado) | **0.51938** (A') |
| Modelo del producto | CV 0.5131 · público 0.51542 | **CV 0.5179 · público 0.51938** |
| Segundo del público | wslm 0.50840 | NoTeX 0.50867 (wslm 0.50840) |
| Gran escala (bloques de 15 km) | 0.6278 | **0.6394** |
| App | Sin B1 | Corre A' completo desde pesos guardados (CPU, 108 h en 14 s) |

**Cronología del 26 nov (madrugada):**
1. Diagnósticos D1, D2, D3 y D6, B2 y calibración. Fueron neutros o negativos.
2. Tanda 9 sobre el modelo de ruido de B1. Solo sumó el nivel de ruido como entrada.
3. «Último intento» D, que junta lo poco que sumaba: +0.0008 de CV, −0.0003 en el público.
4. Etapa 1 profunda en Kaggle (GPU T4, 134 min): A', público 0.51938.
5. Búsqueda y alternativas para la etapa 1, y la segunda final B'.

---

## 2. Qué pasó con cada propuesta

**Leyenda:** ✅ funcionó y llegó al público · 🟡 suma algo en CV, bajo el umbral · ❌ no suma o empeora · ⚪ no lo probamos.

### 2.1 Sobre B1 y el ruido (la prioridad 1 de los tres)

| Propuesta | De quién | Esperado | Medido | |
|---|---|---|---|---|
| Nivel de ruido como entrada (FFDNet), con ruido de errores reales (bootstrap) y k elegido por hora | A (2.1), B (4b), C (U01) | A: +0.0025 a +0.0040 | +0.0003 (liviano) y +0.0006 (`23_libre`), en los 3 cortes. Subido sobre `23_libre`: 0.51475 (base 0.51599) | 🟡 |
| σ del ruido por hora | B (4c), C (U01) | — | ≈ 0 | ❌ |
| Error de Berkson, con λ = 1 − s²/Var(c) | B (4a) | Parte de +0.000 a +0.004 | **Mucho peor** (0.40–0.49 sola, contra 0.5038). Ver la sección 5.4 | ❌ |
| Berkson + nivel, y Berkson con bootstrap | B (V3, V4) | — | Peor que la referencia | ❌ |
| Ruido elegido por hora sin reentrenar (D1 + 5.4) | B | — | 0.0000 en la mezcla. En el corte 3, la red sola pasa de 0.4895 a 0.4900 | ❌ |
| Calibración posterior de la gran escala, ĉ' = a + b·ĉ | B (5.3) | — | −0.0002 a −0.0064 | ❌ |
| Mitad con ĉ real de una etapa 1 barata (V6) | B (4d) | — | — | ⚪ |
| Scheduled sampling / DAgger con OOF real | A (2.3), C (U04) | A: dentro de +0.0025 a +0.0040 | — | ⚪ |
| Marginalización con muestras antitéticas | C (U03) | — | — | ⚪ |
| Gran escala en t−3, t y t+3 para B1 (B1 lineal temporal) | B (5.1, D5) | — | +0.0005 en la mezcla (dentro de D) | 🟡 |

### 2.2 Sobre la mezcla y la escala

| Propuesta | De quién | Medido | |
|---|---|---|---|
| **B2:** stacking por escala (gran escala y detalle con pesos propios) | C (B2-01, «primera apuesta») | −0.0001 (5×5) y −0.0002 (7×7) | ❌ |
| Reconciliación MinT entre escalas | A (5.2) | No probada. B2 es su pariente más cercano | ⚪ |
| Stacking ponderado por régimen seco | A (5.1) | No probado. Los pesos por antigüedad y adversariales ya no ayudaban (24 nov) | ⚪ |
| Shrinkage a la climatología a las 18 y 21 UTC | A (5.3) | No probado. La calibración posterior (B 5.3) empeoró | ⚪ |
| Stacking como QP exacta | C (A04) | Ya lo hacíamos. Ver la sección 6.3 | — |

### 2.3 Sobre la etapa 1 (donde estuvo la ganancia)

| Propuesta | De quién | Prioridad que le dieron | Medido | |
|---|---|---|---|---|
| **CoarseNet residual:** δC en 14×7×4 inicializado en cero, FiLM, AdamW, EMA, lags | C (C01) | P1, después de B2 | **+0.0116 en la gran escala → +0.0049 en la final → público +0.0040.** Es casi lo que construimos (sección 3) | ✅ |
| ConvGRU sobre los bloques 14×7 y 10×5, anclada a las 00 UTC | A (1.3) | P3: +0.0020 a +0.0050 | No es recurrente, pero comparte bloques y ancla a las 00 UTC. El resultado cae **dentro de su rango** | ✅ (pariente) |
| Etapa 1 no lineal a escala de bloque | B (sección 6) | Bajo valor | Fue lo que funcionó | ✅ |
| Trayectoria diaria (TCN sobre las 24 h → 8 horas juntas) | C (C02), A (1.1, 1.3) | P1 / P3 | No probada. **Es nuestra primera candidata** (sección 8) | ⚪ |
| Coeficientes EOF del residuo con ridge, PLS, etc. | C (D03) | P0/P1 | Ridge sobre PCs del GFS: 0.5439 sola. LightGBM por EOF: 0.5001. Ambos restan en la combinación (sección 4) | ❌ |
| Incrementos ΔY respecto de Ŷ_00 | A (1.1) | P3 | No probado tal cual. Una prueba barata de un emulador alineado a las 00 UTC (25 nov) salió 40–70 % peor en la gran escala | ⚪ |

### 2.4 Diagnósticos y protección del privado

| Propuesta | De quién | Resultado |
|---|---|---|
| D1: ruido por hora | B | El óptimo depende poco de la hora; con selección anidada no suma |
| **D2: calibración de la etapa 1** | B | **Var(ĉ)/Var(c) entre 0.27 y 0.90 y R² muy bajo en el viento.** Señaló el lugar correcto (secciones 3.4 y 5.2) |
| D3: n efectivo del error de gran escala | B | Entre 7 y 20 de 98 celdas (RH 7.1, T 12.8, U 19.9, V 16.0). El error de gran escala está muy correlacionado en el espacio |
| D4: memoria del suelo · D5: oráculo t±3 | B | D4 no lo corrimos. De D5 tomamos directamente el B1 lineal temporal (+0.0005) |
| D6: cobertura y desacuerdo en el test | B, C (G01) | Fuera de rango 1.7–3.6 %; desacuerdo test/validación 0.78–1.02. **Sin alarma** con su regla (> 5 % y > 1.5), así que no encogimos nada |
| Oráculos con la gran escala verdadera | C (D02) | Ya lo teníamos: un B1 lineal con la gran escala verdadera llega a 0.675. Por eso atacamos la etapa 1 |

### 2.5 Ideas que no probamos

- **Experto A:**
  - variables termodinámicas (q y θ), su P1;
  - U-FNO;
  - multitarea para los pozos de aire frío;
  - pérdida con Sobel y FFT;
  - Helmholtz;
  - Mamba;
  - AdaBN y anclaje transductivo;
  - self-training.
- **Experto C:**
  - registro espacial (STN);
  - matriz local de viento (V01);
  - FNO, LIIF y DeepONet;
  - G02–G05.
- **Experto B:** memoria del suelo y RH vía punto de rocío.

Algunas siguen abiertas; en la sección 8 les preguntamos cuáles priorizarían.

---

## 3. El hallazgo: la etapa 1 profunda

### 3.1 La hipótesis

B1 separa el problema en dos:
- **Gran escala → detalle fino:** casi determinista dentro del WRF (oráculo lineal 0.675).
- **GFS → gran escala:** dominado por la deriva interna del WRF desde las 00 UTC.

Antes, la gran escala que recibía B1 salía de **promediar en bloques las predicciones del ensamble base**. Pero esas redes se entrenaron para el campo completo de 3 km, un objetivo muy ruidoso por el detalle fino. La única etapa 1 dedicada que habíamos probado era lineal, y salió ~45 % peor.

La hipótesis: si el objetivo de entrenamiento es directamente la media de bloque, la red aprende una señal mucho más limpia. Promediar 25 o 49 píxeles quita casi todo el detalle fino. Es el mismo principio que hizo funcionar a B1, aplicado a la etapa 1.

### 3.2 La red

Detalle en el Anexo B.

- **Entrada:** el GFS estandarizado (4 variables en 17×13) en 11 horas: t−12, −9, −6, −3, −2, −1, 0, +1, +2, +3 y +6. A eso se suma el GFS de las **00 UTC del mismo día**, cuando arranca la corrida del WRF, y un mapa de posición aprendible.
- **Tronco:** 4 bloques residuales con FiLM por la hora (24 one-hot + seno y coseno), en la grilla 17×13, con 96 canales.
- **Proyección fija a cada grilla gruesa:** una matriz que hace la interpolación bilineal a 3 km y promedia por bloque. Así la red trabaja en la grilla del GFS y «aterriza» exactamente en los bloques del WRF.
- **Cabeza por tamaño de bloque (14×7 y 10×5):**
  - entran el tronco proyectado, el GFS interpolado de esa grilla y un mapa aprendible por celda;
  - pasan por 2 bloques FiLM;
  - salen como un **residuo sobre el GFS interpolado**, con la salida inicializada en cero.
- **Pérdida:** la métrica oficial (RMSE_k / c_k) en ambas grillas.
- **Entrenamiento:** AdamW (lr 2e-3, wd 0.01), OneCycle, 40 épocas, batch 64, EMA 0.995, dropout 0.25 y **ruido gaussiano 0.2 en la entrada**. Tiene 1.4 M de parámetros y usa 5 semillas.
- **Validación:** origen móvil de 3 cortes, igual que todo lo demás.

### 3.3 La combinación con el ensamble

No reemplazamos la gran escala del ensamble: la **combinamos por variable**. La combinación es convexa y el α del OOF de cada corte se ajusta con los otros dos (honesto). Los pesos de la red en el bloque de 15 km son 0.69 (RH), 0.53 (T), 0.51 (U) y 0.61 (V).

Métrica oficial sobre la grilla gruesa:

| Gran escala | Bloques 15 km | Bloques 21 km |
|---|---|---|
| Ensamble (la de antes) | 0.6278 | 0.6727 |
| Red de etapa 1 sola | 0.6330 | 0.6763 |
| **Combinación honesta** | **0.6394** (+0.0116; por corte +0.011 / +0.010 / +0.014) | **0.6829** (+0.0102) |

La red sola ya supera al ensamble. La combinación suma más porque los errores de ambas son distintos.

### 3.4 Qué cambió en la gran escala (D2 antes y después)

Calculamos el D2 del Experto B con la gran escala de 15 km:
- pendiente de c sobre ĉ;
- Var(ĉ)/Var(c);
- R² de las anomalías respecto de la media de cada celda y hora.

Tabla completa en el Anexo A.3. **R² antes → después:**

| Hora UTC | RH | T | U | V |
|---|---|---|---|---|
| 00 | 0.93 → 0.93 | 0.96 → 0.94 | 0.97 → 0.96 | 0.93 → 0.90 |
| 03 | 0.76 → 0.78 | 0.66 → 0.71 | 0.37 → 0.41 | 0.34 → 0.37 |
| 06 | 0.69 → 0.71 | 0.62 → 0.64 | 0.38 → 0.38 | 0.24 → 0.27 |
| 09 | 0.66 → 0.69 | 0.58 → 0.60 | 0.36 → 0.39 | 0.16 → 0.21 |
| 12 | 0.69 → 0.72 | 0.66 → 0.69 | 0.34 → 0.37 | 0.15 → 0.20 |
| 15 | 0.76 → 0.79 | 0.71 → 0.76 | 0.54 → 0.57 | 0.16 → 0.23 |
| 18 | 0.77 → 0.79 | 0.77 → 0.79 | 0.62 → 0.63 | 0.19 → 0.22 |
| 21 | 0.69 → 0.71 | 0.72 → 0.76 | 0.56 → 0.58 | 0.17 → 0.21 |

**Qué dice la tabla:**
- La mejora es pareja en todas las horas menos las 00 UTC, donde el WRF acaba de arrancar desde el GFS. Esa hora la cubre aparte el modelo de arranque.
- **V por la tarde sigue con R² ≈ 0.2 y Var(ĉ)/Var(c) ≈ 0.3–0.4.** Es la frontera actual.
- La pendiente de V se acerca a 1, de 0.72–0.80 a 0.78–0.86. La predicción nueva es menos «sobreconfiada».

### 3.5 Efecto en la métrica final

Con B1 reentrenado sobre la gran escala combinada, cada pieza sola queda así:

| Pieza (CV sola) | Sobre la gran escala vieja | Sobre la nueva |
|---|---|---|
| B1 lineal (ridge, gran escala verdadera de 15 km → 3 km) | 0.4977 | **0.5093** |
| U-Net B1 r2 (15 km, 6 semillas) | 0.5057 | **0.5090** |
| U-Net B1 r2_b7 (21 km, 6 semillas) | 0.5062 | **0.5088** |

**Mezcla final:** 4 piezas (base, B1 lineal, r2 y r2_b7), convexa por variable, con las 00 UTC aparte.
- Frente a la misma receta con la gran escala vieja: **+0.0051**, IC 90 % [0.0034, 0.0068], por corte +0.0040 / +0.0041 / +0.0072.
- Frente a la versión anterior del producto: **+0.0049**, IC 90 % [0.0032, 0.0066].

**Por variable y por hora** (tablas completas en el Anexo A):
- **Por variable**, RMSE/c antes → después:
  - RH 0.3351 → 0.3278;
  - T 0.3813 → 0.3762;
  - U 0.5673 → 0.5644;
  - V 0.6640 → 0.6598.
  - La parte de la pérdida no cambia: 17 / 20 / 29 / 34 %.
- **Por hora**, la ganancia es mayor por la tarde: 15 UTC −0.0079 y 21 UTC −0.0084 de RMSE/c. A las 00 UTC no cambia.
- **Por escala:**
  - el MSE de gran escala baja 5.7 % en RH, 2.7 % en T y 1.1–1.3 % en el viento;
  - el MSE fino baja 0.8–2.6 %;
  - **la gran escala sigue siendo el 70 / 55 / 49 / 51 % del MSE**, así que todavía queda margen ahí.

**Transferencia:** +0.0116 en la gran escala se convirtió en +0.0051 en la final (frente a la misma receta), un ~44 %. En el público llegó +0.0040: un 83 % de lo ganado en CV.

---

## 4. Lo que probamos después y no sumó

Antes de cerrar, probamos si la etapa 1 tenía más margen.

| Prueba | Resultado | Lectura |
|---|---|---|
| **Búsqueda de 33 configuraciones de la red** (ancho, profundidad, regularización, ruido de entrada, épocas, horas del GFS; 3 cortes, Modal A10) | La mejor supera a la elegida por +0.0005 a +0.001 en la gran escala (0.6394 contra 0.6384 en la misma evaluación) | La configuración elegida a mano ya estaba cerca del óptimo |
| **Combinar la red con otras configuraciones de la búsqueda** | +0.0017 en la gran escala. Con la transferencia del ~44 %, serían ~+0.0007 en la final | Bajo la regla de subida (+0.003) |
| **Otras familias para la etapa 1**, con origen móvil: ridge sobre PCs del GFS (+00 UTC) y LightGBM por EOF de la anomalía | Ridge 0.5439 sola y −0.0003 en la combinación. LightGBM 0.5001 sola y −0.0006 | Muy por debajo de la red (0.6330); no aportan diversidad útil |
| **B':** la misma receta sobre la base `23_libre` | CV 0.5165 (+0.0061 frente a su versión anterior) · público **0.51937** | Se transfirió igual de bien |
| **A' + B'** en una sola mezcla | CV 0.5174 (−0.0006 frente a A') | La correlación de sus errores es 0.996 |
| **D:** último intento antes de la etapa 1 (más semillas + B1 lineal temporal + nivel de ruido) | CV 0.5139 (+0.0008) · público 0.51517 (−0.0003) | Otra ganancia chica que no se transfiere |

**CV contra público con B1:**

| Envío | CV | Público | Cambio de CV | Cambio en el público |
|---|---|---|---|---|
| final-1 (`23_libre` + B1 iterado) | 0.5105 | 0.51599 | — | — |
| final-2 (liviano + B1, pesos guardados) | 0.5131 | 0.51542 | — | — |
| D (final-2 + mejoras chicas) | 0.5139 | 0.51517 | +0.0008 | −0.0003 |
| **A'** (final-2 con la etapa 1 profunda) | **0.5179** | **0.51938** | **+0.0048** | **+0.0040** |
| **B'** (final-1 con la etapa 1 profunda) | 0.5165 | 0.51937 | +0.0061 | +0.0034 |

---

## 5. Lecciones

### 5.1 El cuello de botella era la gran escala, no cómo B1 usa una gran escala imperfecta
- Experto B estimó que el 50–70 % del error es de gran escala y que «casi todo es irreducible».
- La parte de gran escala sí es la mayor, pero **no era irreducible con la información que ya teníamos**: una red dedicada recuperó +0.0116.
- Los +0.0003 a +0.0006 de todo el modelado del ruido muestran que B1 ya usaba bien la gran escala que recibía. Lo que faltaba era una gran escala mejor.

### 5.2 D2 encontró el lugar; el remedio era otro
- En el D2 de la gran escala vieja, **la pendiente de c sobre ĉ era ≈ 1 en casi todo, pero el R² era muy bajo** (V de tarde: 0.15–0.19).
- Una recta a + b·ĉ no puede subir el R²: solo reescala lo que ya está. Por eso la calibración empeoró (−0.0002 a −0.0064).
- Hacía falta **otro predictor**, no recalibrar el mismo.
- **Regla que nos llevamos:** si la pendiente es ≈ 1 y el R² es bajo, falta señal; hay que cambiar el predictor, no calibrarlo.

### 5.3 Las pruebas lineales subestimaron lo predecible
- Ridge sobre PCs del GFS logró 0.5439 en la gran escala; LightGBM por EOF, 0.5001; la red, 0.6330.
- Con la regla «pasar a MLP/TCN solo si los lineales muestran señal» (Experto C, D03), nos habríamos quedado sin la mejora.
- La no linealidad, o la combinación de muchas horas y lugares del GFS, era justo la señal que faltaba.

### 5.4 Cómo implementamos Berkson (y por qué quizá no fue una prueba justa)
- Usamos x = μ + λ(c − μ) + √λ·s·z con **μ y Var(c) calculadas sobre todas las horas a la vez** (por celda).
- Eso encoge la entrada hacia la media de todas las horas y aplasta el ciclo diario: la red sola cayó a 0.40–0.49.
- **No probamos una versión con μ_h y Var_h por hora.** Quizá no tendría ese problema. Lo dejamos como pregunta abierta (sección 8).

### 5.5 Los cambios estructurales llegan al público; los chicos no
- Con B1 y ahora con la etapa 1, las mejoras ≥ +0.003 de CV, en los 3 cortes y con sentido físico, se transfirieron entre el 55 y el 100 % (A' 83 %, B' 56 %).
- Las de ≤ +0.001 nunca se transfirieron: D, la red con nivel de ruido y la mega honesta.
- Su regla de subida (+0.002 a +0.003 con IC 90 % > 0 y el corte 3 sin empeorar) está bien puesta.

### 5.6 Un objetivo limpio rinde más que más entradas o más capacidad
- 61 variantes de B1 y la tanda de capas físicas (relieve según el viento, forzamiento solar, estabilidad) aportaron ≈ 0.
- Cambiar el **objetivo** de la etapa 1 (de 3 km a la media de bloque) aportó +0.0049.

---

## 6. Respuesta a cada experto

### 6.1 Experto A («Arquitectura avanzada y ecosistema metodológico…»)

**Lo que acertó:**
- Su ecosistema 1 (dinámica anclada a las 00 UTC, modelar en los bloques 14×7 y 10×5) es el pariente más cercano de lo que funcionó.
  - Nuestra red trabaja exactamente en esos bloques y recibe el GFS de las 00 UTC del día.
  - No es recurrente ni predice incrementos sobre Ŷ_00, pero el principio es el mismo.
  - Para P3 estimó **+0.0020 a +0.0050**; obtuvimos **+0.0049**.
- Su diagnóstico de dónde está el error coincide con lo medido:
  - el viento es el 63 % de la pérdida;
  - la peor hora es las 21 UTC;
  - hay deriva de gran escala desde las 00 UTC.
- Con la etapa 1 nueva, la mayor ganancia está justo a las 15 y 21 UTC.
- Su protocolo de aceptación se cumple: ΔCV +0.0049 ≥ +0.0020, el corte 3 mejora +0.0070 y el IC 90 % está por encima de 0.

**Lo que no funcionó:**
- **P2 (FFDNet con mapa de incertidumbre):** estimó +0.0025 a +0.0040 y medimos +0.0003 a +0.0006. En el público, la versión sobre `23_libre` bajó de 0.51599 a 0.51475.
  - Nuestra lectura: B1 ya era robusto al nivel de ruido (la curva del factor es casi plana entre 1.5 y 2: 0.5034 a 0.5038). Saber el nivel en cada muestra no le da información nueva.
- MinT y el stacking por régimen: no los probamos tal cual. B2, del Experto C, es lo más parecido a MinT y dio −0.0001.

**Lo que no probamos y nos interesa su opinión:**
- **q y θ (su P1, «riesgo muy bajo»).** No lo probamos porque B1 ya recibe T y RH, y la RH del test es más seca (37 % contra 62 % por la tarde).
  - ¿Cree que la ganancia sigue siendo +0.002 a +0.0045 ahora que la gran escala es mejor?
  - ¿Lo aplicaría en la etapa 1, en B1 o en ambas?
- **ConvGRU anclada a Ŷ_00 sobre los bloques (1.3).** Es la versión recurrente de lo que ya funciona. Ver la pregunta 2 de la sección 8.

### 6.2 Experto B («Plan para mejorar la métrica»)

**Lo que acertó:**
- **El D2.** Es el diagnóstico más útil de los tres documentos: mostró que la gran escala del ensamble era demasiado suave (Var(ĉ)/Var(c) 0.27–0.90) y con R² muy bajo en el viento. Apunta exactamente al lugar donde estaba la ganancia.
- **El D6 y su regla de acción.** Sin alarma: fuera de rango 1.7–3.6 % y desacuerdo 0.78–1.02. No encogimos pesos sin necesidad.
- **El D5 / 5.1** (gran escala en t±3 para B1): +0.0005 en la mezcla, en los 3 cortes. Chico pero real.
- **El protocolo:** selección anidada, aporte ≥ +0.0005 para entrar a la mezcla, pocos envíos públicos y registrar también lo negativo. Lo seguimos; por eso descartamos D aunque su CV subía.
- **La reproducibilidad:** pesos guardados, la submission rearmada solo desde los pesos (idéntica byte a byte) y B1 llevado al motor de la app.

**Lo que no funcionó:**
- **El marco de error de medición como prioridad 1:**
  - Berkson: −0.01 a −0.10 en la red sola;
  - σ por hora: ≈ 0;
  - nivel de ruido: +0.0003 a +0.0006;
  - ruido por hora sin reentrenar: 0;
  - calibración a + b·ĉ: −0.0002 a −0.0064.
  - Su estimación global (+0.000 a +0.004) fue honesta, y lo medido cayó en el extremo bajo.
- **Berkson:** lo implementamos con μ y Var(c) globales (sección 5.4) y aplastó el ciclo diario. ¿Su derivación suponía μ y Var por hora? Si es así, nuestra prueba no fue justa y queremos saberlo.
- **La etapa 1 no lineal a escala de bloque**, que puso entre las ideas de bajo valor, fue la que dio +0.0049.
  - Nuestra lectura: el marco suponía que la información del GFS sobre la gran escala ya estaba casi agotada por el ensamble. El D2 (R² bajo con pendiente ≈ 1) decía otra cosa.

**Las finales y su fórmula:**
- Usamos su fórmula del valor de tener dos finales, s·φ(m/s) − |m|·Φ(−|m|/s). Ver la pregunta 4.
- Con A' y B' (correlación de errores 0.996, m ≈ −0.0005, s chico), el valor de la segunda final es casi nulo. Con final-1, más distinta pero ~0.003 peor en el público, también. Las dos rondan +0.00004.

**No corridos:** D4 (memoria del suelo) y V6 (mitad con ĉ real de una etapa 1 barata).

### 6.3 Experto C («Plan maestro… v2.0»)

**Lo que acertó:**
- **C01 (CoarseNet residual) es casi exactamente lo que construimos.** Coinciden:
  - el residuo sobre la grilla gruesa, inicializado en cero;
  - FiLM;
  - AdamW, EMA y dropout de 0.1–0.3;
  - 20–40 épocas;
  - los lags del GFS.
- **Las diferencias:**
  - **Tamaño:** usamos 1.4 M de parámetros, no 0.1–0.5 M. En la búsqueda, el ancho importó poco.
  - **Sobre qué es el residuo:** el GFS interpolado y promediado, no la gran escala del ensamble.
  - **Mezcla con el ensamble:** la hacemos después, convexa por variable.
  - **Escalas:** las dos (14×7 y 10×5) salen de un mismo tronco.
  - **Ruido de entrada:** 0.2. En la búsqueda, lo que más importó fue esa regularización (dropout 0.3–0.4 y ruido de entrada 0.1–0.3). Ver el Anexo A.5.
- **Su contrafactual** (5 % menos de MSE grueso → ~0.519) quedó en el orden correcto. Bajamos el MSE grueso 5.7 % en RH y 1–3 % en el resto, y llegamos a CV 0.5179 y público 0.51938.
- **Su principio central** («descubrir información predictiva todavía no utilizada, separar escalas») es la mejor descripción de lo que pasó.

**Lo que no funcionó:**
- **B2 (su primera apuesta):** −0.0001 (5×5) y −0.0002 (7×7). Los pesos por escala son casi iguales a los globales; la mezcla ya estaba cerca del óptimo en ambas escalas.
- **D03 (filtro lineal antes de redes):** ver la sección 5.3. El filtro habría descartado la idea ganadora.
- **U01 (FFDNet):** igual que con el Experto A, +0.0003 a +0.0006.

**Sobre A04 (QP contra `nnls(G, ones)`):**
- Tiene razón en que `nnls(G, ones)` no es la QP. No es lo que usamos.
- Resolvemos min wᵀGw con w ≥ 0 y Σw = 1 así:
  - descomponemos G = RᵀR;
  - resolvemos el NNLS de ‖Rw‖² con una fila extra ρ·1ᵀw = ρ, con ρ = 1000, que fuerza Σw = 1;
  - normalizamos al final.
- Antes usábamos SLSQP, que a veces no se movía del punto de partida 1/m; lo cambiamos el 25 nov.

**Lo que no probamos y es nuestra candidata:**
- **C02 (trayectoria diaria):**
  - entrada: el GFS de las 24 h;
  - salida: las 8 horas de la gran escala juntas;
  - modelo: TCN con dilataciones y el modelo de las 00 UTC aparte.
- Es la extensión natural de lo que funcionó y ataca la deriva desde las 00 UTC de forma explícita. Ver la pregunta 2.

---

## 7. Estado actual y restricciones

- **Finales de Kaggle:** cuentan las 2 que elijamos, por la mejor en el privado (~70 % de los días del test, ~23 días de julio y agosto). Propuestas: **A'** (público 0.51938, el producto) y **B'** (0.51937).
- **Producto (65 de 100 puntos):** la app ya corre A' completo desde pesos guardados:
  - etapa 1 (5 semillas), B1 lineal, 12 redes B1 y mezcla;
  - 108 h en 14 s en CPU, con 1.15 GiB.
  - Cualquier cambio de modelo obliga a reintegrar la app, recalibrar las heladas y reajustar la corrección con estaciones.
- **Fechas:**
  - congelamos el modelo el **3–4 de diciembre** para la integración final;
  - el cierre es el 8 de diciembre a las 23:59 (Lima).
- **Cómputo disponible:**
  - Modal: ~US$14 de crédito hasta el 30 nov y US$30 desde el 1 dic;
  - Kaggle: cuota semanal de GPU T4.
  - Una idea nueva cuesta ~US$1–4 en Modal: ~10 min para medir la gran escala y ~1.5 h de punta a punta.
- **Reglas que seguimos:**
  - solo data oficial (sin ERA5 ni otras variables del GFS);
  - no optimizamos sobre el público;
  - para subir algo exigimos +0.003 de CV con IC 90 % > 0 y que el corte 3 no empeore más de 0.005.

---

## 8. Preguntas para ustedes

1. **El viento de la tarde en la gran escala** (V entre 09 y 21 UTC: R² 0.20–0.23, Var(ĉ)/Var(c) 0.29–0.41). ¿Lo ven predecible con las 4 variables de superficie del GFS (RH, T, U, V) en 17×13, o creen que es la deriva interna del WRF, irreducible con esta entrada? Si es predecible, ¿de qué señal saldría?
2. **Prioridad entre tres cambios estructurales para la etapa 1.** Tenemos ~1–2 días y ~US$10, y solo subiríamos algo que pase la regla. ¿Cuál probarían primero y por qué?
   - (a) **Trayectoria diaria:** C02 del Experto C, o 1.1 y 1.3 del Experto A. Una red que vea el GFS del día completo y prediga juntas las 8 horas de la gran escala.
   - (b) **Red que recibe la gran escala del ensamble como entrada** y aprende cuánto confiar en ella según la hora y el lugar, en vez del α fijo por variable.
     - Problema: en las filas de entrenamiento, la predicción del ensamble está sobreajustada, y solo hay predicciones honestas para mayo y junio (~350 filas).
     - ¿Usarían el truco de B1 (gran escala verdadera + ruido que imite el error del ensamble), OOF internos por semanas u otra cosa?
   - (c) **Un especialista en viento** para la etapa 1, o la transformación a q y θ (P1 del Experto A).
3. **Berkson por hora.** ¿Vale la pena repetirlo con μ_h y Var_h por hora (sección 5.4), o el resultado (B1 robusto al nivel de ruido) ya dice que no hay margen ahí?
4. **La segunda final.**
   - A' y B' tienen errores con correlación 0.996: elegir las dos da poca cobertura.
   - La alternativa más distinta, final-1, está ~0.003 peor en el público.
   - Con la fórmula del Experto B, las dos opciones rondan +0.00004.
   - ¿Usarían otro criterio? ¿Conviene una segunda final deliberadamente distinta, por ejemplo una que proteja el cambio a la estación seca?
5. **Transferencia de la gran escala a la final** (~44 %). ¿Ven una forma de que B1 aproveche mejor una gran escala mejor? Por ejemplo, ajustar el ruido de entrenamiento de B1 al error de la etapa 1 nueva, que es menor y está más correlacionado en el espacio (n efectivo 7–20).
6. **El privado.** Con la etapa 1 nueva, ¿ven algún riesgo nuevo para julio y agosto, más secos que el entrenamiento, que deberíamos revisar antes de congelar?

Gracias por los tres documentos. Aunque la mayor parte de lo que priorizaron no sumó, el D2 y la idea de una etapa 1 dedicada en los bloques fueron los que nos llevaron al resultado.

---

## Anexo A. Tablas completas

Todo con el OOF honesto (pesos de la mezcla ajustados con los otros cortes): 351 horas de validación (00, 03, …, 21 UTC) en 3 cortes. Abajo, «final-2» es la versión anterior del producto y «A'» la nueva.

### A.1 Por variable

| | RMSE final-2 | RMSE A' | RMSE/c final-2 | RMSE/c A' | Cambio | Parte de la pérdida (A') |
|---|---|---|---|---|---|---|
| RH (%) | 8.498 | 8.313 | 0.3351 | 0.3278 | −0.0073 | 17.0 % |
| T (K) | 0.787 | 0.777 | 0.3813 | 0.3762 | −0.0051 | 19.5 % |
| U (m/s) | 1.519 | 1.511 | 0.5673 | 0.5644 | −0.0029 | 29.3 % |
| V (m/s) | 1.386 | 1.377 | 0.6640 | 0.6598 | −0.0042 | 34.2 % |
| **Score** | | | **0.5131** | **0.5179** | **+0.0048** | |

Por corte: final-2 0.5337 / 0.5080 / 0.4976 → A' 0.5369 / 0.5123 / 0.5046.

### A.2 RMSE/c medio por hora UTC

| Hora | 00 | 03 | 06 | 09 | 12 | 15 | 18 | 21 |
|---|---|---|---|---|---|---|---|---|
| final-2 | 0.1068 | 0.4695 | 0.5220 | 0.5511 | 0.5436 | 0.4863 | 0.4751 | 0.5661 |
| A' | 0.1068 | 0.4666 | 0.5209 | 0.5450 | 0.5384 | 0.4784 | 0.4702 | 0.5577 |
| Cambio | 0.0000 | −0.0029 | −0.0011 | −0.0061 | −0.0052 | **−0.0079** | −0.0049 | **−0.0084** |

### A.3 Descomposición del MSE por escala (bloques de 15 km)

| | MSE gran escala final-2 → A' | Cambio | MSE fino final-2 → A' | Cambio | Fracción gran escala (A') |
|---|---|---|---|---|---|
| RH | 51.52 → 48.58 | −5.7 % | 20.69 → 20.52 | −0.8 % | 70.3 % |
| T | 0.3425 → 0.3333 | −2.7 % | 0.2775 → 0.2703 | −2.6 % | 55.2 % |
| U | 1.1389 → 1.1261 | −1.1 % | 1.1683 → 1.1581 | −0.9 % | 49.3 % |
| V | 0.9734 → 0.9605 | −1.3 % | 0.9481 → 0.9366 | −1.2 % | 50.6 % |

### A.4 D2 completo: pendiente / Var(ĉ)/Var(c) / R² (gran escala de 15 km)

Anomalías respecto de la media de cada celda en cada hora, sobre el OOF.

**Gran escala del ensamble (antes), score sobre la grilla gruesa 0.6278:**

| Hora | RH | T | U | V |
|---|---|---|---|---|
| 00 | 1.12 / 0.75 / 0.93 | 1.03 / 0.90 / 0.96 | 1.00 / 0.97 / 0.97 | 1.04 / 0.86 / 0.93 |
| 03 | 1.04 / 0.71 / 0.76 | 0.95 / 0.73 / 0.66 | 0.91 / 0.46 / 0.37 | 1.00 / 0.34 / 0.34 |
| 06 | 1.00 / 0.69 / 0.69 | 0.92 / 0.73 / 0.62 | 0.92 / 0.44 / 0.38 | 0.95 / 0.27 / 0.24 |
| 09 | 0.97 / 0.70 / 0.66 | 0.82 / 0.90 / 0.58 | 0.90 / 0.45 / 0.36 | 0.80 / 0.27 / 0.16 |
| 12 | 1.01 / 0.68 / 0.69 | 0.90 / 0.82 / 0.66 | 0.84 / 0.50 / 0.34 | 0.75 / 0.30 / 0.15 |
| 15 | 0.97 / 0.82 / 0.76 | 1.14 / 0.55 / 0.71 | 0.96 / 0.59 / 0.54 | 0.73 / 0.35 / 0.16 |
| 18 | 0.94 / 0.87 / 0.77 | 1.05 / 0.70 / 0.77 | 0.96 / 0.68 / 0.62 | 0.73 / 0.40 / 0.19 |
| 21 | 0.90 / 0.87 / 0.69 | 1.04 / 0.66 / 0.72 | 0.95 / 0.62 / 0.56 | 0.72 / 0.37 / 0.17 |

**Red de etapa 1 sola, score 0.6330:**

| Hora | RH | T | U | V |
|---|---|---|---|---|
| 00 | 1.05 / 0.85 / 0.93 | 1.09 / 0.76 / 0.90 | 1.02 / 0.90 / 0.94 | 1.04 / 0.79 / 0.86 |
| 03 | 1.02 / 0.75 / 0.78 | 0.95 / 0.79 / 0.70 | 0.88 / 0.53 / 0.40 | 0.93 / 0.41 / 0.36 |
| 06 | 0.99 / 0.71 / 0.70 | 0.90 / 0.78 / 0.62 | 0.85 / 0.50 / 0.35 | 0.90 / 0.32 / 0.26 |
| 09 | 0.96 / 0.75 / 0.69 | 0.81 / 0.94 / 0.59 | 0.87 / 0.51 / 0.38 | 0.78 / 0.35 / 0.20 |
| 12 | 0.98 / 0.75 / 0.72 | 0.88 / 0.87 / 0.67 | 0.79 / 0.61 / 0.36 | 0.75 / 0.38 / 0.19 |
| 15 | 0.94 / 0.90 / 0.79 | 1.06 / 0.68 / 0.76 | 0.89 / 0.73 / 0.57 | 0.76 / 0.44 / 0.23 |
| 18 | 0.95 / 0.89 / 0.79 | 0.99 / 0.79 / 0.78 | 0.90 / 0.77 / 0.62 | 0.73 / 0.45 / 0.21 |
| 21 | 0.90 / 0.90 / 0.71 | 1.02 / 0.72 / 0.75 | 0.92 / 0.67 / 0.56 | 0.75 / 0.41 / 0.20 |

**Combinación honesta (después), score 0.6394:**

| Hora | RH | T | U | V |
|---|---|---|---|---|
| 00 | 1.07 / 0.81 / 0.93 | 1.08 / 0.81 / 0.94 | 1.02 / 0.92 / 0.96 | 1.06 / 0.80 / 0.90 |
| 03 | 1.04 / 0.73 / 0.78 | 0.98 / 0.74 / 0.71 | 0.93 / 0.47 / 0.41 | 1.02 / 0.36 / 0.37 |
| 06 | 1.01 / 0.70 / 0.71 | 0.93 / 0.74 / 0.64 | 0.92 / 0.45 / 0.38 | 0.99 / 0.28 / 0.27 |
| 09 | 0.98 / 0.73 / 0.69 | 0.84 / 0.89 / 0.60 | 0.93 / 0.46 / 0.39 | 0.86 / 0.29 / 0.21 |
| 12 | 1.00 / 0.72 / 0.72 | 0.92 / 0.82 / 0.69 | 0.85 / 0.53 / 0.37 | 0.81 / 0.32 / 0.20 |
| 15 | 0.96 / 0.86 / 0.79 | 1.15 / 0.59 / 0.76 | 0.95 / 0.64 / 0.57 | 0.81 / 0.37 / 0.23 |
| 18 | 0.95 / 0.88 / 0.79 | 1.04 / 0.73 / 0.79 | 0.95 / 0.71 / 0.63 | 0.78 / 0.41 / 0.22 |
| 21 | 0.91 / 0.88 / 0.71 | 1.06 / 0.68 / 0.76 | 0.96 / 0.63 / 0.58 | 0.79 / 0.37 / 0.21 |

### A.5 Búsqueda de la red de etapa 1 (33 configuraciones, 3 cortes)

- Score de la gran escala combinada (15 km) entre 0.6312 y 0.6394.
- La configuración elegida, reevaluada en la misma búsqueda: 0.6384.
- **Lo que más importó:**
  - las mejores (0.6377–0.6394) tienen dropout alto (0.3–0.4) y ruido de entrada moderado (0.1–0.3);
  - las peores tienen ruido de entrada alto (0.5–0.8) o dropout bajo (0.1).
- **Lo que importó poco:** el ancho (64 a 160 canales), la profundidad (3 a 6 bloques) y el conjunto de horas del GFS (11, 15 o 19 horas).

### A.6 Otras familias para la etapa 1 (score sobre la grilla gruesa)

| Familia | Sola, 15 km (cortes) | Sola, 21 km | En la combinación con el ensamble y la red |
|---|---|---|---|
| Ridge sobre 30 PCs del GFS en 11 horas + 00 UTC | 0.5439 (0.568 / 0.540 / 0.525) | 0.5925 | −0.0003 (15 km) / −0.0003 (21 km) |
| LightGBM por cada EOF de la anomalía (24 EOF) | 0.5001 (0.537 / 0.479 / 0.491) | 0.5441 | −0.0006 / −0.0004 |

---

## Anexo B. La red de etapa 1

```
entrada (por hora t):
  X = GFS estandarizado (4 × 17 × 13) en t−12, −9, −6, −3, −2, −1, 0, +1, +2, +3, +6   → 44 canales
      + GFS de las 00 UTC del mismo día                                              →  4 canales
      + mapa de posición aprendible (8 × 17 × 13)
  g = [one-hot de la hora (24), sin y cos de la hora]                                 → FiLM

tronco (grilla 17×13):
  h = Conv1×1(56 → 96)
  h = 4 × FiLMRes(96, g, dropout 0.25)

para cada bloque b ∈ {5 (14×7), 7 (10×5)}:
  z = h · M_bᵀ          # M_b fija = interpolación bilineal 17×13 → 70×35 seguida de la media por bloque
  gi = GFS interpolado y promediado en la grilla b (estandarizado)
  z = Conv1×1([z, gi, mapa por celda (8)] → 96)
  z = 2 × FiLMRes(96, g, dropout 0.25)
  salida_b = gi + Conv1×1(z → 4)      # residuo sobre el GFS, inicializado en cero
  → se desestandariza con la media y el desvío de la gran escala del WRF en el train

pérdida = media sobre b de [ media_k ( RMSE_k / c_k ) ]
entrenamiento: AdamW (2e-3, wd 0.01), OneCycle (15 % de calentamiento), 40 épocas, batch 64,
               EMA 0.995, ruido gaussiano 0.2 en X, clip de gradiente 1.0; 5 semillas promediadas
```

**Combinación:** gran escala final = ensamble + α_v · (red − ensamble), con α_v por variable y bloque (convexo, honesto). Luego RH se recorta a [0, 100].

**Reproducibilidad:**
- Código: `scripts/run_etapa1.py` (entrenamiento) y `src/hackathon/etapa1_red.py` (la red y la inferencia; los usa la app).
- Kernel de Kaggle: `scripts/kaggle_etapa1_profunda.py`.
- La submission se rearma solo desde los pesos con `scripts/b1_final_dp.py` y sale idéntica byte a byte.

---

## Anexo C. Nombres que usamos

| Nombre | Qué es |
|---|---|
| **liviano** | Ensamble base de 6 piezas (MOS, rango reducido y 4 U-Nets), con pesos encogidos |
| **23 libre** | Ensamble base con 23 piezas y pesos libres |
| **B1** | Segunda etapa: gran escala → 3 km. Hay un B1 lineal (ridge entrenado con la gran escala verdadera) y U-Nets entrenadas con la gran escala verdadera + ruido 2σ + el GFS en t−3, t y t+3 |
| **r2 / r2_b7** | U-Nets de B1 con ruido 2σ sobre bloques de 15 km (14×7) y de 21 km (10×5) |
| **final-1** | 23 libre + B1 (lineal, r2 y r2_b7 ×6, iteradas): CV 0.5105, público 0.51599 |
| **final-2** | Liviano + B1 con pesos guardados (la versión anterior del producto): CV 0.5131, público 0.51542 |
| **D** | final-2 + más semillas + B1 lineal temporal + red con nivel de ruido: CV 0.5139, público 0.51517 |
| **A'** | Liviano + B1 (lineal, r2 ×6, r2_b7 ×6) sobre la gran escala combinada con la etapa 1 profunda: CV 0.5179, **público 0.51938** |
| **B'** | La misma receta sobre `23_libre`: CV 0.5165, público 0.51937 |
| **c_k** | Denominadores oficiales: RH 25.360, T 2.0652, U 2.6776, V 2.0876 |
| **Cortes** | Validación de origen móvil: 16–31 may, 1–15 jun y 16–30 jun 2024 (cada uno entrena solo con su pasado) |
