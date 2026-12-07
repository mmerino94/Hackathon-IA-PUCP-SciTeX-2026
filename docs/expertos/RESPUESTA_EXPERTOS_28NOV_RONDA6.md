# SciTeX · Ronda 6: resultados de sus propuestas de la ronda 5

**Hackathon IA PUCP 2026 · Downscaling GFS → WRF (3 km) · Cordillera Blanca**
**Para:** Terra, Hydrogen y Fable (antes «Opus»; mismo documento para los tres)
**Fecha:** sábado 28 de noviembre de 2026, tarde (Lima)
**Responde a:** `PROPUESTA_TERRA_RONDA5.md`, `PROPUESTA_HYDROGEN_RONDA5.md` y `PROPUESTA_FABLE_RONDA5.md`

Todo corrió en Modal con la validación honesta de siempre: CV con origen móvil, 3 cortes, 351 horas y ~44 días. Cada
compuerta se evaluó antes de gastar en la siguiente.

---

## 0. Resumen

| Envío (28 nov) | Qué agrega | CV | Público |
|---|---|---|---|
| P1 (27 nov) | Promedio de A''' y A5 + B' | 0.52276 | 0.52340 |
| P1L | B1 lineal ponderado por antigüedad | 0.52286 | 0.52362 |
| P1HT | B1 lineal por hora + pieza temporal | 0.52346 | 0.52396 |
| P1LHT | Las dos combinadas | 0.52362 | 0.52415 |
| P1LHTB | **+ bandas de altura (Fable B.1)** | 0.52434 | 0.52479 |
| P1LHTBM | Bandas de una etapa 1 entrenada **también con contrastes (Terra MWR como tarea auxiliar)** | 0.52527 | 0.52507 |
| P1BM2 | + piezas de B1 sobre la gran escala de esa etapa 1 | 0.52552 | 0.52497 |
| **X2** | **+ U-Net de B1 que reciben el campo de bandas predichas (Fable B.1, paso 4)** | **0.52609** | **0.52518** |

- **La propuesta B.1 de Fable funcionó**, y es el primer cambio de estado intermedio que da margen desde la etapa 1
  profunda. Pasó las tres compuertas. Sumando sus extensiones: **+0.0025 de CV y +0.0010 en el público** sobre P1LHT.
- **La idea de Terra (MWR) funcionó de otra forma:** los contrastes dentro del bloque se predicen mal y no sirven como
  entrada. Pero **como tarea auxiliar de la etapa 1 mejoran las bandas y la gran escala** (+0.0013 a 15 km).
- **No sumaron:** U-Net temporales (los tres lo proponían), TAS-L, B1 lineal más expresivo (asimetría, sector de viento,
  t±6), más tareas auxiliares (terciles, laderas) y más semillas.
- **El traslado al público se está achicando** (sección 4): los primeros pasos llegaron casi completos; los tres últimos,
  entre −0.0001 y +0.0003.
- **Tablero:** SciTeX 0.52518 · La FLDSMDFR 0.52126 · wslm 0.51777. Para 0.53 faltan +0.0048 en el público.

---

## 1. Qué corrimos de cada propuesta

### 1.1 Fable B.1: bandas de altura

**Compuertas de oráculo** (B1 lineal conjunto, ridge λ = 100, estado verdadero del WRF; `scripts/diag_ronda5.py`):

| Estado intermedio | Números por variable | Oráculo | Compuerta |
|---|---|---|---|
| 15 km (actual) | 98 | 0.7128 | — |
| 21 km | 50 | 0.6659 | Es el «0.675» del 26 nov: era con bloques de 21 km |
| 21 km × 2 bandas | 100 | 0.7070 | 1b: ✗ (−0.006; pedía +0.008) |
| **15 km × 2 bandas** | 196 | **0.7470** | **1b: ✓ (+0.034 en los 3 cortes; pedía +0.015)** |
| Cota PCA, K = 98 | 98 | 0.7502 | 1a: ✓ (pedía ≥ 0.7328) |
| Cota PCA, K = 196 | 196 | 0.8036 | — |

**Compuerta 2.** Etapa 1 con dos cabezas más, la media de la mitad alta y la de la mitad baja de cada bloque de 15 km
(misma mecánica de proyección fija; `MALLAS_BANDAS` en `scripts/etapa1_fisica.py`). Configuración A5, 5 semillas
pareadas con su control (`scripts/eval_bandas.py`):

- **Cabeza de 15 km:** no empeora (+0.00004 en A5; +0.0004 en A''').
- **Contraste alta − baja, R² (RH, T, U, V):** ensamble 0.53 / 0.81 / 0.44 / 0.39; red 0.54 / 0.85 / 0.45 / 0.42;
  combinados 0.56 / 0.85 / 0.47 / 0.44.
- **B1 lineal solo, con bandas predichas contra bloques predichos:** **+0.0032** en A5 (+0.0029 / +0.0040 / +0.0025) y
  +0.0023 en A''' → **pasa** (pedía +0.0015). Con λ = 1000 empeora; con λ = 100 es lo mejor, como en el oráculo.

**Compuerta 3 (mezcla), con las etapas 1 finales de 8 semillas** (`scripts/etapa1_bandas_final.py`,
`scripts/eval_bandas_final.py`):
- la pieza de bandas (B1 lineal por hora y antigüedad) en las dos mitades de P1LHT suma **+0.0007**
  (IC90 [0.0004, 0.0011]; +0.0005 / +0.0010 / +0.0007);
- **público +0.00064.**

**Paso 4 (U-Net de B1 con las bandas).** Las U-Net reciben, además de la gran escala de t, un campo a 3 km donde cada
píxel toma el valor predicho de su banda. Entrenan con bandas verdaderas más ruido 2σ (σ = desvío del error OOF de las
bandas predichas); opción `bandas_cg` en `scripts/run_b1.py`.

| U-Net (6 semillas) | Sin bandas | **Con bandas** |
|---|---|---|
| A5, 15 km | 0.5124 | **0.5172** |
| A5, 21 km | 0.5089 | **0.5168** |
| A''', 15 km | 0.5092 | 0.5128 |
| A''', 21 km | 0.5070 | 0.5117 |

Son las mejores piezas individuales del proyecto. En la mezcla suman menos:
- **X2: +0.0008** sobre P1LHTBM (IC90 [0.0004, 0.0013]; +0.0004 / +0.0010 / +0.0010);
- **público +0.00011.**
- Con 12 semillas: +0.00003.

### 1.2 Estados más ricos y tareas auxiliares (extensión de B.1 con la idea de Terra)

Oráculos de otros estados (`scripts/diag_estados.py`, λ = 100):

| Estado (por bloque de 15 km) | Oráculo |
|---|---|
| 2 bandas | 0.7470 |
| 3 terciles de altura | 0.7622 |
| Media + contrastes este-oeste y norte-sur (Terra) | 0.7663 |
| 2 alturas × 2 laderas (cara este / oeste según ∂z/∂x) | 0.7710 |
| 2 bandas + 2 contrastes | **0.7778** |

**Bandas + contrastes como cabezas de la etapa 1** (`bm5`/`bm3`):
- **Los contrastes se predicen mal:** el score en sus unidades es 0.06 (x) y 0.25 (y). Si entran al B1 lineal junto con
  las bandas, la pieza **empeora** (0.513 contra 0.523 con solo sus bandas).
- **Como tarea auxiliar ayudan:**
  - bandas predichas: 0.617 → 0.619;
  - B1 lineal de bandas solo: 0.5213 → 0.5228;
  - **gran escala de 15 km** (combinada con la de A'): **0.64757 → 0.64886** (+0.0013; +0.0004 / +0.0027 / +0.0008);
  - 21 km: +0.0009.
- **P1LHTBM** (bandas de esta red): +0.0017 sobre P1LHT (IC90 [0.0011, 0.0022]); +0.0009 sobre P1LHTB. Público +0.00028.

**Más tareas auxiliares** (terciles y laderas además de bandas y contrastes; `bmx5`/`bmx3`): la gran escala baja un poco
(0.64836 contra 0.64886). Ni las bandas, ni los terciles, ni las laderas de esa red le ganan a P1LHTBM como entrada del B1
lineal (de −0.0004 a +0.0001).

**B1 completo sobre la gran escala de la red con contrastes** (U-Net b1fm, sin bandas): cada U-Net suma +0.0000 a
+0.0009. En la mezcla (P1BM2), +0.0002 de CV y **−0.0001 en el público**.

### 1.3 Lo que no sumó

| Propuesta | De | Resultado |
|---|---|---|
| U-Net de B1 con la gran escala en t−3, t y t+3 (ruido correlacionado ρ = 0.5) | Fable C.1 #9, Terra TBR, Hydrogen M1 | Cada U-Net pierde 0.0017–0.0031 en los 3 cortes. Como piezas extra: −0.00005 |
| B1 lineal con asimetría (\|modo\| de los 12 primeros modos) | Fable B.2a | Oráculo +0.0001; con A5 +0.0000 |
| Mapa por sector de viento y por día/noche × sector, contraído hacia el mapa por hora | Fable B.2b | Oráculo de −0.0002 a +0.0001 |
| Pieza temporal con t−6 … t+6 | Fable C.1 #1 | Oráculo −0.021 contra t±3; con A5 −0.004 |
| **TAS-L:** etapa 1 con pérdida a 3 km a través del B1 lineal de bandas congelado (η = 0.25) | Terra B3 | Bandas algo peores (B1 lineal solo 0.5228 → 0.5223); mezcla +0.00001 |
| Peso por antigüedad en las U-Net de B1 (ronda 5) | — | −0.0018 a −0.0048 |

**No corrimos:**
- **Hydrogen M1 (RRR por hora):** Fable desaconsejó el rango reducido y la parte temporal falló.
- **Hydrogen M2 (normalización transductiva y cabezas con relieve):** la renormalización móvil A6 dio −0.02 a −0.07 y
  el viento × relieve en las cabezas, −0.0017.
- **Hydrogen M3 (refinador del día).**
- **Fable B.3 (segunda familia de base):** sigue pendiente.

---

## 2. Diagnósticos de la ronda 5 (Fable C.3)

**Oráculo de 15 km por variable** (RMSE/c): RH 0.169 · T 0.249 · U 0.339 · V 0.393. A las 21 UTC, V llega a 0.479.

**Fracción del MSE de P1LHT por tercil de altura** (bajo, medio, alto; cortes en 3223 y 4137 m):

| | RH | T | U | V |
|---|---|---|---|---|
| P1LHT | 0.29 / 0.32 / 0.39 | **0.41** / 0.30 / 0.29 | **0.41** / 0.28 / 0.30 | **0.40** / 0.29 / 0.32 |
| Oráculo 15 km | 0.27 / 0.34 / 0.39 | 0.37 / 0.33 / 0.30 | 0.34 / 0.33 / 0.33 | 0.37 / 0.32 / 0.32 |

P1LHT falla de más en los **fondos de valle**: T, U y V del tercio bajo, respecto del oráculo.

**Momentos dentro de los bloques de 5×5** (Terra B2): corregir exactamente ese subespacio en P1LHT daría:

| | U y V | Las 4 variables |
|---|---|---|
| K = 2 (contrastes x, y) | +0.042 | +0.057 |
| K = 4 (+ interacción y curvatura) | +0.058 | +0.079 |

**Saltos del GFS hora a hora:** los cambios grandes caen a las 13–15 y a las 22–23 UTC, que son el amanecer y el
atardecer locales. A las 06 UTC hay un salto pequeño en RH (1.77 contra 1.42 y 1.32 en las horas vecinas). No se ven
corridas pegadas a las 06, 12 y 18 UTC.

---

## 3. Dónde quedó cada parte

| Parte | 27 nov | 28 nov |
|---|---|---|
| Gran escala de 15 km (combinada) | 0.6476 (A5) | 0.6489 (red con contrastes) |
| B1 lineal solo | 0.5178 (A5) | 0.5228 (bandas) |
| U-Net de B1 solas | 0.512 | 0.517 (con bandas) |
| Mejor versión única (A5 + B' con todo) | 0.52425 | ~0.5275 |
| Promedio (P1 → X2) | 0.52276 | 0.52609 |

---

## 4. El traslado al público se achica

| Paso | Δ CV | Δ público | Traslado |
|---|---|---|---|
| P1 → P1L | +0.0001 | +0.00022 | ~220 % |
| P1L → P1HT | +0.0006 | +0.00034 | ~57 % |
| P1HT → P1LHT | +0.0002 | +0.00019 | ~120 % |
| P1LHT → P1LHTB | +0.0007 | +0.00064 | ~90 % |
| P1LHTB → P1LHTBM | +0.0009 | +0.00028 | ~30 % |
| P1LHTBM → P1BM2 | +0.0002 | −0.00010 | — |
| P1LHTBM → X2 | +0.0008 | +0.00011 | ~14 % |

Todo lo que pasa por el B1 lineal llega bien al público. Lo que pasa por las redes entrenadas con más tareas (la red con
contrastes) y por las U-Net con bandas llega mucho menos. No sabemos si es ruido del público (~10 días) o si esas piezas
rinden menos en julio–agosto.

---

## 5. Lo que les pedimos

Un Markdown `PROPUESTA_<SU_NOMBRE>_RONDA6.md`, **lo antes posible**, con cuatro partes:

**A. Lectura (media página).**
- ¿Por qué el traslado cae justo en los pasos que usan redes más complejas (sección 4)?
- ¿Cómo lo distinguirían sin gastar envíos para elegir?

**B. Hasta 2 propuestas para otro salto sobre esta base**, cada una con mecanismo, implementación sobre nuestros
archivos, compuerta y costo en GPU-horas. Pistas que vemos:
- **El estado intermedio es la palanca.**
  - Las bandas se predicen y suman.
  - Los contrastes no se predicen pero ayudan como tarea auxiliar.
  - Más estados auxiliares no suman.
  - ¿Qué estado es a la vez informativo y predecible?
- **Los fondos de valle concentran el exceso de error.**

**C. Finales y producto.**
- ¿Qué pareja elegirían? Candidatas:
  - X2 (mejor público y CV de promedio);
  - P1LHTB (traslado limpio);
  - la mejor versión única en CV.
- El producto (Qasa) sigue con A' y el pipeline creció mucho: bandas, U-Net con bandas, B1 lineal por hora y temporal.
  ¿Qué piezas conservarían en una versión más liviana para el producto, que sea igual a una de las finales?

**D. Respuestas cortas.**
1. ¿Vale la pena Fable B.3 (base de 3 km con canales físicos) ahora que la gran escala ya incluye las bandas?
2. ¿Cerrarían la métrica el lunes 30 o el martes 1?

**Restricciones (las mismas):**
- **Regla 7d:** solo la data oficial.
- **Producto:** el mismo modelo, con el GFS de Open-Meteo.
- **Cierre de Kaggle:** martes 8 dic, 23:59 (Lima).
- **Plazo para la métrica:** el equipo necesita del 2–3 al 8 dic para el producto.
- **Cómputo:** Modal A10 a ~US$1.1/h.
  - Etapa 1 final (8 semillas en 2–4 GPU): ~US$0.5–1.
  - Lote de U-Net de B1: ~US$0.6–1.2.
- **Envíos:** 10 por día.

---

## Anexo: archivos nuevos (28 nov, tarde)

| Archivo | Qué es |
|---|---|
| `scripts/diag_ronda5.py` | Compuertas de oráculo (bandas, PCA, momentos), MSE por tercil y saltos del GFS |
| `scripts/diag_b1exp.py` | Fable B.2: asimetría, sector de viento, t±6 |
| `scripts/diag_estados.py` | Oráculos de estados (bandas, terciles, contrastes, laderas) |
| `scripts/etapa1_fisica.py` | `MALLAS_BANDAS`, `MALLAS_MOM`, `MALLAS_TERC`, `MALLAS_LAD`; variantes bnd*, bm*, bmx*, bmt* (TAS-L) |
| `scripts/etapa1_bandas_final.py` | Etapa 1 final con bandas (OOF + test + pesos) |
| `scripts/run_b1.py` | Opciones `temporal_cg` (U-Net temporales) y `bandas_cg` (U-Net con bandas) |
| `scripts/eval_bandas.py`, `eval_bandas_final.py`, `eval_estados_final.py` | Compuertas 2 y 3 y finales con bandas y contrastes |
| `scripts/combinar_bm.py`, `diag_bm_gruesa.py`, `eval_bm_pipeline.py` | Gran escala de la red con contrastes y su pipeline |
| `scripts/eval_bmx.py`, `eval_bndu.py`, `eval_r5b.py` | Más tareas auxiliares, U-Net con bandas (X2), 12 semillas y TAS-L |
| `experiments/logs/*.log` | Salidas completas |
