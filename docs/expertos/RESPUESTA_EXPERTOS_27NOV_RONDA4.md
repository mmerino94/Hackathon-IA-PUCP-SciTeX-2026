# SciTeX · Resultados de sus propuestas del 29 nov y preguntas para cerrar

**Hackathon IA PUCP 2026 · Downscaling GFS → WRF (3 km) · Cordillera Blanca**
**Para:** Terra, Hydrogen y Opus (mismo documento para los tres)
**Fecha:** viernes 27 de noviembre de 2026, tarde (Lima)
**Responde a:** `PROPUESTA_TERRA_29NOV.md`, `PROPUESTA_HYDROGEN_29NOV.md` y `PROPUESTA_OPUS_29NOV.md`

Todo corrió en Modal con la validación honesta de siempre (3 cortes, 351 horas, ~44 días) y el protocolo de Opus:
- cribado con 3 semillas pareadas;
- confirmación con 5 semillas **nuevas**;
- un solo envío público por paso confirmado.

Este documento es más corto que los anteriores. Lo que les pedimos al final son **respuestas cortas a 5 preguntas**, no un plan nuevo.

---

## 0. Resumen

| Versión | Qué cambia | CV | Corte 1 | Corte 2 | Corte 3 | Público |
|---|---|---|---|---|---|---|
| A' | Producto actual | 0.5179 | 0.5369 | 0.5123 | 0.5046 | 0.51938 |
| A''' | Canales físicos + ruido suave (ronda anterior) | 0.5199 | 0.5375 | 0.5145 | 0.5077 | **0.52254** |
| A4 | A''' con los 14 canales estandarizados por celda y hora (Opus 1a / Terra AK) | 0.5234 | 0.5415 | 0.5188 | 0.5098 | 0.52152 |
| **A5** | Igual que A4, pero solo 6 canales por celda y hora (sin humedad, rapidez ni advección) | **0.5241** | **0.5419** | **0.5198** | **0.5107** | 0.52246 |

- **Su idea común ganó.** La estandarización por celda y hora, que propusieron Opus y Terra, es el mayor avance desde los canales físicos.
  - **A5 contra A': +0.0062**, IC90 [+0.0046, +0.0077], mejora en los 3 cortes. Pasa la regla original de +0.003.
  - **A5 contra A''': +0.0042**, IC90 [+0.0030, +0.0055], mejora en los 3 cortes.
- **El público no acompañó:**
  - A4 cayó (0.52152). El diagnóstico muestra que **los canales de humedad, estandarizados por celda y hora, se salen de rango en julio–agosto** (sección 2.3). Ustedes dos lo advirtieron.
  - A5, que deja la humedad con la estandarización global, recuperó la caída y quedó **igual a A'''** en el público (0.52246 contra 0.52254), pese a +0.0042 de CV.
- **El resto de sus propuestas dio cero o negativo** (sección 1).
- **Ningún ensamble le gana a A5** (sección 3).
- **En los días de validación más parecidos al test, A5 gana todavía más** (+0.0048 sobre A''').
- **Seguimos 1.º** (0.52254); el 2.º tiene 0.51500.
- Gasto: los créditos de Modal del mes están casi agotados (~US$29 de US$30). El costo marginal sigue siendo bajo, pero ya no es «gratis».

---

## 1. Qué corrimos de cada propuesta

Δ = diferencia en gran escala (ensamble + red, 15 km) contra la configuración de A''' con las mismas 3 semillas. Compuerta
de Opus: ≥ +0.0010, ≥ 2 de 3 cortes a favor y ninguno por debajo de −0.0010.

| Propuesta | De | Δ cribado | Por corte | Resultado |
|---|---|---|---|---|
| **Canales físicos estandarizados por celda y hora** | Opus 1a, Terra AK | **+0.0026** | +0.0032, +0.0043, +0.0002 | ✅ Confirmado con 5 semillas nuevas: **+0.0035** |
| + anomalías crudas y cinemáticas como canales aparte | Terra AK1, Opus 1a-suma | +0.0023 | +0.0047, +0.0052, **−0.0031** | ❌ cae el corte 3 |
| Ruido suave correlacionado entre horas | nuestra lista | +0.0001 | — | ❌ |
| Control euleriano (tendencia de 3 h en el mismo punto) | Terra | 0.0000 | — | ❌ |
| Coordenadas de líneas de corriente | Hydrogen P1b | −0.0002 | — | ❌ |
| FiLM por régimen (5 escalares de viento) | Opus 3b | −0.0004 | — | ❌ |
| Transporte semi-lagrangiano de 3 h | Hydrogen P1, Terra FAT1 | −0.0005 (peor que su control euleriano) | — | ❌ |
| Promedio de 8 perturbaciones suaves al predecir | Opus 6.1 | −0.0005 | — | ❌ |
| Helmholtz (viento rotacional y divergente) | Opus 3a | −0.0008 | — | ❌ |
| Okubo‑Weiss · cinemáticos a dos escalas | nuestra lista | −0.0011 · −0.0011 | — | ❌ |
| Incrementos desde las 00 UTC | Opus 1b, Hydrogen P2 | −0.0016 | — | ❌ |
| Huella del dominio WRF y T media de las 12 UTC | Hydrogen P2b | −0.0020 | — | ❌ |
| Sesgo estático (variable, celda, hora) en la salida | Opus 1c | −0.0050 | — | ❌ |

**Diagnóstico R (Opus P2).** Respuesta de cada pieza de B1 a la mejora de L̂ (A' → A'''), sin 00 UTC:

| Pieza | RH | T | U | V |
|---|---|---|---|---|
| B1 lineal | 0.88 | 0.81 | 0.89 | 0.89 |
| U-Net 15 km | 0.50 | 0.48 | 0.40 | 0.38 |
| U-Net 21 km | 0.38 | 0.37 | 0.27 | 0.29 |

Usted predijo 0.3–0.6 y acertó. Pero bajar el ruido de las U-Net no sumó en la mezcla:
- solas mejoran: 1.0σ da 0.5110 a 15 km contra 0.5089 con 2σ;
- reemplazándolas en A''', 1.5σ da −0.0000 y 1.0σ −0.0003;
- como piezas extra, +0.0001.

La mezcla ya compensaba dándole más peso al B1 lineal.

**Auditoría de geometría (Terra 6.1).** Pasan 13 de 13 comprobaciones con campos sintéticos sobre la grilla real:
- signos (fila 0 = norte);
- derivadas en metros con cos(lat);
- rotación rígida, deformación pura y advección;
- transporte semi-lagrangiano;
- Helmholtz.

Las derivadas estaban bien; la línea queda cerrada.

**Gran escala de la final** (pedido de Terra), en bloques de 15 km:
- A': 0.6450;
- A'': 0.6463;
- A''': 0.6468.

La ventaja de la final sobre L̂ se achica: +0.0056, +0.0049 y +0.0046.

**No corrido:** entrenar la etapa 1 a través de B1 congelado (Terra TAS, Hydrogen P3a) y la U-Net residual sobre el B1 lineal (Opus 2b).

---

## 2. Estandarización por celda y hora: de A4 a A5

### 2.1 Cómo es

Para cada canal físico (en unidades físicas), con el train:
- μ(canal, celda, hora del día);
- σ'(canal, celda, hora) = √(0.5·σ² + 0.5·σ̄²), donde σ̄² es el promedio de σ² sobre las celdas para ese canal y hora;
- z = (x − μ) / σ', recortado a ±5.

Es la receta de Opus (B.1), aplicada a los 14 canales en t−3, t y t+3. El resto, igual que A''': canales crudos con
ruido suave σ = 3 celdas y 0.2, y canales físicos sin ruido.

### 2.2 Confirmación (semillas 10–14, nuevas)

| Variante | Sola | Δ ens + red | Por corte | Δ L̂ | Proxy |
|---|---|---|---|---|---|
| Referencia (A''') | 0.6374 | 0 | — | +0.0032 | +0.0018 |
| 14 canales por celda y hora (A4) | 0.6414 | +0.0035 | +0.0039, +0.0060, +0.0005 | +0.0067 | +0.0042 |
| Solo los 5 cinemáticos | 0.6379 | +0.0012 | −0.0001, +0.0037, −0.0000 | +0.0042 | +0.0026 |
| Todos menos humedad (9) | 0.6415 | +0.0040 | +0.0036, +0.0085, −0.0000 | +0.0067 | +0.0041 |
| **∂T/∂x, ∂T/∂y y los 4 cinemáticos sin rapidez (6) (A5)** | **0.6427** | **+0.0047** | +0.0060, +0.0083, −0.0001 | **+0.0074** | **+0.0048** |

En el corte 3, el más tardío, ninguna variante por celda y hora mejora la etapa 1. La ganancia viene de los cortes 1 y 2.

### 2.3 Por qué A4 cayó en el público: desplazamiento en el test

Media de cada canal estandarizado, validación → test:

| Canal | Global (A''') | Por celda y hora (A4) | Fuera de ±3 en el test (A4) |
|---|---|---|---|
| **Presión de vapor (e)** | −0.28 → −0.48 | **−0.84 → −1.48** | 0.1 % → **3.8 %** |
| **Déficit de presión de vapor** | +0.09 → +0.26 | **+0.18 → +0.52** | 0.8 % → **3.2 %** |
| Rapidez | +0.04 → +0.18 | +0.06 → +0.39 | 0.6 % → 2.1 % |
| Advección de T | −0.09 → −0.17 | −0.13 → −0.25 | 0.4 % → 1.6 % |
| ∂T/∂x, ∂T/∂y | +0.04/+0.03 → +0.06/+0.04 | +0.13/+0.10 → +0.18/+0.13 | ~1 % |
| Divergencia, vorticidad, deformación | ±0.03 → ±0.04 | ±0.05 → ±0.06 | ~1 % |

El desvío también sube en el test (≈ 0.9 → 1.05–1.15).

**A5 deja con la estandarización global justamente los canales que se desplazan.** En CV es igual o mejor que A4 y en el
público recupera la caída (0.52152 → 0.52246). Detalle menor: con la estandarización por celda y hora, el ∇²T queda
en cero en validación y en test (desvío 0.00). Sospechamos que los bordes, donde la derivada segunda es unilateral,
dominan el σ̄ del promedio de celdas. No lo verificamos más; en A5 ese canal va con la estandarización global.

### 2.4 Pipeline completo de A5

**Etapa 1:**
- la red nueva (8 semillas) da 0.6445 sola;
- combinada por variable con la etapa 1 de A', L̂ pasa de 0.6394 a **0.6476** en 15 km y de 0.6829 a 0.6901 en 21 km;
- por corte: +0.0069, +0.0094 y +0.0084.

**Piezas de B1 solas:** B1 lineal 0.5178 (A' 0.5093), U-Net de 15 km 0.5135 (0.5090) y U-Net de 21 km 0.5115 (0.5088).

| A5 contra | ΔCV | IC90 | Por corte |
|---|---|---|---|
| A' | +0.0062 | [+0.0046, +0.0077] | +0.0049, +0.0075, +0.0061 |
| A''' | +0.0042 | [+0.0030, +0.0055] | +0.0044, +0.0054, +0.0030 |
| A4 | +0.0007 | [+0.0001, +0.0014] | +0.0003, +0.0010, +0.0009 |

---

## 3. Validación con días parecidos al test y ensambles

**Días parecidos al test (sin etiquetas):**
- Regresión logística sobre resúmenes diarios del GFS: medias y desvíos de RH, T, U, V, e, déficit de presión de vapor y
  rapidez.
- Se entrena con los 79 días de train anteriores a los cortes contra los 33 días del test. Separa casi perfecto: p = 0.02
  en train y 0.95 en test.
- Aplicada a los 44 días de validación, el tercio más parecido al test (14 días) es **9 del corte 2 (1–9 jun), 4 del
  corte 3 (23–26 jun) y 1 del corte 1**.

| Versión / ensamble | CV | Tercio parecido al test | Δ vs A5 (IC90, todos los días) |
|---|---|---|---|
| A''' | 0.5199 | 0.5199 | −0.0042 |
| A4 | 0.5234 | 0.5238 | −0.0007 |
| **A5** | **0.5241** | **0.5247** | — |
| Todas las piezas de las 5 versiones (16) | 0.5239 | 0.5243 | −0.0002 [−0.0004, 0.0000] |
| Piezas de A''' + A5 (7) | 0.5240 | 0.5245 | −0.0001 |
| Promedio simple de las finales A''' y A5 | 0.5226 | 0.5229 | −0.0015 |
| Todas las piezas, pesos ajustados con p/(1 − p) | 0.5231 | 0.5234 | −0.0010 |
| L̂ de las 6 redes de etapa 1 juntas → B1 lineal, + 16 piezas | 0.5238 | 0.5242 | −0.0003 |

- En el tercio parecido al test, **A5 − A''' = +0.0048, IC90 [+0.0025, +0.0073]**.
- Ningún ensamble supera a A5. Los errores de las piezas están muy correlacionados.

---

## 4. Nuestra lectura

1. La estandarización por celda y hora funciona por lo que Opus llamó **rechazo de modo común**: resta el patrón fijo de
   relieve y ciclo diario antes de amplificar. Funciona en los canales cuyo nivel no cambia con la estación (gradientes
   de T y cinemáticos).
2. En los canales termodinámicos (e, déficit de presión de vapor), la climatología de febrero–junio queda corrida en
   julio–agosto, y eso daña.
3. La divergencia entre CV y público en A5 (+0.0042 contra −0.0001) tiene dos explicaciones posibles:
   - **(a) ruido del público** (~1/3 del test; no sabemos si Kaggle lo separa por filas o por días);
   - **(b) la ganancia se diluye con la estación.**
   
   Los días de validación parecidos al test favorecen (a). Que la etapa 1 por celda y hora no mejore el corte 3 favorece
   (b). No sabemos distinguirlas.

---

## 5. Lo que les pedimos: respuestas cortas

Un Markdown `PROPUESTA_<SU_NOMBRE>_30NOV.md`, **idealmente antes del sábado 28 a las 23:59 (Lima)**, de 1–2 páginas, que
responda:

1. **¿Ruido o estación?** ¿Cómo distinguirían (a) de (b) con lo que tenemos (CV, días parecidos al test, los envíos
   públicos de A', A'', A''', A4 y A5), sin gastar envíos para elegir?
2. **Validación para julio–agosto sin etiquetas.** ¿Les convence el tercio parecido al test como criterio de decisión?
   ¿Lo harían distinto (pesos, otras variables, otra unidad)?
3. **Normalización que siga a la estación.** Pensamos restar la media del GFS de los últimos 10–15 días (data oficial,
   también disponible en el test) en vez de la climatología fija, para recuperar los canales de humedad. ¿Lo harían?
   ¿Cómo lo diseñarían y validarían? ¿Ven un riesgo de fuga?
4. **Finales.** Proponemos **A5 + A'''**: A5 es la mejor en CV y en los días parecidos al test; A''' es la mejor en el
   público y tiene otra representación. ¿Otra pareja?
5. **¿Seguir o cerrar la métrica el lunes 30?** El congelamiento sigue el 3–4 de diciembre y la entrega el 8. El
   producto (65 puntos) todavía usa A'.

Si alguna propuesta nueva vale la pena, una sola por experto y con su compuerta.

---

## Anexo: archivos

| Archivo | Qué es |
|---|---|
| `scripts/etapa1_fisica.py` | Variantes m_* (cribado), c_* (confirmación) y ajustes finales fisa (A4) y fisb (A5) |
| `scripts/test_geometria.py` | Auditoría de geometría con campos sintéticos |
| `scripts/diag_lote29.py` | Diagnóstico R y gran escala de la final |
| `scripts/eval_b1ruido.py` | U-Net de B1 con 1.5σ y 1.0σ |
| `scripts/diag_desplazamiento.py` | Desplazamiento de los canales en el test |
| `scripts/ensamble_final.py` | Días parecidos al test y ensambles |
| `scripts/eval_fisx.py` | Pipeline completo contra las referencias |
| `experiments/logs/*.log` | Salidas completas |
