# Segunda respuesta a los expertos · Lo que probamos, una corrección de reglas y lo que les pedimos
**Equipo SciTeX · Hackathon IA PUCP 2026 · Downscaling GFS → WRF (3 km) en la Cordillera Blanca**
**Fecha:** 27 de noviembre de 2026 (Lima)

Gracias por sus respuestas del 26 de noviembre. Este documento cuenta qué hicimos con cada propuesta, con los números medidos. También corrige un error nuestro sobre las reglas que limitó sus recomendaciones, y les pide una propuesta nueva (sección 9).

| Aquí lo llamamos | Su documento del 26 nov | Su plan del 25 nov |
|---|---|---|
| **Terra** | «Respuesta técnica del Experto C y plan de cierre experimental» | «Plan maestro… v2.0» (Experto C) |
| **Hydrogen** | «Plan Maestro y Arquitectura Avanzada para Maximizar la Métrica» | «Arquitectura avanzada y ecosistema metodológico» (Experto A) |
| **Opus** | «Propuesta para una mejora significativa de la métrica» | «Plan para mejorar la métrica» (Experto B) |

Es el mismo documento para los tres. La sección 7 tiene una respuesta para cada uno.

---

## Índice

0. Resumen
1. Corrección importante: los modelos preentrenados sí están permitidos
2. Dónde estamos
3. Qué hicimos con cada propuesta
4. Resultados en detalle
5. Lo que aprendimos esta vez
6. Lo que no hemos probado
7. Respuesta a cada uno
8. Restricciones y recursos
9. Lo que les pedimos
- Anexo A. Tablas completas
- Anexo B. Cómo están implementadas las pruebas

---

## 0. Resumen

- **Corrección:** les dijimos que los modelos fundacionales preentrenados con ERA5 estaban prohibidos. **Era falso: fue una inferencia nuestra, no una aclaración de los organizadores.**
  - Las bases (7a) permiten **cualquier modelo de IA disponible públicamente**.
  - Lo prohibido (7d) es usar **otros datasets** para entrenar o predecir en Kaggle.
  - Detalle en la sección 1. Si eso cambia sus recomendaciones, queremos saberlo.
- **El modelo no cambió:** A' sigue siendo el mejor. CV 0.5179, público **0.51938**, 1.º del tablero.
- **El segundo se acercó:** wslm subió de 0.50840 a **0.51464** en un día. La ventaja bajó de 0.011 a 0.0047.
- **Probamos todo lo que tenía fundamento en sus tres respuestas** (~US$1.2 en Modal). **Nada pasó la regla de subida:**

| Prueba | De quién | Resultado |
|---|---|---|
| Diagnósticos de fase 0 (memoria, segunda final, α por hora) | Opus | Sin señal aprovechable |
| B1 entrenado con la gran escala predicha (cross-fitting) | Opus (Línea 2); emparentada con Terra (E4) y Hydrogen (1.2, OOF real) | **Peor:** −0.0022 si reemplaza al B1 lineal actual |
| Etapa 1 con capa espectral (FNO), 2 tamaños | Terra (V05) y Hydrogen (U-FNO), de sus planes del 25 nov | **Peor:** −0.014 a −0.018 sola |
| Etapa 1 con el GFS del día completo, 2 versiones | Terra (E1a), Opus (Plan B), Hydrogen (2.2) | Sin aporte: ±0.0001 |
| α de la combinación por hora | Hydrogen (1.1), Opus (6.1) | 0.0000 |
| **TabPFN** (modelo fundacional tabular, preentrenado solo con datos sintéticos) | Nuestra (para cerrar la familia de «otras etapas 1») | 0.556 sola (la red: 0.633); **−0.0012** como pieza extra |

- **Las cuentas de Opus se confirman.** El error del detalle fino ya está en el piso del oráculo: 0.676 contra 0.675. Y en la predicción final la gran escala subió solo +0.0044 (0.6406 → 0.6450), aunque la etapa 1 había subido +0.0116.
- **Dónde está el margen:** en la **gran escala del viento entre las 03 y las 21 UTC**. El R² de anomalías ahí es 0.37–0.59 en U y 0.36–0.46 en V.
- **Lo que les pedimos:** una propuesta en Markdown para subir la métrica de forma significativa (sección 9), sin tope fijo de cómputo y con su costo estimado. Si es posible, antes del **sábado 29 de noviembre**, para probarla antes de congelar el modelo el 3–4 de diciembre.

---

## 1. Corrección importante: los modelos preentrenados sí están permitidos

En `CONTEXTO_PARA_EXPERTO.md` (sección 1.3) escribimos:

> «Reglas relevantes (aclaradas por los organizadores el 25 nov): Prohibido usar datos externos para entrenar (ERA5, reanálisis, **modelos fundacionales preentrenados en ERA5**, estaciones).»

**La parte de los modelos fundacionales nunca la dijeron los organizadores.** El 25 de noviembre respondieron cinco consultas de otro equipo:
- se permiten las horas futuras del GFS;
- la climatología y el DEM pueden ir junto a los pesos;
- el producto debe usar los pesos de una de las 2 finales;
- el repo puede ser privado hasta antes del cierre;
- el SENAMHI se puede usar solo en el producto.

Al redactar ese documento, mezclamos con esas respuestas una inferencia nuestra («si solo vale la data oficial, un modelo entrenado con ERA5 la trae de contrabando») y la presentamos como regla oficial. Ya lo corregimos en el repositorio.

**Lo que dicen las bases (v1.3, 24 nov):**
- **7a:** «Está permitido el uso de **cualquier modelo de IA disponible públicamente**, sin restricción de proveedor.»
- **7d:** «En la competencia de Kaggle solo se puede usar la data oficial publicada en la competencia, tanto para entrenar como para predecir; está prohibido usar cualquier otro dataset, y los equipos deberán poder reproducir su submission usando solo esa data.»
- **El kickoff** (grabación del 23 nov) no habla de modelos preentrenados. Repite que el modelo se entrena solo con la data de Kaggle, y que la data externa puede usarse en el producto, pero no para reentrenar.

**Cómo lo leemos ahora:**

| Uso | Situación |
|---|---|
| Un modelo preentrenado público (Aurora, Prithvi WxC, ClimaX, TabPFN, un encoder de visión, etc.) **ajustado y usado solo con la data oficial** | Permitido según 7a. La única duda: si los organizadores consideran que pesos aprendidos de reanálisis cuentan como «otro dataset». Podemos consultarlo en el grupo |
| Alimentar ese modelo con ERA5, MERRA-2, variables en niveles de presión u otra fuente | **Prohibido** (7d) |
| Usar las horas del GFS del test como entrada (sin etiquetas) | Permitido: es data oficial. Las horas futuras se aceptaron explícitamente |

**Lo que sí limita en la práctica:**
- Nuestra data son **4 variables de superficie** (RH, T, U, V) en una grilla GFS de 17×13 (~27 km), más el DEM. Aurora y Prithvi esperan decenas de variables y niveles en altura.
- El producto debe correr **el mismo modelo** con el GFS de Open-Meteo. Hoy corre en CPU: 108 h en 14 s con 1.15 GiB.
- Por sus fechas publicadas, Prithvi WxC (MERRA-2, 1980–2019) y el Aurora del artículo de 2024 (datos hasta 2020–2022) no incluyen 2024, así que no hay riesgo de que «conozcan» nuestro test (jul–ago 2024). Aurora 1.5 no publica sus años.

**Por qué importa:** algunas de sus propuestas pudieron autocensurarse por esa regla falsa. En sus planes del 25 de noviembre, Terra («no usar datos o pesos externos») y Opus («modelos fundacionales o datos externos») la incluyeron entre lo que no harían. Si ahora ven una ruta con un preentrenado, ajustado solo con nuestra data, sobre todo para la gran escala del viento, queremos escucharla.

---

## 2. Dónde estamos

**Modelo (sin cambios desde el 26 nov):**
- **A'**: base liviano + B1 lineal + U-Net B1 de 15 km (r2 ×6) + U-Net B1 de 21 km (r2_b7 ×6). Todo sobre la gran escala combinada (ensamble + red de etapa 1), con las 00 UTC aparte.
- **Resultados:** CV 0.5179 (cortes 0.5369 / 0.5123 / 0.5046) y público 0.51938. Es el modelo del producto.
- **B'**: la misma receta sobre la base `23_libre`. CV 0.5165, público 0.51937.

**Tablero público (27 nov):**

| | Equipo | Público |
|---|---|---|
| 1 | SciTeX | 0.51938 |
| 2 | wslm | 0.51464 (el 26 nov: 0.50840) |
| 3 | AmanecerEterno | 0.50941 |
| 4 | NoTeX | 0.50912 |

**La rúbrica, según las bases, la lámina del reto y la grabación del kickoff:**
- **Kaggle, 35 de 100 puntos:** «proporcional a tu score privado frente al mejor». Ser 2.º por 0.005 costaría ~0.3 puntos. No les ocultamos que, en puntos, la métrica ya pesa poco. Aun así, queremos intentar un salto significativo.
- **Producto, 65:** valor para el usuario 20 (incluye UI/UX), uso del modelo de punta a punta 15, originalidad 10, reproducibilidad 10, video 10.

**Fechas:**
- Kaggle y los entregables cierran el **8 de diciembre a las 23:59**. Después solo se puede mejorar el producto y el pitch, no el modelo.
- Nuestro congelamiento interno es el **3–4 de diciembre**: cualquier cambio obliga a reintegrar la app, recalibrar las heladas y reajustar la corrección con estaciones.

---

## 3. Qué hicimos con cada propuesta

**Leyenda:** ✅ probado y suma · ❌ probado y no suma · ⚪ no probado (sección 6) · ⛔ no aplica.

### Terra

| Propuesta | Estado | Resultado |
|---|---|---|
| E1 DailyCoarseNet: el día completo como contexto (E1a) | ❌ | Sola 0.6274 frente a 0.6310 de la referencia; como pieza extra, +0.0000 |
| E1b: trayectoria con salida conjunta de 8 horas (TCN) | ⚪ | No la armamos: E1a no mostró señal, y el error del viento dentro del día se descorrelaciona rápido (sección 4.1) |
| E2 especialista U/V grueso | ⚪ | — |
| E3 termodinámica (e, punto de rocío, VPD) | ⚪ | — |
| E4 fusión aprendida | ❌ (versiones simples) | α por grupo de horas y por hora: 0.0000. La versión con gate aprendido no se probó |
| E5 diagnóstico de la respuesta de B1 | ⚪ (en parte) | El cross-fitting (4.3) responde algo parecido |
| Auditorías: QP, R², forward-only, skip | Respondidas en 7.1 | — |
| Segunda final con bootstrap pareado | ✅ diagnóstico | Ninguna alternativa vale la pena (4.1) |

### Hydrogen

| Propuesta | Estado | Resultado |
|---|---|---|
| 1.1 α por variable y hora | ❌ | 0.6394 → 0.6395 en la gran escala; en el proxy +0.0000 |
| 1.2 Reentrenar B1 con σ_nueva | ⛔ / ⚪ | La premisa no se cumple: B1 ya se entrenó con el error de la etapa 1 nueva (7.2). El barrido del factor de ruido con la etapa 1 nueva no se hizo |
| 1.3 Tercera cabeza de ~30 km | ⚪ | — |
| 2.2–2.4 TrajectoryCoarseNet con canales físicos | ❌ (en parte) | La parte del día completo no suma. Los canales físicos (div, ζ, w_oro, ∂T, topografía) **dentro de la etapa 1** no se probaron; en B1 dieron 0.0000 |
| 3.1 Rama en q | ⚪ | — |
| 3.2 Ponderación por régimen seco | ⚪ | — |
| 3.3 Auditoría del sesgo de RH seca | ⚪ | — |
| Final 2 deliberadamente distinta | ❌ | Por bootstrap, ninguna alternativa da valor (4.1) |

### Opus

| Propuesta | Estado | Resultado |
|---|---|---|
| Cuentas del Anexo A | ✅ | Todas verificadas (4.2) |
| Fase 0 · M: persistencia y predictibilidad | ❌ | Hay persistencia (rezago 1 de +0.34 a +0.50), pero la historia del GFS no la predice: fracción explicada negativa |
| Fase 0 · correlación dentro del día | ✅ diagnóstico | Baja en el viento: 12→21 UTC 0.05–0.15 |
| Fase 0 · H: ¿el WRF del train es horario? | ✅ | Sí, 2,935 horas. La etapa 1 ya entrena con todas |
| Línea 1: pérdida alineada, bloques desplazados, memoria, horas auxiliares | ⚪ / ❌ | La memoria murió en la compuerta M. Pérdida alineada y bloques desplazados no se probaron |
| Línea 1.5: ensamble de configuraciones | ❌ (26 nov) | +0.0017 en la gran escala ≈ +0.0007 en la final |
| **Línea 2: cross-fitting de B1** | ❌ | El B1 lineal cross-fit da 0.448–0.468 solo (el actual 0.509) y −0.0022 si lo reemplaza. No pasa la compuerta del proxy, así que no hicimos las U-Net |
| Línea 3: α por hora | ❌ | 0.0000 |
| Plan B: trayectoria | ❌ | Igual que E1a |

---

## 4. Resultados en detalle

Siempre usamos la validación honesta: 3 cortes de origen móvil, 351 horas evaluadas (00–21 UTC cada 3 h) y ~44 días. La «gran escala» es el score oficial sobre la grilla de bloques de 15 km (14×7) o 21 km (10×5).

### 4.1 Fase 0: diagnósticos en CPU

**a) Valor de la segunda final.** Bootstrap de 23 días (el tamaño del privado) en bloques de 1, 3 y 5 días, recalculando el RMSE global en cada réplica, 4,000 réplicas.

| A' + … | Dif. media de score | Desvío | P(supera a A') | E[max] − E[A'] | Ídem, centrado en la dif. del público |
|---|---|---|---|---|---|
| B' | −0.0014 | 0.0006–0.0008 | 0.01–0.03 | ~0.00000 | +0.00024 a +0.00030 |
| final-1 | −0.0075 | 0.0019–0.0024 | 0.00 | 0.00000 | +0.00003 a +0.00010 |
| final-2 | −0.0049 | 0.0015–0.0019 | 0.00–0.01 | ~0.00000 | ~+0.00002 |

**Conclusión:** A' + B' es la mejor pareja, aunque la segunda final valga casi nada.

**b) Memoria de varios días (la compuerta M de Opus).**
- **Error diario:** tomamos el error de gran escala de A' en 15 km, lo promediamos por día sin las 00 UTC y le quitamos la media de cada corte.
- **Autocorrelación con rezago 1 de la media del dominio** (40 pares de días consecutivos):

| | Por corte | Todos | Rezago 2 | EOF 1–3, rezago 1 |
|---|---|---|---|---|
| RH | 0.43 / −0.00 / 0.54 | **+0.34** | +0.12 | 0.40 / 0.21 / 0.33 |
| T | −0.37 / 0.73 / 0.08 | **+0.50** | +0.04 | 0.66 / 0.58 / 0.32 |
| U | 0.40 / 0.35 / 0.42 | **+0.39** | +0.29 | 0.46 / 0.25 / 0.63 |
| V | 0.68 / 0.12 / 0.52 | **+0.45** | +0.15 | 0.31 / 0.49 / 0.25 |

- **La sonda de predictibilidad falla.** Probamos un ridge con medias exponenciales de días anteriores (vidas medias de 1, 3 y 7 días) de 7 rasgos diarios del GFS: T media y amplitud, RH media y mínima, presión de vapor, U y V medias. Más la hora, prediciendo el error de gran escala. Ajustado en 2 cortes y evaluado en el tercero:

| λ | Fracción del MSE grueso explicada (RH, T, U, V) |
|---|---|
| 10 | −0.67, −0.77, −0.54, −0.74 |
| 100 | −0.50, −0.40, −0.33, −0.43 |
| 1000 | −0.22, −0.08, −0.10, −0.20 |
| Control: solo la hora | −0.18, −0.03, −0.08, −0.09 |

**Lectura:** el error sí persiste de un día a otro, pero el nivel medio cambia entre cortes, y la historia del GFS no lo anticipa fuera de muestra. Creemos que es memoria interna del WRF (suelo, nubosidad, régimen) que la data oficial no ve. La proyección de Opus (ΔS = Σ coef_k·e_k) da 0.

**c) Correlación del error de gran escala entre horas del mismo día** (anomalías por celda y hora, promediadas sobre celdas):

| | 03→06 | 12→15 | 15→18 | 18→21 | 12→21 | 03→21 |
|---|---|---|---|---|---|---|
| RH | 0.58 | 0.74 | 0.68 | 0.62 | 0.35 | 0.16 |
| T | 0.41 | 0.41 | 0.50 | 0.42 | 0.12 | 0.11 |
| U | 0.33 | 0.44 | 0.36 | 0.36 | 0.05 | 0.07 |
| V | 0.34 | 0.49 | 0.51 | 0.48 | 0.15 | 0.09 |

En el viento casi no hay una componente diaria común: el error de las 12 UTC dice muy poco del de las 21 UTC. Eso explica por qué la trayectoria diaria no aportó.

**d) α de la combinación (ensamble frente a la red de etapa 1) según la hora, honesto:**

| Grupos | Gran escala 15 km | 21 km | Proxy (base + B1 lineal) frente a global |
|---|---|---|---|
| Global (A') | 0.6394 | 0.6829 | — |
| 3 grupos (00 / 03–09 / 12–21) | 0.6395 | 0.6829 | −0.0000 |
| Por hora (8) | 0.6394 | 0.6828 | −0.0001 |

### 4.2 Las cuentas de Opus, verificadas con nuestros datos

| Cantidad | final-2 | A' |
|---|---|---|
| Score de la gran escala **de la predicción final** (bloques de 15 km) | 0.6406 | 0.6450 (**+0.0044**) |
| Score «solo fino» (si la gran escala fuera perfecta) | 0.6739 | **0.6760**, frente al oráculo lineal de 0.675 |
| Gran escala **de entrada** a B1 (etapa 1) | 0.6278 | 0.6394 (+0.0116) |

- **+0.0013 por cada 1 % de MSE grueso:** lo recalculamos y da lo mismo. Por variable: 0.00115, 0.00104, 0.00139 y 0.00167.
- **La final ya superaba a su entrada** (0.6406 contra 0.6278): la base, las U-Net de B1 con el GFS en t±3 y el modelo de las 00 UTC aportan gran escala propia. Por eso solo ~38 % de la mejora de la etapa 1 era «nueva» para la final.

### 4.3 Línea 2 (cross-fitting): B1 entrenado con la gran escala predicha

- **Cómo:** para cada corte externo partimos el entrenamiento en **K = 5 bloques contiguos** y dejamos una **purga de 24 h** a cada lado. Entrenamos la red de etapa 1 de A' (2 semillas) sin cada bloque y predijimos ese bloque. Así cada fila de entrenamiento recibe una ĉ con error real (4 GPU A10, ~3 min por corte).
- **Calidad de esa ĉ en el entrenamiento:** 0.6145 / 0.6211 / 0.6212 (y 0.6231 en el ajuste final), frente a 0.633 de la red y 0.6394 de la combinación en validación.
- **Con esa ĉ** ajustamos el B1 lineal (ridge, ĉ de 15 km → 3 km). En validación recibe la red o la combinación.

| B1 lineal cross-fit | Solo | Proxy (base + B1 lineal) | A' + esta pieza (5 piezas) | A' con esta pieza en lugar del B1 lineal |
|---|---|---|---|---|
| Entrada red, λ = 100 | 0.4477 | 0.5013 | +0.0000 [−0.0005, +0.0005] | −0.0022 [−0.0031, −0.0012] |
| Entrada red, λ = 1000 | 0.4676 | 0.5019 | −0.0001 | −0.0021 |
| Entrada combinada, λ = 100 | 0.4538 | 0.5001 | −0.0000 | −0.0024 |
| Entrada combinada, λ = 1000 | 0.4668 | 0.4998 | −0.0003 | −0.0026 |
| **B1 lineal actual** (gran escala verdadera) | **0.5093** | **0.5114** | — | — |

Los corchetes son el IC 90 % por bootstrap de días.

**Lectura:** la *perfect prognosis* gana con claridad. Aprendida con la gran escala verdadera, la relación gran escala → 3 km es casi determinista. Aprendida con ĉ ruidosa, el ridge «promedia» el detalle fino y lo pierde. Además, la ĉ cross-fit tiene un error distinto al de validación: modelos con 80 % de los datos que extrapolan hacia atrás en el tiempo. No pasamos a las U-Net porque el proxy empeoró.

### 4.4 Variantes estructurales de la etapa 1

Todas tienen el mismo tronco que A', 3 semillas y 3 cortes. La referencia es A' reentrenada con esas mismas semillas.

| Variante | Sola (15 km) | Con el ensamble | Pieza extra sobre ensamble + red de A' | 21 km, pieza extra |
|---|---|---|---|---|
| Referencia (A', 3 semillas) | 0.6310 | 0.6386 | −0.0002 | −0.0002 |
| **FNO** (capa espectral 6×5 modos tras cada bloque, con relleno) | 0.6134 | 0.6330 | −0.0005 | −0.0007 |
| **FNO liviana** (3×3 modos) | 0.6167 | 0.6334 | −0.0007 | −0.0007 |
| **Día completo** (GFS de 00, 03, …, 21 UTC + 00–06 del día siguiente, anclado al día) | 0.6274 | 0.6377 | +0.0000 (por corte −0.0002 / +0.0010 / −0.0007) | +0.0001 |
| **Día liviano** (00, 06, 12, 18, 24) | 0.6283 | 0.6374 | −0.0003 | −0.0005 |
| FNO + día completo | 0.6149 | 0.6333 | −0.0003 | −0.0005 |

**Notas:**
- **El tronco ya ve casi todo el dominio:** tiene 4 bloques de 2 convoluciones 3×3, con un campo receptivo de 17×17 celdas, sobre una grilla de 17×13. La FNO no agrega alcance espacial; agrega otra forma de mezclar, y en un dominio chico y no periódico rinde peor, incluso liviana.
- **El día completo no agrega información** frente a la ventana t−12…t+6 + 00 UTC que ya usa la red, y es coherente con 4.1c.

### 4.5 TabPFN, el modelo fundacional tabular

- **Qué es:** el modelo de Prior Labs, preentrenado solo con datos sintéticos. Lo usamos con la licencia aceptada y una GPU A10.
- **Cómo lo usamos:** como Ridge y LightGBM en la prueba de «otras familias». Entrada: 30 componentes principales del GFS en 12 horas (t−12…t+6 + 00 UTC) + la hora. Salida: 24 coeficientes EOF de la anomalía de la gran escala, escalada por c_k. Todo honesto: PCA, EOF y medias ajustadas solo con el pasado de cada corte.

| Familia | Sola, 15 km (cortes) | Sola, 21 km | Sumada a ensamble + red de A' |
|---|---|---|---|
| LightGBM | 0.5001 | 0.5441 | −0.0006 / −0.0004 |
| Ridge | 0.5439 | 0.5925 | −0.0003 / −0.0003 |
| **TabPFN** | **0.5560** (0.577 / 0.548 / 0.547) | **0.6038** | **−0.0012 / −0.0011** |
| Red de etapa 1 (A') | 0.6330 | 0.6763 | — |

**Lectura:** TabPFN es el mejor modelo tabular, pero la representación tabular (PCs globales) pierde frente a la red, que procesa el campo del GFS completo con convoluciones. Sumado a la combinación, resta.

### 4.6 Qué tan bien explica A' cada variable

Validación honesta, 859,950 observaciones por variable:

| Variable | RMSE | RMSE / c | R² total | R² de anomalías (contra la climatología por píxel y hora) |
|---|---|---|---|---|
| RH | 8.31 % | 0.328 | 0.848 | 0.863 |
| T | 0.777 K | 0.376 | 0.981 | 0.829 |
| U | 1.511 m/s | 0.564 | 0.715 | 0.495 |
| V | 1.377 m/s | 0.660 | 0.712 | 0.408 |

R² de anomalías de A' por hora UTC:

| | 00 | 03 | 06 | 09 | 12 | 15 | 18 | 21 |
|---|---|---|---|---|---|---|---|---|
| RH | 0.94 | 0.86 | 0.83 | 0.80 | 0.79 | 0.87 | 0.92 | 0.90 |
| T | 0.98 | 0.82 | 0.80 | 0.80 | 0.83 | 0.83 | 0.84 | 0.81 |
| U | 0.97 | 0.40 | 0.37 | 0.39 | 0.42 | 0.55 | 0.59 | 0.56 |
| V | 0.92 | 0.40 | 0.36 | 0.36 | 0.40 | 0.46 | 0.42 | 0.40 |

En la gran escala (15 km, sección 3.4 del documento anterior), V sigue con R² de 0.20–0.23 entre las 09 y las 21 UTC.

---

## 5. Lo que aprendimos esta vez

1. **La arquitectura no es el cuello de botella; la información sí.**
   - Siete cambios de estructura o familia en la etapa 1 dieron entre −0.018 y +0.0001 (FNO ×2, día completo ×2, FNO + día, TabPFN, ridge/GBM).
   - Antes, 61 variantes de B1 y la búsqueda de 33 configuraciones dieron ≤ +0.001.
   - El único salto grande (+0.0049) vino de **cambiar el objetivo**, no la red.
2. **La *perfect prognosis* le gana al entrenamiento con la entrada real** (cross-fitting) para B1, al menos en su versión lineal.
3. **El error de gran escala tiene memoria, pero no es visible desde el GFS.** Persiste de un día a otro (rezago 1 de +0.34 a +0.50), pero la historia del GFS no lo predice. Apunta a estado interno del WRF.
4. **Dentro del día, el error del viento se renueva cada ~6 h:** 12→21 UTC, 0.05–0.15. Contextos diarios más largos no ayudan.
5. **Las cuentas de escala de Opus son la mejor brújula:**
   - el fino está en su piso;
   - cada 1 % de MSE grueso vale +0.0013;
   - para +0.005 hay que bajar ~3.8 % el MSE grueso **de la predicción final**, no solo de la entrada de B1.
6. **La segunda final casi no vale:** con A' y B' tan correlacionadas (0.996), el valor de tener dos finales es ≤ +0.0003. Diversificar con modelos peores tampoco ayuda.

---

## 6. Lo que no hemos probado

De sus listas, lo pendiente con más sentido según lo que medimos:

**Etapa 1 (donde está el margen):**
- **Canales físicos dentro de la etapa 1** (Hydrogen 2.2): topografía gruesa, ∂T, divergencia, vorticidad, w_oro = U·∂z, v_par. En B1 no sumaron, pero en la etapa 1 nunca los probamos.
- **Pérdida alineada** con la final (Opus 4.3): pesos √f por variable y las 00 UTC con peso ~0.
- **Bloques desplazados** como objetivo auxiliar (Opus 4.4).
- **Especialista U/V** de gran escala (Terra E2): pérdida solo de U y V, o una matriz 2×2 sobre el viento del GFS.
- **Termodinámica** (Terra E3, Hydrogen 3.1): e, punto de rocío, VPD, q y θ como entradas o salidas.
- **Tercera cabeza de ~30 km** o de dominio completo (Hydrogen 1.3).
- **Un encoder preentrenado** (Aurora, Prithvi, ClimaX u otro) ajustado solo con nuestra data, ahora que sabemos que no está prohibido.

**B1 y la mezcla:**
- **Barrido del factor de ruido de B1** con la etapa 1 nueva: el óptimo de 2σ se eligió con la vieja.
- **U-Net de B1 con scheduled sampling o cross-fitting.** Solo probamos la versión lineal.
- **Berkson por hora**, con μ_h y Var_h (Terra P3).
- **MinT o reconciliación entre escalas** (Hydrogen, Terra).

**Transductivo y robustez:**
- **AdaBN o ajuste de estadísticas con el GFS del test,** que es data oficial (Hydrogen 4.1).
- **Ponderación por régimen seco** (Hydrogen 3.2).

---

## 7. Respuesta a cada uno

### 7.1 Terra

- **R² frente a corr²:** tienes razón. Nuestro R² es 1 − SSE/SST de las anomalías, así que una recalibración lineal sí puede subirlo, hasta corr² = b²·r. Para V a las 21 UTC iría de 0.215 a 0.231. Nuestra frase («una recta no puede subir el R²») era imprecisa. La conclusión práctica se mantiene: la calibración a + b·ĉ empeoró en validación (−0.0002 a −0.0064).
- **QP del stacking:**
  - resolvemos min wᵀGw con w ≥ 0 por NNLS sobre [R; ρ·1ᵀ], con RᵀR = G y ρ = 1,000, y luego normalizamos con w / Σw;
  - es una **penalización** de la igualdad, no una igualdad exacta;
  - no verificamos KKT. Si crees que importa, lo hacemos.
- **«Honesto» no es forward-only:** de acuerdo. El α y los pesos de cada corte se ajustan con los otros dos, incluido el futuro, y el corte 3 se reutilizó muchas veces. No es una confirmación virgen.
- **Tu E1** fue lo primero que probamos, con resultado negativo (4.4). Retirar el cribado lineal fue acertado: TabPFN, ridge y LightGBM quedaron muy por debajo de la red.
- **Pregunta:** con la corrección de la sección 1, ¿cambia tu prioridad entre E2, E3 y un encoder preentrenado?

### 7.2 Hydrogen

- **Tu diagnóstico 1 parte de una premisa que no se cumple.**
  - Las U-Net B1 de A' se entrenaron con ruido calibrado al error de la gran escala **nueva**: `run_b1.py` calcula σ con los errores de la etapa 1 que recibe (`errores = etapa1_oof − verdad`), y para A' esa etapa 1 era la combinada nueva.
  - El 44 % es la transferencia de la mezcla final (+0.0051 / +0.0116), no la de las U-Net.
  - Lo que sí queda abierto es re-optimizar el factor de ruido (1–2σ) con la etapa 1 nueva.
- **La «dilución a las 00 UTC» no ocurre en la final:** las 00 UTC se mezclan aparte, y A' no cambió a esa hora (0.1068 contra 0.1068).
- **Tus canales físicos dentro de la etapa 1** siguen sin probar y nos interesan (sección 6).
- **Pregunta:** ¿qué esperas de q/θ ahora que la gran escala de RH ya tiene R² ~0.7–0.8 y el margen está en el viento?

### 7.3 Opus

- **Tus cuentas son correctas** (4.2) y ordenaron todo lo que hicimos.
- **Seguimos tu protocolo:**
  - **Fase 0:** la compuerta M falló por predictibilidad, no por persistencia (4.1b).
  - **Línea 2:** falló en la compuerta del proxy (4.3).
  - **Línea 3:** dio 0.
  - **Plan B:** sin aporte.
- **Una pregunta abierta, con un dato que no anticipaste:** la final mejora la gran escala de su propia entrada (0.6406 frente a 0.6278 con la etapa 1 vieja; 0.6450 frente a 0.6394 con la nueva). ¿Ves una forma de que **la predicción final** gane más gran escala que la que recibe de la etapa 1? Por ejemplo, reconciliando, o ajustando B1 para que preserve la media de bloque.
- **En tu respuesta mencionas una sugerencia anterior** («reconciliar la gran escala de la final hacia L̂») que no está en ninguno de los documentos que tenemos. Si hubo otra respuesta tuya, nos interesa.

---

## 8. Restricciones y recursos

- **Datos:** solo la data oficial para entrenar y predecir:
  - GFS de 17×13 con RH, T, U y V, cada hora;
  - WRF de 70×35 con las mismas 4 variables;
  - DEM.
  
  Se permiten las horas futuras del GFS. Un modelo preentrenado público se puede usar si se ajusta y se usa solo con esa data (sección 1).
- **Reproducibilidad:**
  - **Notebook:** todo debe reproducirse en un notebook de Kaggle o Colab, solo con la data oficial.
  - **Pesos:** se publican en el repo o en un link público.
  - **Producto:** debe cargar **esos mismos pesos** y correr con el GFS de Open-Meteo. Hoy corre en CPU, en segundos.
- **Cómputo:** **sin tope fijo por ahora**. Tenemos Modal (GPU A10, y A100 si hace falta) y Kaggle (T4, cuota semanal). Costos de referencia:
  - etapa 1 de punta a punta, 3 cortes × 3 semillas: ~3–5 min en A10, < US$0.3;
  - pipeline completo (etapa 1 + 12 redes B1 + mezcla): ~US$2–4.
  - Indiquen el costo estimado de lo que propongan.
- **Tiempo:**
  - lo ideal es probar entre el **29 de noviembre y el 2 de diciembre** y congelar el **3–4 de diciembre**;
  - lo que pase la regla después de esa fecha difícilmente llegue a la app, que es el núcleo del 65 % de la nota.
- **Regla de subida:** ΔCV ≥ +0.003, con IC 90 % > 0 por bootstrap de días, mejora en los 3 cortes y el corte 3 sin empeorar más de 0.005.

---

## 9. Lo que les pedimos

Una **propuesta en Markdown** (por ejemplo `PROPUESTA_<SU_NOMBRE>_28NOV.md`) para **subir la métrica de forma significativa**: al menos +0.003 de CV en los 3 cortes, idealmente +0.005 a +0.010, con todo lo que saben ahora. Esta estructura nos ayuda a ejecutarla rápido:

1. **Diagnóstico:** dónde ven el margen con nuestros números (secciones 4–5), y por qué lo que no funcionó no funcionó.
2. **Propuesta principal**, y como máximo dos alternativas, cada una con:
   - mecanismo e hipótesis (qué información nueva usa o qué sesgo corrige);
   - implementación concreta: entradas, salidas, arquitectura o fórmula, pérdida, hiperparámetros iniciales y pseudocódigo si ayuda;
   - en qué parte del pipeline entra: etapa 1, B1, mezcla o posproceso;
   - ganancia esperada en la gran escala y en la final (con las cuentas de la sección 4.2), y la **probabilidad** de pasar la regla;
   - costo en horas de GPU y US$, con el hardware que suponen;
   - **compuertas:** qué medimos primero (barato) y cuándo paramos;
   - riesgos para el privado (julio y agosto, más seco que el train) y cómo los revisaríamos.
3. **Modelos preentrenados:** ¿cambia algo su recomendación ahora que sabemos que están permitidos? Si proponen uno, digan cuál, cómo se ajustaría solo con nuestra data y si podría correr en el producto.
4. **Lo que no harían,** con la evidencia nueva.
5. **Las finales:** ¿mantendrían A' + B'?
6. **Si no ven una ruta con probabilidad razonable de +0.003, dígannoslo.** Una respuesta honesta de «congelen» también nos sirve.

Gracias de nuevo. Sus documentos ordenaron todo este trabajo, aunque los resultados hayan sido negativos.

---

## Anexo A. Tablas completas

### A.1 Cada pieza de A', sola (RMSE / c; menor es mejor)

| Pieza | RH | T | U | V | Score |
|---|---|---|---|---|---|
| Climatología (píxel y hora) | 0.887 | 0.909 | 0.794 | 0.857 | 0.138 |
| GFS interpolado | 0.631 | 1.746 | 0.918 | 1.178 | −0.118 |
| Ensamble base (liviano) | 0.342 | 0.404 | 0.582 | 0.687 | 0.496 |
| B1 lineal | 0.331 | 0.387 | 0.574 | 0.671 | 0.509 |
| U-Net B1, 15 km | 0.335 | 0.386 | 0.573 | 0.670 | 0.509 |
| U-Net B1, 21 km | 0.337 | 0.388 | 0.572 | 0.668 | 0.509 |
| **A' (mezcla)** | **0.328** | **0.376** | **0.564** | **0.660** | **0.518** |

### A.2 Pesos de la mezcla final de A' (por variable: RH, T, U, V)

| Pieza | 00 UTC | 03–21 UTC |
|---|---|---|
| Ensamble base | 0.72 / 1.00 / 1.00 / 0.93 | 0.00 / 0.00 / 0.11 / 0.00 |
| B1 lineal | 0.27 / 0 / 0 / 0 | 0.60 / 0.48 / 0.38 / 0.46 |
| U-Net B1, 15 km | 0.00 / 0 / 0.00 / 0.07 | 0.16 / 0.13 / 0.12 / 0.00 |
| U-Net B1, 21 km | 0.01 / 0 / 0 / 0 | 0.23 / 0.39 / 0.38 / 0.54 |

### A.3 Búsqueda de la red de etapa 1 (26 nov, 33 configuraciones)

- Gran escala combinada (15 km) entre 0.6312 y 0.6394; la configuración elegida, reevaluada, da 0.6384.
- Las mejores tienen dropout de 0.3–0.4 y ruido de entrada de 0.1–0.3; las peores, ruido de entrada de 0.5–0.8 o dropout de 0.1.
- El ancho (64–160), la profundidad (3–6) y la ventana del GFS (11, 15 o 19 horas) importaron poco.

### A.4 Costo de lo hecho el 27 nov

Diagnósticos en CPU, cross-fitting en 4 A10, 6 variantes de etapa 1, TabPFN y evaluaciones: **~US$1.2 en Modal** en total (medido con la facturación de Modal).

---

## Anexo B. Cómo están implementadas las pruebas

Todo está en el repositorio del equipo, en `scripts/`. Lo publicaremos al hacer público el repo, antes del 8 de diciembre.

| Prueba | Script |
|---|---|
| Fase 0 (segunda final, memoria, correlación diaria, α por hora) | `diag_fase0.py` |
| Cross-fitting de la etapa 1 (GPU) | `crossfit_etapa1.py` |
| B1 lineal cross-fit y evaluación | `crossfit_eval.py` |
| Variantes de etapa 1: FNO y día completo | `etapa1_variantes.py` |
| Ridge, LightGBM y TabPFN como etapa 1 | `etapa1_otras.py` |
| R² por variable y hora | `r2_por_variable.py` |
| Red de etapa 1 (la misma de la app) | `src/hackathon/etapa1_red.py` + `run_etapa1.py` |
