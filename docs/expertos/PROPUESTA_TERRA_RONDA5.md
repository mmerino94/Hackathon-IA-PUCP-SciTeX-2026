# PROPUESTA TERRA · RONDA 5
## SciTeX — estrategia para pasar de 0.52415 a 0.53 sin perseguir el leaderboard

**Fecha:** 28 de noviembre de 2026 (Lima)  
**Destinatarios:** equipo SciTeX / responsables de modelamiento y producto Qasa  
**Base:** `RESPUESTA_EXPERTOS_28NOV_RONDA5.md`, secciones 0–5 y anexo, y las respuestas anteriores de las rondas 3–4.  
**Estado:** propuesta de investigación, no resultados de experimentos nuevos.  
**Horizonte:** 28 de noviembre–2 de diciembre; congelamiento del 3 al 4 de diciembre; cierre oficial el 8 de diciembre, 23:59 Lima.

> **Decisión central:** probar un B1 temporal que aprenda únicamente las correcciones que el operador lineal no captura; ensayar una representación intermedia que incluya momentos de viento dentro de los bloques, no solo sus medias; y, como tercera apuesta, optimizar una rama gruesa a través de un decodificador B1 congelado. No abrir otra búsqueda de decenas de arquitecturas. El público no se utiliza para ajustar modelos, pesos, umbrales ni elegir variantes.

**Resumen de las tres rutas:**

| Orden | Cambio de método | Lugar | ΔCV final de planificación* | GPU-h A10, cribado + confirmación** |
|---|---|---|---|---|
| 1 | TBR: B1 temporal residual sobre el operador lineal | B1 | 0 a +0.003; escenario favorable +0.005 | 0.6–2.2 |
| 2 | MWR: momentos de viento residuales, fuera del embudo de medias | Etapa 1 → rama directa fina | 0 a +0.0035; favorable +0.006 | 0.8–3.5 |
| 3 | TAS-L: etapa 1 optimizada a través del B1 lineal congelado | Etapa 1 → B1 | 0 a +0.0025; favorable +0.005 | 1.2–4.5 |

\* Rangos de planificación subjetivos, condicionados a que la propuesta funcione; no son intervalos estadísticos ni resultados esperados en sentido probabilístico. Cualquiera puede empeorar el score. No son aditivos.  
\** GPU-horas agregadas, no tiempo de reloj. El costo de US$1.1/GPU-h es la referencia del equipo; agregar CPU, almacenamiento y arranque cuando corresponda. No tengo los logs ni el código para verificar los costos reales. En cada ruta se gasta primero en el cribado y solo si pasa se libera la confirmación.

---

# A. Diagnóstico (respuesta ejecutiva)

P1LHT tiene CV 0.52362 y público 0.52415; la mejor versión individual por CV, A5+B' con B1 lineal temporal, por hora y antigüedad, llega a 0.52519. No son la misma referencia. El objetivo 0.53 público exige +0.00585 respecto de P1LHT público. No existe una transformación fiable CV→público; la ganancia pública del B1 lineal y el desacople de A5 se estiman en pocos días y varias decisiones sobre modelos relacionados. No convertir esos cocientes en factores predictivos.

La evidencia de la ronda 5 favorece modificar **la representación de la tarea y el operador de reconstrucción**, no agregar capacidad. B1 lineal por hora aporta, la pieza temporal aporta en tres versiones y tres cortes, el descuento de historia aporta modestamente en ridge, pero los coeficientes dependientes del régimen y el recency weighting neuronal empeoran. La rama gruesa original, A4/A5 y la normalización adaptativa A6 ya han consumido gran parte del espacio de optimización convencional.

El viento concentra 63.7% aproximadamente de la pérdida, y su MSE se reparte casi por mitades entre escala gruesa y fina. A las 21 UTC V tiene RMSE/c = 0.839. El R² grueso de V de 0.16–0.35 fuera del reinicio señala escasa capacidad explicativa de las anomalías; no demuestra irreducibilidad. El nuevo oráculo B1 lineal con gran escala verdadera de 0.7128 indica que la reconstrucción se beneficia de estados intermedios correctos. No es un techo físico ni se compara directamente con el score de detalle fino perfecto (0.6498) o de gran escala perfecta con detalle fijo (0.6790): son contrafactuales distintos. Es especialmente importante no concluir que el detalle fino ya es inmejorable basándose en los oráculos anteriores de 0.675.

**Mi prioridad:** una reconstrucción temporal residual, luego un cuello de botella enriquecido por momentos finos del viento que puedan aprenderse de la data oficial, y finalmente una etapa 1 entrenada para la métrica de destino, no la métrica del intermediario. El riesgo principal es el cambio estacional; toda mejora debe demostrar robustez en los cortes y en pruebas de estrés, sin usar el leaderboard para escoger hiperparámetros. Si las tres compuertas fallan, cerrar el modelamiento.

## A.1. Presupuesto matemático del error

Métrica oficial (denominadores de las bitácoras):

```math
S=1-\frac14\sum_{k\in\{RH,T,U,V\}}\frac{\sqrt{MSE_k}}{c_k},\qquad
c=(25.360,2.0652,2.6776,2.0876).
```

Para bloques disjuntos de 5×5, sea `P` el promedio por bloque y `A` la réplica constante a 3 km. `AP` es una proyección ortogonal con la norma euclidiana uniforme; `Q=I-AP`. Para el error `e=Y−Yhat`:

```math
MSE(e)=MSE(APe)+MSE(Qe).
```

Esto no implica que el proceso de aprendizaje de los dos componentes sea independiente. Si el decodificador depende del estado grueso, corregirlo puede mejorar (o empeorar) ambos componentes. Para un bloque incompleto o una ponderación distinta hay que definir la proyección con pesos compatibles con la métrica.

| Variable | RMSE/c | MSE grueso | MSE fino | Fracción gruesa calculada |
|---|---:|---:|---:|---:|
| RH | 0.3233 | 47.09 | 20.14 | 0.7004 |
| T | 0.3692 | 0.319 | 0.262 | 0.5491 |
| U | 0.5597 | 1.106 | 1.141 | 0.4922 |
| V | 0.6532 | 0.938 | 0.922 | 0.5043 |

Con `r_k=RMSE_k/c_k`, `f_k=MSE_grueso/MSE_total`, y reducciones relativas `a_k` (grueso), `b_k` (fino):

```math
\Delta S=\frac14\sum_k r_k\left[1-\sqrt{1-f_ka_k-(1-f_k)b_k}\right].
```

Cálculos sobre los números redondeados de la sección 2 (dan 0.52365 en lugar de 0.52362; para la decisión se usa la métrica sin redondear):

| Contrafactual sobre P1LHT, sin modificar otros errores | Δscore aproximado |
|---|---:|
| −5% del MSE grueso de las cuatro variables | +0.00651 |
| −5% del MSE fino de las cuatro variables | +0.00548 |
| −5% de ambos componentes | +0.01206 |
| −10% del MSE grueso de todas | +0.01311 |
| −10% del MSE fino de todas | +0.01102 |

Para obtener exactamente +0.00585 **en CV**, los siguientes escenarios alternativos bastarían:

| Componente que cambia | Reducción relativa necesaria |
|---|---:|
| MSE grueso de las cuatro variables | 4.50% |
| MSE fino de las cuatro variables | 5.34% |
| MSE total de las cuatro variables | 2.44% |
| MSE grueso de U y V | 7.66% |
| MSE fino de U y V | 7.62% |
| MSE total de U y V | 3.82% |
| MSE grueso de V exclusivamente | 13.95% |
| MSE total de V exclusivamente | 7.04% |

**Interpretación:** el objetivo es ambicioso, pero no exige resolver por completo la deriva del WRF. Basta una reducción modesta y estable del error total. No obstante, tras tantas variantes negativas no hay evidencia suficiente para asegurar que alguna de estas reducciones sea alcanzable con las entradas permitidas.

Para el objetivo mínimo, propongo conservar la regla histórica de +0.003 en CV respecto del comparador congelado. Para una ruta orientada a un salto significativo, exigir además un incremento alrededor de +0.005 sobre P1LHT, y que no dependa únicamente de cambiar el peso entre A5 y A'''. Reportar el Δ frente a **ambas** referencias: P1LHT y el modelo individual 0.52519. Una CV de 0.52819 ya supone +0.003 sobre el mejor individual; 0.5295–0.530 sería una meta de investigación útil, no una condición suficiente para 0.53 público.

## A.2. Preparar un control de comparación antes de empezar

1. Congelar el código, los pesos, las predicciones OOF y las predicciones test de P1LHT y del mejor individual (0.52519). Guardar hashes y manifiestos.
2. Usar exactamente los 351 timestamps evaluados y la misma correspondencia `id → hora, fila, columna` en todos los candidatos. No completar etiquetas faltantes ni cruzar el reinicio WRF de medianoche al construir salidas auxiliares.
3. Guardar SSE diario por variable, escala y hora. Calcular score desde SSE acumulado y número de observaciones, nunca como promedio de scores de días o variables ya enraizados.
4. Reproducir los tres cortes y guardar también resultados estrictamente forward-only para la estimación de pesos y ruido. La validación de redes base es cronológica; el stacking entre cortes con datos posteriores no lo es. El corte 3 se ha utilizado muchas veces, de modo que deja de ser un holdout independiente para selección acumulativa.
5. La métrica global y los intervalos deben corresponder al pipeline final de cada candidato; no sumar ganancias de oráculos ni comparar un candidato entrenado con más semillas frente a un control de menos semillas.

---

# B. Tres cambios de método (por valor esperado frente al costo)

# B1. TBR — Temporal B1 Residual: reconstrucción temporal condicional y de baja capacidad

## B1.1. Hipótesis

La pieza lineal de `C_{t−3}, C_t, C_{t+3}` mejora ~0.0005–0.0006 en los tres cortes y sobre tres bases. Un mapa por hora contraído hacia el global también mejora. Esto es evidencia experimental de que hay información temporal útil **en el espacio del WRF grueso**, aunque aumentar el contexto GFS de la etapa 1 no ayudara. La correlación baja de errores entre horas lejanas no descarta predictibilidad de la estructura fina a partir de las horas vecinas del estado WRF.

En lugar de construir otra U-Net completa, propongo conservar el operador lineal temporal como camino principal y entrenar un residual pequeño, con entrada en perfect prognosis. Así la red no tiene que reaprender la parte estable que ya resuelve el ridge. La innovación no consiste únicamente en añadir seis o doce canales más: consiste en una factorización temporal con residual estructurado y regularizado alrededor de la solución lineal.

## B1.2. Datos y objetivos

Para una escala `b∈{5,7}`:

- `C_h = P_b Y_h` (verdad gruesa de entrenamiento), `Chat_h` (etapa 1 en inferencia).
- `D_h(C)` es B1 lineal global o por hora y antigüedad, exactamente el que usa el control correspondiente; `D_temp` es el B1 lineal temporal existente.
- `L_h(C)` es un camino lineal fijo, preferiblemente `D_temp` o la combinación lineal ya congelada para esa rama (sin nuevos pesos escogidos con público).
- `Y_h` es WRF a 3 km. El residual objetivo se calcula en unidades físicas y se divide por `c_k` para entrenamiento o se escala internamente con estadísticas del train de cada corte.
- GFS en `t−3, t, t+3`, DEM y coordenadas existentes. No replicar la rama física del GFS en B1: dio cero o empeoró. El contexto nuevo es el **WRF grueso estimado**, no GFS adicional.

Descomponer la información temporal en tres componentes:

```math
m_h=C_h,\qquad d_h=\tfrac12(C_{h+3}-C_{h-3}),\qquad
q_h=\tfrac12(C_{h+3}+C_{h-3})-C_h.
```

La primera representa el estado; `d` captura tendencia; `q` captura curvatura temporal. Es una transformación lineal invertible cuando las tres horas existen. No genera información nueva por sí misma, pero permite que las ramas aprendan diferentes interacciones sin confundirse con el nivel medio.

**Regla de bordes temporales:** construir mediante timestamps reales, no índices. Si falta una hora o si el vecino pertenece a otra corrida WRF (en particular 21→00 y 00→21), en el primer experimento sustituir por el estado central, poner máscara de disponibilidad a cero y calcular diferencias unilaterales o nulas según corresponda. El control lineal temporal existente puede tener otra convención; reproducirlo y hacer una ablación aislada para no atribuir una diferencia de calendario a la red. Preservar exactamente la predicción final de las 00 UTC.

## B1.3. Arquitectura compacta

```text
WRF grueso en t-3,t,t+3 (real + ruido en train; predicho en inferencia)
                │
       [nivel, tendencia, curvatura, máscaras]
                ├──────────────→ B1 lineal temporal fijo ───────────┐
                │                                                   │
    encoder temporal 1×1 + 3×3 en 14×7 o 10×5                       │
                │                                                   │
        expansión bilineal a 70×35                                  │
                ├─ DEM, DEM relativo, hora, GFS existente            │
                ↓                                                   │
      3–4 bloques FiLMRes, ancho 24–32, sin pooling agresivo         │
                ↓                                                   │
      residual de 4 canales, inicializado en cero ──────────────────┤
                ↓                                                   ↓
                          Yhat = B1_lineal + residual
```

Dos opciones **dentro de la misma familia**; empezar solo por la primera:

- **TBR-S (principal):** corrección fina `Q_b Rθ`, donde `Q_b=I−A_bP_b`. Es una forma de no destruir la mejora gruesa. El resultado conserva la gran escala del camino lineal, no necesariamente la gran escala de entrada. No reemplazar toda la mezcla por esta pieza; ofrecerla como experto complementario.
- **TBR-M (solo si la primera pasa y el análisis detecta residuo grueso útil):** permitir también una corrección gruesa con cabeza separada de baja capacidad, fuertemente regularizada. Evitar parámetros libres por hora×zona. Verificar que aporte más que TBR-S; no abrir una grilla extensa.

Configuración inicial: 24–32 canales, 3–4 bloques residuales, GroupNorm, FiLM con sin/cos de hora 24 h y 12 h; dropout 0.10–0.20, AdamW lr 1e−3, wd 1e−3, EMA 0.995, 25–35 épocas, batch 16–32. Cabeza cero. Pérdida principal RMSE/c o el MSE normalizado actual como control. Penalización moderada de la corrección (por ejemplo 0.02 × MSE normalizado de R) para reducir la sobrecorrección; comparar contra residual nulo. No incluir pérdida perceptual ni forzar gradientes o dispersión de los campos.

### Por qué no usar una U-Net temporal completa de 24 horas como primera prueba

La señal empírica está en ±3 h. Una ventana de todo el día en etapa 1 falló; el error intradiario del viento se descorrelaciona. El WRF horario de train permite aprender de todas las horas, pero la secuencia completa introduce costo, problemas de discontinuidad y mayor riesgo de memorizar ciclos. Primero medir la pequeña ventana; si el oráculo temporal mejora claramente y existe señal residual en ±6 h, ampliar solo después de la compuerta. La salida conjunta de 8 horas no ha sido probada como tal; no la doy por descartada matemáticamente, solo la relego por costo de oportunidad.

## B1.4. Entrenamiento: perfect prognosis con ruido temporal coherente

Durante train, la entrada al camino lineal y al camino residual debe ser la **misma gran escala perturbada**. No entrenar un residual sobre `L(C_real)` y sumarlo después a `L(Chat)` sin verificar la distribución.

```math
\tilde C_{h+j}=C_{h+j}+\epsilon_{h+j},\quad j\in\{-3,0,3\}.
```

Estimar la escala de ruido únicamente a partir de predicciones OOF internas del pasado del corte. Control principal: amplitud 2σ ya utilizada en B1; no repetir barridos amplios de 1–2σ que no mejoraron la mezcla. Para conservar la información de la tendencia, generar ruido común + independiente:

```math
\epsilon_j=s_j[\sqrt{\rho}\,z_0+\sqrt{1-\rho}\,z_j].
```

`z0`, `zj` centrados, de varianza 1. Comenzar `rho=0.5` o usar una covarianza 3×3 regularizada estimada con errores de C del train interior. El propósito es no destruir por completo las diferencias temporales; **no confundirlo con el ruido temporal del GFS de etapa 1**, que ya fue probado y dio cero. Mantener la opción de ruido iid como control. Si se dispone de un banco interno de errores de tres horas reales, usarlo solo como comprobación, no como búsqueda abierta.

El B1 lineal temporal se ajusta con C verdadero y datos del pasado. Puede congelarse una vez ajustado dentro del outer train. Para descartar que el residual aprenda el sesgo in-sample de ese mapa, implementar preferiblemente 3–5 bloques internos con purga de al menos 24 h para construir el camino lineal de entrenamiento. El costo es CPU y es mucho menor que cross-fitting del pipeline completo. Si el mapa se ajusta en todo el outer train y se usa para generar residuo allí, reportar explícitamente ese diseño y verificar su sensibilidad con cross-fitting.

### Pseudocódigo

```python
# Convenciones: C es WRF grueso, Q_b proyecta al detalle fino.
# stats y noise_stats se ajustan SOLO con historia autorizada del corte.
for batch in loader_train:
    C3, masks = gather_same_run_by_timestamp(batch.C, offsets=(-3, 0, 3))
    C3_noisy = inject_coherent_coarse_noise(C3, noise_stats, masks)
    c0, d, curvature = temporal_basis(C3_noisy, masks)
    linear = frozen_b1_temporal(C3_noisy, batch.hour, masks)
    delta = residual_net(c0, d, curvature, masks, batch.gfs, batch.dem, batch.hour)
    pred = linear + project_fine(delta, block=b)
    loss = normalized_rmse(pred, batch.y) + 0.02 * normalized_mse(delta, 0)
    loss.backward(); optimizer.step(); optimizer.zero_grad()

# Inferencia: misma representación, sin ruido artificial, sin WRF verdadero.
pred = frozen_b1_temporal(Chat3, hour, mask) + Q_b(residual_net(...))
# Mezclar con el pipeline vigente; proteger exactamente las 00 UTC.
```

El pseudocódigo no es un parche probado; adaptar dimensiones, tipos, normalizaciones y función de pérdida al repositorio.

## B1.5. Diagnóstico y compuertas

**CPU, 30–90 min:** comparar B1 lineal temporal y B1 lineal horario con gran escala verdadera y predicha, en exactamente los mismos timestamps. Calcular RMSE de `Q_b` y de `P_b`, además del score. Cuantificar el oráculo temporal: ¿el uso de C verdadero en ±3 h mejora específicamente el detalle fino? Hacer un control que use una hora vecina de otro día del train para descartar que se trate únicamente de aprender el ciclo horario; nunca permutar test. Una permutación negativa no prueba que el modelo use causalidad, solo ofrece un control de asociación temporal.

**GPU, cribado:** 15 km, 3 semillas pareadas, 3 cortes, TBR-S. Comparar: (a) lineal congelado; (b) residual con C_t únicamente y misma capacidad; (c) TBR temporal. Calcular score individual, pero el criterio de promoción es el aporte a la mezcla final existente. El control individual de C_t no constituye otro programa de investigación, es una ablación imprescindible.

Promover si el mejor candidato añade al menos +0.0008 de CV final en cribado, con ≥2/3 cortes positivos y ninguno <−0.001; o si el MSE fino de U/V baja ≥2% y el score final no empeora (vía de diagnóstico, no autorización de envío). Requerir un incremento de TBR sobre el control C_t; de lo contrario, no atribuir la mejora a temporalidad. La prueba neural no depende de que un ridge adicional pase una compuerta estricta: la experiencia de CoarseNet mostró que un filtro lineal puede descartar señal no lineal.

**Confirmación:** cinco semillas nuevas, eventualmente 21 km si 15 km funciona; comparar mezcla en todos los cortes, últimos días secos y subconjuntos de soporte. Para nueva final, aplicar regla global del apartado A.2 y del protocolo B4. No subir una versión de +0.0002 por haber mejorado el oráculo.

**Costos:** 0.2–0.6 GPU-h de cribado (~US$0.22–0.66); 0.4–1.6 GPU-h adicionales de confirmación (~US$0.44–1.76). Total estimado 0.6–2.2 GPU-h (~US$0.66–2.42), más CPU. Si el input temporal duplica la memoria, usar batches menores y medir costo real. El residual pequeño permite CPU en Qasa; probar con 108 h antes de congelar.

**Ganancia:** 0 a +0.003 de CV en planificación; una mejora de +0.005 sería un escenario favorable que debe demostrarse, no una promesa. Probabilidad subjetiva de ≥+0.003 adicional sobre P1LHT: 10–25%; de ≥+0.00585: 5–10%. El hecho de que el temporal lineal haya aportado solo 0.0005 limita la expectativa, aunque la no linealidad y el residual cambian la hipótesis.

**Riesgo privado:** error de `Chat` en julio–agosto, extrapolación de las tendencias y cambios de fase. Mantener variables absolutas, no reestandarizar por celda/hora canales de humedad, preservar la rama lineal robusta y verificar máscaras en Open-Meteo. Evitar que la red produzca un detalle fino más nítido si no reduce MSE.

**Integración:** `scripts/run_b1.py` (modo temporal residual, masks y ruido); `scripts/eval_b1lin.py` (reutilizar lineal temporal congelado, agregar candidato); `scripts/eval_23dp.py` (si existe y tiene el rol indicado en el pedido, integrar en la rama A5+B'); verificar scripts reales antes de editar. Guardar pesos, normalización, definición de offsets, matrices y hashes. No cambiar la implementación de las variantes congeladas.

---

# B2. MWR — Moment-Wind Residual: añadir coordenadas predictivas de detalle fino al cuello de botella

## B2.1. Hipótesis y diferencia respecto de lo que ya se probó

La etapa 1 actual predice medias de bloques de 15 y 21 km. La media no distingue un campo de viento uniforme de uno con fuertes diferencias entre los lados de un bloque. B1 intenta reconstruir esa distribución a partir de la media y del GFS. Si existen patrones subbloque que son más fácilmente predecibles **directamente** desde la circulación GFS que a través de la media WRF, el embudo puede estar eliminando una coordenada de aprendizaje útil.

Esta propuesta no agrega datos ni pretende reconstruir turbulencia a partir de una grilla de 27 km. Agrega **una nueva variable objetivo supervisada**, calculada con el WRF oficial del train: momentos espaciales de U/V dentro de cada bloque. Es una representación intermedia de baja dimensión. El supuesto contrastable es que algunas proyecciones de la estructura fina son predecibles desde el GFS, incluso cuando las fluctuaciones de los píxeles individuales no lo son.

No confundir con:

- las cabezas auxiliares de bloques desplazados que ya fallaron: aquellas daban otra media como objetivo auxiliar y no necesariamente entregaban un componente nuevo a la final;
- RRR/EOF global sobre PCs del GFS: aquí se conservan las estructuras espaciales GFS, se predicen momentos locales y se proyecta la corrección al error fino real de la final;
- B2 stacking por escala: no son pesos diferentes sobre los mismos mapas, sino una nueva predicción supervisada;
- un especialista exclusivamente U/V que ya falló: conservar entrenamiento multitarea de las cuatro variables; la rama adicional solo entrega corrección de viento.

## B2.2. Construcción de una base ortogonal local

Para cada bloque 5×5, usar coordenadas centradas `i,j∈{−2,−1,0,1,2}`. Definir una base ortonormal respecto de los 25 píxeles, comenzando por dos contrastes lineales:

```math
\phi_x(i,j)=\frac{j}{\sqrt{\sum_{i,j}j^2}},\qquad
\phi_y(i,j)=\frac{i}{\sqrt{\sum_{i,j}i^2}}.
```

La normalización de las coordenadas debe respetar fila 0 sur del WRF. Las bases tienen suma cero. Si se añaden modos cuadráticos, usar Gram-Schmidt o QR en float64; no mezclar escalas sin verificar ortogonalidad. Primer experimento K=2 por bloque y variable: 14×7×2×2 = 392 salidas adicionales. Puede añadir K=4 solo después de una compuerta favorable (curvatura e interacción). No probar decenas de rangos.

Sea `H` el operador de proyección a esos momentos y `J` el operador de reconstrucción (transpuesto de H bajo la norma utilizada). Entonces:

```math
H A=0,\quad P J=0,\quad H J=I,\qquad
D_{mom}(Y)=JHY.
```

Con base ortonormal local, la energía de los momentos es una fracción exacta del SSE fino. Calcular primero cuánta energía del error de P1LHT cae en los primeros dos momentos. Si es ínfima, una red perfecta no puede aportar un salto en ese subespacio.

**Advertencia sobre fronteras:** una corrección por bloques puede introducir discontinuidades artificiales. No usar como primer ensayo una interpolación que pierda `PJ=0`. Si hay artefactos, proyectar una reconstrucción suave de los momentos de vuelta al nullspace o utilizar una base DCT global de media cero por bloque; esa modificación exige verificar de nuevo el presupuesto de error. No confundir nitidez con score.

## B2.3. Oráculo barato y objetivo correcto

Tomar `Yhat0` del pipeline de referencia (mejor individual y P1LHT). Para validación retrospectiva, calcular:

```math
E=Y-Yhat_0,\qquad E_M=JHE.
```

El oráculo `Yhat0 + E_M` corrige exactamente el subespacio de momentos y nada más. Su incremento de score es un límite para una corrección confinada a ese subespacio y ese baseline; no es un límite de toda la familia de modelos. Reportar oráculos por U/V, corte y hora, especialmente 12–21 UTC. No usar las etiquetas del outer validation para escoger bases a partir de los resultados; K=2 se fija de antemano. Las bases aprendidas deben ajustarse solo en outer train.

### La corrección debe entrenarse contra residuos fuera de muestra

El objetivo operativo es `r = H(Y−Yhat0)` en U/V. Si `Yhat0` se obtiene con modelos ajustados sobre esas mismas horas, el residual no representa el error de inferencia. Por eso:

- Ideal: reutilizar predicciones internas OOF reales del pipeline (no solo las de mayo/junio), si ya están guardadas y corresponden a exactamente esa versión y a modelos entrenados sin ese bloque.
- Si no existen: generar 3–4 cortes internos de origen móvil en el outer train, con historia mínima suficiente (por ejemplo 45–60 días) y purga coherente con ventanas. Las primeras horas sin predicción OOF no se inventan. Para final, generar un banco interno equivalente en todo el train.
- Si el costo del pipeline entero es prohibitivo, usar un proxy de base + etapa 1 + B1 lineal, reproducido fuera de muestra. En tal caso, entrenar el residual contra el proxy y evaluar aporte a la final completa, pero **no** llamarlo residual OOF exacto de P1LHT. Si mejora proxy y no la final, parar.

El dataset ya contiene 2935 horas de WRF; para formar el objetivo usar todas las horas con predicción OOF válida, no exclusivamente las 351 horas de validación externa. Evitar OOF de mayo/junio compartido entre cortes de forma que las etiquetas del corte objetivo se filtren al entrenamiento.

## B2.4. Arquitectura y entrenamiento

Partir de `RedF` A5 o A''' (según la rama), con sus 14 canales físicos, 6 normalizados por celda/hora en A5 y ruido suave, sin modificar la convención de las 00 UTC. Añadir una cabeza de momentos en la escala 15 km tras la proyección fija. La salida inicializada en cero predice `H(Y−Yhat0)` para los dos componentes del viento. Puede utilizar features estáticas agregadas de DEM de los bloques WRF, pero no se extrapola DEM a todo GFS ni se inventa presión.

```text
GFS y canales físicos A5 ──→ encoder espacial de etapa 1
                              ├─ cabezas gruesas 15 / 21 km (tarea existente)
                              └─ cabeza residual de 392 momentos de U/V
                                                   ↓ J
                                corrección fina de 3 km (sin alterar medias)
                                                   ↓
                                    sumar a predicción final congelada
```

Empezar congelando tronco durante 5 épocas y entrenar cabeza; luego descongelar último bloque con lr 2e−4–5e−4, cabeza lr 1e−3, AdamW wd 0.01, dropout 0.25–0.35, EMA, 15–25 épocas. Comparar contra control de misma capacidad con objetivo nulo/no residual. El tronco puede recibir supervisión gruesa multitarea aunque la rama final únicamente corrija el detalle fino. En muestras sin residual OOF usar solo pérdida gruesa (máscara).

```math
\mathcal L=\mathcal L_{coarse}+\eta\sum_{k\in\{U,V\}}\|\widehat r_k-r_k\|^2/c_k^2 + \lambda\|\widehat r\|^2.
```

Ajustar las pérdidas para que la escala de suma vs promedio de momentos sea consistente: los 392 coeficientes tienen unidades físicas con base de norma 1; al pasar a MSE por píxel dividir por el número de píxeles correspondiente. Usar `eta` para equilibrar gradientes, no para optimizar en el público. Valor inicial 1 tras normalizar cada término por el número de grados/píxeles; regularización moderada, `lambda=0.01–0.05`. Guardar registro de gradientes de ambas tareas y no asumir que el mismo peso reproduce la métrica final.

En inferencia: `Y_new = Yhat0 + gamma_k J rhat_k` para U/V; RH/T se conservan; 00 UTC se conserva. Inicialmente `gamma=0.5` o estimado con fuerte contracción desde OOF internos, restringido a [0,1]. No optimizar gamma por cada celda u hora. Evaluar `gamma=1` como predicción propia para saber si la cabeza tiene valor; no ajustar gamma en el público.

### Criterio exacto de aporte

Con `a = J rhat`, la reducción de SSE es:

```math
SSE(E)-SSE(E-a)=2\langle E,a\rangle-\|a\|^2.
```

Para el ajuste escalar `gamma`, el óptimo sin restricción es `<E,a>/||a||²`, evaluado exclusivamente con predicciones internas honestas. Un candidato con alta correlación pero amplitud excesiva puede empeorar, de modo que reportar ambos términos. Una ganancia en RMSE de momentos no implica automáticamente una ganancia en el score global si cambian otras componentes.

### Pseudocódigo de implementación

```python
# shape de e: [time, 70, 35, 4]; U/V índices 2 y 3
# H y J son operadores de contraste local precomputados
fine_residual = project_moments(y_train - baseline_inner_oof, b=5)[..., 2:4]

h = etap1_encoder(gfs_phys_inputs)
c15, c21 = coarse_heads(h)
wind_moments = moment_head(project_to_15km(h))
loss = coarse_loss(c15, c21, y_coarse) + eta * masked_moment_mse(wind_moments, fine_residual)

# Inferencia
correction_uv = reconstruct_moments(wind_moments, b=5)
assert max_abs(block_mean(correction_uv, 5)) < tolerance
pred_final[..., 2:4] += gamma_uv * correction_uv
pred_final[hour == 0] = baseline_final[hour == 0]
```

La tolerancia debe adaptarse a float32/float64; no permitir NaN ni cambios de media relevantes por redondeo. No guardar etiquetas de validación/test como parte de la inferencia.

## B2.5. Compuertas y costo

1. **CPU, oráculo K=2:** si la corrección perfecta de esos momentos sobre la final no aporta ≥+0.004 de CV, no hay margen suficiente para buscar un salto en ese subespacio; probar K=4 solo si la energía residual adicional es grande y estaba predeclarado. Si ni el oráculo K=4 alcanza +0.006, no invertir en este método con la meta actual. Los umbrales son decisiones de presupuesto, no resultados estadísticos.
2. **CPU/GPU, proxy:** construir OOF internos de la rama base. Entrenar una cabeza ligera con 3 semillas y comparar con gamma fijo y misma entrada. Medir reducción del MSE fino U/V, score final y mejora en el corte 3. La compuerta no depende de que un modelo lineal de PCs prediga momentos.
3. **Promoción:** ≥+0.0012 sobre P1LHT en cribado final, al menos 2 cortes positivos y ninguno <−0.001, disminución de SSE de momentos en el corte más seco. Si el oráculo es alto pero el predictor no recupera señal, el cuello de botella sigue siendo predictibilidad; parar.
4. **Confirmación:** reconstruir banco OOF exacto si inicialmente se usó proxy, cinco semillas nuevas, evaluación completa y control forward-only. Requiere ganancia incremental sobre el mejor individual, no solo el modelo público.

**Costo:** 0.2–0.8 GPU-h para proxy y cabeza inicial, 0.6–2.7 GPU-h adicionales para OOF exacto/confirmación (total 0.8–3.5 GPU-h, ~US$0.88–3.85). La parte OOF es la principal incertidumbre; si cada ajuste interno cuesta más que las referencias informadas, recalcular antes de continuar. No estimar costo multiplicando tiempo de reloj por número de contenedores sin verificar GPU-horas facturadas.

**Ganancia y probabilidad:** 0 a +0.0035 en planificación, escenario favorable +0.006. Probabilidad subjetiva de ≥+0.003 adicional 10–20% antes de medir el oráculo, de ≥+0.00585 3–10%. Si oráculo bajo, probabilidad de un salto mediante esa base es prácticamente nula. No interpretar la base de momentos como nueva información independiente del GFS.

**Riesgo privado:** los contrastes locales pueden cambiar con régimen; regularizar hacia cero, usar representaciones cinemáticas A5 con control A''' y evaluar errores de signo y magnitud sin reescalar a la varianza WRF. Los momentos son deterministas en ubicación; no rotar ni reflejar la geografía. Inferencia barata en CPU, pero incluir pesos y matrices en el mismo bundle final que Qasa.

**Integración:** `scripts/etapa1_fisica.py` (nueva cabeza, máscara de etiquetas OOF y escala), nuevo `scripts/diag_momentos.py` (oráculo, pruebas H/J), nuevo `scripts/oof_momentos.py` (banco de residuos si no existe); `scripts/eval_b1lin.py` o `scripts/eval_23dp.py` (corrección posterior a la final, respetando las ramas de P1LHT). No modificar las salidas históricas ni reutilizar nombres de archivos ya enviados.

---

# B3. TAS-L — Task-Aware Stage1 mediante el B1 lineal congelado

## B3.1. Hipótesis

TAS fue propuesto en una ronda anterior y no aparece entre los experimentos ejecutados del documento actual. Por ello no lo presento como una idea inédita en el historial del equipo, sino como un experimento pendiente que adquiere mayor interés ahora que el B1 lineal por hora y el temporal han demostrado utilidad. Esta versión reduce mucho su complejidad: no es necesario diferenciar a través de doce U-Net, ni entrenar simultáneamente toda la cadena.

La etapa 1 minimiza el error de los 392 valores de medias de bloques de 15 km y de los 200 valores de 21 km. Sin embargo, los errores de distintas celdas gruesas y variables tienen un impacto desigual sobre los 9800 valores de la salida fina. Un error en una dirección del espacio grueso puede ser amplificado por B1; otro puede tener poco impacto. Las pérdidas ponderadas por fracciones de MSE ya ensayadas no representan esa geometría completa: tienen pesos escalares por variable, no un operador de propagación espacial y multivariado.

La hipótesis es que **un encoder de etapa 1 puede aprender una representación gruesa que sea más útil para B1** si se optimiza el producto de ambos operadores. La media gruesa debe permanecer interpretable y próxima a WRF para que la red no descubra atajos artificiales. No se pretende mejorar forzosamente el score grueso: el indicador de éxito es el score final de 3 km.

## B3.2. Fundamento matemático: pérdida inducida por el operador de reconstrucción

Sea `C=P Y` el campo grueso de WRF. Para una hora, el B1 lineal fijo se puede escribir, en unidades compatibles, como:

```math
D_h(C)=A_h C+b_h.
```

Para la variante temporal, `C` representa las tres horas apiladas y `A_h` incorpora sus tres contribuciones. Sea `Chat=f_theta(X)` la salida de etapa 1. Si `R_h=Y-D_h(C)` es el error de reconstrucción incluso con gran escala verdadera:

```math
Y-D_h(\widehat C)=R_h-A_h(\widehat C-C).
```

Al elevar al cuadrado, con `W` diagonal que normaliza las variables y píxeles:

```math
\|Y-D_h(\widehat C)\|_W^2=
\|R_h\|_W^2+(\widehat C-C)^\top A_h^\top W A_h(\widehat C-C)
-2R_h^\top W A_h(\widehat C-C).
```

El segundo término muestra el costo de propagación del error grueso y el tercero representa la interacción entre el error grueso y el error de reconstrucción. Una pérdida gruesa convencional no considera estos términos.

Dos consecuencias:

- No hace falta calcular una gran matriz de Hessiano de la red: la autodiferenciación a través de un producto matricial fijo proporciona el gradiente necesario.
- Si se desea una etapa 1 rigurosamente meteorológica, se puede comenzar por la pérdida de sensibilidad `||A_h(Chat−C)||²_W`, que conserva `C` como objetivo. Optimizar directamente `||D_h(Chat)−Y||²_W` también incluye el término cruzado y podría compensar errores del decodificador, pero puede deformar el significado de C. Por eso debe existir un término de anclaje fuerte y una comprobación de calidad gruesa.

No confundir esta propuesta con una afirmación de que `A_h^T W A_h` es automáticamente la Hessiana de la métrica oficial RMSE global. Es la forma cuadrática de un objetivo MSE ponderado. Para aproximar la métrica oficial, se puede usar RMSE normalizado por variable, o pesos que dependan del RMSE global estimado **solo en train**; no utilizar los errores de outer validation para ajustar esos pesos.

## B3.3. Implementación inicial: un camino diferenciable barato

1. Recuperar las matrices de B1 lineal por hora y temporal de `diag_b1hora.py` / `eval_b1lin.py` y comprobar que su versión en PyTorch reproduce exactamente, dentro de tolerancia numérica, la versión NumPy. Incluir coeficientes de contracción, interceptos, escalados, pesos por antigüedad, convención de horas y máscaras. Hacer pruebas de gradiente mediante diferencias finitas y verificar `D(C+δ)−D(C)=Aδ` en el dominio lineal; si clipping de RH u otros límites forman parte de D, manejarlos por separado.
2. Entrenar o cargar la etapa 1 de la rama A5 (o una réplica de 3 semillas) en cada outer train. Los pesos iniciales y estadísticas deben proceder del propio outer train, nunca del modelo final entrenado en todo febrero–junio para evaluar mayo.
3. Congelar B1 lineal; generar los coeficientes con datos etiquetados del pasado del corte, en perfect prognosis. Para el entrenamiento del nuevo encoder, preferiblemente utilizar mapas B1 de bloques internos que no incluyan las filas a las que se aplica la pérdida fina. Esto evita que una matriz lineal de gran capacidad artificialmente favorable en train guíe al encoder. El ajuste de B1 en el mismo outer train no es una fuga de etiquetas de outer validation; es un riesgo de sobreajuste que se debe contrastar, no confundir con fuga externa.
4. Entrenar una rama adicional sobre las salidas de la etapa 1 existente. Cabeza residual de salida cero, inicialmente tronco congelado; después liberar el último bloque FiLMRes. No volver a buscar anchos, profundidades y ventanas.
5. Primera versión: 15 km, B1 contemporáneo por hora, por simplicidad de batching. Segunda versión de la misma ruta, solo si pasa: B1 temporal en ±3 h con batches agrupados por tripletas de timestamps y sin atravesar reinicios WRF. El modelo genera las tres `Chat` necesarias con pesos compartidos. Puede almacenar encodings para evitar cómputo duplicado, pero no almacenar encodings entrenables desactualizados en el backward.
6. Mantener intactas las 00 UTC en la inferencia final. Entrenar con ellas como tarea gruesa auxiliar si así lo hace el control, sin permitir que la rama nueva reemplace al especialista init00.

### Pérdida

```math
\mathcal L_{TAS}=\mathcal L_{coarse}(\widehat C,C)+
\eta\,\mathcal L_{fine}(D_h(\widehat C),Y)
+\lambda\|\widehat C-\widehat C_0\|_{c}^{2}.
```

`Chat0` es la salida de la etapa 1 congelada de referencia. El término de anclaje, en unidades normalizadas por variable, limita el cambio de significado del estado intermedio. Para 15/21 km utilizar las pérdidas separadas y sumar con pesos fijos; primera prueba solo cambia 15 km para aislar el efecto.

- `eta = 0.25` después de normalizar las pérdidas a escalas comparables; una sola alternativa `eta = 0.5` si la primera resulta claramente subponderada por magnitud de gradiente. Si los gradientes del término fino exceden mucho los del grueso, reducir eta según estadísticas del train, no de validación.
- `lambda = 0.1` para comenzar, medir la magnitud del desplazamiento frente al error típico de etapa 1. No permitir que Chat deje de representar razonablemente medias de WRF.
- lr de cabeza `3e−4–1e−3`, último bloque `1e−4–3e−4`, AdamW wd 0.01, EMA 0.995, 10–20 épocas de ajuste adicional, batch 16–32. Preservar canales físicos, estandarización A5 y ruido suave del control.
- Control obligatorio: misma inicialización, número de épocas y semillas, `eta=0`; si la mejora viene únicamente de más entrenamiento, no atribuirla a TAS.
- Control diagnóstico opcional de la misma familia: sustituir el término fino por `||D_h(Chat)−D_h(C)||²_W`, lo que aísla el costo de sensibilidad sin el término cruzado. No ampliar las pruebas si el candidato principal es claramente negativo.

```python
# Pseudocódigo: B1 conserva su escalado, intercepto y matrices por hora.
# frozen_stage1 y frozen_b1 se ajustaron en el pasado del corte.
with torch.no_grad():
    c0 = frozen_stage1(x)
c_hat = c0 + residual_stage1(x)
coarse_loss = official_coarse_loss(c_hat, c_true)
y_proxy = frozen_b1(c_hat, utc_hour, temporal_mask)
fine_loss = official_fine_loss(y_proxy, y_true)
anchor = normalized_mse(c_hat, c0)
loss = coarse_loss + 0.25 * fine_loss + 0.1 * anchor
loss.backward()
# No gradient en pesos de frozen_b1; sí en su entrada c_hat.
```

Usar `requires_grad_(False)` en los parámetros de B1, **no** `torch.no_grad()` al evaluar `frozen_b1(c_hat)`, porque impediría el gradiente hacia la etapa 1. Mantener acumulación de SSE y comprobación de precisión numérica. La matriz lineal puede ser grande (9800 salidas por centenares de entradas); utilizar productos matriciales por hora y batch, no materializar matrices de Jacobiano 4D por muestra. Validar inferencia CPU.

## B3.4. Inferencia y mezcla: no destruir un intermediario compartido

En el cribado no entregar de golpe `Chat_TAS` a todas las U-Net B1 existentes. Esto cambiaría su distribución de entradas y podría hacer perder cualquier mejora. Comenzar con la **pareja específica Chat_TAS → B1 lineal congelado** como nueva pieza del ensamble. Optimizar únicamente el aporte de esa pieza con pesos convexos, fuertemente contraídos, dentro del protocolo OOF. Si el candidato funciona, entonces comparar:

- dejar la etapa 1 convencional para las U-Net y TAS para la rama lineal;
- reemplazar parcialmente la gran escala de las U-Net y reentrenarlas solo si hay una razón empírica y presupuesto.

Para el primer ensayo el modelo de Qasa puede reutilizar las matrices B1 ya incluidas; el costo adicional es una rama pequeña. No usar archivos de predicciones de train como requisito de inferencia, salvo climatologías o estadísticas autorizadas que ya formen parte del estado del modelo. La posibilidad de reducir costo mediante destilación no justifica cambiar el modelo del producto después de seleccionar finales sin validar la equivalencia.

## B3.5. Compuertas

- CPU: auditar unidades, gradientes, sensibilidad al operador B1 y calidad de sus reconstrucciones con gran escala verdadera. Calcular singular values o `||Aδ||/||δ||` para modos relevantes. Un operador mal condicionado no significa automáticamente que su inversa deba aplicarse; no invertir matrices para amplificar ruido.
- GPU: 15 km, 3 semillas pareadas, 3 cortes. Exigir una mejora de ≥+0.0010 en el proxy fino respecto del mismo modelo inicial más ajuste `eta=0`, y evidencia de aporte ≥+0.0008 a la mezcla final existente; 2/3 cortes positivos, ninguno <−0.001. Comparar MSE grueso y fino; un empeoramiento de gran escala no autoriza automáticamente desechar una rama que mejora la final, pero sí obliga a estudiar la desviación y su robustez.
- Confirmación: 5 semillas nuevas; mapas B1 internos y forward-only; 21 km/temporal si la primera prueba funciona; comparar con la mejor versión individual 0.52519 y P1LHT. Exigir regla global, no seleccionar únicamente por la mejora sobre un proxy más débil.

**Costo:** 0.4–1.2 GPU-h de cribado; 0.8–3.3 GPU-h adicionales de confirmación (total 1.2–4.5 GPU-h, ~US$1.32–4.95). La versión que atraviesa todo B1 neuronal sería más costosa y no se recomienda en esta ventana. Si el OOF interior del pipeline completo es necesario, estimar su costo aparte antes de arrancar; los rangos suponen B1 lineal fijo, no el reentrenamiento repetido de todas las redes.

**Ganancia:** 0 a +0.0025 en planificación, escenario favorable +0.005. Probabilidad subjetiva de ≥+0.003 adicional: 8–18%; de ≥+0.00585: 3–8%. No hay evidencia suficiente para dar una probabilidad calibrada; estas cifras sirven solo para asignar presupuesto y no deben sumarse con las de las otras rutas.

**Riesgo privado:** si el encoder aprende a compensar un sesgo de B1 particular del periodo húmedo, podría empeorar en julio–agosto. Mantener el anclaje, el camino A''' de referencia y evaluar robustez del error grueso y fino por fecha y régimen. No usar el GFS de test para adaptar los pesos de TAS ni las etiquetas públicas para orientar su loss. El calendario operativo de Open-Meteo debe permitir las horas vecinas que se usan; si no están disponibles, el mismo fallback de máscara debe existir en train, Kaggle y app.

**Integración:** `scripts/etapa1_fisica.py` (rama residual y loss); `scripts/eval_b1lin.py` / `diag_b1hora.py` (exportar B1 diferenciable), `scripts/run_b1.py` solo si la fase posterior requiere reentrenar U-Net, `scripts/eval_23dp.py` (ensamble, tras verificar su API). Proponer un nuevo `scripts/run_tas_lineal.py` para no romper los experimentos existentes. Los nombres de funciones son propuestas; no he inspeccionado el repositorio.

---

# B4. Protocolo conjunto: decisiones, robustez y calendario

## B4.1. Cribado y confirmación sin seleccionar por leaderboard

El equipo ya ha observado que cambios de 0.0005 son sensibles a semillas, al tamaño efectivo de validación y a selección múltiple. Por eso se aplicará una jerarquía de comparaciones preespecificadas, no un torneo de 60 variantes.

| Fase | Qué se congela | Criterio |
|---|---|---|
| Diagnóstico | Datos, timestamps, métricas y baseline | Verificar matemáticas, capacidad máxima del subespacio, errores de unidades y costos |
| Cribado | Una configuración principal por ruta; semillas comunes | Criterios específicos B1/B2/B3; 2/3 cortes positivos y ninguno peor que −0.001 |
| Confirmación | Arquitectura y configuración elegidas antes de ver semillas nuevas | 5 semillas nuevas, score final completo, 3/3 cortes positivos para envío según regla del equipo |
| Evaluación robusta | Predicciones congeladas | IC90 de diferencia >0, bootstrap por bloques, estrés de dominio, forward-only |
| Selección final | Pareja de modelos y bundle de producto | Elegir por evidencia OOF y compatibilidad operativa; no afinar usando score público |

**Criterio de salto:** exigir una mejora de al menos +0.003 en CV frente al mejor individual congelado de 0.52519 para considerar una sustitución relevante; también reportar Δ frente a P1LHT. Si el objetivo es llegar a 0.53 público, un candidato con CV cercano a 0.5295–0.530 y buena robustez sería atractivo, pero no una garantía. Un candidato menor puede ser útil como investigación o diversidad si pasa una prueba predeclarada, pero no obligaría a cambiar el producto.

Los umbrales de cribado de +0.0008/+0.0012 se aplican solo para decidir si financiar la confirmación; no equivalen a una regla de envío. Para evitar que el candidato ganador sea el máximo de ruido, elegir entre las tres rutas con las métricas predeclaradas, registrar los resultados negativos y efectuar la confirmación con semillas nuevas. Esto reduce ruido de inicialización, no elimina el sesgo por reutilización de los mismos días.

### Bootstrap de la métrica oficial

Usar los mismos días en baseline y candidato, almacenar SSE por día y variable, recalcular RMSE global por variable para cada réplica. Muestrear bloques de 2, 3 y 5 días además del bootstrap de días que ya usan. No concatenar como adyacentes fechas separadas por huecos. Si se estratifica por corte, conservar pesos o proporciones coherentes. Reportar número efectivo de bloques y dispersión. Con ~44 días, las colas y el IC tienen resolución limitada; la selección repetida sobre los mismos datos hace que un IC nominal no sea una garantía de generalización.

Para simular leaderboard de forma exclusivamente diagnóstica, usar escenarios de partición por días, bloques y filas, si no está documentada la unidad real. No ajustar a la discrepancia pública observada ni hacer ingeniería inversa de etiquetas. Una partición por filas no hace independientes los errores espacio-temporales. Si una decisión cambia radicalmente entre mecanismos de partición, reconocer la incertidumbre.

## B4.2. Validación de julio–agosto sin etiquetas

El clasificador adversarial ya discrimina train y test casi perfectamente y los pesos por parecido empeoraron. No reutilizar el cociente de densidades `p/(1−p)` como nueva loss sin soporte. No hay identificación de la diferencia de rendimiento en el test sin supuestos de invariancia condicional y cobertura.

Usar el GFS del test **solo para diagnósticos de soporte**, y no para reponderar modelos en función de los resultados públicos. Construir resúmenes diarios separados por familias: viento/derivadas normalizadas, humedad absoluta, amplitud térmica y hora, y distancia de Mahalanobis regularizada o distancia a vecinos en un espacio de baja dimensión entrenado solo con historial. Medir rango, cuantiles, saturación de clipping, desacuerdo del ensamble y tamaño efectivo de muestra. Reportar tanto los días cercanos como los no cubiertos; no concentrar toda la decisión en los 14 días más parecidos. Los resultados de esos 14 días de la ronda anterior favorecen A5, pero no representan necesariamente el soporte julio–agosto.

Para cada nuevo modelo:

- Cortes cronológicos completos: score global y por variable.
- Estrés seco dentro del historial: excluir el régimen seco al entrenar y evaluarlo, con máscaras temporales y protocolos fijos. No seleccionar ventanas por correlación con el leaderboard.
- Comparar por bandas de distancia al soporte; si la nueva rama mejora únicamente la región más húmeda, bajar su prioridad aunque el score agregado suba.
- Reportar gráficos de RMSE de V y U por hora, por bloques de 15 km y por detalle fino; auditar también temperatura nocturna y probabilidades de helada del producto.
- Si la aplicación consume GFS de Open-Meteo, evaluar snapshots oficiales disponibles con el mismo preprocesamiento sin incorporar sus etiquetas o datos externos a Kaggle. Si necesitan normalizaciones móviles o predicciones futuras, confirmar que el producto tiene suficiente historial/ventana y documentar el fallback.

### Riesgos comunes

1. **Desplazamiento estacional:** la representación A5 amplifica ciertas anomalías estables pero el cambio observado en humedad, rapidez y advección impide asumir estacionariedad. Preservar A''' y no extrapolar linealmente las ganancias de CV.
2. **Fuga temporal:** la futura información GFS oficial está permitida; las etiquetas WRF futuras para entrenar/calibrar un corte no lo están dentro de un CV prospectivo. Aplicar purga a las ventanas internas; ninguna media, EOF, matriz de B1 o ajuste de escala debe ver etiquetas del outer validation.
3. **Redundancia de modelos:** el valor de una pieza depende de la covarianza de errores, no de su CV individual. Medir aporte al control fijo con pesos ajustados solo en OOF interno. No hacer otro barrido de miles de combinaciones.
4. **Sobreajuste por objetivos auxiliares:** limitar coeficientes libres. El éxito de una pérdida intermedia se mide por su transferencia a 3 km. No promover una rama por mejorar exclusivamente su score grueso.
5. **Reproducibilidad:** datos oficiales únicamente; si surge un modelo preentrenado público, consultar por escrito su elegibilidad y disponibilidad de pesos/licencia, además de la capacidad CPU. No usar datos externos para entrenar, predecir o calibrar submissions.

## B4.3. Calendario hasta el congelamiento

| Fecha (Lima) | Actividad | Entregable / decisión |
|---|---|---|
| 28 nov | Congelar referencias; diagnósticos de B1 temporal, oráculo de momentos, integridad de datos y matrices | Resultados CPU, costos actualizados, continuar/detener cada ruta |
| 29 nov | Cribado TBR; construir OOF proxy para momentos si su oráculo pasa; preparar TAS-L | Tres comparaciones controladas como máximo, sin envío exploratorio |
| 30 nov | Confirmar solo candidatos que pasaron; si ninguno pasa, cerrar | Predicciones nuevas fuera de muestra y bootstrap |
| 1 dic | Evaluación forward-only, estrés seco, integración del mejor candidato si procede | Una decisión de modelo, no una nueva búsqueda |
| 2 dic | Reentrenar con todos los datos autorizados; exportar pesos y reproducir submission desde cero | Bundle versionado, hashes, notebook reproducible |
| 3–4 dic | Congelamiento; integrar Qasa, recalibrar probabilidades, validar 108 h en CPU | Una de las finales debe ser el mismo modelo que ejecuta Qasa |
| 5–8 dic | Producto, evidencia de usuario, reproducibilidad, reporte y video | Entrega antes del 8 dic, 23:59 Lima |

La asignación de personas no está especificada en la bitácora; no supongo responsables nuevos. Un agente de código puede implementar las tres rutas en ramas separadas, sin cambiar archivos congelados. Mantener el máximo de una variante promovida por ruta antes de la selección; el límite de 10 envíos/día no es una cuota que deba agotarse.

## B4.4. Presupuesto

| Ruta | Cribado GPU-h | Confirmación adicional GPU-h | Total GPU-h | Costo estimado A10 a US$1.1/h |
|---|---:|---:|---:|---:|
| TBR | 0.2–0.6 | 0.4–1.6 | 0.6–2.2 | US$0.66–2.42 |
| MWR | 0.2–0.8 | 0.6–2.7 | 0.8–3.5 | US$0.88–3.85 |
| TAS-L | 0.4–1.2 | 0.8–3.3 | 1.2–4.5 | US$1.32–4.95 |
| **Tres cribados** | **0.8–2.6** | — | **0.8–2.6** | **US$0.88–2.86** |
| Todas las fases si las tres pasan | 0.8–2.6 | 1.8–7.6 | 2.6–10.2 | US$2.86–11.22 |

Son presupuestos orientativos y no mediciones. El equipo informa ~US$0.10 por un cribado normal de etapa 1 y US$0.75 por un pipeline completo (~0.091 y ~0.682 GPU-h a la tarifa indicada). OOF interno de varios pipelines completos puede superar fácilmente mis rangos si se reentrena todo por cada bloque; comprobar si existen artefactos reutilizables antes de arrancar MWR. Si no, limitar la fase a un proxy o detenerla. El reentreno final de un candidato, si no está incluido en su confirmación, y la integración Qasa requieren presupuesto adicional; reservar al menos una ejecución completa de referencia y el tiempo de CPU. La tarifa y el gasto disponible deben verificarse en Modal; no confundir créditos con costo nulo.

---

# C. Inventario exhaustivo de oportunidades restantes y alternativas descartadas

Una línea por idea, orden aproximado por valor esperado frente a costo para la ventana de cuatro días. Este inventario es un registro de decisión, no autorización para abrir decenas de experimentos. Los tres únicos métodos propuestos para ejecución en esta ronda están en B. Las demás opciones son controles, alternativas futuras o líneas explícitamente cerradas por evidencia. Costos cualitativos: CPU, GPU bajo (hasta ~0.5 GPU-h por primera sonda), GPU medio (0.5–3 GPU-h), GPU alto (>3 GPU-h o integración compleja). El costo real depende de las ejecuciones requeridas.

## C.1. Alto valor diagnóstico; incluir en las tres rutas, no son nuevas búsquedas

| Prioridad | Idea | Estado / motivo | Costo inicial |
|---|---|---|---|
| 1 | Oráculo temporal B1 a 15/21 km, descompuesto en grueso/fino | Cuantifica cuánto aporta la secuencia a la reconstrucción antes de ampliar ventanas | CPU |
| 2 | Oráculo de momentos residuales de viento K=2/4 | Pone un límite verificable al subespacio MWR | CPU |
| 3 | Diagnóstico del adjunto de B1 lineal por hora | Detecta modos gruesos amplificados y permite TAS-L | CPU |
| 4 | OOF interno forward-only y máscaras temporales exactas | Reduce optimismo en las nuevas ramas y mezcla | CPU/GPU medio |
| 5 | Bootstrap global pareado por bloques 2–5 días | Evalúa estabilidad de mejoras pequeñas y persistencia meteorológica | CPU |
| 6 | Auditoría de errores gruesos/fino por variable y hora | Identifica si cada candidato ataca V, U o solo RH/T | CPU |
| 7 | Soporte test por familias de variables y cuantiles | Evalúa saturación y extrapolación sin usar etiquetas test | CPU |
| 8 | Prueba de cobertura según patrón de partición público | Distingue hipótesis plausibles de ruido, sin identificar etiquetas | CPU |
| 9 | Auditoría de unidades de B1, normalizaciones y clipping RH | Particularmente importante al exportar operador diferenciable | CPU |
| 10 | Reproducibilidad desde pesos y latencia de 108 h | Obligatoria antes de sustituir el modelo de Qasa | CPU |

## C.2. Ecosistemas con hipótesis no agotadas; no lanzar además de B salvo nueva decisión explícita

| Prioridad | Idea | Estado / motivo | Costo inicial |
|---|---|---|---|
| 11 | TBR con temporalidad corta sobre B1 lineal | Propuesta B1, prioritaria | GPU bajo |
| 12 | Momentos residuales locales de viento | Propuesta B2, condicionada al oráculo | CPU → GPU medio |
| 13 | TAS-L mediante B1 lineal congelado | Propuesta B3, distinta de ponderación por variable ya fallida | GPU medio |
| 14 | B1 ridge con coeficientes continuos por hora mediante spline cíclico y contracción | Parcial pooling entre horas; alternativa estadística futura a mapas independientes | CPU |
| 15 | B1 temporal de rango bajo con una base compartida y coeficientes por hora | Reduce grados de libertad; no repetir truncado duro aislado que ya falló | CPU |
| 16 | Kernel ridge aditivo sobre nivel, tendencia y curvatura del estado grueso | Más expresivo, usar Nyström o RFF y pocas bases; riesgo de extrapolación | CPU |
| 17 | Cabeza bilineal de rango bajo (interacción entre modos gruesos de U,V y T) | No usar coeficientes libres por régimen; probar solo como residual con regularización fuerte | CPU/GPU bajo |
| 18 | B1 temporal no lineal con mezcla de pocos expertos lineales | Puertas suaves de baja dimensión y fuerte contracción; sobreajuste ya observado con regímenes | CPU/GPU medio |
| 19 | B1 con secuencia diaria completa o TCN de 8/24 salidas | No se ensayó exactamente; prioridad baja tras resultados de contexto largo y error decorrelacionado | GPU medio |
| 20 | Base ortogonal aprendida en residuos OOF y ordenada por predictibilidad | Extensión de MWR, ajustar base solo en pasado; evitar buscar modos por outer validation | CPU/GPU medio |
| 21 | Corrección directa residual gruesa de la final sobre OOF exacto del pipeline | Propuesta R anterior pendiente; cara por cross-fitting, TAS-L ofrece otra vía | GPU alto |
| 22 | Descomposición vectorial local con matriz 2×2 regularizada hacia identidad | No ejecutada tal cual; especialista U/V sí dio cero, por eso relegada | GPU bajo |
| 23 | Especialista de fase del viento y probabilidad de cambio de dirección | Objetivo auxiliar solo si se demuestra que el error temporal de fase es predecible | GPU medio |
| 24 | Mapas de error de desplazamiento y spatial transformer de residuales | Medir primero error de posición con un oráculo; no deformar geografía fija | CPU → GPU medio |
| 25 | Cuello de botella de componentes de viento a escalas irregulares adaptadas al relieve | Diferente de medias rectangulares, pero complejidad y riesgo de fuga si se ajusta fuera del train | GPU medio/alto |
| 26 | Acoplamiento de 15 y 21 km mediante decoder conjunto en lugar de dos refinadores separados | Puede aprovechar complementariedad, no imponer que ambas grillas sean anidadas; reconciliación simple ya falló | GPU medio |
| 27 | Distillation del oráculo de B1 con objetivos intermedios predictibles | Información privilegiada solo durante train; no crea información nueva en test | GPU medio |
| 28 | Marginalización probabilística de C mediante muestras antitéticas | La media de un B1 no lineal no equivale a B1 de la media; riesgo de duplicar incertidumbre del ruido | CPU/GPU medio |
| 29 | B1 no lineal con scheduled sampling / OOF real | Cross-fit lineal empeoró; una prueba neural es posible, no prioridad actual | GPU medio |
| 30 | Ruido conjunto temporal de C en B1 | Solo como control del método TBR; el ruido correlacionado del GFS de etapa 1 ya dio cero | GPU bajo |
| 31 | ClimaX u otro encoder meteorológico público con adaptador | Requiere autorización expresa; transferencia local con 4 canales incierta y riesgo CPU | GPU alto |
| 32 | Encoder auto-supervisado desde GFS oficial (masking y reconstrucción de lags) | Puede ayudar a regularizar, pero 33 días sin etiquetas no crean información WRF nueva | GPU medio/alto |
| 33 | Adaptación transductiva de estadísticas latentes (AdaBN/CORAL) | A6 móvil falló y GroupNorm/FiLM no equivale a BN; solo con regla de producto y estrés seco | GPU medio |
| 34 | Presión de vapor y punto de rocío como parametrización de salida conjunta T–RH | No inventar presión atmosférica; menor prioridad por saturación y desplazamiento de humedad | GPU bajo |
| 35 | Modelar humedad en espacio de log vapor o depresión del punto de rocío, con loss original | Restricción física útil, pero transformación no garantiza mejor media condicional | GPU bajo |
| 36 | Revisar el canal Laplaciano de T que se volvió casi nulo al normalizar por celda/hora en A4 | Auditoría barata si se reabre representación; no prometer ganancia, A5 ya lo deja global | CPU |
| 37 | Termodinámica dinámica y estabilidad superficial derivada sin presión externa | Solo proxies, no N² real de perfil vertical; ya probaron física de superficie útil y otras negativas | GPU bajo |
| 38 | Memoria multidiaria mediante factores espaciales no lineales | La sonda con resúmenes diarios falló; no demostraría irreducibilidad, pero baja prioridad | GPU medio |
| 39 | VARX/estado latente, Koopman o DMDc con reinicio diario | Modelos alternativos de dinámica, primera prueba Ridge de reinicio ya fue negativa | CPU/GPU medio |
| 40 | Graph neural network con aristas dinámicas de viento | Campo receptivo actual cubre casi toda grilla; hipótesis anisotrópica específica necesaria | GPU alto |
| 41 | HRNet, LIIF, DeepONet o CNN multirresolución para detalle fino | Pueden mejorar representación, pero el B1 actual ya es fuerte y hay mayor costo de integración | GPU medio/alto |
| 42 | Wavelet neural operator / DCT en una rama nueva | No equivale a FNO, pero el filtro espectral y Wiener no aportaron; prioridad baja | GPU medio |
| 43 | Pérdidas auxiliares vectoriales, divergencia/vorticidad o Sobel | Solo pérdidas suaves supervisadas por WRF; no imponer divergencia cero al viento superficial | GPU bajo |
| 44 | Multi-task para temperatura nocturna y heladas | Puede valer para Qasa; no asumir que subirá score Kaggle, que evalúa cuatro variables globalmente | GPU medio |
| 45 | Cuantificación de incertidumbre y ensemble probabilístico para alertas | Valor de producto, no de una realización determinista de RMSE | CPU/GPU medio |

## C.3. Líneas cerradas por evidencia (no repetir con pequeños cambios)

| Idea | Evidencia / decisión | Costo evitado |
|---|---|---|
| Más ancho/profundidad y Optuna de etapa 1 | 33 configuraciones y rendimientos marginales | GPU |
| Aumentar semillas de etapa 1 a 16 | 16≈8; saturación salvo control de incertidumbre | GPU |
| FNO grueso | −0.014 a −0.018 sola; no aporta diversidad útil | GPU |
| Concatenar todo el día GFS | Sin aporte; distinto de B1 temporal con WRF grueso | GPU |
| Incrementos desde 00 UTC como nueva representación directa | −0.0016 en prueba previa | GPU |
| Pérdida alineada únicamente por variable/fracción gruesa | Negativa; TAS-L sí considera el operador completo | GPU |
| Cabezas auxiliares de bloques desplazados o sinópticas | No aportaron; MWR tiene un objetivo nuevo y aporte directo a la salida | GPU |
| Helmholtz, Okubo–Weiss, cinemáticos a dos escalas | Negativos en la ronda 4 | GPU |
| Advección semi-Lagrangiana, coordenadas de corriente y control euleriano | Cero/negativo | GPU |
| Estandarizar todos los canales por celda y hora (A4) | Desplazamiento en julio–agosto; A5 es preferible | GPU |
| A5kin (solo cinemáticos normalizados localmente) | Cerrada según sección 3 | GPU |
| Renormalización móvil de 30 días (A6) | Cerrada; la propuesta anterior de Terra usaba 14 días, no confirmo que sea exactamente la misma variante, pero no reabrir por ajustes de ventana | GPU |
| Ruido iid de entrada, ruido temporal del GFS y TTA | Cero/negativo frente a ruido suave espacial | GPU |
| FiLM por régimen y sesgo estático libre en salida | Negativos | GPU |
| Especialista U/V entrenado solo con pérdida de viento | Sin aporte en proxy; conservar multitarea | GPU |
| Recency weighting de redes etapa 1 y U-Net B1 | Empeora; no extrapolar el éxito del ridge al deep learning | GPU |
| Entrenar solo con últimos 45 días | Empeora incluso en lineales; tamaño efectivo crítico | CPU/GPU |
| Pesos por parecido al test/density ratio | AUC 0.93–0.99 y pocos datos efectivos; negativo | CPU/GPU |
| Ridge/GBM/TabPFN global sobre PCs/EOF | Inferiores a red y sin aporte útil | CPU/GPU |
| B1 lineal entrenado exclusivamente con C predicha (cross-fit) | Peor que perfect prognosis | CPU/GPU |
| B1 lineal truncado duro a K=4/8/16/32 | No aporta como pieza | CPU |
| Wiener por modo, calibración a+bC y corrección fija de sesgo | Pendientes inestables entre cortes, empeoran | CPU |
| Ruido B1 1–1.5σ en lugar de 2σ | Mejora sola, no en mezcla; no repetir barrido | GPU |
| Canales físicos en U-Net B1 | Cero/negativo; preservar representación que funciona | GPU |
| Reconciliación simple hacia Lhat y B2 stacking grueso/fino | Cero/negativo | CPU |
| Stacking por hora×zona, régimen, altura y docenas de subconjuntos | Inestable; ya midieron sesgo de selección | CPU |
| Suavizado temporal de salida | −0.00025; no confundir con usar contexto como entrada | CPU |
| Suavizado espacial global y aumento artificial de dispersión | No respeta objetivo RMSE; negativos previos o carencia de justificación | CPU |
| Nuevas variantes de promedio escogidas mirando leaderboard | No permite estimar generalización y contradice el protocolo | Envíos |
| GAN, ESRGAN, pérdidas perceptuales o difusión de una muestra | Pueden crear detalle plausible pero no acertar realización WRF; media condicional favorecida por error cuadrático | GPU alto |
| PINN con ecuaciones atmosféricas completas | Faltan campos 3D, presión, estados del suelo y condiciones físicas; no inventarlos | GPU alto |
| ERA5, variables GFS adicionales, estaciones para Kaggle | Fuera de la regla 7d; no intentar | Prohibido |
| Rotaciones/flips globales de grillas sin consistencia geográfica/vectorial | Invalidan ubicación y orientación; ya evitadas | GPU |

---

# D. Respuestas a las cinco preguntas del equipo

## D1. Si etapa 1 está saturada con cuatro variables, ¿qué señal oficial queda sin usar?

No existe evidencia de un canal meteorológico independiente omitido dentro de la entrada oficial: toda transformación determinista de X sigue conteniendo la misma información en sentido estadístico. Sin embargo, siguen abiertas representaciones que pueden mejorar la extracción de esa información con datos finitos. En particular, la evolución temporal **del WRF grueso estimado** en horas cercanas, los momentos subbloque del viento como objetivos supervisados de baja dimensión y el aprendizaje de las direcciones gruesas más relevantes para la salida de 3 km. También quedan objetivos de reconstrucción condicionados a factores latentes del WRF disponibles exclusivamente en entrenamiento; no se pueden usar como entradas verdaderas en test. El DEM tiene cobertura fija y la red ya ha aprovechado gran parte de su información; no inferir variables verticales ausentes. Es una oportunidad de mejor representación, no una nueva fuente de datos.

## D2. ¿Por qué B1 lineal se traslada al público y la normalización por celda/hora no? ¿Dónde invertir?

Existen tres explicaciones compatibles, que no es posible identificar con los scores publicados:

- **Invariancia condicional:** B1 aprende WRF grueso→WRF fino con gran escala verdadera durante train. Si esa relación depende principalmente de topografía y dinámica local, puede cambiar menos con la estación que GFS→WRF. La regularización ridge y el mapa horario contraído limitan grados de libertad. El peso por antigüedad puede aproximar la relación estacional sin estimar una red compleja.
- **Amplificación del cambio de distribución:** A5 resta un patrón climatológico por celda/hora y divide por una escala local; esto amplifica anomalías útiles en CV, pero puede amplificar desplazamientos o escalas de varianza diferentes en julio–agosto. A4 ofrece evidencia directa de ese mecanismo para humedad, no una prueba de que explique por completo A5.
- **Ruido de selección y dependencia:** el leaderboard público es una fracción del test y los candidatos se parecen mucho. El aumento de P1→P1LHT es +0.00085 CV y +0.00075 público. Un cociente de transferencias en ese rango puede cambiar mucho con una diferencia pequeña, y no identifica una ventaja física estable. La selección repetida sobre los mismos cortes añade incertidumbre.

Implicación: priorizar el B1 temporal residual y complementar con una rama de etapa 1 de bajo riesgo. No abandonar A5 por no subir el público, ni escoger un peso de mezcla optimizado con el público. Para contrastar las hipótesis, comparar la descomposición grueso/fino de A5 y A''' con P1LHT en cortes cronológicos y estrés seco, sin gastar envíos para escoger. Si el beneficio de B1 se conserva con campos gruesos perturbados plausiblemente y el de A5 se concentra en zonas de soporte, la hipótesis de invariancia gana plausibilidad; no se convierte en causalidad demostrada.

## D3. La pieza temporal sumó. ¿Dar t−3 y t+3 a las U-Net B1 o la secuencia diaria completa?

**Sí a t−3 y t+3; no a todo el día como primera opción.** El cambio de B1 que propongo incluye las tres horas, pero con un camino lineal temporal congelado y un residual neuronal pequeño. Aprovecha la evidencia positiva sin pedir a la red que reaprenda todo. Controlar nivel/tendencia/curvatura, ruido del WRF grueso temporal y discontinuidad 21→00. Evaluar oráculo y aporte a la mezcla. Solo ampliar a ±6 h o secuencia diaria si el diagnóstico muestra predictibilidad de la estructura fina que no captura ±3 h. El contexto diario GFS en etapa 1 ya falló; no es una prueba directa contra un decoder B1 temporal, pero reduce la prioridad de ventanas muy largas.

## D4. ¿Qué mapa grueso→fino más expresivo y controlado probaría?

Primero TBR, que combina un mapa lineal ya validado con un residual de baja capacidad. Como alternativa estadística futura, utilizaría una corrección de rango bajo con coeficientes que varíen suavemente con la hora. Una formulación posible, por hora h y vector estandarizado z de C contemporánea/temporal:

```math
D_h(z)=D_{0,h}(z)+U\,B_h\,V^\top z,
\qquad B_h=B_0+B_c\cos(2\pi h/24)+B_s\sin(2\pi h/24).
```

`U` y `V` son bases de salida y entrada de rango bajo (por ejemplo 8–16 modos) ajustadas solo con datos de entrenamiento; `D0,h` es el mapa lineal horario vigente. Penalizar `B_c` y `B_s` fuertemente hacia cero; no usar coeficientes independientes por celda/régimen. Incorporar una máscara de reinicio. Si el interés es la interacción no lineal, la primera opción sería kernel ridge aditivo de baja dimensión aplicado a los residuos del operador, no a todos los píxeles directamente. Usaría Nyström con 32–64 puntos de referencia seleccionados solo en el train, y una base de salida regularizada; no una matriz kernel grande por cada variable y hora. La contracción por hora ya funcionó, mientras los coeficientes por régimen y el truncado duro no sumaron. Esas alternativas están en el inventario, no forman una cuarta ruta de esta ronda.

## D5. ¿Es alcanzable el viento de la tarde?

No es demostrablemente irreducible, pero tampoco veo evidencia para garantizar un gran avance. El R² grueso de V 0.16–0.35 fuera de las 00 UTC deja mucho error, pero parte puede deberse a estados atmosféricos no observados: estructura vertical, condiciones de superficie y dinámica propia del WRF. Un R² bajo no implica que toda la varianza no explicada sea predecible. Si los diagnósticos de momentos muestran energía residual importante y una nueva rama recupera parte de esa energía fuera de muestra, existe margen operativo. Si el B1 temporal no mejora el detalle fino y TAS-L no mejora la salida completa, el conjunto de pruebas negativas será una razón suficiente para cerrar por costo de oportunidad, aunque el límite de Bayes siga siendo desconocido.

Para ganar +0.00585 exclusivamente con viento se necesita, aproximadamente, 3.82% menos MSE total en U/V o 7.66% menos MSE grueso de ambos, según la tabla A.1. No aumentaría la varianza de V para igualarla al WRF: la predicción condicional puede tener legítimamente menor varianza y la métrica penaliza el error cuadrático. No intentaría reproducir fluctuaciones internas del WRF que el GFS de superficie no permite inferir.

---

# E. Selección final y producto (decisión de riesgo)

Aunque el documento no pide explícitamente una nueva pareja en la sección D, conviene resolverla como parte del cierre.

**Mantendría P1LHT congelado** como candidato operativo por su score público reportado, y conservaría como candidato de validación el mejor individual de CV 0.52519. No afirmo que el segundo sea mejor en el privado; no tengo su score público ni sus errores pareados. Evaluaría la pareja por SSE diarios y bootstrap pareado de un subconjunto privado, sin centrar la distribución en la diferencia pública para seleccionar. Si una nueva ruta aporta un salto robusto, reemplazaría solo uno de esos candidatos. A5 y A''' son representaciones útiles para diversificar, pero un promedio que mejora el público no prueba por sí solo que sea mejor en julio–agosto privado.

El equipo confirmó en rondas anteriores que el producto debe utilizar el modelo/pesos de una de las dos finales. El documento actual indica que Qasa sigue usando A'. Por tanto, seleccionar P1LHT y otra final distinta de A' implica migrar Qasa y comprobar que reproduce el mismo pipeline, incluido B1 temporal, ponderación por antigüedad ya incorporada y mapas por hora. Si la integración no se puede completar, conservar A' como una de las finales o elegir otra que sí ejecute el producto conforme a las reglas; no prometer una combinación reglamentariamente válida sin comprobarlo.

Validar, además de score Kaggle:

- Inference parity en datos oficiales: mismo orden de variables, coordenadas y timestamps; reproducción del CSV desde pesos guardados, con tolerancias documentadas.
- Disponibilidad real de GFS de Open-Meteo en las ventanas que requiere el modelo; 108 h de inferencia, bordes del pronóstico, faltantes, máscaras y reinicio.
- CPU y memoria; el rendimiento de A' no garantiza el de P1LHT ni el de una nueva rama.
- Recalibración de heladas con el motor final; validación WRF no equivale a validación con temperatura observada en estaciones. SENAMHI solo para el producto si lo permiten las bases, no para Kaggle ni para ajustar los pesos que se usan en la submission.
- Registro de pesos, código, climatologías, licencias y fuentes de datos autorizadas, notebook de reproducción y video según bases vigentes.

El equipo ha decidido explícitamente seguir hasta intentar 0.53. Respeto esa decisión y propongo una última campaña acotada. Si el 30 de noviembre–1 de diciembre no aparece un candidato con margen claro y estable, recomendaría congelar: el segundo equipo está a 0.00289 en el público, pero esa diferencia no mide el margen privado ni determina por sí sola el resultado global de la hackathon. En rondas anteriores se informó que producto representa 65 de 100 puntos; mejorar una décima de milésima en Kaggle no justifica sacrificar la reproducibilidad o la app.

---

# F. Especificación de handoff para Claude Code / Codex

## F.1. Orden de implementación

```text
0. Read-only: abrir RESPUESTA_EXPERTOS_28NOV_RONDA5.md y el plan actual.
   Inspeccionar scripts y artefactos antes de asumir nombres o firmas.
1. Freeze: P1LHT y A5+B' individual (CV 0.52519), OOF y test, pesos y hashes.
2. Crear diag_ronda5: SSE diario, proyecciones AP/Q, oráculo temporal y de momentos.
3. TBR-S: reutilizar B1 temporal fijo; C_t vs C_t±3; residual fino, controles pareados.
4. MWR: solo si el oráculo K=2/4 justifica el costo. OOF interno o proxy explícito.
5. TAS-L: exportar B1 lineal diferenciable y verificar paridad/gradiente.
6. Confirmar únicamente rutas que pasen su compuerta, con semillas nuevas.
7. Evaluar forward-only, bootstrap por bloques, estrés seco y aporte a dos baselines.
8. Si pasa criterio global, reentrenar y exportar el bundle, integrar y validar Qasa.
9. Si no pasa, cerrar sin nuevos envíos exploratorios y documentar resultados negativos.
```

## F.2. Pruebas de integridad mínimas

| Prueba | Criterio |
|---|---|
| `P(A(C)) == C` | Tolerancia adecuada a dtype; sin cambios de orientación |
| `P(Q(Y)) == 0` | Por variable, timestamp y bloque |
| `H(J(r)) == r`, `P(J(r)) == 0` | Momentos normalizados y reconstrucción correcta |
| SSE grueso + fino = SSE total | En float64, dentro de tolerancia |
| B1 Torch vs NumPy | Paridad de predicción; incluye offsets, normalización y hora |
| Gradiente B1 | Comparación con diferencia finita en tensores sintéticos |
| Timestamps | Sin usar etiquetas de otro día como contexto dentro de corrida; máscaras coherentes |
| 00 UTC | Predicción idéntica a referencia en cada candidato que no modifica init00 |
| Estadísticas | Calculadas únicamente con el pasado autorizado del corte |
| Split | Sin outer validation en OOF interiores o selección de coeficientes |
| Score | Coincide con script oficial de métrica y referencia redondeada solo en reportes |
| Submission | 646800 filas esperadas según bitácoras anteriores; verificar contra sample_submission real |
| Producto | Inferencia únicamente con GFS disponible, DEM y pesos/estadísticas autorizados |

## F.3. Plantilla única para resultados

```yaml
experiment_id: R5_TBR_S_001
method: TBR-S
baseline_id: P1LHT_frozen
secondary_baseline_id: A5_Bp_LHT_frozen
code_commit: null
config_hash: null
fold_definitions: null
seeds_screen: []
seeds_confirm: []
inner_oof_method: null
outer_validation_labels_used_for_training: false
training_input_definition: null
normalization_fitted_on: null
score_baseline: null
score_candidate: null
delta_vs_P1LHT: null
delta_vs_best_individual: null
delta_per_fold: []
rmse_per_variable: []
coarse_mse_per_variable: []
fine_mse_per_variable: []
wind_v_utc21_rmse: null
bootstrap_ic90_days: []
bootstrap_ic90_blocks_3d: []
dry_stress_delta: null
weight_selection_method: null
gpu_hours_billed: null
cpu_wall_time: null
cost_usd: null
product_cpu_latency_108h: null
public_score_used_to_select: false
passes_screen: null
passes_confirmation: null
decision: null
reason: null
```

No inventar métricas pendientes. Mantener `null` hasta medir. El log debe incluir comando ejecutado, versiones, hashes de artefactos, advertencias y diagnóstico de fallos. En ningún caso sustituir una prueba no ejecutada por una cifra hipotética de este plan.

---

# G. Fuentes, alcance y límites de la propuesta

**Fuentes del proyecto:** `RESPUESTA_EXPERTOS_28NOV_RONDA5.md`, sección 0 (resultados y leaderboard), sección 1 (B1 horario/temporal/antigüedad), sección 2 (presupuesto de error y oráculos), sección 3 (negativos), sección 4 (interpretación), sección 5 (pedido, reglas y costos), y anexo (rutas de archivos). Las rondas anteriores de SciTeX sustentan las convenciones de grilla, normalizaciones, regla de uso del producto y experimentos históricos citados. Los números de la sección A.1 se recalcularon a partir de las tablas redondeadas del documento actual. Las propuestas de las secciones B–F son inferencias y diseños nuevos o pendientes, no resultados proporcionados por el equipo.

**Fundamentos metodológicos:** proyección ortogonal y descomposición exacta de SSE; regresión regularizada de rango bajo y partial pooling; residual learning; validación de origen móvil con cross-fitting; propagación de sensibilidad a través de un operador lineal; media condicional bajo error cuadrático. Estos fundamentos son matemáticos, no evidencia de que el experimento funcione en este dataset. No es necesario incorporar literatura externa, pesos externos ni otros datos para ejecutar las tres rutas.

**Limitaciones:** no inspeccioné los NPZ, código del repositorio, pesos, predicciones OOF, facturación de Modal ni el leaderboard actual en vivo. Las rutas de scripts proceden de la documentación del equipo; su API y dimensiones deben verificarse antes de programar. Los rangos de costo y probabilidades son subjetivos y los escenarios de ganancia no son aditivos. La reutilización de pocos días de CV reduce la independencia de la confirmación. No puedo garantizar 0.53 en el público ni en el privado; una respuesta científica válida puede ser que el salto no sea alcanzable con la información disponible, el plazo y el presupuesto.

## Conclusión de Terra

El resultado más importante de esta ronda no es que el B1 lineal haya ganado ocho diezmilésimas, sino que **el operador de reconstrucción sigue mostrando señal predictiva explotable** aun después de saturar muchas variaciones de etapa 1. La combinación de un camino lineal robusto y un residual temporal pequeño es la apuesta de menor costo. Una representación de momentos de viento ofrece una manera genuinamente distinta de aprender desde WRF sin depender exclusivamente de medias gruesas. TAS-L corrige una desalineación estructural entre tarea intermedia y objetivo final.

Ejecutaría estas tres rutas con compuertas estrictas, no decenas de arquitecturas. Si el salto no aparece, conservaría las referencias congeladas, resolvería la compatibilidad de las finales con Qasa y cerraría antes de comprometer el 65% de producto. El objetivo de investigación es maximizar la calidad de la predicción, no fabricar evidencia de que una meta pública específica deba alcanzarse.
