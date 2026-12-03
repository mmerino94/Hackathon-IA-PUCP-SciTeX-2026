# SciTeX · Plan maestro de investigación y optimización de la métrica
## Hackathon IA PUCP 2026 | Downscaling GFS → WRF en la Cordillera Blanca

**Versión:** 2.0 · 25 de noviembre de 2026 (Lima)  
**Propósito:** documento técnico autocontenido, backlog ejecutable y handoff para el equipo SciTeX y agentes de programación (Claude Code, Codex).  
**Objetivo primario:** mejorar de manera reproducible el score oficial de Kaggle, protegiendo la generalización al leaderboard privado.  
**Referencia vigente:** CV 0.5131; público 0.51599 (mejor envío) y 0.51542 (motor reproducible del producto).  
**Estado del documento:** propuesta de investigación, no resultados nuevos de entrenamiento.

> Principio central: después de B1, no se trata de probar más redes por probar. Se trata de descubrir información predictiva todavía no utilizada, separar escalas físicas y estadísticas, reducir la discrepancia entre entrenamiento e inferencia y obtener una mejor estimación de la media condicional del WRF.

## 0. Cómo utilizar este documento

- **Evidencia:** hechos reportados en `CONTEXTO_PARA_EXPERTO.md` (25 nov) y `BITACORA_MODELADO.md` (24 nov), documentos suministrados por el equipo. El primero prevalece para el estado actual.
- **Propuesta:** hipótesis, fórmulas, arquitecturas, diseños experimentales y prioridades de esta auditoría. No asumir que ya fueron implementados o que mejorarán el score.
- **No duplicar:** consultar los scripts y los registros reales antes de ejecutar cada experimento; hay aproximadamente 80 ideas previas y 61 variantes B1 documentadas, con posibles solapamientos entre recuentos.
- **Sin garantías:** no se conocen las etiquetas privadas, y no se dispone en esta auditoría de `train.npz`, `test.npz`, código fuente ni OOF. No se verificaron externamente los scores ni las reglas; se toman de la versión reciente del documento del equipo.
- **Alcance:** maximizar la métrica, no rediseñar Qasa. Se incluyen únicamente restricciones del producto que afectan la selección y reproducibilidad de los modelos finales.
- **Prioridades:** P0 = auditoría/experimento barato imprescindible; P1 = hipótesis estructural principal; P2 = investigación condicionada a evidencia; P3 = exploración de menor retorno. No representan probabilidades de éxito.

---

# 1. Contexto experimental y restricciones

## 1.1. Dataset

| Elemento | Especificación reportada |
|---|---|
| Entrada | GFS global de 0.25°, grilla 17×13, canales RH/T/U/V |
| Etiqueta | WRF regional de 3 km, grilla 70×35, mismos cuatro canales |
| Train | 2935 horas, 18 feb–30 jun 2024, 281 horas faltantes |
| Test | 792 horas, 2 jul–4 ago 2024, 24 horas faltantes |
| Evaluación | 264 horas (00, 03, 06, 09, 12, 15, 18, 21 UTC), 646800 filas de salida |
| Estáticos | DEM, latitudes, longitudes |
| RH | Humedad relativa, porcentaje |
| T | Temperatura, Kelvin |
| U/V | Viento horizontal, m/s, 10 m |
| Orientación | GFS fila 0 norte; WRF/DEM fila 0 sur; columnas oeste→este |
| Dominio | Cordillera Blanca y alrededores, lat. −10.26 a −8.40, lon. −78.03 a −77.10 |
| Régimen | Train húmedo→seco; test seco |

La resolución espacial no equivale a información independiente. Millones de píxeles-horas no son millones de situaciones atmosféricas independientes. La unidad temporal efectiva está más cerca de días y episodios sinópticos.

**Discrepancia a resolver:** la bitácora antigua reporta elevación 115–5782 m; el documento reciente reporta aproximadamente 1000–6700 m. Leer `static.npz` antes de construir estratos altitudinales o interpretar variables topográficas. Verificar además cómo se definieron los 33 días del test y si todos tienen las ocho horas evaluadas usando `sample_submission.csv` como referencia.

## 1.2. Reglas reportadas el 25 de noviembre

- Prohibidos datos externos de entrenamiento, ERA5, reanálisis, estaciones y modelos fundacionales preentrenados sobre fuentes externas.
- Permitidas horas futuras del GFS suministrado.
- DEM y climatología pueden acompañar los pesos.
- SENAMHI solo para el producto, nunca para entrenar/puntuar Kaggle.
- El producto debe usar los pesos de una de las dos submissions finales; el ensamble debe ser exactamente el mismo.
- Repo público antes del 8 dic, 23:59, según documento del equipo.
- Kaggle = 35 puntos; producto = 65 puntos. El privado representa aproximadamente 70 % del test.
- Confirmar explícitamente antes de usar aprendizaje transductivo con X_test, normalización estimada en test o entrenamiento autosupervisado sobre test. El permiso de usar horas futuras del GFS no implica permiso universal de adaptar parámetros al test.

No descargar variables GFS adicionales ni utilizar pronósticos históricos externos para mejorar Kaggle. La literatura se puede usar como inspiración metodológica, no como fuente de datos o pesos prohibidos.

## 1.3. Estado actual y evidencia de saturación

| Hito | CV |
|---|---:|
| MOS | 0.390 |
| LightGBM residual | 0.444 |
| U-Net ConvGRU Optuna (6 semillas) | 0.4771 |
| Primer stacking ajustado | 0.4808 |
| Especialista 00 UTC | 0.4871 |
| Ensamble liviano encogido (RRR + redes) | 0.4962 |
| B1 lineal | 0.4998 |
| B1 neural + GFS | 0.5066 |
| B1 con ruido factor 2 | 0.5108 |
| B1 15 y 21 km | 0.5123 |
| B1 iterado + 6 semillas | **0.5131** |

Público reportado: SciTeX 0.51599; wslm 0.50840; NoTeX 0.50556. Diferencia al segundo = 0.00759. La posición es una fotografía del 25 nov, no el resultado privado.

Hallazgos:
- El WRF se reinicia a las 00 UTC; el error aumenta marcadamente en las siguientes horas.
- B1 aprende detalle fino usando WRF agregado verdadero perturbado durante entrenamiento; en inferencia usa agregado de predicciones del ensamble y GFS.
- B1 + GFS + ruido factor 2 + escalas 15/21 km es el cambio estructural más exitoso reciente.
- AUC adversarial reportada = 0.996. La humedad GFS de tardes cae aproximadamente de 62 % a 37 % del train al test.
- Muchas mejoras menores a 0.001–0.003 no son reproducibles; selección múltiple infló resultados hasta 0.005–0.009.
- CV por cortes del modelo diagnosticado: 0.533, 0.507, 0.497.
- Error persistente interno del WRF: hipótesis plausible de límite informacional, no demostración de irreducibilidad.

---

# 2. La métrica como función objetivo exacta

Para cada variable k, con N valores evaluados:

```text
MSE_k = sum((y_k - yhat_k)^2) / N
RMSE_k = sqrt(MSE_k)
S = 1 - (1/4) * sum_k(RMSE_k / c_k)
c = [25.360, 2.0652, 2.6776, 2.0876]  # RH, T, U, V
```

Calcular el score en float64, sobre todos los píxeles y horas evaluadas concatenadas, usando los denominadores fijos. No promediar scores por hora, día, batch o fold como sustituto del score agrupado. Si hay diferentes N por corte, usar sus conteos reales.

```python
import numpy as np
C = np.array([25.360, 2.0652, 2.6776, 2.0876], dtype=np.float64)

def score(y, pred):
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(pred, dtype=np.float64)
    assert y.shape == p.shape and y.shape[-1] == 4
    assert np.isfinite(y).all() and np.isfinite(p).all()
    mse = ((y-p)**2).reshape(-1, 4).mean(axis=0)
    return float(1 - np.mean(np.sqrt(mse)/C))
```

En caso de etiquetas faltantes, implementar la máscara oficial explícita y verificar con sample submission; no excluir predicciones malas ni valores finitos arbitrariamente.

## 2.1. Error actual diagnosticado (CV 0.5123, no el 0.5131 exacto)

| Variable | RMSE/c | RMSE aproximado original | Proporción de pérdida | Fracción MSE grueso (15 km) |
|---|---:|---:|---:|---:|
| RH | 0.335 | 8.4956 pp | 17 % | 71 % |
| T | 0.383 | 0.7910 K | 20 % | 55 % |
| U | 0.568 | 1.5209 m/s | 29 % | 49 % |
| V | 0.665 | 1.3883 m/s | 34 % | 51 % |

Viento = aproximadamente 63 % de la pérdida **normalizada RMSE**, no 63 % del MSE total. Diferenciar ambos conceptos. Los RMSE se deducen de cifras redondeadas; no sustituir por resultados medidos.

Por hora UTC, RMSE/c medio: 00=0.107; 03=0.470; 06=0.523; 09=0.551; 12=0.544; 15=0.487; 18=0.476; 21=0.568. Estas cifras son diagnósticos por hora, no términos aditivos del score global.

## 2.2. Sensibilidad y metas

Un cambio de RMSE Δr (positivo significa reducción) produce exactamente ΔS = Δr/(4c_k), si el resto permanece constante. Para mejorar +0.005 únicamente en una variable, la reducción requerida sería 0.5072 pp RH, 0.041304 K T, 0.053552 m/s U o 0.041752 m/s V.

Si r_k es el RMSE normalizado y f_k la fracción gruesa del MSE, reduciendo α del MSE grueso y β del fino:

```text
r'_k = r_k * sqrt(1 - α*f_k - β*(1-f_k))
S'   = 1 - mean_k(r'_k)
```

| Escenario matemático (referencia 0.51225 por redondeo) | S hipotético |
|---|---:|
| 5 % menos MSE grueso | 0.51896 |
| 10 % menos MSE fino | 0.52345 |
| 10 % menos MSE grueso | 0.52577 |
| 10 % menos de ambos | 0.53728 |
| 20 % menos MSE grueso | 0.53969 |
| Eliminar todo error grueso conservando el fino | 0.67288 |
| Eliminar todo error fino conservando el grueso | 0.64029 |

Estos son contrafactuales algebraicos, no estimaciones de mejoras alcanzables. El 0.67288 tampoco es un límite de Bayes. Si se reduce el MSE de las cuatro variables en igual proporción, alcanzar desde 0.5131 los scores 0.520/0.530/0.550/0.600 exigiría aproximadamente 2.81/6.82/14.58/32.51 % de reducción respectiva.

**Metas propuestas:** 0.520 como primera meta de investigación; 0.530 si se demuestra un cambio estructural. No afirmar que 0.55 o 0.60 sean alcanzables. Optimizar CV cronológicamente robusta y no perseguir un decimal del público.

## 2.3. Límite informacional

Bajo pérdida cuadrática, el predictor ideal por variable es `E[Y | X, DEM]`, incluyendo el contexto temporal autorizado en X. La descomposición de riesgo es:

```text
E[(Y - f(X))²] = E[Var(Y | X)] + E[(E[Y|X] - f(X))²].
```

El primer término es irreducible para esas entradas y distribución; el segundo puede disminuir. Un gran residuo, una AUC adversarial alta o un oráculo con WRF verdadero no identifican por sí solos ambos términos. Además, el objetivo de competencia es una realización finita y la suma de RMSE, no exactamente la esperanza de una pérdida cuadrática individual. La media condicional es el objetivo poblacional natural, no una garantía del ranking finito.

---

# 3. P0 · Auditoría de integridad antes de nuevos entrenamientos

## A01 — Alineación espacial, unidades y grillas

1. Verificar coordenadas reales de cada grilla, orden de filas y columnas, lat/lon y convención de vector U/V. No inferir equivalencia por índices de arrays.
2. Probar `grid_sample`, `align_corners=True/False` conforme a la transformación de coordenadas utilizada; comprobar interpolación en puntos coincidentes, bordes y padding 70×35→72×36.
3. Usar campos sintéticos: constante, rampa norte-sur, rampa este-oeste, impulso puntual y vector (U=1,V=0) / (U=0,V=1). Confirmar signos de Sobel y derivados.
4. Calcular gradientes por distancia física (m), no por grados sin conversión; comprobar signo de latitud y orientación de aspecto.
5. Verificar DEM real, orografía efectiva estimada del GFS, RH en % y T en K, componentes de viento geográficas frente a componentes de grilla si hay metadatos de proyección. No suponer un giro que no esté documentado.
6. Verificar si hay fronteras que usan extrapolación/padding distinto y comparar RMSE interior/borde.

**Aceptación:** tests unitarios reproducibles; cualquier corrección necesita reevaluar todos los folds y reentrenar si afecta features. No introducir una modificación geométrica únicamente por mejorar el leaderboard.

## A02 — Tiempo, ventanas y evaluación

- Construir lags por timestamps UTC exactos, no desplazamientos por índice. Comprobar 281/24 horas faltantes y días incompletos.
- Agregar máscaras de validez y delta-tiempo cuando corresponda; evitar interpolar etiquetas. Si se interpola GFS faltante, hacerlo de forma documentada y coherente en train/test.
- Comprobar ciclos GFS, saltos 23→00, edad desde reinicio WRF, y no atravesar el reinicio con un suavizado WRF indiscriminado.
- Las horas futuras de X permitidas no constituyen fuga de Y. Purgar si una ventana de etiquetas de entrenamiento cruza el corte o si preprocesadores usan información no autorizada; no purgar X futuro permitido automáticamente.
- Verificar que los IDs de la submission coincidan con el sample exactamente, sin duplicados, faltantes, cambios de orden o valores NaN.

## A03 — Integridad numérica

- Mezclar en float64 o mediante acumulación estable; normalizar pesos después de leer JSON. Test de suma = 1 con tolerancia 1e-10 en float64.
- Centrar T alrededor de una referencia física (ej. 280 K) al hacer sumas si ayuda numéricamente, y restaurar el centro. No centrar los residuos eliminando sesgos en el objetivo del stacking.
- Verificar equivalencia entre motor con pesos y script de generación de submission por IDs y por variable: máximo error absoluto, RMSE y diferencia de score en datos con Y.
- Aplicar clipping RH a [0,100] solo si se verifica que todas las etiquetas están en ese rango: la proyección a un intervalo que contiene Y no aumenta el error cuadrático punto a punto. No recortar U/V extremos por percentiles de train.
- Comprobar normalizadores, EOF, climatologías, escaladores y estados EMA: ajustados solo en el conjunto permitido de cada fold.

## A04 — Stacking: verificar la optimización exacta

Para una variable, con matriz de errores E (N×M), `G = E.T @ E / N`. Resolver:

```text
min_w wᵀ G w
s.a. w >= 0, sum(w) = 1
```

La minimización separada por variable es exacta para stacking con pesos independientes y sin otras restricciones cruzadas, ya que sqrt es monótona. No eliminar sesgos al construir G.

El documento reporta una solución NNLS. Aplicar `nnls(G, ones)` directamente NO es equivalente en general a la QP. Verificar el código. Alternativas válidas: QP con OSQP/CVXPY; active-set; o minimizar `0.5*z.T G z - ones.T z`, `z>=0` y normalizar z (si el problema es finito y no degenerado). Para G definida positiva, también puede construirse NNLS mediante una factorización G=L.T L y un vector b que satisface L.T b=ones. Si G es singular o mal condicionada, usar QP robusta o ridge explícito.

```python
# Ejemplo de referencia (dependencia opcional: cvxpy)
import cvxpy as cp
import numpy as np

def convex_weights(G, prior=None, shrink=0.0):
    G = np.asarray(G, dtype=np.float64)
    G = (G + G.T) / 2
    m = len(G)
    prior = np.full(m, 1/m) if prior is None else np.asarray(prior)
    # Escalar G para que shrink sea comparable entre variables.
    scale = max(np.trace(G)/m, 1e-12)
    G = G/scale
    w = cp.Variable(m)
    obj = cp.quad_form(w, cp.psd_wrap(G)) + shrink*cp.sum_squares(w-prior)
    problem = cp.Problem(cp.Minimize(obj), [w >= 0, cp.sum(w) == 1])
    problem.solve(solver=cp.OSQP, eps_abs=1e-8, eps_rel=1e-8)
    if problem.status not in ('optimal', 'optimal_inaccurate') or w.value is None:
        raise RuntimeError(problem.status)
    a = np.maximum(np.asarray(w.value), 0.)
    return a/a.sum()
```

Verificar KKT: gradientes iguales (dentro de tolerancia) en pesos positivos, gradiente no menor en los inactivos; comparar valor objetivo con promedio, solución anterior y solver independiente. `psd_wrap` no corrige una G inválida: construir Gram desde residuos y revisar autovalores/tolerancias. No cambiar el método de pesos sin comparar CV. Mantener especialista 00 UTC.

## A05 — Bases residuales, OOF y fugas de segundo nivel

- MOS, RRR, predicciones base y B1 utilizados como entradas para otro modelo deben generarse de forma fuera de muestra dentro del train de cada corte cuando representan predicciones de producción.
- Un OOF de junio entrenado con mayo no puede usarse sin cuidado para evaluar un meta-modelo de mayo: puede depender de etiquetas del fold objetivo a través de sus modelos base.
- El procedimiento reportado de calibrar el ruido de B1 con los otros cortes y ajustar stacking con dos cortes es útil como diagnóstico, pero no es una reproducción estrictamente cronológica. Auditar dependencias concretas antes de llamarlo estimador honesto del futuro.
- Crear un DAG de procedencia de cada artefacto: train timestamps, pred timestamps, folds de origen, checkpoints, transformaciones, etiquetas usadas, hash de configuración.
- Para cada fold externo, construir predicciones internas forward-only, ajustar ruido, base residual, pesos y calibraciones solo con datos anteriores al inicio del fold externo; congelar antes de predecirlo.
- El reentreno final usa todo train, pero calibración/stacking se ajustan a predicciones OOF válidas, no a predicciones in-sample.

---

# 4. P0 · Protocolo estadístico para que las mejoras sean reales

## 4.1. Particiones

| Fold externo | Entrena | Valida |
|---|---|---|
| F1 | 18 feb–15 may | 16–31 may |
| F2 | 18 feb–31 may | 1–15 jun |
| F3 | 18 feb–15 jun | 16–30 jun |

F3 no participó en Optuna original, pero ya se ha consultado en muchos experimentos. Tratarlo como holdout histórico reutilizado, no como evaluación completamente independiente. Añadir validación interna cronológica en meses anteriores (ej. ventanas de abril y primera mitad de mayo, si tienen suficientes días). Fechas exactas y máscaras a fijar mediante dataset; no crear folds usando Y_test.

## 4.2. Bootstrap pareado con dependencia temporal

Guardar para cada modelo/fold/día el vector SSE y N de cada variable, solo horas evaluadas. Remuestrear bloques de días contiguos (1, 2, 3 y 5 días, sin atravesar discontinuidades de fechas ni límites de folds si eso altera el protocolo). Para cada réplica, usar los mismos días para candidato y control y reconstruir el score completo. Reportar IC 90 % y 95 %, Δ y fracción de réplicas positivas; esta última no es una probabilidad bayesiana de mejora.

```python
def score_from_stats(sse, n):
    # sse y n: día × 4 o n con broadcasting válido
    return 1 - np.mean(np.sqrt(sse.sum(axis=0)/n.sum(axis=0))/C)
```

No promediar scores diarios. Usar 2000–10000 réplicas como presupuesto inicial y semilla fija. Diebold–Mariano (HLN si corresponde) es un complemento para la pérdida diaria aditiva y requiere contemplar autocorrelación; no es prueba exacta de la diferencia en score global no aditivo.

## 4.3. Selección y estabilidad

- Control congelado principal = ensamble liviano B1 final de CV reportada 0.5131. Si el protocolo corregido altera ese valor, recalcular control y todos los candidatos bajo el mismo protocolo.
- Filtro preliminar: un seed, fold(s) de desarrollo definidos previamente; descartar variantes sin señal. Las configuraciones elegidas deben pasar todos los folds.
- Regla de submission existente: ΔCV ≥ 0.003, IC90 % inferior > 0, F3 no empeora más de 0.005. No relajar después de ver un resultado.
- A nivel de componente, una mejora menor puede justificar una prueba si reduce un cuello de botella y es complementaria; no confundir con criterio de subir a Kaggle.
- Reportar el score del procedimiento completo de selección de hiperparámetros, no el mejor trial sin corrección. Usar selección anidada, bootstrap de selección y, opcionalmente, SPA de Hansen / Model Confidence Set con cautela por escasos días y alta dependencia.
- No estimar ranking privado mediante ruido de un modelo aislado ni extrapolar correlaciones de leaderboard de ocho envíos. El público no es un set de tuning.
- Registrar Δ por variable, escala, hora, corte, régimen y costo. No elegir en función de un solo subgrupo.

---

# 5. P0 · Diagnóstico de predictibilidad residual

## D01 — Autopsia post-B1

Usar residuos OOF del mejor ensamble actual `R=Y-Yhat`, no los de la U-Net antigua. Generar:

| Dimensión | Análisis | Decisión que informa |
|---|---|---|
| Espacio | RMSE, bias, mapas por hora, Moran I, variograma, autocorrelación | Concentración de errores y escala espacial |
| Tiempo | ACF, PACF, FFT temporal con máscaras, persistencia diaria | Estado latente diario, lags, dinámica |
| Frecuencia espacial | DCT/FFT con padding y wavelets | Qué escalas son predecibles |
| Viento | Error de magnitud, angular, proyecciones, extremos | Si vale un especialista vectorial |
| T/RH | Error por elevación, noche, sequedad, amplitud térmica | Transformación termodinámica / robustez |
| Regímenes | Conditional RMSE por condiciones GFS y distancia a train | Stress tests y adaptación |
| Diversidad | Gram de residuos, correlación, covarianza, aportes marginales | Stacking por escalas |
| Atribución | Gradientes, occlusion, permutation agrupada, SHAP selectivo | Fuentes útiles de señal |

El error angular debe excluir o ponderar poco vientos muy débiles; distinguir error de magnitud y dirección sin asumir que su suma es el MSE oficial. Para desplazamientos, medir correlación cruzada espacial de anomalías y no confundir patrones topográficos estáticos con estructuras móviles.

## D02 — Oráculos progresivos (diagnóstico solamente)

Reemplazar con Y verdadero componentes seleccionadas de predicciones OOF, sin reentrenar sobre la validación, para dimensionar oportunidades:

- Media gruesa a distintas escalas (9, 15, 21 km; otras bases si justificadas).
- Detalle fino verdadero con gran escala predicha.
- Primeros K modos EOF del residuo (K=1, 2, 5, 10, 20, 50; base ajustada en train).
- Componente residual media diaria y componente por hora.
- Dirección o rapidez correcta del viento, conservando la otra predicha.
- Desplazamiento óptimo retrospectivo regularizado (solo diagnóstico).
- Gran escala verdadera con refinador entrenado en datos internos del fold.

Cada oráculo indica cuánto error explica esa componente, no cuánto es aprendible desde GFS. No enviar predicciones con información privilegiada de validación/test.

## D03 — Predicción de modos residuales

1. Ajustar SVD/EOF del residuo en OOF **interno** y únicamente en train externo. Separar componente por variable, escala y día; ponderar variables normalizadas para EOF conjunta si procede.
2. Proyectar residuos de entrenamiento en esa base, predecir coeficientes desde GFS y evaluar en el fold externo.
3. Features: GFS t−3/t/t+3; tendencias 1/3/6/12/24h; trayectorias diarias; estadísticas sinópticas; máscaras; fase solar; desacuerdo de modelos.
4. Modelos iniciales: ridge, PLS, elastic net, kernel ridge, GAM, regresión multivariada de rango reducido. K=8/16/32/64 (reducir según rango y días efectivos).
5. Usar shrinkage de las correcciones, por ejemplo α=0,0.25,0.5,0.75,1 fijado en validación interna. Analizar R² OOS por modo, reducción de SSE reconstruido y score final.
6. Comparar contra cero (sin corrección) y contra RRR previo. Solo avanzar a MLP/TCN si los modos importantes son predecibles.

**Criterio de descarte:** si los modos dominantes no tienen mejora OOS y el score empeora, no ampliar redes residuales indiscriminadamente. La baja predictibilidad observada es evidencia, no prueba de error irreducible.

---
# 6. P0/P1 · B2: stacking ortogonal y descomposición multiescala

**Primera apuesta operativa.** No exige nuevas redes para el prototipo. La hipótesis es que las piezas del ensamble tienen capacidades complementarias a escalas distintas; los pesos globales esconden esa complementariedad.

## 6.1. Descomposición exacta por bloques

Para una grilla fina y bloques disjuntos, P calcula la media por bloque y A replica cada media en sus píxeles. `PA=I`; `Q=I-AP`. Con promedios uniformes y el producto interno euclidiano sobre píxeles, `AP` y Q son proyecciones ortogonales. Entonces:

```text
Y = APY + QY
Yhat = A Chat + Q Dhat
P Yhat = Chat
||Y-Yhat||² = ||AP(Y-Yhat)||² + ||Q(Y-Yhat)||²
```

Probar dos ensambles independientes: `Yhat = Σ a_m AP Yhat_m + Σ b_m Q Yhat_m`, con pesos no negativos y sumas uno por escala y variable. Para cada variable, resolver dos QP de Gram; la separación minimiza exactamente el MSE en esa base bajo esas restricciones. Las piezas ya disponibles: base liviana, libre, B1 lineal, B1 15 km, 21 km, iterado y eventualmente RRR/redes individuales. Preservar Init00.

```python
# Prototipo para arrays (..., H, W, K), dimensiones divisibles por block.
def block_projection(z, block):
    z = np.asarray(z, dtype=np.float64)
    h, w, k = z.shape[-3:]
    assert h % block == 0 and w % block == 0
    lead = z.shape[:-3]
    c = z.reshape(*lead, h//block, block, w//block, block, k)
    c = c.mean(axis=(-4, -2))  # (..., H/b, W/b, K)
    return np.repeat(np.repeat(c, block, axis=-3), block, axis=-2)

def decompose(z, block=5):
    low = block_projection(z, block)
    return low, z-low

# Pruebas: P(P(z))=P(z), P(z-P(z))=0,
# dot(P(e), e-P(e))≈0; reconstrucción exacta.
```

No usar interpolación bilineal como A y asumir ortogonalidad: la expansión por bloques del ejemplo es constante. Si se usa otro operador, verificar `PA=I` y simetría de AP, o definir la proyección ortogonal `P.T @ pinv(P @ P.T) @ P`. Si los bloques no son del mismo tamaño, ponderar por número de píxeles al optimizar en la grilla gruesa. Si hay máscaras, definir producto interno correspondiente.

### B2-01: plan mínimo

- Piezas: 4–6 modelos congelados con OOF comparable; no buscar miles de subconjuntos.
- Bloques: 5 y 7, elegir mediante validación interna. Baseline: mismo peso en ambas escalas.
- Shrinkage: ajustar hacia pesos globales (λ normalizada: 0, 0.1, 0.5, 1, 3), con grid pequeño fijado previamente.
- Salidas: pesos por variable/escala, SSE grueso/fino, score agrupado, score por fold, IC de Δ, predicciones OOF y final.
- Comparar con la mezcla no separada usando las mismas piezas y el mismo solver.
- Si la mejora depende de un solo corte o de un peso extremo inestable, descartar o aumentar shrinkage.

## 6.2. B2-02: DCT y wavelets ortogonales

Los bloques pueden introducir fronteras arbitrarias. La DCT tipo II ortonormal no exige extensión periódica, y ofrece una separación frecuencial global simple. Aplicar DCT a ambos ejes espaciales (no a variables/tiempo), usar una máscara fija de modos bajos y su complemento. Parseval permite separar exactamente el SSE por bandas.

```python
from scipy.fft import dctn, idctn

def dct_bands(z, ky=14, kx=7):
    f = dctn(z, axes=(-3,-2), norm='ortho')
    low = np.zeros_like(f)
    low[..., :ky, :kx, :] = f[..., :ky, :kx, :]
    return idctn(low, axes=(-3,-2), norm='ortho'), idctn(f-low, axes=(-3,-2), norm='ortho')
```

La máscara rectangular es un control barato. Alternativas: umbral de frecuencia en ciclos/km, máscara elíptica según dimensiones físicas, 3 bandas (regional/meso/local), frecuencias orientadas según el eje del valle. No asignar peso por coeficiente individual con ~46 días efectivos. Las dimensiones 70×35 son anisotrópicas: no equiparar índices de frecuencia con longitudes físicas sin normalizar por extensión del dominio.

Otros operadores:

| Método | Diseño y cautela |
|---|---|
| Haar / Daubechies | Wavelet ortogonal; verificar extensión, padding, dimensiones impares y Parseval |
| Bloques desplazados | Promediar descomposiciones de rejillas desplazadas; la suma de proyecciones no es necesariamente una proyección ortogonal |
| Laplacian pyramid | Suave y localizada; puede no ser ortogonal; optimizar score final directamente |
| EOF | Base aprendida del WRF/residuos; ajustar solo train y limitar K |
| Graph Laplacian | Base espectral adaptada a topografía; empezar estática y de baja dimensión |
| Fourier | Útil para diagnóstico y operadores; controlar periodicidad, padding y bordes |

## 6.3. B2-03: entrenar refinador con restricción de escala

B1 actual puede modificar tanto la gran escala como el detalle. Implementar tres controles:

- B1 sin restricción (actual).
- B1-Fine: predicción `A Chat + Q f_theta(Chat, X, DEM)`, con Chat congelada y loss sobre QY. El refinador no altera medias por bloque.
- B1-Dual: cabezas gruesa y fina; `Chat_new=Chat+delta_C` y salida `A Chat_new + Q f_theta(...)`, entrenadas con pérdidas separadas y score final. La cabeza gruesa puede corregir al ensamble; la fina no duplica esa corrección.

La proyección rígida puede perjudicar porque B1 ya mejoró la gran escala. Por eso la versión dual es importante; no afirmar que imponer consistencia siempre mejora. Comparar bloque vs DCT, y pérdida de bordes débil si aparecen discontinuidades. Evaluar RH final con clipping: el clipping rompe la conservación exacta de bloques y la descomposición del error antes del clipping; recalcular score después de él y documentarlo.

## 6.4. B2-04: reconstrucción jerárquica de escala múltiple

Explorar predicciones de 10×5 o 14×7 → escala media → 70×35, con residuos a cada nivel. Una red puede aprender correcciones distintas para patrones regionales, de valle y locales. Alternativa: wavelet neural operator que predice aproximación y detalles, o cabezas de DCT con convoluciones de grilla fina.

**Gate:** solo entrenar si B2-01/02 o diagnóstico D01 muestra que las bandas tienen errores complementarios o predecibles. No repetir un refinador espacial genérico ya saturado.

---

# 7. P1 · Mejorar B1 como modelo de medición con error

## 7.1. Evidencia existente

B1 entrena sobre gran escala WRF verdadera (bloques 5×5/7×7) con ruido; GFS t−3, t, t+3 interpolado y DEM/relieve relativo/lat/lon. U-Net FiLM de ancho 32, 30 épocas, batch 32, AdamW lr 2e-3, wd 1e-4, OneCycle, EMA 0.995, dropout 0.1. La mejor mezcla usa factor 2 del error grueso, varias semillas e iteración.

| Factor de ruido | CV B1 individual |
|---:|---:|
| 0 | 0.4934 |
| 0.5 | 0.4964 |
| 1 | 0.5022 |
| 1.5 | 0.5034 |
| 2 | 0.5038 |
| 3 | 0.5015 |
| 4 | 0.4986 |
| 6 | 0.4937 |

Duplicar desviación estándar cuadruplica varianza artificial. No implica que la incertidumbre verdadera sea cuatro veces mayor. Puede corregir dependencia excesiva del campo privilegiado, errores condicionales, correlaciones omitidas, covariate shift o regularizar. En un modelo gaussiano simple, el factor de contracción es `var(C)/(var(C)+var(noise))`; B1 real es no lineal y tiene GFS adicional. El bootstrap realista de ruido ya dio solamente +0.0001–0.0006; no repetirlo como prioridad independiente.

## 7.2. U01 — B1 con mapa de incertidumbre (FFDNet-inspired)

Entradas adicionales: incertidumbre gruesa por variable y celda, horizonte desde reinicio, opcional desacuerdo de redes. Entrenar con niveles de ruido variables y entregar al refinador la magnitud aplicada como entrada. En inferencia, estimar incertidumbre usando solo GFS y predicciones disponibles.

- Modelo de error inicial: tabla regularizada `σ(variable, hora, celda)` ajustada a OOF internos; compartir información entre celdas y horas cercanas; incluir 00 UTC como régimen diferente.
- Variante: `σ = exp(a + b log(spread+eps) + c features_GFS)` calibrada fuera de muestra con pérdida de varianza o SSE. El spread no es incertidumbre aleatoria completa: puede ser pequeño cuando todos los modelos comparten sesgo.
- Entrenar factor de ruido aleatorio por ejemplo en [0.5,3] o [1,3], y canal `log σ` normalizado con límites fijados en train; comparar con factor fijo 2.
- Distinguir mapas de ruido sintético y mapas de error esperado. No inferir un canal a partir del Y del fold externo. Incluir casos con mapa incorrecto para estudiar sensibilidad.
- Ablación: control B1; solo canal; solo ruido variable; ambos; canal de desacuerdo sin calibrar vs calibrado.
- Ajustar incertidumbre usando OOF forward-only. Reportar score final y mejora por escala, no solo calibración de varianza.

## 7.3. U02 — Ruido estructurado condicionado (no bootstrap genérico)

Modelo de error `e_C = Chat-C`. Estimar media condicional, covarianzas U/V, estructura espacial y persistencia intradía a partir de OOF internos. Comparar perturbaciones independientes con perturbaciones de rango reducido:

```text
ε = μ(h, regime) + L_h z + η
L_h z = componente espacial/multivariada correlacionada
η = ruido diagonal residual
```

Usar 4–16 modos principales, covarianza encogida y muy pocos regímenes. Si hay evidencia de sesgo condicional, introducirlo con signo coherente con `Chat-C`; no reinyectar un sesgo sin evaluar. Opciones: Student-t de colas moderadas, errores de amplitud/fase, máscaras de canal y perturbación multiescala. Con tan pocos días evitar estimar covarianzas completas por hora y píxel. Si no mejora U01/B1, parar.

## 7.4. U03 — Integración de incertidumbre gruesa (marginalización)

Por esperanza iterada, `E[Y|X] = E_C[E[Y|C,X] | X]`. Generalmente `g(E[C|X],X) != E[g(C,X)|X]` si g es no lineal. Probar un decoder g entrenado con C verdadero (o ruido pequeño, documentado) y una distribución calibrada de C|X.

1. Estimar media gruesa actual y distribución de error `C-Chat` mediante OOF internos.
2. Usar covarianza diagonal, de rango bajo o una combinación; comenzar con rango 4–16 y contracción. No ajustar 392×392 parámetros libres por régimen.
3. Generar muestras `C_j = μ + L z_j`, con pares antitéticos z y −z; M=8,16,32, semilla fija. Escalas de dispersión 0,0.5,1,1.5 como máximo inicial, seleccionadas internamente.
4. Reconstruir `Yhat = mean_j g(C_j,X,DEM)`.
5. Comparar: B1 actual; g limpio con media puntual; g limpio marginalizado; g ruido 2 marginalizado; U01 marginalizado.
6. Evaluar errores de integración, estabilidad con M, coste y reproducibilidad. No usar muestra individual como predicción para RMSE.

**Riesgo:** B1 actual ya aprende una contracción frente a ruido. Agregar incertidumbre en inferencia puede contarla dos veces y suavizar de más. Validar cada combinación; nunca dar por hecho que el enfoque mejora.

Extensiones si existe señal: unscented transform en espacio latente, quadrature de bajo rango, estimación de heterocedasticidad, mixture density network, cuantiles, normalizing flow condicional. Estas son herramientas para la distribución intermedia, no requisito de generación de imágenes.

## 7.5. U04 — Discrepancia train/inferencia: scheduled sampling y OOF reales

Entrenar con `C_alpha = alpha*C_true + (1-alpha)*Chat_OOF + epsilon`. `Chat_OOF` debe provenir de bases que no vieron la etiqueta de esa muestra, con cronología correcta. Probar:

- B1 actual: α=1 más ruido.
- Mezcla fija α=0.5 más ruido moderado.
- Curriculum α: 1→0.5→0 (primer 1/3, segundo 1/3, último 1/3 de épocas), con reducción del ruido al pasar a predicciones reales.
- Fine-tuning corto de B1 usando únicamente Chat_OOF (lr 0.1–0.3 del original), congelando inicialmente encoder.
- Mezclar batches de datos privilegiados y datos OOF (50/50) en vez de interpolarlos, para no crear distribuciones artificiales implausibles.

Comparar con factor 2, evitando entrenar sobre predicciones in-sample. Si los OOF internos reducen mucho la cantidad de datos disponibles, reportar ese trade-off y comparar controles con mismo subconjunto de horas.

## 7.6. U05 — Refinamiento iterativo estable

La iteración B1 actual dio una ganancia pequeña. Analizar `Chat_{j+1} = P g(Chat_j,X)` como operador, medir cambio por iteración y errores gruesos/fino. Si se prueba una iteración extra, amortiguar `Chat_next=(1-α)Chat+αP g(...)` con α moderada (0.25/0.5/1). Validar número de pasos 0–3 predefinido; detener si se degrada, hay oscilación o se sobrerregula. No extrapolar el beneficio del primer refinamiento a iteraciones ilimitadas.

---

# 8. P1 · CoarseNet: aprender el WRF grueso, no solo agregar predicciones finas

La etapa 1 dedicada lineal previa tuvo MSE ~45 % peor; el emulador Ridge alineado al reinicio fue 40–70 % peor. Esto descarta esos modelos, no el especialista neural residual multisalida. La gran escala representa ~49–71 % del MSE por variable del modelo diagnosticado. No destruir el ensamble fuerte: modelar su residuo grueso.

## 8.1. C01 — Residual CoarseNet

Entrada: GFS grueso completo, ventana temporal autorizada, DEM agregado, contexto del día, máscara, Chat del ensamble. Salida: `delta_C` 14×7×4 (o 10×5×4), inicializada a cero; `Chat_new=Chat+alpha*delta_C`.

| Componente | Configuración inicial (propuesta) |
|---|---|
| Encoder espacial | 2–3 bloques CNN, ancho 16–48, kernels 3×3 |
| Temporal | TCN dilatada o GRU pequeña; lags 1/3/6/12/24h |
| Fusión | Concat o FiLM de hora/estado diario |
| Decoder | Conv residual en grilla gruesa, padding explícito |
| Parámetros | objetivo 0.1–0.5 M, verificar real |
| Pérdida | MSE normalizado por c, o pesos adaptativos a métrica gruesa |
| Regularización | wd 1e-4–1e-3, dropout 0.1–0.3, EMA |
| Optimización | AdamW, lr 3e-4/1e-3, 20–40 épocas fijadas internamente |
| Salida | residual en unidades normalizadas, restaurar escala original |

Entrenar con Chat OOF internas. Comparar tres controles: predictor directo grueso, predictor residual grueso, Chat actual. Añadir salida al B1 congelado y al B2 dual, porque reducir el MSE grueso no garantiza que la reconstrucción fina también mejore. Si no hay señal de mejora en gran escala, descartar sin hacer grandes búsquedas.

## 8.2. C02 — Predicción conjunta de trayectoria diaria

GFS suministrado permite usar contexto futuro. Una corrida del WRF tiene estructura diaria y reinicio; explotar la secuencia completa, no solo una hora objetivo.

```text
X_d: [B, 24, 4, 17, 13] (+ contexto permitido, máscaras)
C_d: [B, 8, 4, 14, 7]
```

Diseño inicial:

1. CNN compartida por hora para extraer tokens espaciales.
2. TCN bidireccional/dilatada (kernel 3, dilataciones 1,2,4,8) sobre secuencia de features, o GRU no causal si es coherente con datos disponibles.
3. Pooling temporal en un estado latente diario de 16–64 dimensiones y features horarias.
4. Decoder de ocho horas con cabeza gruesa residual; compartir pesos y condicionar por edad de corrida, armónicos de hora y máscaras.
5. Init00 separado; excluirlo de la corrección o usar control de magnitud aprendido internamente.
6. Pérdida principal gruesa en horas evaluadas; probar supervisión auxiliar de las 24 horas si hay etiquetas y no cruza folds. No volver a introducir ponderación horaria sin ablar, ya se probó sin éxito en red base.

El modelo tiene aproximadamente un centenar de días de entrenamiento efectivo. Evitar Transformer enorme. Comparar la trayectoria directa frente a la corrección residual y el modelo hora a hora de C01. Evaluar si mejora el componente persistente diario.

## 8.3. C03 — Factor diario + desviación horaria

Descomponer el residuo `R_{d,h}=A_d+D_{d,h}` donde A es media diaria ponderada por horas presentes y D tiene media cero en ese conjunto. Predecir A desde trayectoria GFS del día completo y D desde contexto horario. En días incompletos usar máscaras explícitas. Empezar con ridge/PLS y pasar a TCN si existe habilidad OOS.

Puede enseñarse al modelo una restricción de media temporal para D sobre las ocho horas objetivo, sin obligar a que la componente A sea físicamente constante a lo largo del día. Probar separadamente RH/T y U/V; no confundir sesgo persistente observado con un estado necesariamente inferible.

## 8.4. C04 — Modelos de espacio de estados y dinámica latente

```text
z_{d,h+1} = A_h z_{d,h} + B_h u_{d,h}
Chat_{d,h} = D_h z_{d,h} + base_{d,h}
```

Métodos ordenados de menor a mayor complejidad:

- Dynamic factor model, VARX regularizado, Linear Dynamical System, DMDc (control GFS), ridge de factores temporales.
- Kalman smoother o filtrado sobre observaciones permitidas del GFS y estado latente; no asimilar WRF real de test. El smoother no causal se permite únicamente con X disponible.
- Switching LDS, Neural State Space Model, Koopman, S4/S5/Mamba, solo si el modelo lineal o TCN muestra señal y necesidad de más capacidad.
- ConvLSTM, PredRNN, SimVP y 3D CNN como alternativas a ConvGRU, no primera apuesta si no aportan representación distinta.

Ajustar matrices pequeñas (rango latente 8–32 inicial), regularizar estabilidad, reinicializar por día y comparar con estados persistentes entre días. La secuencia GFS puede incluir condiciones previas relevantes aunque WRF se reinicie; no resetear X arbitrariamente.

## 8.5. C05 — Representación funcional del GFS

FPCA de trayectorias diarias multivariadas, bases temporales seno/coseno, splines, low-rank de secuencias, CCA regularizada entre factores GFS y WRF grueso, PLS orientado a residuos. Probar características de fase/amplitud, máximos/mínimos, rampas, cambios de dirección, derivadas temporales y persistencia. Ajustar bases solo con train. Si se añaden características de ciclos GFS, verificar que no sean un proxy de fechas sin capacidad de extrapolación.

---

# 9. P1/P2 · Aprendizaje con información privilegiada y objetivos auxiliares

B1 ya es un caso de entrenamiento con información privilegiada (C_true disponible solo en train). Explorar LUPI y distillation para transferir representaciones, no inventar información WRF en inferencia.

## L01 — Teacher–student multiescala

- Teacher entrenado con GFS, DEM y WRF grueso verdadero (o trayectoria gruesa completa). Solo dentro de train externo.
- Student recibe GFS y DEM, opcional base predicha. Objetivos: Y, PY, QY, factores EOF predecibles y representaciones del teacher.
- Pérdida `L = L_oficial + λc L_coarse + λd L_distill`; ponderaciones iniciales 0.01/0.05/0.1 tras normalizar cada componente. No agregar todas de golpe.
- En distillation, preferir latentes de baja dimensión o patrones medios. Si el teacher incorpora detalle caótico impredecible, forzar al student a imitarlo puede perjudicar.
- Contrastar student sin teacher, teacher con solo gran escala, distill de logits/campos, distill de latentes. Guardar pesos operativos solo del student y componentes que realmente use.

## L02 — Autoencoder de WRF y decoder preentrenado dentro del dataset

Entrenar autoencoder pequeño en Y_train con bottleneck de 16–128 modos o mapa grueso. Después aprender `X→z` y decodificar. Separar factores predecibles y detalle, utilizar pérdida supervisada de Y con fine-tuning. Comparar con RRR lineal (ya fuerte) y B1. Un autoencoder optimizado para reconstruir Y puede memorizar componentes no predecibles desde X; evaluar poder predictivo de cada latente y no solo reconstrucción.

## L03 — Autosupervisión autorizada

Masked autoencoding de campos GFS, predicción de lags, reconstrucción de canales, contrastive learning con segmentos del mismo episodio y perturbaciones físicas, aprendizaje de representación temporal. Entrenar exclusivamente con datos autorizados; por defecto solo X_train. No aplicar augmentations que rompan geografía o relaciones vectoriales; evitar datos/pesos externos. El dataset es pequeño y no garantiza que el preentrenamiento gane a entrenamiento supervisado. Probar únicamente si CoarseNet o diagnóstico muestra necesidad.

---
# 10. P1/P2 · Generalización a la estación seca

La AUC adversarial de 0.996 identifica una diferencia entre distribuciones de X, no demuestra por sí sola un cambio de P(Y|X). La tendencia de CV por cortes y la caída de RH merecen atención especial. Los pesos por antigüedad, adversariales, ajuste fino reciente y corrección de sesgo RH según sequedad ya fueron poco útiles.

## G01 — Diagnosticar soporte y extrapolación

- Adversarial classifiers separados: RH; T; U/V; tendencias; anomalías; ciclo diario; combinaciones físicas. Excluir fecha e identificadores, separar grupos por día y evaluar bloques temporales.
- PSI, Wasserstein, MMD, energy distance, Mahalanobis regularizada, PCA/UMAP de representaciones. No interpretar una distancia como error de predicción.
- Estudiar cuantiles de distancia a train, regímenes y cobertura por variable. Comparar error OOF condicionado a estos cuantiles. Si se usa X_test para comparar distribuciones, confirmar permisos y no usar Y_test ni ajustar a leaderboard.
- Construir stress tests: entrenar sin episodios secos, validar en extremos secos; análogo para viento fuerte, amplitud térmica y cambios de dirección. Los splits adicionales no sustituyen rolling-origin y deben fijarse antes de evaluar candidatos. Reportar tamaños, dependencia y cobertura de los subgrupos.

## G02 — Normalización física y anomalías

`X = climatología(p,h) + anomalía`, ambas disponibles como features junto a magnitud original. Probar medias y amplitudes diarias, anomalías de presión de vapor, componentes vectoriales centradas, normalización robusta con medianas y MAD, RevIN adaptada, GroupNorm y conditional normalization. No eliminar niveles absolutos relevantes; guardar estadísticas de train. No usar normalización global test si las reglas no la autorizan. Comparar en mismos cortes con control de capacidad idéntica.

## G03 — Representación termodinámica de RH/T

Construir presión de vapor `e = RH/100 * e_s(T)`, log-e, punto de rocío Td, depresión T−Td y déficit de presión de vapor. Usar Kelvin→Celsius en Magnus, documentar convención de saturación sobre agua/hielo y proteger RH=0 y e cercano a cero. No deducir humedad específica ni temperatura potencial exacta sin presión; si se aproxima, identificar la hipótesis.

Probar un experto que predice T y depresión de rocío no negativa mediante softplus. Reconstruir RH como `100*e_s(Td)/e_s(T)`; optimizar loss oficial en RH/T originales. Alternativa: predecir log-e y T, calcular RH y clip físico. Comparar representación directa, representación como features, cabeza conjunta y mezcla del experto con B1. No asumir que transformar y regresar preserva la media condicional (Jensen). El objetivo es robustez en estación seca, no menor error en la variable transformada.

## G04 — Domain generalization

Definir grupos por mes y pocos regímenes físicos preespecificados: sequedad, amplitud térmica, viento y estado sinóptico. Probar Group DRO con ponderaciones suavizadas; CORAL/MMD latente, Fishr, MixStyle y SWAD como alternativas condicionadas. Mantener información estacional físicamente útil; DANN puede eliminar señal necesaria. No introducir adversarial weighting ya descartado bajo otro nombre.

Los métodos de distribución robusta optimizan peor grupo o riesgo de shift, no exactamente el score promedio. Evaluar trade-off con la métrica y usar solo si mejora generalización sin degradación importante del score. Evitar regímenes diminutos y calibraciones no identificables fuera del soporte de entrenamiento.

## G05 — Autoentrenamiento: prioridad baja

Pseudoetiquetas ya dieron resultados mixtos (+0.0013/+0.0018 en F3, peor F2). No repetir salvo que haya un mecanismo de selección por incertidumbre validado y una simulación retrospectiva clara. Opciones: Mean Teacher, consistency training, teacher–student con perturbaciones físicamente plausibles, distillation desde ensamble. Usar X_test en entrenamiento solo si se confirma permiso específico. La pseudoetiqueta no agrega información WRF; puede amplificar sesgo estacional.

---

# 11. P2 · Física y visión computacional: investigación dirigida por diagnóstico

Este apartado consolida las ideas de la primera auditoría y las reubica según la evidencia nueva. Muchas ya se ensayaron. No ejecutar todas. Solo reabrir una familia si el diagnóstico post-B1 detecta un fallo concreto o si el diseño cambia sustancialmente respecto a lo probado.

## V01 — Viento vectorial y transformaciones locales

El viento es ~63 % de la pérdida normalizada. El especialista rotado al eje del valle y el B1 de loss U/V ya se probaron sin beneficio material. Una variante diferente es una matriz de transformación local dependiente de GFS y topografía:

```text
[Uhat, Vhat]ᵀ = A(X,DEM,h) [U_GFS,V_GFS]ᵀ + b(X,DEM,h)
```

Regularizar A hacia identidad o hacia transformación MOS aprendida, b hacia cero; predecir residuo sobre control. Otra representación: paralelo/perpendicular al flujo GFS, con transición a coordenadas cartesianas en vientos débiles. Reconstruir U,V para la loss oficial; no optimizar únicamente velocidad o ángulo. Incorporar magnitud y dirección como auxiliares solo si diagnóstico separa claramente errores corregibles.

Losses auxiliares candidatas (peso pequeño y ablación): error de magnitud, error angular ponderado por rapidez, vector endpoint, gradientes, vorticidad y divergencia coincidentes con WRF. **No imponer divergencia cero ni ecuaciones completas de Navier–Stokes** a un campo superficial 2D; faltan verticalidad y variables de estado. No penalizar extremos físicos por ser poco frecuentes.

## V02 — Topografía direccional y kernels

Ya probaron Sobel/Laplaciano/TPI/Gabor/Winstral, features solares/eje valle y Wind-Topo/MicroMet (Sx, orografía direccional, N²/Froude aproximados) sin mejoras recientes. No repetir directamente.

Si D01 muestra concentración espacial y errores de dirección predecibles, considerar:

| Familia | Alternativas |
|---|---|
| Derivadas | Scharr, Hessiano multiescala, curvatura longitudinal/transversal, derivadas cruzadas |
| Orientación | Structure tensor, autovectores, coherencia anisotrópica, valle/cresta |
| Rugosidad | TRI, VRM, varianza local de altura |
| Morfología | Top-hat, bottom-hat, apertura/cierre |
| Multiescala | DoG, wavelets, pirámides, TPI adicional solo si aporta escala distinta |
| Radiación | Sky View Factor, horizon angles, sombreado, exposición solar integrada |
| Flujo | Contexto aguas arriba, exposición a 3/9/15/30/60 km (si cubierto), kernels orientados |
| Geometría | Profundidad, anchura, confinamiento de valle; distancias físicas |

Tensor de estructura `J = Gσ * [[zx²,zx zy],[zx zy,zy²]]`, autovectores y anisotropía; ángulo viento–valle y proyecciones. Explorar steerable convolutions, deformable convolution, dynamic convolution, directional attention o kernels anisotrópicos. Si se rotan parches locales, transformar coherentemente U,V, coordenadas, gradientes y DEM. Evitar flips/rotaciones globales, no corresponden a nuevos ejemplos realistas del dominio fijo.

## V03 — Dinámica aproximada y termodinámica del terreno

Features GFS con diferencias físicas espaciales: divergencia, vorticidad, deformación, advección de T/RH, aceleración advectiva, gradientes y tendencias, temperatura corregida por altura con lapse rate dependiente de hora/región, radiación estimada por geometría solar, acumulación de radiación y amplitud diaria. La hora 21 UTC es 16:00 local; la relación con circulación térmica de valle es hipótesis, no resultado demostrado.

No afirmar que N², Froude, estabilidad vertical o presión son conocidos si solo hay cuatro campos de superficie. Los proxies deben etiquetarse como tales. No incorporar datos externos prohibidos para mejorar Kaggle. Si se utilizan derivadas, comprobar unidades y orientación en A01.

## V04 — Registro espacial y deformación de campos dinámicos

Primero medir oráculo de desplazamiento y error de fase por correlación cruzada sobre anomalías. Si hay señal, aprender `Chat(x)=Cbase(x+Δ(x))+R(x)` con desplazamientos pequeños y regulares (p. ej. límite 1–2 celdas gruesas, determinado internamente), máscara de bordes y loss oficial. Spatial Transformer Networks, optical-flow-inspired decoder, deformable attention o advección aprendida. No desplazar DEM ni patrones topográficos fijos. No usar desplazamientos derivados de Y externo como entrada de inferencia. Comparar mejora real de registro frente a simple residual de intensidad.

## V05 — Arquitecturas espaciales alternativas

| Familia | Uso recomendado después de B1 | Prioridad |
|---|---|---|
| FNO / AFNO | CoarseNet, dependencias no locales; rama CNN local y padding no periódico | P2 |
| Wavelet Neural Operator | CoarseNet o decoder con escalas explícitas | P2 |
| HRNet / residual dilatada sin pooling | Detalle fino si el error revela pérdida de estructuras | P2 |
| LIIF / implicit neural representations | Consultas en coordenadas reales y grillas no coincidentes | P2 |
| DeepONet | Operador de GFS completo a coordenadas con DEM | P2 |
| GNN / GAT / message passing | Aristas por distancia, altura, dirección de valle y viento | P2/P3 |
| EDSR, RDN, RCAN, NAFNet | Refinadores eficientes de escala fina, solo con señal de necesidad | P3 |
| U-Net++, Attention U-Net, ResUNet | Ablación puntual si hay defecto arquitectónico demostrado | P3 |
| ConvNeXt, SwinIR, Uformer | Atención/contexto alternativo; evitar capacidad excesiva | P3 |
| CNN+BiGRU/BiLSTM, 3D CNN | Secuencias gruesas, alternativa a TCN | P2 |
| ConvLSTM, PredRNN, SimVP | Trayectorias espaciales, solo si hay señal temporal | P2/P3 |
| Mamba, SSM neuronal | Estado diario latente, tras control lineal/TCN | P3 |
| PINN | Solo restricciones parciales bien justificadas; faltan variables | P3 |

Configuración inicial FNO: 3–4 bloques, ancho 24–48, modos 3–6 en grilla gruesa; en grilla fina probar 4/8/12 si dimensionalmente válidos. Usar rama local y padding, revisar artefactos periódicos. LIIF: encoder GFS, consulta de lat/lon real, features locales y DEM, MLP pequeño; sin factores enteros forzados. GNN: grafo sparse, vecinos topográficos/direccionales; no grafo completamente conectado. HRNet: 2–3 ramas o residual de alta resolución dilatada de bajo presupuesto, no red de visión gigantesca.

## V06 — Métodos estadísticos adicionales

Ridge por píxel con regularización de coeficientes espaciales `L = SSE + λ Σ||βp||² + γ Σ w_pq ||βp−βq||²`; es distinta de suavizar predicciones finales. Probar sobre MOS/CoarseNet residual, con pesos según conectividad/altitud. También GAM, PLS, kernel ridge, regresión multivariada, Bayesian hierarchical shrinkage, procesos gaussianos de rango bajo y analog ensemble con distancia supervisada por residuo U/V. RRR ya existe (228 patrones; CV 0.4564), RFF no mejoró; priorizar RRR sobre residuos post-B1, no repetir modelo anterior.

Tucker/CP, dynamic factor models, DMDc y Koopman son alternativas para aprender patrones compartidos entre tiempo, espacio y variables. Separar el rendimiento de reconstrucción del poder predictivo fuera de muestra. Evitar decomposiciones sobre todo Y antes de dividir folds.

---

# 12. P2/P3 · Losses, entrenamiento y modelos generativos

## 12.1. Función de pérdida

El RMSE por minibatch no equivale al RMSE agrupado. Ya probaron loss alineada al gradiente global (−0.0001 en ensamble), por lo que no repetir como experimento prioritario. Si cambia la formulación B2 o CoarseNet, comparar:

- RMSE normalizado actual.
- MSE normalizado `mean_k(MSE_k/c_k²)`.
- Aproximación local del gradiente: `w_k=1/(2 c_k sqrt(MSE_k+eps))`, sobre unidades originales y MSE estimado por EMA en train, con pesos estabilizados (detach). No aplicar esta fórmula nuevamente sobre errores ya normalizados sin ajustar unidades.
- Loss multiescala ortogonal, con pesos ligados a MSE grueso/fino y objetivos auxiliares suaves. Con proyecciones ortogonales y pesos iguales dentro de una variable, SSE de ambos suma el total.
- Huber/MAE como controles de robustez, no objetivo principal: los extremos también contribuyen a RMSE.
- Gradiente, frecuencia, divergencia y vorticidad matching como regularizadores opcionales; no perceptual loss ni métricas visuales como objetivo principal.

El clipping de RH válido en A03 tiene una garantía matemática de no aumentar SSE en etiquetas acotadas, pero no una magnitud garantizada ni una garantía de rango privado.

## 12.2. Hiperparámetros

No abrir una nueva búsqueda masiva de hiperparámetros en las U-Net existentes: Optuna v1/v2, más anchura, dropout, epochs, semillas, SWA/EMA y pérdidas ya muestran saturación.

Para una familia nueva, secuencia de búsqueda:

1. Elegir representación/objetivo y arquitectura mínima.
2. Ajustar lr, wd, ancho, dropout, longitud temporal, profundidad con grid pequeño y TPE.
3. Ajustar regularización, EMA/SWA, scheduler y pesos auxiliares.
4. Replicar con semillas y folds, solo para finalistas.

Opcionales: TPE multivariado, CMA-ES, ASHA/Hyperband, BOHB, NSGA-II/Pareto, SAM/ASAM, AdamW/RAdam/Lion, OneCycle/Cosine, DropPath. Optuna multiobjetivo puede incluir score pooled, estabilidad entre folds, error grueso y coste; no convertir F3 reutilizado en objetivo de optimización. Pruning basado en comparaciones equivalentes de presupuesto y folds; no rankear trials podados como si tuvieran CV completa. Registrar todos los trials, incluidos negativos.

## 12.3. Generativos y modelos probabilísticos

GAN, ESRGAN, SRGAN y difusión de imágenes naturales no están alineados con el RMSE determinista. Un campo visualmente realista puede equivocarse en la realización específica del WRF. CorrDiff es útil como inspiración para separar media determinista y residuo probabilístico, pero no justifica entrenar un modelo generativo grande con ~123 días. Si se explora, hacerlo sobre el espacio grueso de bajo rango y evaluar media de realizaciones, no muestras individuales. Normalizing flows, mixture density networks, CVAE y difusión latente pequeña son P3, condicionadas a U03. No utilizar pesos externos prohibidos.

---

# 13. Ensamble y selección de las submissions

## 13.1. Qué no volver a hacer

El stacking por hora, altura, régimen y terreno, la búsqueda de 62 832 subconjuntos y la posterior búsqueda sobre 105 piezas se saturaron. Un pool más grande no es automáticamente mejor. El stacking libre de 23 modelos mostró 0.5011 in-sample vs 0.4917 en evaluación reportada. Por ello, la estrategia es ampliar diversidad estructural, no cantidad de piezas.

## 13.2. Ensamble recomendado

- Mantener un control liviano congelado y reproducible.
- Introducir solo modelos que añadan diversidad de error medible o una mejora robusta directa.
- Calcular Gram no centrado, covarianza, correlación, correlación de sesgos y aporte marginal por variable/escala; separar 00 UTC.
- QP con shrinkage a pesos previos o uniformes. Usar validación anidada para elegir λ; no estimar pesos por cientos de píxeles/coeficientes.
- Ablación leave-one-model-out y contribución marginal; Shapley solo diagnóstico con pool pequeño. No seleccionar exclusivamente por score individual.
- B2 multiescala antes de Mixture of Experts. Si hay evidencia sólida, gating con pocas variables físicas y fuerte shrinkage, no un meta-modelo grande.
- Si se explora pesos negativos, calibración afín o intercepto, hacerlo con penalización fuerte y evaluación robusta. El sesgo por píxel/hora ya empeoró; no corregirlo indiscriminadamente.
- Recalibración específica 00 UTC: verificar si init00 y pesos actuales son suficientes; solo experimentar con residual pequeño y evitar deterioro de la hora casi resuelta. La mezcla B1 sin separar 00 UTC ya mostró degradación.

## 13.3. Candidatas actuales

| Modelo | CV reportada | Público reportado | Papel |
|---|---:|---:|---|
| Libre B1 iterado (23 piezas) | 0.5105 | 0.51599 | Mejor público a fecha del documento |
| Liviano B1, pesos guardados | 0.5131 | 0.51542 | Mejor CV y motor previsto para Qasa |

La diferencia pública de 0.00057 no es concluyente. Conservar ambas mientras se investiga. Confirmar cómo Kaggle/organización resuelve las dos submissions seleccionadas y cuál cuenta en el privado; no suponer que se toma automáticamente la mejor de ambas. Medir diversidad y estrés climático. Si un nuevo modelo cumple el protocolo y es reproducible, considerar sustituir la versión menos robusta sin romper la regla del producto. Si ningún candidato cumple, congelar ambas actuales.

---

# 14. Backlog maestro de experimentación

Cada ID representa una hipótesis y una comparación con control; no una orden de ejecutar todos los métodos. Los tiempos son ventanas sugeridas, no tiempos de entrenamiento garantizados. No se asignan integrantes porque no se conocen acuerdos de responsabilidad.

| ID | Prioridad | Experimento | Recurso | Gate/resultado requerido |
|---|---|---|---|---|
| A01 | P0 | Grillas, signos, interpolación, DEM, unidades | CPU | Tests sintéticos pasan |
| A02 | P0 | Lags, máscara, IDs y corte temporal | CPU | Timestamps exactos |
| A03 | P0 | Integridad float64, pesos, clipping RH, motor | CPU | Equivalencia y validez |
| A04 | P0 | NNLS vs QP, KKT y Gram | CPU | Óptimo y estabilidad |
| A05 | P0 | DAG de OOF y auditoría forward-only | CPU/GPU | Sin dependencia de Y externo |
| D01 | P0 | Mapas, escalas, viento, tiempo y diversidad residual | CPU | Identificar cuello de botella |
| D02 | P0 | Oráculos progresivos | CPU | Cuantificar oportunidades |
| D03 | P0/P1 | Predictibilidad EOF/PLS/ridge post-B1 | CPU | Habilidad OOS en modos dominantes |
| S01 | P0 | Bootstrap pareado bloques 1/2/3/5 días | CPU | IC y estabilidad |
| B2-01 | P0 | Stacking ortogonal por bloques | CPU | Mejora sobre mismas piezas |
| B2-02 | P0 | Stacking DCT, Haar, 2–3 bandas | CPU | Mejora robusta multiescala |
| B2-03 | P1 | B1 fine-only y dual con proyección | GPU | Reducción de error fino/grueso |
| U01 | P1 | B1 mapa de incertidumbre y ruido variable | GPU | Supera factor 2 o es complementario |
| U02 | P2 | Ruido condicionado y covarianza low-rank | CPU/GPU | Supera U01/control; no repetir bootstrap |
| U03 | P1 | Marginalización antitética de estados gruesos | CPU/GPU | Ganancia neta, sin doble incertidumbre |
| U04 | P1 | Scheduled sampling y OOF reales | GPU | Menor discrepancia train/test |
| U05 | P2 | Iteración amortiguada B1 | CPU/GPU | Estabilidad y Δ incremental |
| C01 | P1 | CoarseNet residual pequeño | GPU | Menor MSE grueso OOS |
| C02 | P1 | TCN multi-output de trayectoria diaria | GPU | Menor error grueso/persistente |
| C03 | P1 | Factor diario + desviación horaria | CPU/GPU | Factor diario predecible |
| C04 | P2 | LDS/VARX/Kalman/DMDc; SSM si hay señal | CPU/GPU | Supera baseline temporal |
| C05 | P1/P2 | FPCA/PLS de trayectorias GFS | CPU | Poder predictivo residual |
| B2-04 | P2 | Decoder piramidal / wavelet | GPU | Gate espectral favorable |
| L01 | P2 | Teacher–student multiescala privilegiado | GPU | Mejora student sin C_true en inferencia |
| L02 | P2 | Autoencoder WRF y factores predecibles | GPU | Supera RRR/CoarseNet |
| L03 | P3 | Autosupervisión con datos autorizados | GPU | Mejora OOS, permiso comprobado |
| G01 | P0 | Stress tests climáticos y análisis de soporte | CPU | Diagnóstico de extrapolación |
| G02 | P2 | Anomalías y normalización física | CPU/GPU | Robustez en sequedad |
| G03 | P2 | T–RH conjunta: punto de rocío, vapor, VPD | CPU/GPU | RMSE oficial en unidades reales |
| G04 | P3 | Group DRO, CORAL, Fishr, MixStyle | GPU | Mejora shift sin perder score |
| G05 | P3 | Pseudoetiquetas controladas | GPU | Permiso + mejora retrospectiva consistente |
| V01 | P2 | Matriz vectorial local U/V | GPU | Gate de error direccional/magnitud |
| V02 | P3 | Kernels dinámicos y topografía avanzada | CPU/GPU | Solo si error espacial predecible |
| V03 | P3 | Física derivada y lapse rate adaptativo | CPU/GPU | Ablación realmente novedosa |
| V04 | P2 | Registro/deformación de campos dinámicos | CPU/GPU | Oráculo de desplazamiento significativo |
| V05a | P2 | FNO/AFNO grueso | GPU | Complementar C01/C02 |
| V05b | P2 | LIIF/DeepONet | GPU | Gate de alineación/escala fina |
| V05c | P2/P3 | HRNet/dilatada, wavelet, GNN | GPU | Error fino estructural demostrado |
| V06 | P2 | MOS coeficientes espacialmente regularizados | CPU | Supera control, no simple smoothing |
| T01 | P2 | Loss/Optuna únicamente para nueva arquitectura | GPU | Ganancia tras selección anidada |
| T02 | P3 | Flows/CVAE/difusión latente | GPU | U03 sugiere integración útil |
| E01 | P0 | Stacking final, evaluación anidada y diversidad | CPU | Regla de submission satisfecha |
| E02 | P0 | Reentreno, pesos guardados, equivalencia, IDs | CPU/GPU | Reproducibilidad exacta/tolerancia definida |

## 14.1. Primeras 48 horas (plan sugerido)

**0–6 h:** congelar control y artefactos; A01–A05, S01, G01, D01. En paralelo B2-01/B2-02 usando OOF ya existentes si pasan auditoría. No esperar a redes nuevas para medir señal.

**6–18 h:** D02/D03, C05. Analizar reducción por escala, correlaciones y poder predictivo de modos. Elegir un conjunto corto de candidatos, no decenas.

**18–36 h:** U01, B2-03, C01 y C02 en paralelo según disponibilidad de GPU; si hay evidencia, U03/U04. Un seed de cribado, mismos folds internos y controles. No usar F3 para elegir cada configuración.

**36–48 h:** replicar finalistas, integrar ensamble reducido, evaluar forward-only y estrés, registrar todos los negativos. Si no hay señal, detener expansión y conservar candidatos existentes.

**Distribución computacional orientativa:** ~30 % dinámica y predicción gruesa; 25 % incertidumbre B1; 20 % diagnóstico/stacking multiescala; 15 % robustez; 10 % exploración. Ajustar según hallazgos, no gastar presupuesto por cumplir porcentajes. Infraestructura reportada: MacBook M2, RTX 2080, Kaggle T4, Modal A10 (~USD 22 previos); no asumir disponibilidad ilimitada. Reservar recursos para reproducibilidad y producto, que vale 65 puntos.

## 14.2. Criterio de parada y decisión

Detener una rama cuando: no supera control en escala objetivo; no aporta al ensamble; ganancia depende de un único fold; IC incluye cero sistemáticamente; pérdida F3 excede tolerancia; viola reglas o reproducibilidad; coste desproporcionado frente a ganancia. No confundir falta de evidencia con demostración de irreducibilidad. Si hay mejoras de décimas de milésima en muchas variantes correlacionadas, no subirlas por separado. Mantener la regla oficial interna Δ≥0.003, IC90 inferior>0 y F3 no peor por más de 0.005; recalcular contra el control congelado.

---

# 15. Propuesta de arquitectura B2-Hybrid (solo integrar módulos aprobados)

```mermaid
flowchart TD
    X[GFS autorizado: secuencia diaria y contexto] --> BASE[MOS + RRR + U-Net: ensamble actual]
    X --> C[CoarseNet residual: TCN / SSM / FNO]
    BASE --> P[Media gruesa base]
    P --> C
    C --> MU[Media gruesa corregida]
    P --> MU
    MU --> B[B1 condicionado por incertidumbre]
    X --> B
    DEM[DEM y coordenadas] --> B
    U[Mapa calibrado de incertidumbre OOF] --> B
    B --> D[Detalle fino y corrección gruesa]
    BASE --> M[Stacking ortogonal multiescala]
    D --> M
    I[Init00 separado] --> F[Predicción final WRF 3 km]
    M --> F
```

El esquema es conceptual. No supone que todas las ramas se ejecuten simultáneamente ni que el flujo definitivo sea óptimo. Implementar inicialmente B2-01; después B1 dual o U01; finalmente C01/C02. No combinar todos los módulos antes de hacer ablaciones independientes.

---

# 16. Registro reproducible y contrato para Claude Code / Codex

## 16.1. Reglas de implementación

1. Leer `docs/CONTEXTO_EQUIPO.md`, `docs/BITACORA_MODELADO.md`, `docs/INVESTIGACION_MEJORAS.md`, `docs/PLAN_METRICA_POST_B1.md`, `experiments/RESULTADOS.md` y scripts reales, si existen. El contexto de este archivo no prueba que estén disponibles en el entorno.
2. No modificar ni sobrescribir el baseline ni submissions finales. Crear configuraciones nuevas, artefactos versionados y pruebas unitarias. No cambiar datos originales.
3. Reproducir score y OOF del control antes de comparar candidatos. Si hay divergencia, reportar causa o incertidumbre y no afirmar mejoras.
4. Respetar folds y restricciones. Prohibido introducir datos/pesos externos, etiquetas de validación en meta-modelos o estadísticas de Y posterior al corte en evaluación forward-only.
5. Ejecutar primero P0. Antes de GPU, revisar resultados de diagnóstico. Fijar hipótesis, controles, presupuesto y criterio de decisión.
6. Guardar preds OOF y test alineadas por timestamps/IDs, pesos, config, logs, versiones de librerías y resultados por semilla/fold.
7. Si aparece un error metodológico, documentarlo y recalcular control y candidatos bajo protocolo común. No ocultar negativos ni comparar scores incompatibles.
8. No hacer envíos automáticos a Kaggle, no publicar repo, no iniciar recursos de pago ni modificar la app del producto sin autorización explícita del equipo. Entregar recomendaciones y archivos candidatos.
9. No declarar experimentos ejecutados si solo se escribió el código. Marcar pendiente, ejecutado, bloqueado, descartado o aprobado con evidencia.

## 16.2. Ubicaciones existentes reportadas

- `scripts/run_b1.py`, `scripts/modal_b1.py`, `scripts/b1_submission.py`, `scripts/b1_final.py`.
- `src/hackathon/nn.py`, `src/hackathon/motor.py`, `src/hackathon/ensemble.py`.
- `scripts/pesos_finales.py`, `motor/redes/`, `experiments/RESULTADOS.md`.
- `app/qasa_app.py`, `app/qasa/`.

Nombres nuevos sugeridos, no existentes verificados:

```text
scripts/audit_metric_and_alignment.py
scripts/audit_oof_provenance.py
scripts/diagnose_post_b1.py
scripts/run_b2_orthogonal.py
scripts/run_b1_uncertainty.py
scripts/run_coarsenet.py
scripts/run_daily_trajectory.py
scripts/stress_test_shift.py
scripts/validate_final_motor.py
experiments/post_b1/<experiment_id>/config.json
experiments/post_b1/<experiment_id>/metrics.json
experiments/post_b1/<experiment_id>/README.md
```

## 16.3. Plantilla de registro por experimento

```yaml
id: B2-01
status: planned
hypothesis: 'Los modelos son complementarios por escala espacial'
control: ens_final_liviano_b1
source_commit: null
fold_protocol: forward_nested
folds: [F1, F2, F3]
seeds: [0]
features: []
config: {}
preprocessing_fit_range: null
train_time_seconds: null
inference_time_seconds: null
parameter_count: null
score_pooled: null
score_by_fold: null
rmse_original_RH_T_U_V: null
mse_coarse_by_variable: null
mse_fine_by_variable: null
score_by_hour: null
score_by_regime: null
delta_vs_control: null
paired_bootstrap_ci90: null
paired_bootstrap_ci95: null
bootstrap_block_days: [1, 2, 3, 5]
third_fold_delta: null
marginal_ensemble_gain: null
rules_compliant: null
reproducibility: null
artifacts: []
decision: pending
rationale: null
```

## 16.4. Prompt de continuidad para agente de código

> Actúa como investigador de ML y estadística computacional del equipo SciTeX. Lee este plan y el repositorio real. No asumas que las propuestas están implementadas. El objetivo es elevar de forma robusta la métrica `1−mean(RMSE/c)` sin usar datos externos ni etiquetas de validación fuera de su función. Primero audita datos, solver, procedencia OOF y métrica. Congela un control reproducible. Implementa B2-01 y B2-02 reutilizando predicciones existentes; diagnostica residuos con D01–D03 y cuantifica qué escalas/modos siguen siendo predecibles. Con base en evidencia, implementa U01 y C01/C02 con redes pequeñas y ablaciones. Para cada hipótesis reporta score pooled, folds, variables, escalas, IC pareado por bloques, coste, aporte al ensamble y decisión. No optimices sobre el leaderboard público ni repitas familias descartadas sin una hipótesis distinta. No hagas submissions ni gastos sin autorización. Entrega un reporte de resultados incluidos negativos, código reproducible y la siguiente hipótesis recomendada. Si falta un artefacto esencial, identifica el bloqueo y solicita su ubicación; no inventes resultados.

---

# 17. Referencias metodológicas para orientar la implementación

Las siguientes referencias son puntos de partida bibliográficos (conocimiento metodológico y referencias mencionadas en las auditorías previas), no una revisión sistemática actualizada ni evidencia de que funcionen en este dataset. No se verificaron externamente durante la preparación del archivo. Buscar por título/autores y revisar detalles antes de citar en el reporte académico; no importar datasets/pesos no autorizados.

| Familia | Referencia de partida | Aplicación |
|---|---|---|
| Denoising | Zhang et al., FFDNet: Toward a Fast and Flexible Solution for CNN-Based Image Denoising | Mapa de ruido/uncertainty conditioning |
| Superresolución con consistencia | Hard-Constrained Deep Learning for Climate Downscaling | Proyecciones y restricciones de escala |
| Downscaling probabilístico | Residual Corrective Diffusion Modeling for km-scale Atmospheric Downscaling (CorrDiff) | Media determinista y variabilidad residual |
| Operadores neuronales | Li et al., Fourier Neural Operator for Parametric Partial Differential Equations | Dependencias espaciales no locales |
| Operadores continuos | Lu et al., Learning Nonlinear Operators via DeepONet | Consultas geográficas |
| Superresolución implícita | Chen et al., Learning Continuous Image Representation with Local Implicit Image Function (LIIF) | Grillas no coincidentes |
| Espacio-temporal | Bai, Kolter y Koltun, An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling | TCN |
| Espacio de estados | Gu et al., Efficiently Modeling Long Sequences with Structured State Spaces | S4 |
| Dinámica controlada | Proctor, Brunton y Kutz, Dynamic Mode Decomposition with Control | DMDc |
| Información privilegiada | Vapnik y Vashist, A New Learning Paradigm: Learning Using Privileged Information | Teacher–student con C_true solo en train |
| Distillation | Hinton et al., Distilling the Knowledge in a Neural Network | Objetivos intermedios |
| Exposición train/inferencia | Bengio et al., Scheduled Sampling for Sequence Prediction with Recurrent Neural Networks | Curriculum adaptado a B1 |
| Registro espacial | Jaderberg et al., Spatial Transformer Networks | Corrección geométrica de campos |
| Downscaling topográfico | DEVINE: Emulating the Adaptation of Wind Fields to Complex Terrain | Viento y topografía |
| Arquitectura multirresolución | Sun et al., Deep High-Resolution Representation Learning for Human Pose Estimation | HRNet como inspiración arquitectónica |
| Generalización robusta | Sagawa et al., Distributionally Robust Neural Networks for Group Shifts | Group DRO |
| Normalización | Kim et al., Reversible Instance Normalization for Accurate Time-Series Forecasting against Distribution Shift | RevIN adaptada |
| Evaluación predictiva | Diebold y Mariano, Comparing Predictive Accuracy; Harvey, Leybourne y Newbold, Testing the Equality of Prediction Mean Squared Errors | Comparación pareada con dependencia |
| Selección múltiple | Hansen, A Test for Superior Predictive Ability; Hansen, Lunde y Nason, The Model Confidence Set | Control de búsqueda de modelos |

---

# 18. Conclusión y recomendación operativa

La evidencia disponible indica que la mayor mejora reciente vino de representar una variable intermedia útil (B1), no de aumentar parámetros. El siguiente intento debe perseguir una formulación distinta y medir si todavía hay señal en los errores del sistema.

**Orden recomendado:** (1) B2 stacking ortogonal y análisis de bandas; (2) predictibilidad residual y oráculos; (3) B1 condicionado por incertidumbre y discrepancia OOF; (4) CoarseNet residual con trayectoria diaria; (5) integrar solo mejoras robustas y reproducibles. Las demás familias constituyen líneas condicionadas, no una lista de ejecuciones obligatorias.

El techo práctico reportado 0.513–0.516 es una observación del conjunto de técnicas evaluadas. El objetivo 0.520–0.530 es una meta de investigación, no promesa. Con la información restringida, puede existir un error condicional importante imposible de reducir. En ese caso, conservar las dos finales sólidas y no sacrificar la reproducibilidad por perseguir el leaderboard público.

## Fuentes y limitaciones de esta auditoría

- `CONTEXTO_PARA_EXPERTO.md`: estado del 25 nov, secciones 0–5 (datos, reglas, validación, B1, score y diagnóstico), 6 (negativos), 7–8 (reflexiones), 9–11 (producto, preguntas y repo).
- `BITACORA_MODELADO.md`: estado del 24 nov, secciones 2–6 (datos, metodología, histórico de modelos y error).
- Conversación previa: primera y segunda auditorías técnicas; este documento consolida y actualiza las propuestas, relega lo ya descartado y añade especificaciones de ejecución.
- No se ejecutaron entrenamientos, validaciones ni inspecciones de los archivos NPZ, código fuente o predicciones OOF. Los fragmentos de código son prototipos de referencia, no una integración validada del repo. Los cálculos de escenarios se comprobaron algebraicamente con los valores redondeados del documento. Las decisiones de arquitectura, prioridades, tamaños y presupuestos son sugerencias del análisis, no acuerdos ni hechos del equipo.
