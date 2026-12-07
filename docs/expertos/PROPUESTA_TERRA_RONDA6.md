# SciTeX — Propuesta de Terra · Ronda 6
**28 de noviembre de 2026 | Hackathon IA PUCP | GFS → WRF a 3 km**

Documento de decisión e implementación. Base: resultados de ronda 6 facilitados por SciTeX y antecedentes de las rondas 1–5. Las propuestas son hipótesis, no resultados de entrenamientos. No se ha inspeccionado el repositorio ni los arrays originales. Los nombres de funciones nuevos son interfaces sugeridas, no funciones existentes verificadas.

## Resumen ejecutivo

- X2: CV 0.52609, público 0.52518. Mejor versión única: aproximadamente 0.5275 CV, pendiente de identificar exactamente y reproducir. Faltan 0.00482 en el público para 0.53.
- Bandas de altura: primer estado intermedio enriquecido que aporta tras la etapa 1 profunda. Oráculo 15 km de 0.7128 a 0.7470; contraste de bandas con R² 0.44–0.85 según variable. Los contrastes geográficos aumentan el oráculo pero se predicen mal; como supervisión auxiliar sí mejoran la etapa 1.
- No recomiendo otra búsqueda de arquitecturas o estados definidos solamente por su oráculo. El problema ahora es la elección de una representación informativa **y** recuperable desde el GFS, estable ante la estación seca.
- Dos propuestas, en orden: VCS (estado de fondo de valle con geometría hidrológica y pooling suave) y PLS-State (estado latente supervisado por predictibilidad y reconstrucción). No son más terciles ni PCA ordinario.
- Preservar X2. Preparar una segunda final única y reproducible, preferiblemente A5 con bandas, contrastes auxiliares y B1 lineal mejorado, si la auditoría confirma su desempeño. No elegir una versión liviana sin medirla.
- Fecha de corte recomendada: lunes 30 de noviembre al final del día, martes 1 únicamente para reproducir/confirmar un candidato ya aprobado. El 2 de diciembre debe estar cerrado el motor de Qasa.

# A. Lectura científica

## A.1. Qué demuestra el nuevo resultado

El avance de P1LHT a X2 (0.52362 → 0.52609 CV, 0.52415 → 0.52518 público) demuestra que cambiar el estado intermedio aporta más que añadir capacidad a la red. La mejora total observada es +0.00247 CV y +0.00103 público. El rendimiento de las U-Net de bandas aisladas mejora con claridad; su contribución marginal al conjunto es menor por correlación de errores. La red con contrastes auxiliares también mejora la gran escala de 15 km (+0.0013). No se puede sumar la ganancia de piezas individuales para inferir la ganancia final.

La interpretación previa de que el fino estaba en su piso debe revisarse: el oráculo de bandas alcanza 0.7470 y el de bandas más contrastes 0.7778. El oráculo PCA de 196 componentes alcanza 0.8036. Estos números no son techos de predictibilidad; muestran cuánto puede reconstruir un operador con estados verdaderos que no tenemos en inferencia. La distancia oráculo→operativo es precisamente el problema a atacar.

Los fondos de valle concentran 40–41% del MSE de T, U y V de P1LHT pese a tener un tercio de píxeles. El exceso respecto al oráculo de 15 km sugiere que allí existe un problema adicional de representación/predicción de la escala intermedia. No demuestra que ese exceso sea recuperable. El diagnóstico corresponde a P1LHT, no X2: medir primero si sigue existiendo después de las bandas.

## A.2. Por qué disminuye el traslado al público

Tres hipótesis compatibles, no identificables por los scores agregados:

1. **Cambio condicional y de soporte.** Los mapeos lineales entrenados con WRF verdadero dependen más de relaciones espaciales locales relativamente estables; una red con tareas auxiliares aprende representaciones dependientes del régimen GFS de febrero–junio. En julio–agosto estas asociaciones pueden variar. A5 ya mostró gran ganancia CV y casi ninguna pública. La hipótesis es plausible, no prueba de causalidad.
2. **Selección repetida.** Las variantes se eligieron tras consultar los mismos 44 días. Incluso con semillas nuevas, la incertidumbre por selección de modelos no desaparece. El mayor número de decisiones sobre redes complejas puede aumentar el optimismo. El corte 3 dejó de ser una confirmación independiente.
3. **Ruido de evaluación y redundancia.** El público es una fracción desconocida del test. Mejoras de +0.0001–0.0009 pueden ser menores que la variabilidad pareada. Además, los pasos de la tabla no son independientes; X2 y P1BM2 no son necesariamente un camino acumulativo. Los cocientes de traslado con denominador pequeño (220%, 14%) son inestables, no parámetros físicos.

No concluiría que la complejidad neuronal causa una mala generalización únicamente por la tabla. El B1 lineal también puede sobreajustar si se introducen regímenes, como ya ocurrió.

## A.3. Distinguir ruido frente a estación sin nuevos envíos

Usar predicciones OOF de P1LHT, P1LHTB, P1LHTBM, P1BM2, X2 y de la versión única. Guardar errores cuadrados por día, hora, variable y zona; recalcular RMSE global de cada réplica, no promediar scores diarios. Congelar candidatos antes del análisis.

**Diagnóstico 1: simulación pareada de la partición.** Muestrear la fracción pública bajo tres hipótesis: filas aleatorias, timestamps completos y días completos. Para días, usar bloques de 1, 3 y 5 días, aproximadamente 10 días por réplica si ese es el tamaño supuesto. Si son filas, simular el mecanismo sobre índices OOF manteniendo idéntica selección para todos los modelos; no asumir independencia meteorológica para intervalos de incertidumbre. 4000 réplicas. Registrar diferencias simultáneas respecto a una referencia común y la frecuencia de una secuencia de ganancias tan atenuada como la observada. No usar ese resultado para ajustar pesos ni escoger hiperparámetros. El tamaño y mecanismo público no se conocen, por lo que esto es sensibilidad, no una prueba exacta sobre julio–agosto.

**Diagnóstico 2: dependencia de régimen.** Por día calcular diferencias pareadas de SSE normalizado, amplitud térmica, presión de vapor, rapidez, cinemáticos, distancia al soporte de entrenamiento. Estratificar por terciles previamente definidos. Usar regresión robusta muy pequeña con una variable por vez (o interacción preespecificada), bootstrap por bloques y leave-one-cut-out. No ajustar un nuevo gate de ensamble. Si las ganancias de redes caen sistemáticamente a medida que aumenta distancia al soporte y el lineal permanece estable, aumenta la evidencia de desplazamiento. Si no, no demuestra ausencia de cambio condicional.

**Diagnóstico 3: prueba prospectiva.** Reproducir dos periodos retrospectivos de horizonte 20–30 días, entrenando únicamente hasta el inicio. Usar modelos y reglas fijas. Escoger las fechas antes de ver resultados (por ejemplo, mayo y junio si la disponibilidad permite suficiente entrenamiento). No presentar esto como independiente de toda la selección histórica. A diferencia de la mezcla cross-fit con otros cortes, ajustar normalización, pesos de combinación, ruido B1 y estados latentes exclusivamente con datos previos al corte externo. Generar OOF interiores con purga igual a la ventana temporal máxima. Si la ganancia desaparece, priorizar una versión conservadora.

**Diagnóstico 4: desplazamiento no etiquetado.** Comparar distribución de los nuevos contrastes predichos, bandas y activaciones de las cabezas entre CV y test; usar distancia robusta a vecinos de train, percentiles y fracción fuera de rango por variable/hora/altura. Comparar desacuerdo entre semillas y representaciones. La ausencia de alarma no garantiza que el error sea pequeño. No emplear pseudoetiquetas ni calibrar contra el público.

Conclusión operativa: con los datos actuales no podemos distinguir definitivamente ambas explicaciones. Sí podemos eliminar candidatos frágiles y evitar confundir ruido con transferencia. El hecho de que el público actual esté cerca de 0.525 no autoriza a seleccionar por tanteo de submissions.

## A.4. Presupuesto del salto

Métrica S = 1 - (1/4) Σ RMSE_k/c_k, c = [25.360, 2.0652, 2.6776, 2.0876]. A partir de P1LHT, para una reducción proporcional q de todo el MSE, ΔS=(1-S)(1-sqrt(1-q)). Para X2, el objetivo CV análogo 0.530 exige +0.00391; equivale a reducir aproximadamente 1.64% de todo el MSE si la reducción es uniforme. Igualar en CV la brecha pública de +0.00482 requiere aproximadamente 2.02%. No se presupone que CV y público se trasladen uno a uno.

Como no tenemos el desglose de X2, usar provisionalmente las fracciones de P1LHT (RH/T/U/V grueso 0.70/0.55/0.49/0.50). Reducir solo 5% del MSE grueso de todas las variables aporta alrededor de +0.0065 en P1LHT. Reducir solo 6–7% del MSE fino de U/V aporta alrededor de +0.0046–0.0054. Recalcular con X2. Para U/V en tercil bajo (40–41% de MSE) una reducción de 8% del MSE de esa zona aportaría aproximadamente +0.0049, si todas las demás fuentes permanecen constantes. Este cálculo es contrafactual, no una predicción de la ganancia ni una licencia para cambiar la métrica.

# B. Dos propuestas para otro salto

## B1. VCS — Valley-Connected State: estado intermedio adaptado a la geometría de los fondos de valle

### Hipótesis

Las bandas de altura separan dos poblaciones con comportamiento meteorológico diferente, pero una división por mediana de elevación dentro de un bloque no distingue un fondo de valle real de una ladera baja, ni conserva la continuidad de un valle que atraviesa una frontera de bloque. El relieve absoluto y relativo no son equivalentes. Una representación basada en posición topográfica relativa y continuidad de la depresión puede capturar una parte de la circulación y del enfriamiento que se diluye en la banda baja.

No es repetir terciles o caras este/oeste: el estado se define mediante geometría de depresión/confinamiento multiescala, se mantiene pequeño y utiliza pesos continuos. No requiere datos externos ni una simulación hidrológica real. Tampoco pretende que el flujo atmosférico siga necesariamente el drenaje del terreno.

### Fase 0: comprobar dónde queda el error

En X2, medir exceso de MSE de U,V,T por posición topográfica relativa, DEM, hora y celda. Usar dos definiciones preespecificadas: tercil bajo absoluto (cortes 3223/4137 m) y cuantil local bajo de un índice relativo. Comparar X2 contra el oráculo de bandas, no únicamente contra el oráculo de 15 km. Analizar regiones conectadas y noches/tardes. Si la mejora de bandas ya eliminó el exceso de valle, abandonar VCS antes de entrenar.

### Construcción del estado

Sea z(p) el DEM de 3 km. Para cada píxel construir un indicador de depresión local d_r(p) = G_r*z(p) - z(p), con suavizado gaussiano de escala r=2 o 4 píxeles (6 o 12 km como sigma aproximada). Usar padding reflect y máscara válida; no extrapolar topografía más allá del dominio. Estimar una escala local robusta a partir de la dispersión de z dentro de la vecindad. El índice v(p)=d_r/(s_r+epsilon) distingue depresiones relativas; epsilon, por ejemplo 50 m, fijo y reportado. Como control físico, contrastar con el mínimo/mediana de vecindad y revisar mapas de v. No inferir redes de drenaje reales sin validación.

Dentro de cada bloque b de 5×5 construir pesos suaves a_b(p)=sigmoid((v(p)-m_b)/s), donde m_b es mediana local y s=0.5 como punto inicial; ajustar s solo para evitar masas degeneradas, sin mirar etiquetas. Si el relieve es casi plano, usar a=0.5 o dejar el contraste inactivo. Sea w_V=a y w_R=1-a. Estado de dos medias complementarias:

    C_V = sum(w_V*Y)/sum(w_V)
    C_R = sum(w_R*Y)/sum(w_R)
    C = (sum(w_V)*C_V + sum(w_R)*C_R)/25
    D_V = C_V - C_R

La media se conserva exactamente. En vez de añadir dos cabezas redundantes, predecir C existente y D_V. Mantener las bandas de altura actuales como control. Una alternativa de igual complejidad sustituye su contraste alta-baja por D_V, otra añade D_V como única cabeza. No correr una grilla grande de máscaras. Para evitar confusión con momentos x/y ya fallidos, el contraste se alinea con la geometría topográfica, no con coordenadas cardinales.

### Oráculo y predictibilidad

Para cada fold, usar el mismo ridge λ=100 y mapas por hora/antigüedad si son el control seleccionado. Ajustar transformaciones solo con train del fold. Comparar a igual número de estados y mismas filas:

- B1 bandas vigente.
- B1 C + D_V (sustitución, 196 estados por variable).
- B1 bandas + D_V (294 estados por variable, solamente si hay señal incremental).

Calcular score global, por variable, por hora, por valle y fuera del valle. La máscara del valle es estática y derivada solo del DEM. Evaluar R² de anomalías del contraste respecto a climatología de train por celda/hora; también RMSE físico y habilidad incremental sobre bandas, no solo R² total dominado por relieve. Si el contraste es casi combinación lineal de bandas, medir D_V residualizado respecto a ellas y abandonar si no hay señal incremental.

### Arquitectura y archivos

En `scripts/etapa1_fisica.py` crear `MALLAS_VALLE` con matrices de pooling fijo W_V,W_R; cada fila suma uno. La proyección desde GFS es W @ I_bilineal, análoga a MALLAS_BANDAS. La cabeza predice el contraste en unidades físicas sobre el contraste del GFS proyectado, con salida residual inicializada a cero; alternativamente predecir ambas medias y verificar la identidad de masa. Mantener la red A5/bm como control, ancho, lags, FiLM, ruido suave, AdamW y schedule existentes. En la variante de cabeza adicional, usar peso auxiliar inicial 0.2 respecto a la pérdida principal y normalizar D_V con escala robusta aprendida en train; usar piso de desviación. No excluir las otras variables ni las 00 UTC del aprendizaje. Preservar el experto 00 en la final.

En `scripts/diag_estados.py` añadir oráculos VCS. En `scripts/eval_bandas.py` medir el proxy de B1 lineal con estado predicho. En `scripts/eval_estados_final.py` incorporar la pieza al ensamble congelado con selección de pesos honesta. En `scripts/run_b1.py` solo si pasa la compuerta, construir campos de banda suave como canales adicionales; entrenar con estados verdaderos perturbados según la receta actual. Si se perturban C y D, mantener consistencia de medias y correlación entre errores; no usar valores WRF verdaderos en validación o test. Conservar primero la arquitectura y ruido de B1 para aislar el efecto del estado.

Pseudocódigo:

```python
# Entradas DEM y matrices de interpolación oficiales; sin etiquetas.
d = gaussian_filter(dem, sigma=2, mode='reflect') - dem
v = d / (local_robust_scale(dem, radius=4) + 50.)
Wv, Wr, mass = build_complementary_pooling(v, blocks=5, softness=0.5)
assert np.allclose(Wv.sum(1), 1)
assert np.allclose(Wr.sum(1), 1)
# Verificar que mass*Wv+(1-mass)*Wr reproduce el pooling de 5x5.
# Targets de entrenamiento:
c = pool5(y)
dv = Wv @ y_flat - Wr @ y_flat
# Red existente + cabeza pequeña:
c_hat, bands_hat, dv_hat = stage1(x)
loss = loss_control(c_hat, bands_hat) + 0.2 * loss_std(dv_hat, dv)
# B1 perfect prognosis: fit con C, bandas y dv verdaderos en train.
# Inferencia OOF: usar únicamente C_hat, bands_hat, dv_hat.
```

### Compuertas y costo

| Compuerta | Requisito | Costo estimado |
|---|---|---|
| V0 | Exceso de error de valle persiste en X2 y no es solo sesgo estático | CPU, 20–45 min |
| V1 | Oráculo incremental ≥0.008 sobre bandas, sin pérdida importante fuera del valle | CPU, 10–30 min |
| V2 | Contraste residual con habilidad OOF positiva; B1 lineal predicho +0.0015 o más sobre su control y ≥2/3 cortes, ninguno <−0.001 | 0.2–0.6 GPU-h A10 |
| V3 | Confirmación con 5 semillas nuevas y proxy marginal ≥0.001, mejora en corte tardío | 0.4–1.0 GPU-h |
| V4 | B1 completo mejora X2 ≥0.0015 con IC90 positivo y no deteriora robustez seca | 1.0–2.5 GPU-h |

Total cribado 0.2–0.6 GPU-h (~US$0.22–0.66); total si continúa 1.6–4.1 GPU-h (~US$1.76–4.51), suponiendo US$1.1/h y sin cobros adicionales. Ganancia final plausible si funciona +0.0008 a +0.0030; escenario excepcional +0.004–0.005. Antes de medir no hay base para una estimación calibrada de probabilidad. Mi juicio: éxito modesto más probable que un salto completo a 0.53; probabilidad subjetiva de +0.003 sobre X2 del orden de 5–15%. No confundir estos rangos con intervalos de confianza.

Riesgos: geometría del valle demasiado fina para GFS, contraste correlacionado con bandas, máscaras degeneradas, aumento de ruido en estados pequeños, cambio de estabilidad térmica seca. Mantener pesos suaves, misma arquitectura, prueba por estación y protección de 00. Si solo mejora como auxiliar, no desplegar la cabeza como entrada a B1: evaluar el aporte auxiliar una vez y cerrar. No añadir terciles/laderas de nuevo.

## B2. PLS-State — estado latente que privilegia predictibilidad y utilidad de reconstrucción

### Hipótesis

La PCA WRF ofrece un oráculo de 0.8036 con 196 componentes, pero el orden de varianza no ordena la capacidad de inferir esos modos desde GFS. Los contrastes x/y ilustran esto: son informativos si se conocen, pero no se predicen bien. Proponemos construir un estado complementario a bandas seleccionando un subespacio por la capacidad de predecirlo desde las entradas oficiales y por la reducción de error que aporta a 3 km. Es un estado aprendido supervisado, no más canales físicos, no un RRR global directo ni un FNO.

La idea estadística es aproximar el subespacio de la media condicional de los residuos que queda fuera del estado existente. Un modo de gran varianza que sea impredecible debe recibir peso nulo, mientras un modo de varianza moderada pero estable puede aportar. La parte crítica es seleccionar el subespacio con datos interiores, no con OOF externos que posteriormente evaluaremos.

### Definición del espacio residual

Sea Y estandarizado por c_k (o por variable y luego aplicar pesos oficiales) y P el operador de bandas duras existentes, con filas disjuntas. Sea A el operador que replica las medias de banda a sus píxeles. Q=I-AP es una proyección ortogonal con pesos uniformes de píxel. R=QY. Así los modos adicionales no duplican las medias de banda. Verificar P Q=0 numéricamente. Si usan máscaras suaves VCS, no reutilizar esta fórmula sin construir el proyector general P^T(PP^T)^+P; para este experimento conservar bandas duras de X2.

Dentro de cada fold construir una base B de candidatos sobre R de entrenamiento. Para limitar dimensionalidad, usar PCA residual por variable de rango 32–64, o una base de patches de valle; fijar una sola opción inicial (PCA residual). Nunca usar el PCA global de todas las fechas. El modo j tiene coeficiente a_j=B_j^T R. El subespacio tiene interpretación: patrones que las bandas no expresan.

### Selección por predictibilidad (no filtro lineal excluyente)

Usar representaciones latentes de etapa 1 A5/bm ya existentes. Extraer activaciones antes de las cabezas, con el encoder ajustado exclusivamente en el historial de cada fold interior. Pooling espacial a la huella WRF y reducción moderada de canales. Como las coordenadas de las activaciones pueden cambiar entre semillas o modelos reentrenados, **no mezclar directamente embeddings de encoders independientes**: entrenar y aplicar una cabeza por encoder congelado, o usar características físicas compartidas e invariantes como control.

Para cada fold externo, dividir su train en dos o tres bloques prospectivos interiores. En cada uno estimar una cabeza no lineal pequeña que prediga 32–64 coeficientes, y comparar con ridge/PLS como referencia, nunca como veto automático (el error previo de Terra fue vetar no linealidad por falta de señal lineal). Para poder comparar modos entre periodos, ajustar B en un periodo de anclaje anterior a todos los bloques interiores; fijar signos y orden. Tras elegir la dimensión y la regularización, se puede reajustar la base en todo el train externo y entrenar la cabeza correspondiente, sin comparar identidades de modos rotadas de forma ingenua.

Medir por modo el riesgo pareado en el espacio ortogonal. Si el baseline es climatología, ganancia estimada E[a²-(a-â)²]. Mejor: usar el residuo que queda tras proyectar la predicción final X2, es decir e_j = B_j^T Q(Y - X2). Para esto se necesitan OOF interiores de X2; no entrenar sobre residuos in-sample. Si ese costo es excesivo, primero usar residual de B1 lineal construido con las etapas 1 OOF interiores, y comprobar el aporte marginal a X2 en el fold externo. El propósito de la aproximación es cribado, no certificar la ganancia de X2.

### Diseño del estado supervisado

Una variante barata construye un subespacio de rango reducido de los modos **predichos** en bloques interiores. Sea A_pred la matriz de coeficientes predichos OOF, con unidades normalizadas. Su SVD identifica combinaciones recuperables. Elegir K=8 o 16 de manera preespecificada, no optimizar cientos de modos. Otra formulación es PLS o regresión de rango reducido regularizada sobre características X y coeficientes R. La solución lineal es solo control; la cabeza neuronal puede representar relaciones no lineales.

Una vez seleccionado el estado, entrenar una cabeza sobre encoder congelado (MLP 64–128 unidades, dropout 0.3, AdamW lr 1e-3, wd 0.01, 20–30 épocas, salida cero si se aprende residuo). Inicialmente no reentrenar el tronco. Salida de 8–16 coeficientes por variable o 16 conjuntos multivariados. Usar pérdidas en unidades de métrica, más penalización suave de magnitudes. Comparar con una cabeza igual que prediga modos PCA ordenados por varianza. Este control separa utilidad de la selección de utilidad de simplemente añadir una cabeza.

### Integración

Opción mínima: corrección residual directa, 

    Y_new = X2 + γ Q B a_hat

con γ por variable no negativo, contraído hacia 0 y ajustado solo con OOF interiores. Si se predicen coeficientes del estado residual R y no del error X2, usar

    Y_new = X2 + γ Q B (a_hat - B^T Q X2)

para no duplicar la componente que X2 ya predice. No usar ambas fórmulas indistintamente. Preservar 00 UTC; la corrección debe ser nula a esa hora en el experimento inicial. El campo de corrección queda dentro del subespacio de detalle fino, por lo que no borra las ganancias gruesas. Si se recorta RH después de corregir, la proyección deja de ser exactamente conservativa; medir el score final con el clipping real y verificar desviación de medias. Primero trabajar U,V,T o dejar RH como control sin corrección.

Opción posterior, solo si la mínima funciona: entregar los coeficientes y las bandas como estado a B1 lineal perfect prognosis. No entrenar una U-Net adicional hasta que el aporte lineal/directo sea demostrable.

### Implementación propuesta

- `scripts/diag_estados.py`: base PCA residual, energía por modo, oráculo de corrección sobre X2. No confundir este oráculo retrospectivo con una entrada permitida.
- `scripts/etapa1_fisica.py`: exportar activaciones por encoder y añadir cabeza opcional `predictable_state`. Los pesos y bases deben serializarse junto a normalizadores.
- Nuevo `scripts/diag_predictable_state.py`: ajustar bases y cabezas interiores, medir habilidad por modo, fijar rango, registrar datos excluidos, calcular costo.
- Nuevo `scripts/eval_predictable_state.py`: reconstruir campos, optimizar γ exclusivamente con OOF interiores, comparar contra X2 y contra la versión única. Usar utilidades de `eval_estados_final.py` y `eval_bndu.py` existentes, tras comprobar sus interfaces.
- `scripts/run_b1.py`: únicamente si la corrección muestra ventaja, habilitar estado latente como canal; no necesario para el primer experimento.

```python
# Para cada fold externo, datos anteriores a validación únicamente.
# Q es proyección ortogonal del complemento de bandas.
B = fit_pca(Q(Y_anchor / c), rank=48)  # base anclada al periodo inicial
# Cross-fitting interior: entrenar predictor en cada pasado, predecir bloque siguiente.
# target: coeficientes residuales de Y, o del error de la referencia OOF.
# Nunca calcular el error de referencia con predicción in-sample.
a_oof = predict_coefficients_forward_only(B, inner_folds)
# Selección de combinaciones recuperables, con K fijo.
V = fit_svd_subspace(a_oof, rank=8)
# Reentrenar cabeza y aplicar a validación externa, sin consultar sus etiquetas.
a_hat = model(X_val) @ V.T
correction = Q(B @ a_hat.T).T * c
pred = baseline + gamma_inner * correction  # solo si target fue error de baseline
```

El pseudocódigo es conceptual: implementar dimensiones por variable y batch, aplicar c correctamente, y comprobar ortogonalidad en unidades físicas. Si el objetivo es estado Y, usar la resta indicada arriba.

### Compuertas

| Fase | Requisito | Costo |
|---|---|---|
| L0 | Oráculo incremental de 8–16 modos ≥0.008 de score sobre X2; si no, no tiene suficiente margen | CPU |
| L1 | Habilidad interior positiva de varios modos y mejora de proxy ≥0.001; no basta correlación alta | 0.3–0.8 GPU-h |
| L2 | Corrección marginal en fold externo ≥0.0015, ≥2/3 cortes, corte 3 ≥0 y sin daño notable en valle | 0.5–1.5 GPU-h |
| L3 | Confirmación semilla nueva y bootstrap por bloques, mejora final ≥0.002, estrés seco favorable | 0.8–2.0 GPU-h |

Total 1.6–4.3 GPU-h (~US$1.76–4.73) si pasan las compuertas, siempre que puedan reutilizar OOF/encoders. Si necesitan regenerar X2 completo en muchos cortes interiores, costo adicional de varias GPU-h; medir una corrida piloto y fijar techo de 6 GPU-h antes de expandir. El proxy lineal reduce ese costo pero no sustituye evaluación completa. Ganancia plausible condicional +0.001 a +0.004; excepcional +0.005. Probabilidad subjetiva de +0.003 sobre X2: 5–15%, no calibrada. Si el modo es impredecible, terminar sin intentar compensar con redes mayores.

### Riesgos y diferencias con trabajos descartados

- RRR histórico predijo el campo completo desde PCs GFS; aquí la representación residual es complementaria a bandas y se selecciona por predictibilidad, con encoder no lineal existente.
- PCA con K=196 solo mostró un oráculo; no justifica elegir esos modos. Selección supervisada y pruebas exteriores son el mecanismo nuevo.
- MWR x/y falló como entrada porque no era recuperable. Aquí los modos no se eligen por geometría arbitraria ni por energía solamente.
- El pequeño número de días permite sobreajuste aun con 8 modos. Evitar gate dinámico, pesos por hora/modo y búsqueda amplia. Las bases pueden cambiar con estación: medir estabilidad de subespacios mediante ángulos principales y la habilidad OOF en corte 3.
- Los errores finos pueden estar dominados por incertidumbre condicional. No amplificar varianza artificialmente, ni reconstruir campos visualmente realistas con GAN/difusión para optimizar RMSE.

# C. Finales y producto

## C.1. Selección de dos submissions

Candidatas: X2 (0.52609 CV, 0.52518 público), P1LHTB (0.52434 CV, 0.52479 público) y mejor versión única (~0.5275 CV, público no reportado). No inferir su valor público. Prioridad provisional: **X2 + versión única confirmada**, si esta última se integra en Qasa y tiene estabilidad seca suficiente. P1LHTB es reserva conservadora si la versión única muestra fragilidad o no se puede reproducir. Su traslado histórico limpio no demuestra que sea superior en el privado.

Calcular bootstrap pareado de score máximo para cada pareja con bloques de 1/3/5 días y horizonte privado hipotético de 23 días. Para cada réplica calcular scores globales y valor E[max(Sa,Sb)] - E[Sa], donde a es referencia fijada. Reportar incertidumbre de esta estimación; el máximo en CV no reproduce necesariamente la selección privada. Usar escenarios de estrés: penalización diferencial de redes complejas, días secos, desplazamiento de medias; no centrar o ajustar la predicción por los resultados públicos. No diseñar pesos para explotar el leaderboard. Si las parejas tienen valor casi indistinguible, decidir por reproducibilidad y costo de integración. No es obligatorio que la segunda final sea radicalmente distinta si su desempeño es inferior.

## C.2. Versión operativa para Qasa

La app sigue en A'. No puede quedarse ahí si A' no es una de las dos finales y las reglas exigen el mismo modelo. Congelar una versión única, exacta y reproducible. Mi candidato inicial es la rama A5/bm con la etapa 1 de bandas, el B1 lineal de bandas por hora/antigüedad y la pieza lineal temporal; preservar Init00 y evaluar incluir una U-Net de bandas por escala. Esto es una propuesta de ablación, no un modelo ya medido. La rama única completa (~0.5275) debe ser el control.

Orden de simplificación (una ablación por vez):
1. Conservar la normalización A5, los 6 canales locales, canales globales restantes y las matrices de bandas/contrastes. El ruido suave es solo entrenamiento. No recalcular estadísticas de train en la app con el día actual.
2. Conservar etapa 1 base + rama física con estados y supervisión auxiliar; las cabezas auxiliares que no consumen B1 pueden eliminarse de inferencia si no cambian el tronco ni las salidas consumidas. No eliminar la etapa 1 base sin medir.
3. Conservar B1 lineal de bandas por hora, antigüedad y pieza temporal t±3; son baratos y demostraron buena transferencia. No sustituirlos por una variante aproximada.
4. Conservar especialista Init00 con pesos exactos.
5. Medir ablación de las redes antiguas sin bandas, luego reducción de semillas de las U-Net con bandas y, finalmente, una sola escala. No destilar ni cuantizar si altera el modelo de la submission, salvo que se genere y seleccione esa submission exacta.

Compuerta de producto: pérdida CV respecto a versión única completa ≤0.001 (idealmente ≤0.0005), ningún corte empeora >0.002, recalibración de heladas satisfactoria, prueba con GFS Open-Meteo real, latencia y memoria medidas en CPU. Si falla, ejecutar la versión completa; 14 s previos son referencia, no garantía de rendimiento de X2. Medir tiempos p50/p95 para 108h, RSS, carga fría y disponibilidad de datos. La reducción de tamaño no es un fin en sí mismo: el producto vale 65% de preselección y requiere utilidad, no solo velocidad.

## C.3. Reproducibilidad

Serializar pesos float32/64 según implementación, normalizadores por celda/hora, matrices P/A, bandas, mapas ridge por hora, coeficientes por antigüedad, orden de features, ensemble y reglas de 00. Registrar hashes SHA256, versión de código y datos. Crear manifest de las dos submissions con hash del motor y de archivos. Ejecutar el mismo entrypoint de inferencia Kaggle y Qasa; comprobar equivalencia numérica y, si procede, byte a byte de CSV con formato idéntico. Auditar fechas, lag faltante, orden norte/sur, U/V, Kelvin/Celsius, RH, ventanas t±3 en extremos de pronóstico. No usar SENAMHI en el entrenamiento Kaggle; validación/calibración del producto separada conforme a bases. Qasa estima heladas reales: la concordancia con WRF no equivale a verdad observacional. Recalibrar después de congelar la final.

# D. Respuestas directas

**1. ¿Fable B.3 (base de 3 km con canales físicos)?** Baja prioridad. Fuera de 00, la base pesa poco directamente, pero contribuye a L̂ y podría aportar una representación diferente. Como ya se incorporaron física y bandas en la etapa 1, no sabemos si queda diversidad útil. Solo realizaría una prueba pequeña si VCS/PLS-State fallan temprano y hay cómputo sobrante: un único modelo base con física y ruido suave, mismas semillas y folds; medir primero su gran escala combinada con la etapa 1 actual y el proxy lineal. Si Δ proxy <0.001 o falla corte 3, detener. No dedicaría 3–5 dólares a reentrenar toda la familia por anticipado. No es una tercera propuesta principal.

**2. ¿Cerrar el lunes 30 o martes 1?** Lunes 30 por la noche. Martes 1 reservar para reproducir un ganador ya aprobado, construir la versión operativa, generar las dos submissions y congelar pesos. Desde el 2 dedicar a Qasa, calibración y reproducibilidad. No extender búsquedas simplemente porque quedan 10 envíos diarios. Si aparece una mejora material aprobada el lunes, integrarla el martes; si no, cerrar con X2 y la segunda final reproducible.

# E. Protocolo compartido y calendario

**Antes de entrenar:** fijar X2 y rama única exacta, recuperar OOF, verificar que las comparaciones usan las mismas 351 horas, unidades y máscaras. Recalcular el presupuesto de error X2 por escala y valle. Ejecutar V0/V1 y L0 en CPU en paralelo. Selección por ganancia marginal, no score de la pieza aislada. Rechazar cualquier propuesta sin hipótesis y control pareado.

**Sábado 28 tarde / domingo 29:** VCS cribado; PLS-State oráculos y una cabeza interior. Usar 3 semillas pareadas para cribado, no volver a explorar las decenas de configuraciones ya descartadas. Confirmar solo candidatos que superen la compuerta con 5 semillas nuevas. Las semillas no crean días independientes. Evitar elegir una variante por una mejora de 0.0002.

**Lunes 30:** máximo una integración completa por propuesta aprobada, con métricas globales, corte tardío, estrés seco y bootstrap pareado. Aceptar sustitución de X2 solo si mejora de forma material, idealmente ≥0.003; una mejora de 0.0015–0.002 puede justificar pieza o candidata únicamente si supera criterios de robustez y no amenaza producto. No modificar la regla por un score público favorable. Para aspirar a 0.53, se requieren varias ganancias complementarias o una mejora estructural excepcional; no sumar rangos optimistas como si fueran independientes.

**Martes 1:** reproducir dos finales desde pesos, terminar motor Qasa, medir latencia, congelar manifest. Fecha límite interna. El cierre Kaggle es el 8 de diciembre a las 23:59 Lima según el equipo.

**Presupuesto:** cribado de ambas propuestas ~0.5–1.4 GPU-h, ~US$0.55–1.54; confirmación completa de ambas ~3.2–8.4 GPU-h, ~US$3.52–9.24, sin regeneración costosa de OOF completos ni almacenamiento/CPU. No son cotizaciones. El cómputo paralelo reduce tiempo de reloj, no GPU-h. Medir facturación real de cada etapa. Si hay que regenerar OOF completos, autorizar explícitamente el costo adicional antes de continuar.

## E.1. Registro mínimo por corrida

```yaml
experiment_id: VCS_or_PLS_STATE
baseline: X2_exact_hash
outer_fold: 1
inner_folds: []
train_end: YYYY-MM-DD
validation_dates: []
seed: 0
state_definition_hash: null
normalizer_hash: null
model_hash: null
score_coarse_15: null
score_coarse_21: null
score_oracle: null
score_linear_proxy: null
score_final: null
delta_vs_X2: null
rmse_by_variable: []
mse_by_scale_height_hour: []
bootstrap_ci90_block_1_3_5: []
stress_dry_delta: null
gpu_hours: null
cost_actual_usd: null
gate: pending
reason: null
```

# F. Lo que no haría de nuevo

- Más semillas: 12 no sumaron en U-Net de bandas; 16 tampoco en física.
- FNO, más contexto diario, transporte semi-Lagrangiano, Helmholtz, Okubo-Weiss: evidencia negativa previa.
- U-Net B1 temporal con t±3 tal como se ejecutó, o expansión t±6: evidencia negativa. No asumir que otra versión mayor resuelve el problema.
- TAS-L con la misma pérdida y decoder congelado: aporte nulo.
- Añadir terciles, laderas o contrastes x/y directamente al B1 sin prueba de predictibilidad: ya falló.
- Stacking por región/hora, Wiener, calibración por modo, pesos adversariales, antigüedad en redes, adaptación móvil de humedad: evidencia negativa o inestable.
- Penalizar dispersión para forzar varianza de WRF, aplicar GAN o generar detalle estocástico para RMSE: no corresponde al objetivo determinista.
- Modelo fundacional externo de última hora: elegibilidad de pesos no confirmada; canales y escalas incompatibles, integración costosa. No abrir esa línea en estos cuatro días.
- Optimizar sobre el público, ajustar calibración a sus diferencias o tratar cada submission como observación independiente.

# G. Instrucción para Claude Code / Codex

Inspecciona el repositorio real y verifica interfaces y shapes antes de modificar. No sobrescribas X2 ni sus pesos. Crea scripts de diagnóstico independientes. Ejecuta primero oráculos VCS y PLS-State con los folds existentes y proyecciones verificadas por tests. Documenta cada compuerta con score global y por corte, error por variable y zona. No uses etiquetas de validación para elegir base, escalas, γ, normalización o pesos de ensamble dentro del fold. No inventes predicciones OOF; si faltan, genéralas con un protocolo interior prospectivo o declara que el experimento no puede validarse. No uses fuentes externas. Si el presupuesto o el tiempo no permiten evaluación honesta, detén la línea. Entrega logs, hashes, predicciones OOF, costo real y decisión explícita de continuar/detener. No hagas submissions automáticamente.

## Conclusión

Las bandas han demostrado que enriquecer el estado intermedio sí importa. La siguiente pregunta es qué parte del estado faltante puede estimarse realmente. VCS aprovecha el exceso de error de valle mediante una geometría distinta; PLS-State aprende un subespacio complementario seleccionado por habilidad de predicción. Ambas pueden fallar por falta de información. No existe evidencia que garantice 0.53. Si las compuertas fallan, congelar sin buscar otra familia por desesperación. La mejora más valiosa para el concurso completo puede ser integrar una de las finales sólidas en Qasa y demostrar su utilidad real.
