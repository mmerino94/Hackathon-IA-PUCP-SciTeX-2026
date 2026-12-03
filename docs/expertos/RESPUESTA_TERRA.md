# SciTeX — Respuesta técnica del Experto C y plan de cierre experimental

**Corte de información:** 26 de noviembre de 2026. **Fuente:** `RESPUESTA_EXPERTOS_26NOV.md`, contrastada con `CONTEXTO_PARA_EXPERTO.md` y el plan maestro post-B1. Se trata de recomendaciones de investigación, no de resultados nuevos ni de una garantía de mejora. No se inspeccionó el código ni los NPZ/OOF originales. No se incorpora información externa al entrenamiento. Presupuesto experimental propuesto: hasta US$10 en 1–2 días; congelamiento comunicado por el equipo: 3–4 de diciembre; cierre: 8 de diciembre a las 23:59 Lima.

## 1. Revisión crítica de mis recomendaciones

La etapa 1 profunda confirmó que el objetivo de entrenamiento, no la complejidad de una arquitectura, podía desbloquear una mejora. B2 por bloques fue neutro/negativo, FFDNet aportó marginalmente en CV y no se transfirió, y el cribado lineal habría sido demasiado restrictivo. Retiro ese cribado como condición necesaria: un predictor lineal débil no descarta señal no lineal o interacciones espacio-temporales. No recomiendo volver a buscar cientos de variantes de B1.

| Referencia | CV | Público |
|---|---:|---:|
| Modelo previo del producto | 0.5131 | 0.51542 |
| A', actual producto | 0.5179 | 0.51938 |
| B', base alternativa | 0.5165 | 0.51937 |

El equipo reporta +0.0049 frente a su versión anterior del producto, IC90% [0.0032, 0.0066], DM p=0.0004 y mejora en los tres cortes. La diferencia de cifras redondeadas es +0.0048. El incremento público de A' frente a la versión previa del producto es 0.00396; frente al máximo público anterior de 0.51599 es 0.00339. El incremento grueso de 15 km fue 0.0116. La ventaja pública sobre el segundo es 0.01071 al corte del documento. Ninguna de estas cifras es una verificación independiente del ranking.

## 2. Pregunta 1: ¿es predecible V de la tarde?

No puede identificarse el error de Bayes a partir del R² de un único predictor. La evolución del WRF depende de estados verticales, suelo, parametrizaciones y condiciones de frontera que no están disponibles. La deriva no observada es plausible, pero no se ha cuantificado su fracción irreducible. No buscar datos prohibidos. El único camino es extraer información adicional de la secuencia GFS ya autorizada y del DEM.

### 2.1. Interpretación correcta del D2

Con anomalías centradas y la misma ponderación de observaciones, sea r=Var(pred)/Var(real), b=Cov(real,pred)/Var(pred). Entonces corr²=b²r y R² predictivo (1−SSE/SST) = 2br−r si no hay sesgo medio. A las 21 UTC, V tiene b=0.79 y r=0.37, así corr²≈0.231 y R² predictivo≈0.215. Los valores son aproximados y compatibles con la tabla redondeada. Confirmar en código qué definición se usa, si hay sesgos medios y cómo se agregan celdas/horas. No intercambiar ambas métricas. El score Kaggle usa RMSE global en unidades originales, no R² de anomalías.

Un estimador de esperanza condicional puede tener varianza muy inferior a la del target; por la ley de varianza total Var(Y)=Var(E[Y|X])+E[Var(Y|X)]. No obligar a la predicción a reproducir la varianza del WRF. Con pendiente menor que 1, una ampliación de anomalías puede empeorar aun en el conjunto de ajuste; el resultado negativo de recalibración es coherente con esta advertencia. La afirmación de que una recta no puede subir el R² es cierta para corr², no para 1−SSE/SST. El período 09–21 UTC corresponde a 04–16 h de Perú, no exclusivamente tarde. Analizar 15,18,21 UTC (10,13,16 h) y madrugada por separado para diagnóstico, sin ajustar decenas de pesos por horario.

### 2.2. Hipótesis prioritarias de señal no extraída

- Estado compartido de la corrida: amplitud/fase del ciclo diario de V, transición nocturna-diurna, acoplamiento U/V.
- Diferencia de temperatura valle–entorno y de humedad absoluta aproximada; evolución horaria de T, RH y viento. Pueden actuar como proxies imperfectos de calentamiento, estratificación o circulación local.
- Forzamiento acumulado: historia de 12–48 h de GFS, calentamiento/enfriamiento previo, circulación aguas arriba. No se observan el suelo ni la estabilidad vertical verdadera.
- Patrón regional y propagación: gradientes y rotaciones de viento en el dominio GFS completo, diferencias entre bandas geográficas; las fronteras del WRF son importantes.
- Coherencia temporal de las correcciones: distinguir un sesgo del día, fase de un ciclo y cambios de intensidad, en vez de tratar cada hora como independiente.

Diagnóstico CPU previo: conservar el OOF de A' por corte y variable; descomponer V grueso residual en media diaria, armónicos de 24/12 h y componente transitoria, usando máscaras de disponibilidad. Ajustar EOF/normalizaciones solo dentro del train de cada corte. Comparar magnitudes de estos componentes y cuánto mejoraría el score con un oráculo que sustituya cada uno por su valor real, exclusivamente como diagnóstico. Un oráculo grande señala oportunidad, no demuestra predictibilidad. Un modelo lineal puede aportar una referencia, pero nunca descartar por sí solo un TCN.

## 3. Pregunta 2: prioridad de experimentos

Orden: (a) trayectoria diaria; después (c) especialista vectorial de viento; luego (b) fusión aprendida si hay OOF interno adecuado. Las transformaciones termodinámicas constituyen una ablación barata dentro de (a) o (c), no una garantía. Proteger la app y no sustituir A' antes de demostrar una mejora.

### E1 — DailyCoarseNet: contexto diario compartido, prioridad máxima

**Hipótesis:** el éxito de CoarseNet proviene de predecir un objetivo más limpio; la trayectoria conjunta añade una representación diaria, no meramente más lags. La red actual ya recibe 11 lags y GFS00, por lo que una comparación debe controlar el contexto de entrada y el cómputo.

- Entrada por día UTC: GFS [B,24,4,17,13] con máscaras de disponibilidad, tiempo desde 00 y contexto anterior opcional; evitar completar huecos cruzando timestamps de forma incorrecta. Usar GFS futuro permitido, nunca WRF futuro como entrada.
- Encoder espacial compartido por hora: Conv 3×3, 32–64 canales, 2–3 bloques residuales. TCN temporal no causal, dilataciones 1,2,4,8, kernel 3, padding/máscara coherente. Puede factorizar convolución temporal y espacial. GroupNorm/normalización entrenada en train; dropout 0.25–0.4 y ruido de entrada moderado (0.1–0.3, según escala de estandarización existente).
- Pooling temporal enmascarado para contexto compartido diario, conservando también features de cada hora. Añadir FiLM por hora y estado diario al tronco existente como variante económica.
- Usar matrices de proyección M5 y M7 existentes, verificadas con latitud invertida y tests sintéticos. Cabezas de salida [B,24,4,14,7] y [B,24,4,10,5]; residuo sobre el GFS interpolado o sobre una referencia de anomalía horaria aprendida solo en train. La versión inicial conserva el skip y la receta probada. Las 00 UTC siguen cubiertas por init00 en el ensamble final.
- Entrenar sobre todas las horas con etiquetas disponibles; en inferencia/validación evaluar las ocho oficiales. Comparar peso uniforme y, si hay evidencia, énfasis leve en horas evaluadas (la variante anterior no sumó en la U-Net fina, no asumir que se repetirá). No eliminar horas no evaluadas si ofrecen supervisión útil.
- Loss: media de las dos escalas de la métrica normalizada (en unidades físicas). Controlar agregación de batch diario; un RMSE por minibatch no coincide exactamente con el RMSE global. Mantener la loss actual inicialmente para atribuir diferencias a arquitectura.
- AdamW/EMA/scheduler de referencia; batch de 2–8 días según memoria, acumulación de gradientes opcional. Ajustar número de actualizaciones y presupuesto frente al control, no comparar solo épocas (batch de días cambia steps). Hacer una semilla y tres cortes; dos o tres semillas únicamente si hay señal. Solo ~123 días disponibles, no 2935 trayectorias independientes.

**Ablaciones predefinidas:**
1. E1-control: reproducir CoarseNet actual con la misma semilla, grillas y split.
2. E1a: encoder actual + vector/mapa de contexto diario compartido; salidas por hora.
3. E1b: encoder diario + TCN; salidas conjuntas. Mantener mismo presupuesto aproximado.
4. E1c (solo si E1a/b prometen): decoder con componente diaria + armónicos + residual transitorio. Usar basis compartida y ortogonalizar con pesos/máscara si se desea una descomposición exacta. No imponer que toda trayectoria sea sinusoidal ni suavizar el resultado real.

**Objetivos alternativos, no variantes simultáneas:** predecir incremento respecto a 00 (baseline predicho, no etiqueta real) o incremento de corrección respecto a GFS de 00; supervisión auxiliar de diferencias horarias. Probar pérdida de niveles siempre dominante; el incremento por sí solo acumula error. No cruzar reinicio 23→00 con pérdidas de continuidad.

### E2 — Especialista U/V grueso, segunda prioridad

Reutilizar el tronco E1 o CoarseNet; salida conjunta U,V en dos escalas. Comparar pérdida oficial de U,V sola frente a multitarea con RH/T como regularización auxiliar. Mantener las otras dos predicciones de A' al ensamblar. Una versión no necesita reentrenar toda la app para cribar.

Representaciones propuestas: U,V directos (control), anomalías U,V de la climatología de celda-hora, y un contexto diario con fase/amplitud. Opcional: matriz local residual 2×2 que actúe sobre el viento GFS, con identidad inicial y amplitud regularizada. No repetir el especialista orientado al valle que ya fue negativo. La pérdida debe evaluar U,V originales con sus denominadores respectivos; velocidad/dirección solo auxiliares, excluir dirección en calmas y no imponer divergencia cero en flujo superficial. Evitar aumentar varianza por estética.

### E3 — Termodinámica, ablación barata

No hay presión observada. Calcular presión de vapor e=RH/100·es(T), log(e+ε), VPD=es(T)−e y punto de rocío con convención documentada, RH=0 tratada con epsilon. No confundir presión de vapor con humedad específica q=0.622e/(p−0.378e), ni temperatura potencial θ=T(p0/p)^(Rd/cp). Si se usa presión de atmósfera estándar derivada del DEM, marcar q*, θ* como proxies; estimar altitud de la grilla GFS con cuidado y no extrapolar DEM fuera de su cobertura. No incorporar campos externos. Probar añadir e/VPD y tendencias como entradas, no reemplazar RH/T de inmediato. Alternativa cabeza termodinámica que reconstruya RH y T, optimizada en unidades oficiales. No asegurar ganancia +0.002–0.004 sin medir.

### E4 — Fusión aprendida, tercera prioridad

No entrenar un selector espacial libre con solo ~44 días OOF ni usar predicciones in-sample como si fueran honestas. Preferir inner forward OOF: para cada corte externo, entrenar base solo con su pasado interno y generar predicciones de bloques semanales posteriores; conservar todas las dependencias de preprocessing, MOS, selección de modelos y stacking. Si resulta demasiado caro, no ejecutar una red de fusión nueva. Una base barata puede servir de preentrenamiento, pero su error debe contrastarse con el ensamble real.

Probar α_v,h(x) = sigmoid(logit(α_v)+ε·g(x)), con g de dimensión pequeña, regularizado hacia cero, y sin pesos independientes por píxel. Comparar α global actual, un gate escalar por variable con 1–3 features predefinidas y únicamente después mapas suaves de baja dimensión. Separar Init00. El ruido tipo B1 es referencia, no reemplazo automático de OOF porque los errores de un ensamble dependen de X. Distillation de una base liviana puede ahorrar cómputo, pero no recuperar información ausente. En caso de ausencia de OOF genuino, cancelar E4.

## 4. Pregunta 3: Berkson por hora

Baja prioridad. La fórmula ensayada x=μ+λ(c−μ)+√λ·s·z mezcla variación del ciclo diario cuando μ y Var(c) se calculan sobre todas las horas. En un modelo gaussiano de error de Berkson C=Ĉ+E, E independiente de Ĉ, Var(Ĉ)=Var(C)−s² y Ĉ|C tiene media μ+λ(C−μ), varianza λs², con λ=1−s²/Var(C). Esto requiere esos supuestos, que pueden no cumplirse: errores condicionales, sesgos y cambios de dominio. λ fuera de [0,1] señala incompatibilidad/estimación inestable; no corregir ciegamente con clipping.

Si sobra presupuesto, una sola variante con μ(cell,h), varianza residual shrinkage entre horas y estimación de parámetros interna al train de cada corte; conservar ciclo diario explícito, comparación con gaussiano 2σ y misma etapa 1. Con los resultados de ruido/FFDNet no dedicar más de una prueba ni desplazar E1. Marginalización antitética y scheduled sampling son ideas pendientes, no descartadas, pero hoy tienen menor valor esperado que E1.

## 5. Pregunta 5: transferencia gruesa→fina

El 44% es el cociente local entre incrementos de dos scores calculados en resoluciones distintas. No es eficiencia física ni techo de B1: denominadores, promedios, correlación de errores y raíz cuadrada cambian. La contribución de una mejora de MSE grueso al score fino es dependiente de la variable, de la fracción gruesa del error y del MSE fino.

Para A' y V: RMSE/c=0.6598 y MSE grueso≈50.6% del total. Si todo lo demás se mantiene constante, +0.003 de score requiere −0.012 en RMSE/c de V (≈0.0251 m/s), o ≈3.6% del MSE total de V, equivalente a ≈7.1% de su MSE grueso. Es un objetivo contrafactual, no una predicción de mejora. Alcanzar 0.520 requiere +0.0021 de CV, pero la regla del equipo exige +0.003 para reemplazar A', es decir, 0.5209 como mínimo.

### E5 — Medir respuesta de B1 antes de reentrenar

- Guardar C_old, C_new, C_true, B1_old, B1_new por corte; verificar si el ruido de B1 se recalculó con el OOF interno de la nueva etapa 1, no solo si se reentrenó la red.
- Comparar 2×2 (decoder viejo/nuevo × entrada gruesa vieja/nueva), sin cambiar ensemble ni hora 00. Medir MSE grueso/fino, score final y errores por variable. Los cruces son diagnóstico fuera de muestra.
- Medir respuesta local de P·B1 a una interpolación C_old + a(C_new−C_old) para a=0,0.5,1. No elegir a con labels externos al train; identificar amortiguación sistemática.
- Si hay evidencia, probar una sola corrección global por variable: Y'=Y_B1 + A·β(C_new−P Y_B1), donde A expande bloque, β entre 0 y 1 regularizado hacia 0 y evaluado honestamente. No forzar P Y'=C_new sin comprobar: B1 puede corregir la gran escala usando GFS. B2 ya fue negativo; esto se limita al diagnóstico de respuesta ante la nueva etapa 1.
- Repetir ruido solo si la diferencia de errores gruesos es material. n efectivo 7–20 sugiere covarianza espacial de bajo rango; si se prueba, estimar shrinkage/EOF de errores en inner OOF, por variable y horas agrupadas, preservar correlación entre celdas y separar la media de ciclo diario. Comparar contra ruido iid actual. No insistir si no supera control.

## 6. Pregunta 4: las dos finales

Mantener A' obligatoriamente como candidato de referencia por CV y producto reproducible. B' es la segunda opción provisional: pública casi idéntica, CV menor en 0.0014. La correlación 0.996 entre residuos de píxel no es la correlación entre scores privados; calcular distribución pareada del diferencial con bloques de días (preferentemente 1,2,3,5 días), recalculando RMSE global cada vez. La selección por máximo privado es la regla reportada; verificar que siga vigente. No utilizar leaderboard público como objetivo de ajuste.

Comparar pares A'+B', A'+final-1 y A'+candidato E1 si existe. Estimar utilidad E[max(S_A,S_B)]−E[S_A], probabilidad de que el candidato supere A', cola de desempeño y sensibilidad al régimen seco. La fórmula normal del equipo supone diferencia gaussiana; contrastar con bootstrap empírico. Si el candidato tiene media inferior y poca diversidad de score, el valor marginal es muy pequeño. Una alternativa seca deliberadamente distinta solo merece plaza si evidencia retrospectiva o un mecanismo validado la respalda, no por diversidad arbitraria. No cambiar el motor de Qasa si la segunda final no es la que usa el producto.

## 7. Pregunta 6: riesgos del privado y auditorías de cierre

- **Shift:** repetir D6 sobre features/latentes de CoarseNet y sobre las correcciones, no solo rango marginal. Distancia a vecinos por día, percentiles, distribución de estados diarios y desglose de RH/T/U/V. Ausencia de alarma en desacuerdo no demuestra generalización ni ausencia de conditional shift. Estrés sobre días secos de train definidos por GFS sin etiquetas. No adaptar el modelo al test sin regla explícita y simulación retrospectiva.
- **Cronología:** el stacking que aprende con otros dos cortes puede usar etiquetas de fechas posteriores al corte evaluado; no es fuga directa de ese corte, pero no es forward-only. Los parámetros de ruido y todos los meta-modelos deben estimarse solo con el pasado interno para la auditoría estricta. Mantener un reporte paralelo con protocolo histórico para comparabilidad. El corte 3 se reutilizó y no constituye confirmación virgen. No prometer un p-valor confirmatorio tras selección repetida.
- **QP:** el NNLS con factor R y fila de penalización ρ=1000, normalizado al final, es una aproximación de penalización, no igualdad exacta garantizada. Verificar KKT y objetivo contra QP con restricciones explícitas; ya corrigieron SLSQP y el redondeo, no dedicar búsqueda adicional si concuerda.
- **Normalización de residual GFS:** anexo B dice que el skip GFS está estandarizado y la salida desestandarizada con estadísticas WRF. Verificar que ambos utilicen la misma referencia de salida para que el skip inicial equivalga exactamente al GFS físico. Si usan estadísticas distintas, no es necesariamente fallo del modelo entrenado, pero sí invalida la interpretación de inicialización residual. Auditar con cabeza cero y comparar unidades.
- **Datos:** lags por timestamps UTC, máscara de 281 h faltantes y 24 test, ninguna mezcla de WRF entre días/cortes. Verificar grillas, DEM, orden de CSV, clipping RH y float64 para sumas. Comparar predicción desde pesos vs notebook/CSV byte a byte o tolerancia predefinida.
- **Estadística:** bootstrap pareado en bloques de días con recalculación del score completo; reportar IC90 e IC95 de sensibilidad, no promediar scores diarios. Guardar todas las variantes para evitar selección informal. No aflojar umbrales a última hora.
- **Qasa:** verificar que la fuente GFS operativa, los ciclos, lags futuros y preprocesamiento corresponden al entrenamiento. Validar heladas contra estaciones solo en producto, separar estaciones/noches, recalibrar para la versión final real. No afirmar que WRF es verdad observacional. Mantener A' y su integración estable, 108 h/14 s CPU reportados. Producto vale 65 puntos de preselección y el Kaggle 35.

## 8. Plan ejecutable y presupuesto máximo propuesto

| Orden | Acción | Coste techo orientativo | Decisión |
|---|---|---:|---|
| 0 | Guardar A'/B', auditorías D2, unidades, máscaras, OOF y diagnóstico B1 2×2 | CPU / US$0 adicional si local | No modificar finales |
| 1 | E1a contexto diario + E1b TCN, cribado de una semilla, tres cortes, mismo control | US$4 | Conservar como máximo una variante por mérito grueso y diversidad |
| 2 | E2 especialista viento o E3 termodinámica, una variante predefinida | US$2 | Aporte genuino a U/V o generalización, no solo score de train |
| 3 | Confirmación de mejor candidato, más semillas si procede, B1 extremo a extremo | US$4 | Únicamente si supera cribado |
| 4 | Robustez privada y congelamiento | CPU | A' permanece si no hay mejora robusta |

Costes son límites propuestos, no tarifas verificadas. Si el control consume más, reducir experimentos. E4/E5 con reentrenos, Berkson, FNO y otros se posponen salvo evidencia diagnóstica y presupuesto restante. Se puede ejecutar E5 diagnóstico antes de GPU.

**Cribado grueso:** referencia contemporánea con mismos datos/semillas, no comparar 0.6384 de búsqueda contra 0.6394 de otra configuración sin reproducir. A modo de priorización, +0.0068 grueso daría +0.003 final si se repitiera la transferencia 44%; no exigir ese número como veto si hay ganancia específica de V o diversidad útil. No tratar la transferencia como constante.

**Aceptación final:** CV ≥0.5209 respecto a A'=0.5179 redondeado (usar valores sin redondear en código); IC90 de delta >0; corte 3 no peor que A' en más de 0.005; revisar estabilidad de todos los cortes, prueba seca y sensibilidad de bloques. Si no cumple, no subir y proteger app. Toda selección interna solo con train/cortes autorizados; no perseguir público. Registrar scores por variable/escala, por hora, diferencias por día, tiempo GPU, seeds y hash de pesos.

### Plantilla de registro

```yaml
experiment_id: E1a
hypothesis: contexto diario compartido mejora gran escala
baseline: A_prime
train_data: oficial_only
outer_split: rolling_origin
inner_oof: forward_only
seeds: [0]
coarse_15_cv: null
coarse_21_cv: null
coarse_uv_rmse: null
coarse_v_15_18_21_utc_rmse: null
final_cv: null
delta_final_cv: null
ci90_delta_block_bootstrap: null
fold_deltas: null
dry_stress_delta: null
cost_usd: null
accepted: null
notes: null
```

### Instrucción de continuidad para Claude Code/Codex

Leer esta respuesta, `RESPUESTA_EXPERTOS_26NOV.md`, `scripts/run_etapa1.py`, `src/hackathon/etapa1_red.py` y el código de validación. No modificar A', B' ni artefactos finales. Crear rama experimental. Reproducir control, verificar unidades y máscaras, medir D2 correctamente, generar E1a y E1b reutilizando las matrices M5/M7 y las convenciones de normalización de salida. Usar tres cortes y una semilla para cribado, guardar predicciones OOF, score y costes. Ejecutar E2/E3 solo dentro del presupuesto, y reentrenar B1 solo sobre el mejor candidato que justifique la prueba. No usar datos externos ni el leaderboard para elegir hiperparámetros. Reportar incluso resultados negativos. No inventar mejoras. Detenerse al agotar US$10 o al aproximarse el congelamiento. Mantener el motor y pesos de Qasa intactos hasta la decisión final.

## 9. Conclusión

El próximo salto, si existe, debería provenir de una estructura de trayectoria diaria, un estado latente compartido o una representación vectorial de viento que extraiga señal no explotada. No se ha demostrado que 0.5179 sea el techo informacional ni que 0.530 sea alcanzable. A' es una final competitiva y reproducible; no sacrificar el 65% del producto por mejoras marginales no verificadas. Las prioridades y presupuesto son propuestas de esta revisión, no acuerdos del equipo.
