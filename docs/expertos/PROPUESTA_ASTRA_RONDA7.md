# SciTeX · Propuesta Astra para la ronda 7

**Hackathon IA PUCP 2026 · Downscaling GFS → WRF de 3 km · 29 de noviembre de 2026, Lima**

**Decisión propuesta.** Dedicar la primera jornada a una familia de viento que prediga, desde el GFS, cuánto cambia el flujo entre laderas dentro de cada banda de altura y cuánto viento entra al bloque durante la tarde. Se puede probar con los campos WRF de entrenamiento, las predicciones fuera de muestra (OOF) y una regresión en CPU. Mantendría **W70T + 1.2 %RH** como primer finalista mientras se evalúa. Para el segundo cupo, probaría una corrección de humedad que use el GFS de julio–agosto únicamente si demuestra que anticipa los cambios de sesgo entre períodos.

El punto de partida es **0.52810 público** según el informe del equipo. La distancia a 0.53000 es **0.00190** en ese tablero. El score privado de partida es desconocido. Los resultados siguientes que se expresan como escenarios, probabilidades o presupuestos son estimaciones de planificación. El material disponible para esta propuesta fue el informe de ronda 7. Quedan por ejecutar las pruebas con los campos y predicciones del equipo.

## 1. Cuánto viento hay que recuperar

La métrica oficial primero acumula los errores cuadrados de cada variable sobre todas las filas, luego calcula su RMSE y finalmente promedia los cuatro RMSE normalizados. Con los valores de W70T en CV, U aporta 0.557 y V aporta 0.653 antes de dividir entre cuatro. Estos son tres escenarios con RH y T fijas.

| Cambio en RMSE respecto de W70T | Ganancia aproximada en el score global de CV |
|---|---:|
| Reducir U y V un 0.63 % relativo en todas las horas | +0.00191 |
| Reducir solo V de las 21 UTC un 5 % relativo | +0.00165 |
| Reducir U y V un 2 % relativo a las 15, 18 y 21 UTC | **+0.00267** |

Para las dos últimas filas usé las ocho horas con igual peso y los RMSE redondeados del informe. Por ejemplo, para V el tercer escenario cambia su error normalizado global de 0.653 a la raíz de `0.653² − (1 − 0.98²) × (0.669² + 0.682² + 0.839²) / 8`. En la evaluación real se usarán los conteos efectivos. Esto justifica trabajar el tramo de **10:00, 13:00 y 16:00 de Perú**. Incluso una buena mejora aislada a las 21 UTC puede quedarse corta.

## 2. Experimentos en orden de valor esperado

Las bandas siguientes son juicios previos sobre **Δ de score total**, incluso si la prueba falla. El intervalo de la columna pública expresa un escenario plausible de traslado, no un intervalo de confianza. Las probabilidades son deliberadamente aproximadas. Los ~10 días públicos introducen ruido comparable a las ganancias buscadas.

| Prioridad y comparación | Δ CV orientativo | Δ público orientativo | Probabilidad subjetiva antes de probar | Costo previsto |
|---|---:|---:|---|---|
| 1. Sustituir parcialmente la predicción de viento en tres horas. Comparar con el mismo W70T + RH | −0.0015 a +0.0030 | −0.002 a +0.003 | 15–25 % de sumar al menos +0.00190 en privado | 4–7 h de implementación y análisis, 0.5–2 h de CPU, 0 GPU, 0–1 envío |
| 2. Estimar una corrección constante de RH para el período objetivo. Comparar con W70T + 1.2 %RH | −0.0015 a +0.0010 | −0.002 a +0.0015 | 20–35 % de superar el +1.2 en privado. Menos de 10 % de ganarle por +0.00190 | 2–3 h de implementación, hasta 0.5 h de CPU con OOF disponibles, 0 GPU, 0–1 envío |

**Presupuesto.** Con OOF ya calculadas, ambas pruebas caben en CPU local por **US$0 de Modal**. Si se usa Modal, el costo previsto es `horas de CPU × tarifa efectiva del contenedor de 8 núcleos`; el informe solo especifica la tarifa A10. Pondría topes de **US$2 y US$1**, respectivamente. El costo de regenerar predicciones históricas se presupuesta aparte únicamente si faltan para la validación cronológica. Se puede hacer el diagnóstico de viento con las OOF existentes antes de incurrir en ese costo.

## 3. Primera apuesta · Viento de ladera y flujo de entrada

### Qué estado aprendería

Dos píxeles a la misma altura pueden quedar en laderas con orientaciones opuestas. El promedio de su banda puede acertar aunque la predicción de V falle en sentidos contrarios en ambos píxeles. La hipótesis comprobable es que **parte de esa diferencia cambia con el calentamiento observado por el GFS desde la mañana y con la persistencia del viento que entra al dominio**. Los oráculos de bandas (0.747) y de 196 modos verdaderos (0.804) motivan buscar estructura espacial adicional. Ninguno mide la fracción que el GFS puede anticipar.

Para cada bloque de 5 × 5 y cada componente del viento construiría una base espacial fija. Usaría la misma máscara, partición por altura y orden de píxeles que B1. Para las 70 × 35 celdas hay 98 bloques completos.

| Coordenada del estado por bloque | Construcción | Qué aporta |
|---|---|---|
| Viento de la banda baja y de la alta | Dos indicadores disjuntos, normalizados a longitud uno | Una línea de comparación con el estado que ya funciona. Las coordenadas equivalen a las medias multiplicadas por la raíz del tamaño de banda. |
| Contraste de ladera dentro de cada banda | Suavizar el DEM con una ventana 3 × 3 sobre el dominio. Para U usar la derivada hacia el este y para V hacia el norte, con distancias físicas y signo geográfico. Restar a cada píxel la media de su derivada en su banda y normalizar el vector resultante sobre el bloque. | Un coeficiente nuevo por componente y bloque. Mide cuánto del viento dentro de cada banda sigue el patrón de pendiente. El signo puede cambiar entre días. |

Usar centro de banda y norma calculados sobre píxeles válidos. Omitir columnas vacías o de norma numéricamente nula. Verificar que la proyección del nuevo vector sobre ambos indicadores sea cero y que las medias de banda se recuperen exactamente. Una rotación uniforme de U/V en todo el bloque sería reversible a partir de las bandas existentes. La variación **entre píxeles de una misma banda** es lo que hace nueva esta propuesta. El experimento también puede revelar que el relieve ya está suficientemente representado en W70T.

### Prueba de techo y de predictibilidad

1. **Medir el error recuperable antes de entrenar.** Llamar `Q` a la matriz de columnas ortonormales del bloque, `b` al viento OOF del ensamble y `y` al WRF. En las tres horas seleccionadas, calcular `b + Q @ (Q.T @ (y - b))`. Puntuar sobre **todas** las filas con el evaluador oficial. Repetir con solo bandas y con bandas más pendiente. El primer resultado cuantifica el error todavía presente en las bandas predichas. La diferencia entre ambos cuantifica el espacio adicional abierto por la ladera. El WRF de validación interviene solo en este diagnóstico.
2. **Fijar la inversión.** Como regla de presupuesto, exigir **+0.006 de techo total** en el escenario de sustitución completa para dedicar la jornada al prototipo. Si añadir la pendiente abre menos de **+0.0005** sobre el oráculo de bandas, conservar únicamente el experimento de predecir mejor las bandas. Estas cifras son umbrales de decisión. La sustitución completa con WRF es una referencia optimista.
3. **Aprender las coordenadas con un predictor independiente.** Para cada hora objetivo (15, 18, 21 UTC) formar una fila por día. La salida conjunta contiene las coordenadas de U y V de todos los bloques, divididas por sus respectivas constantes de la métrica. Como primer valor usar el GFS de esa hora interpolado con el operador existente y proyectado sobre `Q`. El modelo aprende la diferencia **WRF menos ese GFS** en el estado. Así se puede entrenar con todos los días anteriores al corte, incluso cuando no haya OOF del ensamble en febrero.
4. **Construir la entrada desde las cuatro variables oficiales.** Dividir los 17 × 13 puntos en una cuadrícula de 3 × 3 regiones contiguas con bordes fijos, cubriendo también la periferia. En cada región calcular T, RH, U y V medias a la hora objetivo. Añadir la variación térmica desde las 12 UTC, el cambio de RH desde las 12 y las componentes medias U/V entre 06 UTC y la hora objetivo. Usar la misma cadencia de tres horas en entrenamiento y test. Se obtienen 72 predictores por día y hora. Los contrastes entre regiones permiten detectar un calentamiento desigual y la dirección del flujo entrante. Todos los insumos llegan como máximo hasta la hora que se predice.
5. **Ajustar una regresión ridge multisalida de rango reducido.** Empezar con rango 4 y penalización `λ = n_días / 4` bajo el objetivo `||Y − XB||² + λ||B||²`. Centrar las salidas y estandarizar los predictores solo con el pasado del corte, con intercepto sin penalizar. Restringir el rango de B hace que todos los bloques compartan cuatro patrones de respuesta estimables desde el GFS. Para implementarlo con una matriz pequeña, calcular `L = cholesky(X.T @ X + λI)`, obtener la SVD de `solve(L, X.T @ Y)`, conservar cuatro valores singulares y resolver con `L.T` para recuperar B. Restaurar el intercepto en inferencia. Rango y penalización quedan fijados para la primera prueba. El PCA aplicado solo al WRF ordenaría los patrones según la variación del campo, que puede incluir deriva impredecible.
6. **Introducir la predicción sin reentrenar B1.** Una vez devueltas las coordenadas predichas `a` a sus unidades físicas, formar `b_nuevo = b + 0.25 × Q @ (a − Q.T @ b)`. El peso 0.25 queda fijado antes de evaluar. La fórmula modifica solo la parte del viento representada por esos patrones y permite medir su aporte a 3 km. El modelo aprende directamente del estado WRF. La corrección residual general tras la mezcla que ya falló tenía otro objetivo de entrenamiento.

**Controles que distinguen una mejora real.** Puntuar tres salidas con el mismo peso 0.25: bandas con GFS instantáneo, bandas con la historia de la mañana y bandas más pendiente con esa misma historia. El primer contraste mide el aporte temporal. El segundo mide el aporte de la nueva coordenada. La variante principal se fija tras el diagnóstico de techo en datos de desarrollo y antes del último corte de comprobación. Registrar también el RMSE de cada coordenada frente al de las coordenadas extraídas de W70T, el Δ a 3 km, y la correlación entre los errores del predictor independiente y los de A''' sobre las mismas coordenadas y horas. **<0.99** contesta la pregunta sobre diversidad. Para promover la variante manda su aporte al ensamble, porque un predictor débil también puede tener baja correlación.

**Compuerta para un envío.** Exigir **Δ global OOF ≥ +0.0015**, mejora en al menos 2 de los 3 cortes, mejora estricta en el corte más reciente y límite inferior del IC pareado al 90 % mayor que cero. Además, exigir que el Δ ponderado hacia los días parecidos al test siga siendo positivo cuando haya soporte suficiente (§5). Para declarar que hay evidencia de un salto de la magnitud buscada, exigir una estimación puntual de al menos **+0.00190** e informar el intervalo. Si se atribuye el salto específicamente a la ladera, publicar el Δ frente al control con historia y solo bandas. **Riesgo privado:** que el viento de julio–agosto dependa de estructura vertical ausente en el GFS de superficie. El porcentaje de error persistente durante el día (28–45 % según el equipo) por sí solo no demuestra predictibilidad.

## 4. Segunda apuesta · Cobertura de humedad informada por el GFS

La pregunta operativa es cuánto sumar a W70T en un **período completo**. Definir `e = RH_WRF − RH_W70T`, de modo que un valor positivo pide subir la predicción. Verificar la convención al importar los diagnósticos del equipo. Para dos correcciones constantes de 0 y +1.2 puntos de RH, la segunda reduce el MSE exactamente cuando **la media de e supera +0.6 puntos**, si ambas usan las mismas filas y se evalúan sin recorte. Si la salida de producción limita RH a [0, 100], comparar las dos salidas ya recortadas en el evaluador. La frontera de +0.6 sirve para interpretar por qué los dos finalistas cubren escenarios distintos.

**Estimador concreto.**

1. Construir, por día UTC, cuatro resúmenes GFS del dominio a las ocho horas oficiales: RH media, amplitud térmica de las medias horarias, U media y V media. Calcular el residuo OOF medio diario y guardar también suma de residuos y conteo de píxeles-hora. Mantener fija la corrección horaria de T.
2. Para cada período de evaluación, clasificar «días históricos» frente a «días del período objetivo» con regresión logística L2, cuatro entradas estandarizadas con el histórico y clases de igual peso. Usar probabilidades fuera de muestra por bloques de días para estimar las razones de densidad del histórico. Con clases equilibradas, el peso de un día fuente es `p(objetivo | x) / (1 − p(objetivo | x))`. Limitarlo previamente a [0.25, 4]. Verificar que ponderar acerque efectivamente los cuatro resúmenes al período objetivo.
3. Estimar una sola corrección `δ = Σ(w_d × suma_residuo_d) / Σ(w_d × n_d)`. Restringirla a [−2.4, +2.4] puntos RH como límite operativo fijado con la magnitud histórica informada. Comparar con el promedio OOF sin ponderar, con cero y con +1.2. Registrar el tamaño efectivo `ESS = (Σw)² / Σw²`.
4. Simular primero «histórico → corte 2» e «histórico → corte 3» usando exclusivamente residuos de períodos anteriores. Incluir OOF anteriores adicionales si ya se pueden generar con la misma receta. Solo después aplicar el estimador a los **33 días completos** de julio–agosto. Se desconoce qué 23 días aproximadamente integran el privado. La inferencia supone que, a igualdad de esos cuatro resúmenes, el sesgo medio de RH permanece comparable.

**Compuerta para adoptar δ.** Exigir mejora frente a **ambas** constantes en el score conjunto de los dos períodos secuenciales, Δ ≥ +0.0005 frente a +1.2, IC pareado 90 % por encima de cero frente a +1.2 y Δ positivo en el período más reciente. Exigir `ESS ≥ max(10, 0.5 × n_histórico)` en cada transferencia, incluida la final. Como el recorte de pesos puede ocultar extrapolación, exigir también que al menos 80 % de los días objetivo tenga un vecino histórico a distancia inferior o igual al percentil 95 de las distancias históricas al vecino más cercano. Calcularlas en los cuatro descriptores estandarizados, excluyendo el propio día de cada búsqueda histórica. Si solo se dispone de dos períodos, informar cada uno por separado. Para T, U y V calcular la misma tabla firmada como diagnóstico. Su adopción exigiría evidencia secuencial propia y una hipótesis anterior a mirar el público. **Riesgo privado:** el cambio de humedad puede depender de un estado que los cuatro campos de superficie no captan. En ese caso los pesos no identifican el sesgo y se preserva la cobertura 0/+1.2.

## 5. Validar para julio–agosto y elegir las dos finales

- **Referencia emparejada.** Reproducir el score OOF de W70T (~0.5258 según el informe) con su evaluador y generar también `W70T + 1.2` sobre las mismas filas. Usar este último como referencia de las dos propuestas. La elección de 1.2 ya recibió información del público. Su evaluación histórica es una comparación retrospectiva.
- **Cronología de extremo a extremo.** En cada corte, congelar escalas, modos, regresiones y correcciones con datos anteriores al primer día evaluado. Revisar los pesos internos de W70: el protocolo histórico de usar los otros dos cortes puede incorporar un corte futuro. Para la comprobación de traslado usar pesos ajustados con OOF anteriores, o una mezcla previamente congelada con datos anteriores. Aplicar la misma receta al control y al candidato. Si falta el historial necesario, identificar esa comparación como exploratoria y reservar el último tramo cronológico para confirmar con piezas que sí respeten la fecha. El último corte ya se ha consultado en rondas anteriores. Sirve como prueba temporal condicionada al historial del proyecto.
- **Dos lecturas del mismo Δ.** La principal es el score oficial con todas las filas. La secundaria pondera días por parecido con el test, con los cuatro descriptores y los controles de soporte de §4. Para cada variable, ponderar las sumas de errores cuadrados y los conteos antes de sacar la raíz. Comparar también A''' y A5 con este protocolo: si vuelve a favorecer fuertemente a A5 o da bajo ESS, reportarlo y tratar la lectura de traslado como inconclusa.
- **Incertidumbre.** Remuestrear 2 000 veces bloques móviles de tres días consecutivos dentro de cada corte, con las mismas fechas para candidato y referencia. Recalcular todo el score global en cada réplica y usar los percentiles 5 y 95 de Δ. Repetir con bloques de cinco días como sensibilidad. Conservar SSE y conteo por día, variable y hora. Los 2 450 píxeles de una hora comparten la corrida WRF. El número de días determina gran parte de la incertidumbre.
- **Un envío por hipótesis aprobada.** Congelar el archivo, los pesos y el criterio de elección antes de enviarlo. Una variación pública de unas décimas de milésima no decidiría una nueva ronda de ajuste.

| Resultado de las pruebas | Final 1 | Final 2 |
|---|---|---|
| Ninguna pasa | W70T + 1.2 %RH | W70T con RH +0 |
| Solo pasa viento | W70T + 1.2 %RH | W70T con viento nuevo y RH +0 |
| Solo pasa RH | W70T + 1.2 %RH | W70T con δ si difiere de +1.2 por ≥0.5 puntos de RH. Si son más próximas, W70T con RH +0 |
| Pasan ambas | W70T + 1.2 %RH | Viento nuevo con δ, previa evaluación conjunta contra el ancla. Si δ queda a menos de 0.5 de +1.2, usar viento nuevo con RH +0 para cubrir ambos escenarios |

El umbral de 0.5 puntos en la última columna es una decisión previa de diversificación. Para las combinaciones recalcular el score exacto con las predicciones ya guardadas. Dado que las modificaciones afectan variables distintas, sus Δ frente a una referencia común son aditivos salvo diferencias en filas o en el posproceso. Comprobar esta identidad ayuda a detectar un error de ensamblado. Si el candidato de viento con RH +0 llega al segundo cupo, reportar también su comparación emparejada frente a W70T con RH +0.

## 6. Entrega al equipo de implementación

Los nombres de archivos provienen del anexo. Los nombres de funciones siguientes son **propuestos**; el informe no contiene las firmas del repositorio.

| Orden | Punto de integración | Salida verificable |
|---|---|---|
| 1 | Reusar el armado de las mitades en `scripts/eval_pesos_mitades.py` y las correcciones de `scripts/eval_sesgo.py` y `scripts/diag_sesgo_t.py` | OOF de ambas referencias, identificación inequívoca de fecha UTC, hora, píxel, componente y corte |
| 2 | Reusar las máscaras de banda de `scripts/etapa1_bandas_final.py` y los operadores de bloque de `scripts/eval_b1lin.py` donde estén implementados. Añadir un evaluador de viento con `crear_base_ladera`, `proyectar_estado` y `evaluar_oraculo` | Tabla de techo por corte y Δ incremental de la pendiente. Parar aquí si no hay margen |
| 3 | Reusar lectura, coordenadas y unidades de `scripts/etapa1_fisica.py`. En el evaluador nuevo añadir `resumir_gfs_hasta_hora`, `ajustar_ridge_rango_reducido` y `reemplazar_estado` | OOF de los dos controles y el candidato. Tabla U/V × hora, score global y correlación de errores con A''' |
| 4 | Añadir el estimador por período al análisis de `scripts/eval_sesgo.py` y los contrastes cronológicos a `scripts/eval_secuencial.py` | Por período: sesgo observado, δ estimada antes de ver WRF, ESS, score de ambas constantes, score con δ e IC pareado |
| 5 | Usar el mismo ensamblador de envío. Registrar decisiones en la bitácora del equipo y medir el candidato en la CPU de Qasa | 646 800 filas en el orden de la plantilla, IDs idénticos, valores finitos y mismas unidades. Medir latencia y RAM en las 108 horas de referencia frente a ~14 s y 1.15 GiB |

**Plan de trabajo.** Día 1: reproducir las referencias, medir los dos oráculos y decidir si continuar. Día 2: predictor de viento y ablaciones. Día 3: transferencia de humedad, bootstrap y decisión sobre los dos finalistas. Si el viento tiene techo pero el GFS no bate a las coordenadas de W70T, cerraría esa vía y dedicaría el tiempo restante a Qasa, que concentra 65 de los 100 puntos. Descartaría en esta ronda otra U-Net, más semillas, una rejilla de offsets públicos y climatologías por celda: los experimentos del equipo ya cuantifican su baja aportación o su mal traslado.

### Referencias de método

La penalización ridge con restricción de rango proporciona el estimador multisalida propuesto para el viento. [Mukherjee y Zhu, 2011](https://doi.org/10.1002/sam.10138)

La ponderación por cambio en la distribución de entradas requiere estabilidad condicional. Esa es precisamente la hipótesis a poner a prueba en la transferencia de humedad. [Sugiyama, Krauledat y Müller, 2007](https://www.jmlr.org/papers/v8/sugiyama07a.html)

**Fuente de cifras y restricciones del reto:** informe del equipo `CONTEXTO_RONDA7_29NOV.md`, 29 de noviembre de 2026.
