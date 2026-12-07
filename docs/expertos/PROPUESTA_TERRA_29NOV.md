# Terra · Propuesta de investigación posterior a A''' (29 NOV)

**SciTeX | Hackathon IA PUCP 2026 | GFS → WRF a 3 km | Cordillera Blanca**  
**Versión:** 1.0 — preparada el 27 de noviembre de 2026 para el pedido del 29 NOV.  
**Destinatarios:** equipo SciTeX y agentes de implementación (Claude Code / Codex).  
**Base:** `RESPUESTA_EXPERTOS_27NOV_LOTE.md`, especialmente §§3–9, y las bitácoras anteriores del 24–27 de noviembre.  
**Horizonte:** experimentación hasta el 2 de diciembre; congelamiento 3–4 de diciembre; entrega 8 de diciembre.

> **Decisión ejecutiva.** Mantener A''' y A' protegidos. Hacer una última campaña pequeña, centrada en tres mecanismos distintos a los de la sección 6 del equipo: (T29-1) separar la circulación anómala de la estructura espacial climatológica; (T29-2) representar transporte espacial mediante trayectorias cortas del GFS; (T29-3) optimizar la etapa 1 a través del operador B1 y de la mezcla final congelados. No se propone un nuevo barrido de arquitecturas ni un catálogo de 50 modelos. La primera hipótesis es la más barata y está directamente conectada con la ablación cinemática. La tercera tiene mayor costo y es una investigación opcional, no un requisito para cerrar.

**Ninguna ganancia está garantizada.** Este es un diseño de experimentos, no un resultado de entrenamiento. No he inspeccionado el repositorio, NPZ, predicciones OOF o checkpoints. Las probabilidades y presupuestos son juicios de planificación, no inferencias estadísticas calibradas ni cotizaciones.

## 0. Resumen operativo

| Orden | Propuesta | Qué cambia respecto a A''' | Presupuesto de cribado | Presupuesto total si pasa | Prioridad |
|---|---|---|---:|---:|---|
| T29-1 | **Anomaly-Kinematics** | Descomposición por celda/hora del estado GFS y de su tensor de gradiente; preserva valores absolutos | USD 0.4–1.2 | USD 2–5 | Alta |
| T29-2 | **Flow-Aligned Transport** | Muestreo del estado y la deformación a lo largo de trayectorias cortas, no más lags fijos ni más derivadas locales | USD 0.6–1.8 | USD 3–7 | Alta-media |
| T29-3 | **Task-Aware Stage1** | Gradiente de la métrica de 3 km hacia un adaptador de gran escala, con B1 fijo y entrenamiento interno separado | USD 2–5 | USD 6–20 | Condicional |

El costo total incluye el cribado; no sumar ambas columnas. En T29-1 y T29-2 los totales incluyen confirmación y propagación a B1 si procede. El presupuesto de T29-3 es más incierto porque depende de cuántos ajustes interiores completos puedan reutilizarse. Son rangos deliberadamente conservadores sobre las referencias del equipo (USD 0.08 por variante A10, USD 0.6 por tanda de B1), no precios medidos. Si dos candidatos pasan, compartir ajustes de B1 y no sumar ganancias como si fueran independientes.

| Escenario | CV objetivo | Ganancia sobre A''' (aprox.) | Ganancia sobre A' (aprox.) |
|---|---:|---:|---:|
| Referencia anterior A' | 0.5179 | — | 0 |
| Referencia vigente A''' | 0.5199 | 0 | +0.0019 reportado |
| Umbral acumulado original | 0.5209 | +0.0010–0.0011 | +0.0030 |
| Nueva mejora autónoma | 0.5229 | +0.0030 | +0.0050 |
| Salto fuerte | 0.5249 | +0.0050 | +0.0070 |

Las cifras visibles están redondeadas: 0.5199 − 0.5179 = 0.0020, aunque el delta calculado con precisión completa es +0.0019. Calcular umbrales y decisiones con predicciones originales en float64. No cambiar retrospectivamente la regla para declarar que un ensayo pasó.

## 1. Lectura del hallazgo y respuesta directa a Terra (§7.1)

### 1.1. Qué está demostrado

Fuente: lote del 27 NOV, §§0, 3.1–3.7.

| Modelo | CV | Corte 1 | Corte 2 | Corte 3 | Público |
|---|---:|---:|---:|---:|---:|
| A' | 0.5179 | 0.5369 | 0.5123 | 0.5046 | 0.51938 |
| A'' | 0.5193 | 0.5379 | 0.5129 | 0.5072 | 0.52147 |
| A''' | 0.5199 | 0.5375 | 0.5145 | 0.5077 | 0.52254 |

- A''' vs A': delta completo +0.0019, IC90 [0.0011, 0.0028], tres cortes favorables.
- A''' vs A'': delta +0.0006, IC90 [0.0001, 0.0011], pero el corte 1 empeora 0.0004. No decir que los tres cortes mejoran respecto de A''.
- La gran escala de entrada a B1, 15 km, pasa de 0.6394 a 0.6423; la de 21 km pasa de 0.6829 a 0.6858.
- El cálculo de gran escala de la **salida final** de A''' no aparece en el nuevo informe. El valor 0.6463 corresponde a A'', no a A'''. Medir antes de proyectar nuevos resultados.
- La ablación con cinco semillas indica que retirar cinemática reduce 0.0017 el score de ensamble + red gruesa; retirar humedad reduce 0.0002. Estos efectos no son contribuciones causales independientes ni tienen por qué sumar.
- La QP auditada coincide con enumeración exacta en 24 problemas (≤4e-16). Cierro esa línea de auditoría; no invertir más tiempo en cambiar solver.
- La mejora pública de 0.00316 no debe emplearse como estimador de la ganancia privada. La ventaja sobre wslm reportada es 0.00754 y puede variar.

### 1.2. Por qué creo que funcionó la cinemática

La convolución puede representar derivadas, pero no significa que vaya a identificarlas eficientemente con aproximadamente 120 días de entrenamiento, cambio estacional, regularización fuerte y múltiples variables de escalas diferentes. Entregar explícitamente el tensor de gradientes del viento reduce la dificultad del aprendizaje.

Definir **J = ∇v**, con v=(U,V), filas de J indexadas por componente del viento y columnas por coordenada física:

```text
J = [[Ux, Uy],
     [Vx, Vy]]
div = Ux + Vy
vort = Vx - Uy
strain_n = Ux - Vy
strain_s = Vx + Uy
```

Son cuatro combinaciones lineales invertibles de los cuatro elementos de J. Por ejemplo, Ux=(div+strain_n)/2, Vy=(div−strain_n)/2, Vx=(vort+strain_s)/2, Uy=(strain_s−vort)/2. Por tanto, las cuatro no aportan cuatro mediciones independientes nuevas: representan los mismos gradientes en una base de significado físico diferente. La rapidez es una no linealidad adicional. Las divergencias y deformaciones representan aproximaciones superficiales de la circulación, no observaciones directas de velocidad vertical ni de dinámica de toda la columna atmosférica.

Esto apoya el enfoque de sesgos inductivos, no la afirmación de que los canales crean información. Tampoco demuestra que la vorticidad sea el canal dominante por sí solo: la ablación agrupa cinco canales. La siguiente pregunta científica no es simplemente cuál derivada falta, sino qué parte del estado circulatorio se aprende mal cuando se mezclan la geografía, el ciclo diurno, la escala regional y la circulación transitoria.

### 1.3. Por qué el ruido suave pudo funcionar

Para una perturbación de desviación estándar s y correlación ρ entre vecinos, la desviación de su diferencia es s√[2(1−ρ)]. Con s=0.2 y ρ=0.87 (valor aproximado de §3.6), da 0.102; con ruido iid da 0.283. Frente a la señal dinámica de diferencia de T (0.14–0.18) y V (0.34–0.35), se entiende la ventaja de no inventar gradientes grandes. Es una explicación coherente con los datos del equipo.

Matiz: no sabemos que la covarianza real del error GFS sea esa. El ruido suave está actuando como regularizador de representación, no como simulador validado de error del GFS. La igualdad empírica entre sin ruido e iid y la superioridad del ruido suave hacen plausible que importe la dirección de la perturbación en el espacio de entrada, más que su mera magnitud. La sección 6 ya prevé ruido temporalmente correlacionado y recálculo coherente de canales; no lo repito como propuesta central.

### 1.4. Por qué los otros cambios no sumaron

| Resultado | Explicación plausible (no identificación causal) |
|---|---|
| Pérdida alineada: −0.0009 grueso | La ponderación por fracción de MSE grueso es un proxy, no el gradiente real de la métrica a través de B1. Retirar 00 UTC también modifica la supervisión de un régimen de alta señal; no es una comparación aislada de los pesos. |
| Viento × relieve en cabezas: −0.0017 grueso | En la grilla de salida se dispone de una representación ya comprimida y el DEM no cubre toda la grilla GFS. La interacción local no representa toda la circulación regional. La interpolación previa puede eliminar estructuras y la red debe aprender interacciones difíciles con poca muestra. |
| Cabezas auxiliares: neutras o negativas | La supervisión de bloques desplazados puede ser redundante o competir con el objetivo principal. No demuestra que todo aprendizaje multitarea sea malo. |
| Especialista U/V: no suma | Quitar supervisión de T/RH puede eliminar señal compartida; además el score agregado de 0.2929 de ese especialista incluye RH y T como GFS interpolado, por lo que no se compara directamente con la red conjunta. Evaluar contribución U/V sobre su métrica y sobre el ensamble, no el score global bruto. |
| Más física en B1: neutro/negativo | La estructura fina ya está bien reconstruida y la nueva señal parece servir sobre todo para el mapa intermedio. |
| Wiener / reconciliación / stacking condicional | Estimación inestable de relaciones entre residuos altamente correlacionados; los coeficientes cambian entre cortes. No hay evidencia para un posproceso genérico. |

### 1.5. Respuesta a las dos preguntas pendientes

**Corrector R del residuo grueso de la final.** Tiene menos atractivo como corrector libre que en mi propuesta previa. La reconciliación falló, los errores de piezas son altamente correlacionados y A'' transfiere mejor la ganancia de etapa 1. Aún es posible que un corrector no lineal con OOF anidados aprenda algo distinto, pero requiere muchas predicciones internas y tiene alto riesgo de ajuste al ruido. Lo reemplazaría en esta ronda por T29-3: una intervención **antes de B1**, diferenciando a través del decoder fijo y manteniendo el ajuste próximo a la gran escala WRF. Esto no es reconciliar la salida a L̂ ni corregir libremente el residuo posterior.

**ClimaX.** La evidencia actual aumenta mi preferencia por representaciones específicas frente a modelos fundacionales. Enviar la consulta de elegibilidad si el esfuerzo es mínimo y conservar la opción para investigación posterior, pero no lo incluiría en las tres apuestas de cierre. Un encoder meteorológico global preentrenado tiene ventajas de representación potenciales y serias incompatibilidades aquí (dominio 17×13, variables, resolución, escalas temporales, tamaño, pocos días de ajuste y CPU de producto). TabPFN no descarta ClimaX, pero tampoco lo apoya. No usar pesos externos sin confirmación expresa de los organizadores ni datos externos en ninguna fase. El nuevo plan no depende de preentrenamiento.

## 2. Cuantificación del margen: objetivos realistas

Métrica oficial:

```
S = 1 - 0.25 * sum_k sqrt(MSE_k) / c_k
c = [25.360, 2.0652, 2.6776, 2.0876]
```

Si se reduce una fracción r del MSE grueso final de una variable y el detalle fino permanece fijo, con error normalizado e_k y fracción gruesa f_k:

```
ΔS = 0.25 * e_k * (1 - sqrt(1 - f_k*r))
```

Usando **A' como aproximación** para e_V=0.6598 y f_V=0.506 (no se dispone de su equivalente actualizado de A'''):

| Ganancia adicional de score | Reducción necesaria del MSE grueso final de V, si es la única mejora |
|---|---:|
| +0.0011 | 2.63 % |
| +0.0030 | 7.12 % |
| +0.0050 | 11.80 % |

Si se redujera proporcionalmente el MSE de **todas** las variables, con score 0.5199 de referencia, se necesitaría 0.46 %, 1.25 % y 2.07 % de MSE total, respectivamente. Estos son contrafactuales matemáticos, no resultados esperados.

La transferencia observada desde el score de gran escala de entrada hacia el CV de salida fue ~0.41–0.44 en A', y ~0.65 en A'' y A''' (según los deltas redondeados). No es una constante física. Para planificación usar 0.38–0.65 y verificar el extremo bajo:

| Objetivo de incremento final | Incremento grueso de entrada requerido con transferencia 0.65 | Con 0.38 |
|---|---:|---:|
| +0.0011 | +0.00169 | +0.00289 |
| +0.0030 | +0.00462 | +0.00789 |
| +0.0050 | +0.00769 | +0.01316 |

De aquí sale la compuerta práctica: para una nueva etapa 1, buscar +0.0017–0.0030 de score **después de combinar con la etapa 1 de A'''**, no contra la red aislada de A', acompañado de una mejora del proxy. Para T29-3, que optimiza la final directamente, la compuerta es distinta. La meta mínima acumulada es razonable como objetivo; una mejora autónoma +0.003 sobre A''' es difícil dada la saturación observada.

## 3. Propuesta 1 — Anomaly-Kinematics (AK): separar circulación transitoria de estructura fija

### 3.1. Hipótesis y novedad

El equipo midió que una parte importante de las diferencias espaciales del GFS crudo es un patrón relativamente fijo (especialmente T), mientras que el cambio dinámico entre celdas puede ser pequeño. Esto fue precisamente la base del diagnóstico de ruido. Pero los canales físicos actuales se estandarizan por canal sobre todas las celdas. El modelo recibe conjuntamente gradientes de fondo, ciclo horario y perturbaciones meteorológicas.

Propongo una separación **por celda y hora**, calculada solo con el pasado de cada corte. Es distinta de calcular derivadas a dos escalas, Okubo-Weiss, ruido temporal o más términos de forzamiento (§6). No es aplicar PCA al campo, ni calibrar las predicciones a posteriori. Es mejorar la representación de lo que cambia respecto al patrón local esperado.

En un dominio fijo, el campo climatológico horario es una señal estructurada (incluye orografía efectiva, circulación diurna y climatología de la muestra). La red aprende a separar ambos componentes en lugar de gastar capacidad en descubrirlos desde pocos días. No eliminar los valores absolutos, porque el cambio a estación seca puede modificar también el nivel medio y el estado físico.

### 3.2. Construcción de entradas

Sea X(t,p,k) el campo GFS físico. Para cada fold ajustar una media suavizada en hora h:

```
mu[h,p,k] = weighted_mean(X[t,p,k], t in train, hour(t) near h)
A[t,p,k] = X[t,p,k] - mu[hour(t),p,k]
```

Usar kernel horario circular de amplitud pequeña (1 hora) o una regresión armónica de 24 h y 12 h. Fijar el método antes de comparar; recomiendo armónicos de 24 y 12 h como primera implementación. No usar día del año ni test para estimar las medias. Es una referencia de pocos meses, no climatología meteorológica multianual.

**Canales nuevos iniciales**, en t−3,t,t+3 (tres horas, como A'''):

- A_U, A_V, A_T, A_RH (4 campos).
- div(A_v), vort(A_v), strain_n(A_v), strain_s(A_v) (4 campos).
- Opcional en variante AK2: ∇A_T (2 campos). No comenzar con todo un catálogo de humedad.

El gradiente de A_v es ∇v−∇mu_v; esa diferencia lineal elimina parte de la geometría fija. Para una interacción no lineal, por ejemplo advección, no restar ingenuamente su media sin especificar qué términos se eliminan. En AK2, si se quiere reemplazar ∇A_T por una representación del transporte, probar una sola descomposición preespecificada: v·∇T = mu_v·∇mu_T + A_v·∇mu_T + mu_v·∇A_T + A_v·∇A_T. Evitar duplicar todos los términos en la primera ronda.

Escalar los nuevos campos con desviaciones estimadas solo en train. **Control:** desviación global por canal. Alternativa AK3: escala por celda parcialmente contraída hacia la escala global para reducir inestabilidad:

```
s2_local = shrink*s2_global + (1-shrink)*s2_empirical_local
s_local = max(sqrt(s2_local), 0.25*s_global, eps)
```

Fijar shrink=0.5 inicialmente y estimar sobre todas las horas una vez removida la media horaria. No hacer una normalización por imagen que borre los niveles atmosféricos relevantes. Si los mapas absolutos y anómalos son casi colineales, reducir canales en vez de agregar más.

### 3.3. Integración con A'''

Mantener `RedF`, ancho 96, cuatro FiLMRes, proyección fija M5/M7, pérdida de cuatro variables en ambas grillas, 40 épocas, AdamW lr=2e-3, wd=0.01, batch 64, EMA=0.995 y dropout 0.25. Mantener ruido suave σ=3 celdas, amplitud 0.2, solo en los 48 canales crudos. Calcular las anomalías y diagnósticos nuevos desde el GFS limpio, siguiendo la receta ganadora. No aplicar normalización de entrada a los lags después de restar medias en unidades equivocadas. No cambiar hiperparámetros durante el cribado.

Implementación mínima: `Conv1x1` inicial con 24 canales adicionales (8×3), más los 90 canales existentes y embedding. Para mantener la comparación y evitar una ampliación innecesaria, se puede proyectar los canales extra por 1×1 a 8 canales latentes y sumarlos a la proyección existente; escoger concatenación simple como primera prueba. Igualar controles con un número de parámetros similar si la mejora parece dependiente del ancho.

Pseudocódigo (conceptual; adaptar al repo):

```python
# Fit separately inside each outer training set, in physical units
mu = fit_hourly_harmonics(gfs_train, times_train, periods=[24, 12])
A_train = gfs_train - mu.predict(times_train)
A_val = gfs_val - mu.predict(times_val)

def channels_A(A, lat, lon):
    AU, AV = A[..., 2], A[..., 3]
    ux, uy = physical_grad(AU, lat, lon)
    vx, vy = physical_grad(AV, lat, lon)
    return stack([A[..., 0], A[..., 1], AU, AV,
                  ux+vy, vx-uy, ux-vy, vx+uy])

scaler = fit_channel_scaler(channels_A(A_train, lat, lon))
# Use actual timestamps, same missing-time rules as RedF.
new = concat_by_lags(scaler.transform(channels_A(A_val, lat, lon)), [-3,0,3])
# During train use identical logic, not validation statistics.
model_input = concat([raw_gfs, physics_14, new, positional_embedding])
```

### 3.4. Matriz pequeña de pruebas y control

| ID | Cambio único | Finalidad |
|---|---|---|
| AK0 | A''' exacta con mismas semillas | Referencia |
| AK1 | +4 anomalías crudas y +4 diagnósticos cinemáticos anómalos | Prueba principal |
| AK2 | +∇A_T sobre AK1, o descomposición de advección definida antes de correr | Evaluar interacción térmica |
| AK3 | AK1 con escalado local contraído | Distinguir problema de amplitud vs representación |
| AK-placebo | Mismos canales y costo, pero anomalías desplazadas entre días dentro del train de forma controlada, sin mezclar validación | Opcional: verificar si la ganancia es solo capacidad/regularización; no usar para envío |

El placebo no es una variante para seleccionar ni para entrenar el candidato final. Si el número de ensayos amenaza el presupuesto estadístico, omitirlo. Comparar AK1 con un control donde se agregan solo las anomalías crudas (sin sus diagnósticos), en caso de resultado favorable, para saber si la física residual aporta más allá de recentrado.

### 3.5. Compuertas y aceptación

0. CPU: medir varianza de los gradientes anómalos, media por hora y por celda, distribuciones por corte y cobertura en test sin etiquetas. No exigir correlación lineal de residuos como criterio obligatorio (error de nuestra recomendación anterior). Verificar que las anomalías no sean casi cero por un error de broadcasting o climatología calculada usando la misma observación como único dato.
1. Tres cortes × tres semillas emparejadas. Medir score grueso de 15 y 21 km combinado con A''', y proxy que usa B1 lineal más las piezas fijas. Si AK1/2/3 no aporta al menos +0.0008 grueso o +0.0004 proxy, no escalar. Si hay contradicción importante entre ambas grillas o el corte 3 cae más de 0.002 en la gran escala, parar y revisar; no ampliar automáticamente la búsqueda.
2. Para el único candidato elegido, cinco u ocho semillas; buscar +0.0017 grueso (preferible +0.0029) y proxy +0.0007 o superior respecto a A'''. Un resultado ligeramente inferior puede mantenerse como hipótesis para la campaña conjunta solo si el patrón de errores es complementario y favorable en los cortes 2 y 3. No hacer una nueva búsqueda exhaustiva de ensambles.
3. Reentrenar B1 sobre la nueva etapa 1; evaluar métricas exactas completas y la regla acumulada respecto a A'. Exigir también incremento sobre A''' y evidencia favorable al menos en el corte 3; idealmente 3/3 sobre A'''.

### 3.6. Ganancia, costo y riesgo

- Intervalo de planificación para delta de CV final sobre A''': **−0.001 a +0.0025**; si funciona, rango útil +0.0005–0.0020. Una mejora autónoma +0.003 sería excepcional, no la expectativa.
- Probabilidad subjetiva de que esta ruta llegue por sí misma a +0.003 acumulado sobre A' (≈+0.0011 adicional): **20–35 %**. No calibrada; depende de repetir el efecto en varias semillas y del sesgo de selección. Probabilidad subjetiva de +0.003 adicional: <10 %.
- Cribado: 3–4 variantes de referencia emparejada, ~0.2–0.6 horas GPU A10 (acumuladas, no tiempo de pared), USD 0.4–1.2 incluyendo overhead; finalización USD 2–5 si pasa, incluidas redes B1 y repeticiones.
- Riesgo estacional: una media GFS ajustada febrero–junio puede descentrar fuertemente julio–agosto. Por eso conservar los absolutos, no actualizar climatología usando test y mantener la comparación sobre días más secos dentro del train. Verificar si el modelo aprende a identificar meses implícitamente a través de las anomalías; no es necesariamente un error, pero exige prueba de extrapolación.

## 4. Propuesta 2 — Flow-Aligned Transport (FAT): representación semi-Lagrangiana local

### 4.1. Hipótesis y diferencia con la sección 6

Los canales que ganaron expresan deformación, convergencia y rotación local. Sin embargo, una derivada euleriana en t no indica cómo una estructura llegó a esa celda ni qué aire estaba aguas arriba. La red tiene un campo receptivo suficiente para cubrir gran parte de 17×13, pero debe aprender implícitamente una operación espacial que cambia con el flujo.

No propongo más lags fijos, la misma advección −v·∇T, un Laplaciano ni una trayectoria diaria WRF de ocho horas. Propongo **alinear estados GFS de distintas horas siguiendo el propio viento GFS**, dentro de la ventana existente. Es un operador de transporte dependiente del contenido, con geometría física aproximada y sin aprender millones de parámetros adicionales. Las trayectorias son diagnósticos cinemáticos superficiales, no trayectorias reales de partículas en la atmósfera tridimensional.

Ejemplo de escala: a 5 m/s, el desplazamiento en 3 h es 54 km, unas dos celdas GFS; a 2 m/s son unos 22 km, casi una celda. La operación es relevante a la resolución de su problema. En cambio, concatenar t−3, t y t+3 en una misma posición no alinea el desplazamiento.

### 4.2. Operador

Para cada celda p y tiempo t, integrar hacia atrás usando el viento superficial interpolado espacial y temporalmente:

```
dx/dt = U(x,y,t)
dy/dt = V(x,y,t)
```

Construir posición de partida p_−τ con τ=3 h; para la versión de mayor contexto también τ=6 h. Usar RK2 / midpoint con pasos de 30 o 60 minutos, coordenadas físicas y conversión correcta de m/s a grados o índice. Para retroceder se usa el incremento temporal negativo; no invertir U/V por la orientación del arreglo dos veces. Se permite contexto futuro de GFS, por lo que opcionalmente se puede integrar hacia adelante para t+3 en una variante separada. No es autorregresivo sobre WRF.

Para un escalar φ, definir:

```
phi_up = interp(GFS_phi[t-tau], departure_point)
innovation_phi = GFS_phi[t,p] - phi_up
```

La innovación es una aproximación a un cambio a lo largo de la trayectoria, no una ecuación exacta de conservación. Para el vector se puede calcular la innovación de U y V por separado. Para el tensor de gradiente, muestrear div, vort y las deformaciones a lo largo de la trayectoria. No interpretar RH como escalar conservado; si se incluye humedad, usar presión de vapor como representación empírica, no masa conservada.

### 4.3. Canales iniciales y variantes

**FAT1 (principal):** en el tiempo objetivo, añadir ocho campos: innovación U,V; div y vort en el punto de partida t−3; deformación normal y de cizalla en ese mismo punto; y desplazamiento zonal y meridional en celdas. Agregar máscara de trayectoria válida como noveno canal. No añadir inicialmente tres ventanas completas de estos canales.

**FAT2:** sustituir una parte de los cuatro diagnósticos aguas arriba por sus promedios a lo largo del camino (integral discretizada / duración válida). El objetivo es representar la historia de la deformación, no únicamente su valor instantáneo. Mantener τ=3 h; explorar 6 h solo si hay alta cobertura válida.

**FAT3 opcional:** incorporar innovación T y e y/o la trayectoria futura t+3 con máscara. Probar solo si FAT1 muestra beneficio o si el control euleriano evidencia que el término térmico es útil. No comenzar con el tensor completo de deformación de flujo, exponentes de Lyapunov o integración de varios días: la resolución y el dominio son pequeños.

**Control euleriano de igual capacidad:** mismos campos, pero usar posición p sin transporte y desplazamiento cero. Este control distingue si el beneficio viene de más canales/lag local o del alineamiento físico. Un segundo control barato puede usar velocidad media del dominio para el desplazamiento, si FAT1 pasa. No rotar la topografía ni toda la imagen.

### 4.4. Bordes, timestamps y producto

- El dominio GFS es limitado. No extrapolar fuera de él con `padding_mode='border'` sin máscara: eso crea vientos persistentes ficticios. Enmascarar trayectoria inválida, volver al estado local como fallback y añadir indicador binario. Reportar cobertura por celda, hora, velocidad, fold y test.
- Usar latitudes físicas decrecientes del GFS de manera consistente. Si se usa `grid_sample`, convertir a coordenadas normalizadas con la convención de `align_corners` realmente utilizada.
- Interpolar entre horas GFS cuando existan y estén autorizadas. Si falta una hora y se supera el límite de interpolación elegido (recomiendo 1–2 h como prueba conservadora), marcar inválida. No rellenar de forma distinta en train y producto. Confirmar ciclos de Open-Meteo y lags disponibles.
- Precomputar campos en CPU o vectorizar en NumPy/Torch. El cálculo de trayectorias se realiza sobre 221 puntos por hora, no 2,450; debería ser viable en CPU, pero medir 108 h completas en Qasa antes de decidir.

Pseudocódigo:

```python
def departure(p0, t, hours=3, step_seconds=1800):
    p = p0.copy()  # geographic or projected physical coordinates
    tt = t
    valid = all_true(p)
    for _ in range(int(hours * 3600 / step_seconds)):
        v0, ok0 = sample_wind(p, tt)
        midpoint = shift_physical(p, -0.5*step_seconds*v0)
        vm, okm = sample_wind(midpoint, tt - step_seconds/2)
        p = shift_physical(p, -step_seconds*vm)
        tt -= step_seconds
        valid &= ok0 & okm & inside_domain(p)
    return p, valid

p3, ok = departure(grid, t)
up = sample_fields(gfs[t-3], p3)
up = where(ok, up, gfs[t-3])
innov = gfs[t] - up
# Build channels using up and sampled kinematics, then fit scaler on train.
```

La sintaxis de `tt` depende de timestamps reales; no restar números enteros a índices de fila. Unidades de desplazamiento físicas y normalizadas deben quedar documentadas.

### 4.5. Test sintético obligatorio

1. Viento constante U>0,V=0: origen de partida al oeste.
2. Viento V>0,U=0: origen al sur; la fila GFS debe aumentar si fila cero es norte.
3. Campo escalar lineal trasladado con velocidad constante: innovación cercana a cero en interior dentro del error de interpolación.
4. Flujo cero: trayectoria identidad y equivalencia con control euleriano.
5. Hora faltante y salida por borde: máscara falsa y ausencia de NaN.
6. Comparación de gradientes de los campos alineados con los no alineados, sin usar etiquetas del test.

### 4.6. Entrenamiento, compuertas y decisión

Usar la misma arquitectura de A''' y concatenar únicamente los campos adicionales en el tronco de 17×13; no insertar un STN libre entrenable ni deformar DEM. Mantener 40 épocas, ancho 96, batch 64, pérdida cuatro variables, EMA, AdamW y ruido suave. Mantener los canales cinemáticos originales limpios.

- Compuerta CPU: cobertura válida de trayectorias 3 h preferiblemente ≥80 % en el subdominio WRF y su vecindad. No descartar automáticamente si cobertura global menor: máscara y control local permiten uso parcial. Si la mayor parte del subdominio resulta inválida o la innovación coincide casi exactamente con diferencia euleriana, reducir horizonte o parar. No interpretar un test de correlación lineal débil como ausencia de señal no lineal.
- Cribado: FAT1, control euleriano y FAT2 (tres cortes × tres semillas). FAT1 debe mejorar **también frente al control**, no solo frente a A'''. Umbral orientativo +0.0008 grueso combinado y +0.0004 proxy, sin deterioro relevante del corte 3.
- Confirmar con cinco/ocho semillas un único candidato. Buscar +0.0017–0.0029 grueso o beneficio complementario medible sobre AK (si este pasa). Si FAT1 aporta pero el control euleriano aporta lo mismo, conservar únicamente el cambio barato que funcionó; no atribuirlo a transporte.
- Pipeline completo y métricas de aceptación de §7, midiendo adicionalmente latencia y RAM.

### 4.7. Ganancia, costo y riesgo

- Delta de CV final de planificación: **−0.0015 a +0.0030**; rango útil condicional +0.0005–0.0025. Alto riesgo de neutralidad, ya que la CNN tiene contexto espacial y temporal amplio.
- Probabilidad subjetiva de cruzar el umbral acumulado sobre A': **15–30 %**; de +0.003 adicional sobre A''': **5–10 %**. No calibradas, y no sumar a las de AK.
- Cribado: ~0.3–0.8 horas GPU A10 acumuladas y CPU de features, USD 0.6–1.8. Confirmación completa USD 3–7. Medir costos reales; no cobrar por 8 GPU simultáneas como si el tiempo de pared fuera tiempo GPU total.
- Riesgo privado: vientos y cambios de régimen diferentes en época seca pueden disminuir cobertura de trayectorias o cambiar validez del supuesto de transporte superficial. Evaluar error por rapidez, orientación y porcentaje de máscaras. No usar ERA5, altura de capa límite ni viento en altura para corregir la trayectoria.

### 4.8. Por qué no basta con los resultados negativos de la trayectoria diaria anterior

La variante de día completo agregó contexto euleriano fijo y fue neutra. Aquí el horizonte es corto (3 h), coherente con la decorrelación de los errores y la ventana que ganó. La transformación es espacial y dependiente de la circulación, no una extensión de la memoria. Por tanto es una hipótesis diferente, aunque tampoco garantiza señal nueva. La literatura sobre operadores semi-Lagrangianos inspira el mecanismo; no demuestra mejora en un problema de emulación GFS→WRF a 3 km.

## 5. Propuesta 3 — Task-Aware Stage1 (TAS): supervisión de gran escala mediante la salida de 3 km

### 5.1. Hipótesis, novedad y justificación

B1 fue entrenado para reconstruir el WRF fino desde una escala gruesa privilegiada y perturbada. La etapa 1 fue entrenada para maximizar la métrica sobre las medias de bloque. Ambas etapas tienen objetivos defendibles, pero **el óptimo de la etapa 1 para la métrica gruesa no tiene por qué coincidir con el óptimo para el sistema completo**, que incluye dos decoders no lineales, un B1 lineal y un ensamble fijo.

Ya se probó una pérdida gruesa ponderada aproximadamente por la fracción de error fino/grueso y un posproceso de reconciliación; ambos fueron negativos. TAS es diferente: calcula el gradiente de la pérdida realmente evaluada a través del B1 congelado y de los pesos existentes. El corrector R anterior aprendía errores después de la mezcla; TAS actúa antes de B1 y restringe el cambio a las entradas de 15 y 21 km. No se necesitan etiquetas gruesas de test, ni un modelo fundacional, ni alterar el detalle de 3 km arbitrariamente.

El hecho de que la etapa 1 nueva transfiera cerca de 65 % de su ganancia no prueba que sea posible recuperar el 35 % restante: parte de ese error ya se corrige desde el GFS en B1 y parte podría ser irreducible. No es válido sumar la ganancia perdida como un presupuesto recuperable. La única razón para ejecutar TAS es investigar si la sensibilidad del decoder a la representación gruesa deja un error predictivo que el objetivo grueso aislado no captura.

### 5.2. Formulación

Sea L_b(X) la entrada gruesa combinada de A''' para b=5 y b=7. Sea F el pipeline de salida, incluyendo B1 lineal, B1 de 15/21 km, predicción base, pesos convexos y especialista de 00 UTC:

```
Y0 = F(L5, L7, X; theta_frozen)
L5_new = L5 + delta5(X, L5)
L7_new = L7 + delta7(X, L7)
Ynew = F(L5_new, L7_new, X; theta_frozen)
```

Ajustar solo un pequeño adaptador de la etapa 1. Durante el entrenamiento, los parámetros de F están congelados, **pero no se usa `no_grad` sobre F**, pues se requiere la derivada respecto a L. La red base y sus pesos se mantienen idénticos. La salida de las 00 UTC debe conservarse exactamente durante el piloto. Como el ruido usado por B1 es de entrenamiento, el decoder congelado opera sin ruido ni dropout; EMA de los checkpoints correspondientes.

En unidades estandarizadas por los denominadores oficiales, con `C_b=P_b(Y)` y `d_b=delta_b/c`, una primera función objetivo es:

```
L_total = L_final(Ynew, Y)
        + lambda_c * mean_b L_coarse(L_b_new, P_b(Y))
        + lambda_d * mean_b mean(d_b**2)
```

- L_final: suma de RMSE normalizados o una aproximación MSE con pesos congelados estimados solo en train; calcular la métrica exacta global al evaluar. La raíz del MSE por minibatch no es idéntica a la raíz del MSE global.
- L_coarse: misma pérdida de la etapa 1. Su papel es evitar que los mapas intermedios se conviertan en códigos artificiales que el decoder explota pero que no representan WRF.
- L_d: penalización de amplitud para conservar A''' y reducir el riesgo de extrapolación.

Usar valores iniciales `lambda_c=0.5` y `lambda_d=0.1` si las pérdidas están en las unidades normalizadas indicadas. No hacer una búsqueda masiva; observar magnitud de cada gradiente en el primer minibatch. Si uno domina por órdenes de magnitud, ajustar una sola vez mediante un criterio fijo basado en train y registrar el cambio.

El gradiente de L_final respecto de L_b contiene la sensibilidad del pipeline:

```
d L_final / d L_b = (d F / d L_b)^T * (d L_final / d Ynew)
```

Esto puede captar interacciones entre variables y escalas que una ponderación √f no representa. No presupone que se deba aumentar la dispersión de los vientos. Se mantiene el error de la media condicional como objetivo principal.

### 5.3. Arquitectura pequeña y controles

Propuesta inicial: reutilizar features del tronco físico de A''' (o sus salidas y GFS proyectado si cachear las features de ocho semillas es costoso). Adaptador compartido por escala de 2 bloques residuales, ancho 16–32, GroupNorm o FiLM horario igual al actual, última convolución inicializada en cero. Predice los cuatro canales, no únicamente U/V. Conservar las referencias de GFS y las entradas gruesas originales.

```
delta_b = a * c_k * tanh(head_b(features))
```

Inicialmente a=0.10 (límite de ±0.1 denominadores por variable; por ejemplo V ±0.209 m/s en una celda gruesa). Si los ajustes saturan ese límite y la ganancia es robusta, una segunda prueba a=0.20 es admisible, no obligatoria. No modificar el DEM ni la orientación de las grillas. Si RH de entrada debe recortarse, conservar el procedimiento de A''' y evitar una función que produzca NaN o gradientes no definidos. No obligar a que la etapa 1 y el refinador tengan conservación física incompatible con las etiquetas.

Entrenamiento: AdamW, lr=1e-4 a 3e-4, 8–12 épocas de adaptador, batch 8–16 (según VRAM de A10), weight decay 1e-2, dropout 0.1 y grad clip 1.0. Mantener pesos de mezcla fijos. Seleccionar una configuración preestablecida y no usar el corte externo para elegir época.

Controles imprescindibles:

| ID | Ajuste | Objetivo |
|---|---|---|
| TAS0 | Adaptador cero | Reproduce A''' con tolerancia numérica |
| TAS-C | Mismo adaptador, solo pérdida gruesa y regularizador | Control de capacidad; separa ganancia por otro predictor de ganancia por supervisión final |
| TAS-L | Loss final a través de B1 lineal y mezcla proxy, más pérdida gruesa | Cribado barato |
| TAS-F | Loss final a través de B1 lineal y U-Net congeladas | Prueba real del mecanismo |

TAS-L negativo no demuestra que TAS-F sea negativo, porque las redes B1 poseen respuestas diferentes. Si el diagnóstico de gradientes de TAS-F muestra señal distinta y el costo es bajo, permitir **un** ensayo completo de TAS-F aun si TAS-L no supera el proxy. No repetir el error de usar un control lineal como veto universal de una hipótesis no lineal. Tampoco tomar los gradientes in-sample como evidencia de generalización.

### 5.4. Particiones: cómo evitar que el corrector aprenda artefactos de entrenamiento

El peligro central es ajustar un corrector con predicciones demasiado buenas de la etapa 1 entrenada sobre las mismas etiquetas. La prueba de cross-fitting de B1 lineal del equipo no funcionó, pero aquí no estamos reentrenando el mapa fino de perfect prognosis con entradas ruidosas: ese mapa permanece fijo. El objetivo es ajustar un módulo pequeño que reciba una representación gruesa de calidad comparable a inferencia.

**Piloto forward-only dentro de cada fold externo.** Ejemplo orientativo: de la historia disponible antes del fold, reservar dos bloques cronológicos de 10–14 días para validación interna y ajuste del adaptador. Ajustar un pipeline A''' interno con toda la historia anterior al bloque de adaptación; congelarlo; generar predicciones sobre el bloque posterior y ajustar el adaptador allí. Los bloques externos nunca intervienen. Si se utiliza un segundo bloque interior para seleccionar una configuración, no reutilizar sus etiquetas para declarar resultado final del outer fold. El intervalo de 10–14 días es pequeño, así que utilizar el adaptador con fuerte shrinkage.

**Versión confirmatoria:** construir dos o tres orígenes móviles internos, con el mismo mecanismo de A''' y B1 perfect prognosis y todas las estadísticas de ruido, climatologías y mezcla calculadas solo en el pasado de cada origen. Guardar predicciones base, L5/L7 y checkpoints B1 necesarios. No entrenar un B1 lineal sobre predicciones cross-fit; usar su mapeo original entrenado con gran escala verdadera.

Para comparar limpiamente un adaptador entrenado sobre pipelines internos con el A''' externo de máxima historia:

1. Evaluar ambos usando el mismo pipeline base externo y los mismos timestamps; el adaptador no ve el outer fold durante entrenamiento.
2. Registrar la brecha entre la calidad del pipeline interno y el externo. El adaptador puede transferir mal si esa brecha es grande. No confundir ausencia de mejora con prueba de irreducibilidad.
3. Reentrenar los modelos finales con la historia total y el adaptador con el mismo protocolo interno; evaluar reproducibilidad. Alternativa conservadora: usar directamente el pipeline y adaptador interno congelados si su CV comparativa resulta mejor, aunque no use todo el train. No asumir que retomar entrenamiento conjunto con todo el train conserva la ganancia.
4. Purgar ventanas de contexto según los máximos lags, mantener el uso permitido de GFS futuro como covariable exógena y excluir cualquier Y de la frontera que corresponda al fold evaluado. No hacer que un origen interno aprenda de errores etiquetados posteriores.

Un bloque interno con 2 semillas puede utilizarse como cribado, pero la confirmación necesita verificar el efecto con el ensamble real o con una aproximación cuya concordancia haya sido medida. Si no hay tiempo para esa verificación, abandonar TAS: una variante más compleja que no reproduce el producto no es un candidato final.

### 5.5. Pseudocódigo

```python
# Each inner origin: pipeline fitted on strictly earlier labels.
for frozen_pipeline, block in inner_train_blocks:
    G, Y = block.G, block.Y
    L5, L7, base, features = cached_inputs(frozen_pipeline, G)
    # Existing B1 modules + mixing weights are frozen, eval mode.
    # Cache only computations independent of delta.
    for param in frozen_pipeline.parameters():
        param.requires_grad_(False)
    for epoch in range(10):
        for batch in chronological_or_shuffled_batches(block):
            d5, d7 = adapter(features[batch], L5[batch], L7[batch])
            d5, d7 = zero_if_00utc(d5, d7, batch.times)
            new5, new7 = L5[batch] + d5, L7[batch] + d7
            y = frozen_pipeline.decode(new5, new7, G[batch], base[batch])
            loss = final_loss(y, Y[batch])
            loss += 0.5 * coarse_loss(new5, new7, Y[batch])
            loss += 0.1 * normalized_delta_penalty(d5, d7)
            opt.zero_grad()
            loss.backward()
            clip_grad_norm_(adapter.parameters(), 1.0)
            opt.step()
# In outer validation: no fit, no tuning, evaluate original vs adapted.
```

En implementación real, organizar bloques en un único conjunto de entrenamiento para que no se ponderen accidentalmente los últimos bloques por el orden de optimización; alternar minibatches de distintos orígenes si comparten adaptador y memoria. El pseudocódigo es ilustrativo, no un script ejecutado. Evitar mutar pesos de A''' y guardar todas las predicciones del control.

### 5.6. Compuertas y riesgo

- **CPU / A10 inicial:** reproducir F exacto para un subconjunto; comparar el gradiente autograd con diferencias finitas en 2–3 componentes de L. Verificar que las 00 UTC son idénticas, que clipping y normalización son coherentes y que el peso de cada pieza es el del control. Si no reproduce, parar.
- **Diagnóstico:** medir cuánto cambia la métrica al perturbar L5/L7 con un incremento pequeño en dirección del gradiente calculado a partir de etiquetas, exclusivamente en train. Este es un oráculo local, no un predictor ni una estimación de generalización; si no hay sensibilidad útil o toda la mejora exige amplitudes enormes, parar.
- **Piloto interior y externo:** TAS-C y TAS-L, con una variante TAS-F si el mecanismo justifica el gasto. Requerir al menos +0.0005 sobre el control en dos cortes, y no deteriorar significativamente el último. Este umbral de cribado no es el umbral de aceptación final. Para TAS-F exigir una ventaja frente a TAS-C; de lo contrario preferir la alternativa simple. Si aparece una ganancia solo a costa de deteriorar gran escala o romper límites físicos, no promover sin explicación y diagnóstico independiente.
- **Confirmación:** mismo pipeline, tres folds, 5–8 semillas si el adaptador es estocástico, revisión forward-only, bootstrap por días/bloques y score acumulado. Evaluar latencia de producto; no integrar más de un adaptador por escala si ello complica el despliegue.

### 5.7. Ganancia, costo y riesgo

- Delta final sobre A''' de planificación: **−0.0020 a +0.0025**; condicional a un piloto exitoso, +0.0006–0.0020. Probabilidad subjetiva de llegar a +0.003 acumulado sobre A': **10–20 %**, de +0.003 adicional sobre A''': <8 %. No son frecuencias estimadas.
- Costo piloto ~1–3 horas GPU A10 agregadas, USD 2–5. Confirmación con orígenes internos completos ~4–12 horas GPU agregadas, USD 6–20 total si se reutilizan artefactos; puede excederse si deben volver a entrenar la base y todas las semillas en cada origen. Primero cotizar/medir un origen y poner límite de USD 5 antes de escalar.
- Riesgo privado mayor que AK/FAT: el adaptador puede compensar peculiaridades del B1 interior o del régimen húmedo; sus offsets pueden ser incorrectos en el régimen seco. El límite de amplitud, la regularización gruesa y el protocolo forward-only son condiciones necesarias, no garantías. Si no disponen de un OOF interior confiable, no hacerlo.

## 6. Auditorías baratas y cuestiones que no cuentan como propuestas adicionales

Estas son verificaciones obligatorias o diagnósticos de los tres experimentos, no nuevas rutas de búsqueda. El objetivo es proteger las ganancias actuales, evitar errores de implementación y conocer exactamente qué se ha mejorado.

### 6.1. Geometría y consistencia física

- Auditar `canales_gfs` en `scripts/etapa1_fisica.py`: `np.gradient` debe recibir coordenadas monotónicas correctas por eje; si x depende de latitud, calcular derivada longitudinal fila a fila o emplear factores métricos de la esfera. No pasar indiscriminadamente una coordenada 2D a una función que espera un vector 1D. No deducir que hay un bug sin ver el código.
- Derivadas en unidades por metro, no por píxel; verificar que el signo norte/sur es correcto en las dos grillas. A 9°S la variación del factor cos(lat) es pequeña, pero una inversión de signo de vorticidad sí sería importante.
- Si se evalúan términos esféricos, las expresiones de divergencia y vorticidad vertical para viento este/norte en esfera son `div = (∂λ U + ∂φ(V cosφ))/(R cosφ)` y `ζ = (∂λ V - ∂φ(U cosφ))/(R cosφ)`. La aproximación local del equipo puede ser suficiente en este dominio; no propongo un barrido de correcciones métricas. La finalidad es verificar consistencia, no declarar que el término de curvatura dará un salto.
- Con RH en porcentaje, usar RH/100 en Magnus y T en °C solo dentro de la expresión de saturación. No tratar e como humedad específica q sin presión; la corrección del equipo sobre cobertura DEM es acertada.
- Probar constantes, campos lineales, gradientes de signos conocidos, vorticidad de rotación rígida y deformación pura. Repetir para la convención sur/norte de WRF si se derivan campos de salida.

### 6.2. Recalcular la descomposición de A''' antes de cualquier nueva variante

Registrar MSE grueso/fino con bloques disjuntos uniformes 5×5, RMSE por variable y hora, R² de anomalías (1−SSE/SST) y correlación² por separado, score grueso de entrada y salida, pérdidas por día. En bloques 7×7 usar la geometría exacta y comprobar tamaños 70×35 divisibles. La descomposición por bloque es un operador matemático, no una ley de conservación del GFS.

No repetir el cálculo de R² sobre medias evaluadas como si fueran climatologías de entrenamiento para el score operativo. Si se usa media por celda/hora del fold evaluado como diagnóstico descriptivo, etiquetarlo; para la métrica de referencia de anomalías operacional usar climatología ajustada en train.

### 6.3. Medir el cambio estacional con variables que importaron

El equipo reporta que el efecto de la cinemática se concentra en el corte 3 y el del ruido suave en el corte 2. No se sabe si es sequedad, viento, combinación de ambos o variación muestral. No inferir causalidad a partir de tres periodos.

Construir en train resúmenes **por día** de rapidez, dirección del viento regional, intensidad de divergencia/deformación, RH, T y amplitud térmica. Fijar pocos grupos físicos con cuantiles de train (por ejemplo tertiles de rapidez y RH o cuatro direcciones dominantes). Medir score diferencial emparejado por grupo y cobertura de test sin etiquetas. No ajustar los pesos del ensamble según esos grupos, porque ese enfoque ya fracasó. No elegir los grupos a partir de cuáles muestran un resultado positivo.

Auditar si los canales nuevos aumentan la distancia de test a train; reportar cuantiles extremos y proporción fuera de soporte, no solo AUC adversarial. Un score adversarial alto indica separación de entradas, no necesariamente cambio de la relación condicional. Para AK medir niveles absolutos y anomalías; para FAT porcentaje de caminos válidos y cambios de viento; para TAS magnitud de offsets antes de B1 y si se satura el `tanh`.

### 6.4. Regla de validación y selección

El cross-fitting entre tres cortes es útil, pero no estrictamente forward-only cuando se utilizan estadísticas de errores de cortes posteriores para evaluar un corte anterior. Ya se reconoció esto en la bitácora previa. No repetir la auditoría como si fuera un hallazgo nuevo. Mantener el protocolo histórico para comparación de cifras y agregar una sensibilidad forward-only de la **selección final de un solo candidato**: estimar ruido B1, pesos y cualquier climatología de referencia con orígenes internos previos a cada corte. El corte 3 ha sido consultado repetidamente; no tratarlo como holdout virgen ni prometer control exacto del error tipo I.

- Semillas emparejadas, mismos datos y mismas ventanas. Las variantes de física se ejecutan con semillas idénticas al control A''', no A' como referencia principal.
- Separar resultados del proxy, etapa 1 aislada, etapa 1 combinada y pipeline final. No comparar los scores de diferentes escalas como si fueran la misma métrica espacial.
- Bootstrap pareado: guardar SSE por variable y día y número de píxeles/horas válidos. Remuestrear los mismos días para referencia y candidato, recalcular las cuatro raíces del MSE global. No promediar scores diarios. Usar 4,000–10,000 réplicas, longitud de bloque 1, 3 y 5 días dentro de los cortes, sin unir artificialmente días discontinuos. Reportar IC90 e IC95 cuando sea informativo. Los intervalos no corrigen automáticamente la selección múltiple.
- Reportar por corte y leave-one-day/block-out de la ganancia acumulada para ver si uno o dos eventos la sostienen. Para comparar dos finales usar bootstrap del máximo, no correlación por píxel solamente.
- No generar envíos para seleccionar hiperparámetros mirando el público. Mantener registro de todas las variantes, incluidas las negativas. El público sirve como resultado observado de una versión ya elegida, no como señal de entrenamiento.

## 7. Decisiones de cierre (§8) y protocolo de aceptación

### 7.1. Las dos finales

Mi preferencia provisional es **A''' + A'**, tal como propone el equipo. A''' tiene mejor CV y la mejora es favorable en los tres cortes sobre A', con IC90 positivo. A' conserva una representación más simple y ha sido validada y reproducida en el producto. A'' es intermedia y presumiblemente muy correlacionada con A'''; no hay en el nuevo documento una tabla de bootstrap que justifique escogerla como seguro frente a cambio de régimen.

La correlación 0.996 y los valores de opción del bootstrap anterior correspondían a A'/B' y otras versiones, no a A'''/A'. Recalcular con las cuatro opciones disponibles y, si el equipo ejecuta B'' de su sección 6, incluirlo. Usar ~23 días privados, bloques de 1/3/5 días, mismos días por modelo, score global y estimar `E[max(S_A''', S_candidato)] - E[S_A''']`, con incertidumbre. Repetir con una sensibilidad a días secos definida a priori. No asumir que más diversidad compensa una media mucho menor. No elegir por el público exclusivamente.

### 7.2. ¿Relajaría el umbral de +0.003?

**Sí, para la política de selección de un modelo ya construido y no para reetiquetar el experimento como si hubiera pasado la regla original.** Hay que separar tres decisiones:

1. Regla histórica para gastar GPU y promover cambios nuevos: exigir +0.003 acumulado respecto al control A' congelado, IC90 positivo y 3/3 cortes favorables; conservar el registro de que A''' no la cumple por magnitud. Para una mejora autónoma respecto a A''' exigir evidencia similar y no cambiar silenciosamente el denominador.
2. Selección de las dos finales: no es lo mismo que declarar significancia de un experimento. Es razonable mantener A''' como primera candidata y A' como respaldo por su evidencia fuera de muestra. No hace falta descartar A''' solo porque el umbral de ingeniería anterior fue 0.003.
3. Modelo de Qasa: seleccionar A''' únicamente si se completa una auditoría de reproducibilidad y revalidación de la helada sin degradación operativa importante. Si eso no sucede antes de congelar, mantener A' como modelo del producto y A''' como la otra final. No es obligatorio que el producto use el modelo que termina siendo el de mayor score privado, siempre que use los pesos de una de las dos finales según las reglas reportadas.

Mi criterio explícito para una excepción de ingeniería es un delta positivo con IC90 pareado >0, tres cortes favorables contra A', estabilidad bajo bloques temporales, ausencia de deterioro material en el caso de uso y costo de integración bajo. No uso el incremento público como sustituto de esos criterios. A''' satisface parte de estos requisitos según el informe; falta revisar bloques temporales más largos y el producto actualizado.

### 7.3. Aceptación de un candidato nuevo T29

| Nivel | Condición |
|---|---|
| Cribado grueso | +0.0008 combinado o +0.0004 proxy, con último corte razonable y repetición por semillas; ninguna cifra es suficiente sola |
| Promoción GPU | Candidato único por línea; buscar +0.0017–0.0029 grueso combinado o evidencia directa de mejora final en TAS |
| Umbral acumulado | Score exacto del candidato − score exacto de A' ≥0.003; CV visible alrededor de 0.5209 |
| Incremento genuino | Superar A''' y reportar delta pareado; preferir IC90 >0 respecto de ambos, no solo A' |
| Estabilidad | Tres cortes favorables respecto de A', último corte no peor que A''' en lo posible; registrar cualquier excepción |
| Robustez | Bootstrap bloque 1/3/5 días, estrés seco, forward-only de candidato elegido y sin errores de reproducibilidad |
| Producto | Mismos pesos/submission, CPU, compatibilidad GFS, recalibración heladas, RAM y tiempos documentados |

El objetivo ideal +0.005–0.010 **adicional** sobre A''' (CV ~0.5249–0.5299) no tiene una ruta respaldada por los datos actuales. Se puede investigar, no presupuestarlo como expectativa. La ganancia acumulada mínima +0.003 sobre A' es una meta mucho más próxima. Si el nuevo método aporta +0.0006 y el conjunto no llega al umbral, registrar y no continuar multiplicando variantes hasta encontrar ruido positivo.

### 7.4. ¿Seguir o congelar?

Seguiría con un último ciclo breve de AK y FAT, además de las pruebas de §6 que el equipo ya decidió ejecutar por su cuenta. TAS solo si quedan capacidad y tiempo después de comprobar que pueden reproducir el pipeline y disponer de orígenes internos. Congelar como máximo el 3–4 de diciembre, incluso si una idea atractiva no alcanzó confirmación.

La rúbrica previa reporta 35 puntos de Kaggle y 65 de producto. Si la fórmula de Kaggle es proporcional al score privado frente al mejor, una mejora de 0.003 cerca de 0.52 representa alrededor de 0.2 puntos de esa parte, no tres puntos. La exactitud depende de la regla real y del mejor score privado. El riesgo de retrasar Qasa puede superar el beneficio marginal de Kaggle. No asigno responsables específicos porque el equipo no los ha establecido en el documento.

## 8. Calendario y presupuesto de cierre

| Fecha (Lima) | Actividad | Entregable / condición de paro |
|---|---|---|
| 27–28 nov | Congelar referencias A'/A''' y ejecutar auditorías de geometría, métrica y predicciones | Hashes, CV exacta, score grueso final de A''', splits y costos |
| 28–29 nov | AK y FAT, con controles emparejados; el equipo continúa su lista §6 por separado | Tabla por fold, semilla, variable, escala, proxy y grupos meteorológicos |
| 29–30 nov | Confirmar solo ganadores, 5–8 semillas; integrar una combinación AK+FAT solo si ambos muestran beneficio independiente | OOF comparable, un candidato por línea, evitar búsqueda combinatoria |
| 30 nov–1 dic | Propagar mejor cambio a B1; piloto TAS si queda tiempo y hay OOF interiores | Predicciones completas y delta sobre A' / A''' |
| 1–2 dic | Prueba forward-only y bootstrap por bloques, comparación de finales, prueba motor CPU | Elegir o descartar candidato sin mirar público para ajustar |
| 3–4 dic | Congelar modelos y pesos, decidir cuál opera Qasa | Reproducción desde notebook/pesos, calibración y pruebas del producto |
| Hasta 8 dic | Entregables y comunicación | Repo público y entrega según bases reportadas |

Presupuesto razonable de esta propuesta: USD 1–3 para el cribado AK/FAT; hasta USD 8–12 para confirmar ambos si lo justifican; TAS opcional con tope inicial USD 5 y un presupuesto total de hasta USD 20 solo si supera sus compuertas. El peor caso de ejecutar todos los máximos propuestos sería aproximadamente USD 32, pero no recomiendo comprometerlo antes de ver resultados. Si solo AK/FAT mejoran y se comparte un reentreno B1, será menor. El costo de las otras ideas de la sección 6 del equipo es adicional y no está incluido.

## 9. Lo que NO haría

| Descartar o relegar | Motivo basado en la evidencia |
|---|---|
| Más Optuna de ancho, profundidad, épocas, dropout y semillas | Las búsquedas alrededor de A'' ya saturaron, 16 semillas apenas sumaron. |
| Especialista U/V que elimina T/RH | Ya fue neutro; conservar supervisión conjunta y acoplamiento. |
| FNO global, más contexto diario indiscriminado | Dos FNO y dos variantes de día completo fallaron; no reiniciar esa línea. |
| Más física en las U-Net de B1 | Reemplazarlas empeoró, sumarlas apenas dio diversidad. |
| Wiener, reconciliación hacia L̂, stacking por hora/relieve | Coeficientes inestables entre cortes, sin margen confirmado. |
| Penalizar predicciones por tener menor varianza que WRF | La media condicional puede ser menos dispersa de manera óptima para MSE; no imponer varianza de realizaciones. |
| GAN, difusión generativa y pérdidas perceptuales | Métrica determinista; más detalle plausible no equivale a menos RMSE. |
| Presión estimada desde DEM inexistente fuera del dominio WRF | No hay datos suficientes para q o θ físicamente coherentes en toda la entrada. |
| Volver a buscar decenas de subconjuntos de ensamble | El equipo ya midió inflación por selección y ganancias marginales bajas. |
| ClimaX como obligación de esta semana | Elegibilidad no confirmada; adaptación compleja para datos superficiales y CPU. Mantener como investigación futura. |
| Tratar el error restante como estrictamente irreducible | No demostrado. Pero tampoco declarar que el oráculo garantiza un gran margen alcanzable. |
| Reentrenar con datasets externos o ajustar al leaderboard público | Fuera de las reglas y/o invalida selección. |

La lista propia del equipo en §6 (Okubo-Weiss, divergencia de humedad, perturbación temporalmente correlacionada, derivadas multiescala, forzamiento adicional, α por hora, B'', nuevos backbones, física en la base) es complementaria. No presento esas ideas como descubrimientos de Terra de esta ronda ni cuento sus ganancias futuras en los presupuestos anteriores. Si esas pruebas ya cubren una parte de AK o FAT, comparar contra su mejor variante física con iguales semillas, no duplicar trabajo.

## 10. Formato de salida para experimentación y handoff a Claude Code / Codex

### 10.1. Registro mínimo de experimento

Crear un registro JSON/CSV y su resumen Markdown por ejecución:

```yaml
experiment_id: T29-AK1
parent: A_triple_prime
source_commit: null
config_hash: null
fold_ids: [1, 2, 3]
seeds: []
train_fit_only_stats: true
validation_protocol: legacy_crossfit  # add forward_only for sensitivity
input_features: []
params_count: null
stage1_solo_15km: null
stage1_solo_21km: null
stage1_combined_15km: null
stage1_combined_21km: null
proxy_score: null
final_score: null
delta_vs_A_triple_prime: null
delta_vs_A_prime: null
per_fold_delta: []
per_variable_rmse: []
coarse_fine_mse: []
bootstrap_ci90_block_1: []
bootstrap_ci90_block_3: []
bootstrap_ci90_block_5: []
product_latency_cpu_seconds: null
peak_ram_gib: null
gpu_hours_aggregate: null
cost_usd_measured: null
artifacts: []
decision: pending
reason: null
```

Los valores `null` son campos por llenar, no resultados fabricados. Registrar scores con al menos 6 decimales y almacenar sumas cuadráticas en float64. No etiquetar una prueba como confirmada si solo se corrió el proxy.

### 10.2. Instrucción de ejecución

> Trabaja sobre el repositorio de SciTeX y lee primero `RESPUESTA_EXPERTOS_27NOV_LOTE.md` y `PROPUESTA_TERRA_29NOV.md`. Protege los artefactos y checkpoints de A', A'' y A'''. Reproduce A''' con las mismas semillas, timestamps y pesos antes de iniciar variantes. Inspecciona `scripts/etapa1_fisica.py`, `scripts/eval_fisica.py`, `scripts/combinar_fis.py`, `scripts/run_b1.py`, `scripts/eval_fisx.py` y el motor del producto; adapta nombres y interfaces al código existente, no inventes rutas de scripts que no estén presentes. Implementa T29-1 y T29-2 como variantes nuevas, sin modificar el comportamiento por defecto de A'''. Ejecuta sus tests sintéticos, compuertas CPU y comparaciones GPU emparejadas. Solo si un candidato pasa, aumenta semillas y propaga a B1. Para T29-3 verifica primero la diferenciabilidad de B1, la disponibilidad de OOF interiores cronológicos y la reproducción de la salida de control; si no existen, registra el bloqueo y no entrenes con predicciones in-sample como sustituto. No accedas a etiquetas del test, no uses otros datasets ni modelos preentrenados sin autorización, y no optimices sobre el público. Reporta costos, intervalos, fallas y resultados negativos. No cambies la regla de aceptación. Devuelve una tabla comparativa respecto de A''' y A' y una recomendación clara de promoción o congelamiento. La app debe poder reproducir exactamente los pesos de una de las finales.

## 11. Referencias metodológicas externas (solo ideas, no datos ni pesos)

1. *Learning to Advect: A Neural Semi-Lagrangian Architecture for Weather Forecasting*, arXiv:2601.21151. https://arxiv.org/abs/2601.21151 — inspira el uso de transporte semi-Lagrangiano dependiente del campo, no valida FAT en este reto. Se trata de un trabajo de pronóstico global con datos distintos; no transferir sus resultados numéricos.
2. *Setting the Standard: Recommended Practices for Data Preprocessing in Data-Driven Climate Prediction*. https://journals.ametsoc.org/view/journals/bams/aop/BAMS-D-24-0292.1/BAMS-D-24-0292.1.xml — discusión sobre anomalías y elección de escala de normalización; motiva controles de AK y la preservación de patrones espaciales.
3. *Downscaling of surface wind forecasts using convolutional neural networks*. https://npg.copernicus.org/articles/30/553/2023/ — evidencia de que el objetivo para rapidez puede diferir del objetivo para componentes del viento; motivo para mantener U/V de la métrica oficial y no imponer pérdidas direccionales por defecto.
4. *An Enhanced Optical Flow Technique for Radar Nowcasting of Precipitation and Winds*. https://journals.ametsoc.org/view/journals/atot/34/12/jtech-d-17-0110.1.xml — principio de advección hacia atrás y muestreo del punto de origen; no implica que el viento superficial sea suficiente para reproducir toda la dinámica WRF.

Estas referencias se consultaron como fundamento conceptual. No se ha reproducido ningún resultado de esos artículos, ni se han incorporado sus datasets o checkpoints. TAS es una formulación propuesta aquí a partir de la arquitectura del equipo y la regla de la cadena; no se atribuye una ganancia validada a un paper.

## 12. Veredicto de Terra

La ablación de la cinemática y el ruido suave son la evidencia más útil para escoger la siguiente investigación. No veo una ruta de alta certeza hacia +0.005–0.010 adicional. Sí veo un espacio razonable para buscar alrededor de +0.0011 adicional, que llevaría la mejora acumulada sobre A' a la regla original. La combinación de tres ideas no debe valorarse como suma de ganancias ni de probabilidades: comparten la misma información de entrada y pueden fracasar conjuntamente.

Priorizar AK y FAT. Hacer TAS solo con datos internos adecuados y si el producto está protegido. Si el cribado no muestra señal robusta, **cerrar la métrica con A''' y A'**. A''' es el mejor candidato reportado, y A' constituye una opción sólida para Qasa si la nueva versión no llega a tiempo a la validación del producto. No sacrificar el 65 % del producto por intentar demostrar un incremento marginal en un conjunto de validación ya explorado muchas veces.
