# Propuesta de Opus · Tercera ronda
**Equipo SciTeX · Hackathon IA PUCP 2026 · Downscaling GFS → WRF (3 km) en la Cordillera Blanca**
**Fecha:** 27 de noviembre de 2026 (Lima)
**Responde a:** `RESPUESTA_EXPERTOS_27NOV_LOTE.md`, secciones 7.3, 8 y 9
**Punto de partida:** A''' (CV 0.5199, público 0.52254)

---

## Índice

0. Resumen y cambio de veredicto
1. Lectura del hallazgo
2. Cuánto falta y dónde
3. Propuesta 1: rechazo de modo común (anomalías por celda y hora, e incrementos desde las 00 UTC)
4. Propuesta 2: que las U-Net de B1 dejen pasar la mejora de L̂
5. Propuesta 3: separación de Helmholtz y condicionamiento por régimen de flujo
6. Extras de bajo costo
7. Protocolo: cómo no engañarse con mejoras de +0.0005
8. Lo que no haría
9. Opinión sobre las decisiones de la sección 8
10. Calendario, costo y probabilidades
11. Riesgos para el privado
- Anexo A. Cuentas
- Anexo B. Código de referencia (probado)

---

## 0. Resumen y cambio de veredicto

- **Mi veredicto del 28 («no hay ruta, congelen») quedó desactualizado.** El lote en CPU que propuse dio cero o negativo, como anticipé, pero no vi la veta que sí funcionó: una mejor **representación** de la entrada en la etapa 1. Ahora hay una dirección que rinde, con experimentos de 4 minutos y US$0.08. **Recomiendo seguir hasta el lunes 30, con una sola persona.**
- **Mi lectura del hallazgo (sección 1):** los canales cinemáticos son **diferencias pequeñas entre valores grandes**. La red podía calcularlas, pero con dropout, ruido y pocos días no aprende cancelaciones exactas. Dárselas hechas resuelve eso. Si esta lectura es correcta, hay otras tres diferencias del mismo tipo que la red todavía tiene que calcular sola.
- **Tres propuestas, ninguna en su lista de la sección 6:**
  1. **Rechazo de modo común:** anomalías por celda y hora de los canales, incrementos del GFS desde las 00 UTC del día (cuando arranca el WRF) y sesgo estático GFS → WRF como línea base de la salida.
  2. **B1:** sus tablas muestran que las U-Net solo dejan pasar entre el 30 y el 50 % de lo que mejora L̂, y el B1 lineal el 100 %. Un diagnóstico de 5 minutos lo confirma o lo descarta. Si se confirma, hay hasta ~+0.0008 de CV sin tocar la etapa 1.
  3. **Helmholtz y régimen:** viento rotacional y divergente por separado, y FiLM condicionado al flujo medio del dominio.
- **Lo que falta:** +0.0011 de CV para llegar a +0.003 sobre A'. Equivale a ~+0.0017 en L̂ con la transferencia actual (~65 %), o menos si la Propuesta 2 funciona.
- **Probabilidad honesta de llegar a +0.003 sobre A':** 25–30 % con estas tres propuestas; 35–45 % sumando su lista de la sección 6.
- **Costo:** ≤ US$6.
- **Decisiones (sección 9):** finales **A''' + A'**. Para elegir finales, la regla de +0.003 ya no es el criterio correcto. El producto se cambia **una sola vez**, al congelar, y solo si la integración cuesta menos de medio día.

---

## 1. Lectura del hallazgo

### 1.1 Por qué funcionaron los canales cinemáticos

La divergencia, la vorticidad y la deformación son **combinaciones lineales de celdas vecinas** de U y V. Una convolución 3×3 las puede calcular exactas. Entonces la red no carecía de la información ni de la capacidad. Mi explicación es otra:

1. **Son diferencias pequeñas entre valores grandes.** Ustedes lo midieron: la parte dinámica de la diferencia entre celdas vecinas vale entre 0.14 y 0.59 en unidades estandarizadas, mientras cada celda varía con desvío ~1. Para obtener el gradiente, el filtro tiene que restar dos valores grandes con pesos casi exactamente opuestos.
2. **El entrenamiento castiga esas cancelaciones.**
   - El dropout (0.25–0.4, lo que más ayudó en la búsqueda) apaga a veces uno de los dos términos, y entonces el «gradiente» sale con un error enorme. La red aprende a no depender de restas finas.
   - El weight decay empuja contra los pesos grandes que hacen falta para amplificar una señal chica.
   - Con ~120 días muy autocorrelacionados, no hay datos para afinar esos filtros.
3. **Al precalcular la resta, la señal chica pasa a ser un canal propio**, con desvío 1 y robusto al dropout.

Esto es lo que en electrónica se llama **rechazo de modo común**: restar la parte compartida antes de amplificar. Lo prefiero a la hipótesis 5.1 («el ruido borra los gradientes») porque explica dos resultados que aquella no explica:
- **El ruido iid en los canales crudos resultó neutro** (3.6). Si el ruido fuera el problema principal, quitarlo habría ayudado.
- **El grupo cinemático es el que importa** y es casi todo lineal. No se trata de no linealidades difíciles de aprender (hipótesis 5.2), que sí aplicaría al déficit de presión de vapor, y ese grupo casi no aporta.

**Lo que esta lectura predice:** cualquier otra señal del tipo «diferencia pequeña entre valores grandes» que la red todavía calcule sola es candidata. Quedan al menos tres, y son la Propuesta 1.

### 1.2 Por qué no funcionó lo mío

| Prueba | Por qué falló |
|---|---|
| **Pérdida alineada** (−0.0009) | El cambio de pesos √f era de 6 a 12 %, irrelevante. El daño vino de quitar las 00 UTC. Las traté como capacidad desperdiciada y son lo contrario: las muestras con mejor señal (R² > 0.9), que anclan la relación GFS → WRF en el arranque y ayudan a aprender los rasgos compartidos. Su tabla lo confirma: las variantes sin 00 UTC rinden peor |
| **Viento × relieve en las cabezas** (−0.0017) | El viento del GFS interpolado a 3 km es suave. Multiplicado por la pendiente del DEM y promediado por bloque, queda casi una combinación fija de U y V por celda, que la cabeza ya podía formar con su mapa por celda. No agregó señal y sí parámetros en la parte más propensa a sobreajustar |
| **Wiener por modo** (−0.0007 a −0.0050) | Las pendientes por modo cambian entre cortes. Con 44 días y errores correlacionados, son ruido de estimación. Mi compuerta D miraba la pendiente promedio y no su estabilidad entre cortes; debió incluirla |
| **B1 truncado y pesos por zona** (≈ 0) | Los errores de gran escala de las piezas tienen correlación 0.90–0.99. No hay diversidad que explotar en la mezcla |

**Diferencia común con lo que funcionó:** lo útil entra al **tronco**, en la grilla del **GFS**, como **diferencia ya calculada**. Lo mío actuaba después (cabezas, pérdida, posproceso), donde no queda señal por rescatar.

### 1.3 Por qué esta mejora transfirió ~65 % y la de A' ~38 %

Coincido con su explicación 5.4 y agrego dos piezas, con sus propias tablas:

1. **Solapamiento.** Las U-Net de B1 se entrenan con la gran escala verdadera más ruido 2σ, así que aprenden a limpiar su entrada usando el GFS en t−3, t y t+3. Lo que la etapa 1 de A' sacó del GFS crudo, ellas en parte ya lo sacaban. Los diagnósticos cinemáticos no los podían formar, por la misma razón de la sección 1.1. Por eso tampoco sirvió dárselos directamente (3.5): entrenadas con la verdad más ruido, casi no necesitan el GFS para la gran escala.
2. **La mezcla tiene un tope propio.** La gran escala de la final superaba a L̂ por 0.0056 con A' y por 0.0049 con A''. La ventaja se achica: lo que la mezcla aporta por su cuenta se está agotando.
3. **Las piezas no transfieren igual.** Esto no lo mencionan y es la base de la Propuesta 2:

| Pieza sola | A' | A'' | A''' | Ganancia A' → A''' | Frente al B1 lineal |
|---|---|---|---|---|---|
| B1 lineal | 0.5093 | 0.5115 | 0.5125 | +0.0032 | 100 % |
| U-Net 15 km ×6 | 0.5090 | 0.5102 | 0.5106 | +0.0016 | 50 % |
| U-Net 21 km ×6 | 0.5088 | 0.5097 | 0.5098 | +0.0010 | 31 % |

   Con A' las tres piezas valían lo mismo (0.509). Ahora el B1 lineal se despega. Las U-Net, entrenadas para desconfiar de su entrada al doble del error real, **dejan pasar la mitad o menos** de cada mejora de L̂.

---

## 2. Cuánto falta y dónde

| | Valor |
|---|---|
| A''' sobre A' | +0.0019 de CV |
| Falta para +0.003 | **+0.0011** |
| Transferencia L̂ → CV en A''' | +0.0029 → +0.0019, ~66 % |
| L̂ necesario | **+0.0017** (de 0.6423 a ~0.6440) |
| Referencia | Los canales físicos dieron +0.0020 en L̂; el ruido suave, +0.0009 |

Hay dos caminos, y se suman:
- **Subir L̂ otros +0.0017** (Propuestas 1 y 3, y su lista).
- **Subir la transferencia** (Propuesta 2). Si las U-Net dejaran pasar todo, la cuenta gruesa del Anexo A da hasta ~+0.0008 de CV con la L̂ actual.

---

## 3. Propuesta 1: rechazo de modo común

**Idea:** precalcular las otras tres «diferencias pequeñas entre valores grandes» que la red hoy tiene que formar sola.

### 3.1 Anomalías por celda y hora (1a)

**Mecanismo.**
- Hoy cada canal se estandariza con una sola media y un solo desvío para todas las celdas. La varianza del canal queda dominada por el patrón estático del relieve y por el ciclo diario. La parte que cambia de un día a otro, que es la que predice la anomalía del WRF, es una fracción chica.
- Esto vale también para los canales cinemáticos: la divergencia del GFS tiene un patrón fijo forzado por su orografía.
- La red puede restar el patrón fijo con su mapa de posición, pero no reescalar por celda sin pesos grandes, y el ciclo diario por celda exige una interacción celda × hora.

**Implementación.**
- Con el train de cada corte: μ(canal, celda, hora del día) y σ(canal, celda, hora del día).
- σ se suaviza para no amplificar ruido: σ' = √(0.5·σ² + 0.5·σ̄²), con σ̄ el promedio de σ sobre las celdas para ese canal y hora.
- Anomalía: z = (x − μ) / σ', recortada a ±5.
- **Dos variantes, para no diluir** (su ronda 2 mostró que más canales con poca señal restan):
  - **1a-reemplazo:** los 42 canales físicos pasan de estandarización global a estandarización por celda y hora. No cambia el número de canales.
  - **1a-suma:** además, las anomalías de las 4 variables crudas solo en t (4 canales).
- Ruido suave: igual que en A''', solo sobre los 48 canales crudos.

**Por qué debería sumar sobre A''':** es el mismo mecanismo que ya rindió (+0.0020 en L̂), aplicado a un modo común que sigue presente, incluso dentro de los canales que funcionaron.

### 3.2 Incrementos desde las 00 UTC (1b)

**Mecanismo.**
- El WRF arranca a las 00 UTC desde el GFS. Lo que el WRF hace entre las 00 y la hora t se parece más a «lo que cambió el GFS desde las 00» que al valor absoluto del GFS en t.
- La red recibe el GFS de las 00 UTC y el de t como canales separados. El incremento es, otra vez, una resta de dos valores grandes que tiene que aprender.
- Su prueba «canales físicos también en las 00 UTC» empeoró. Es coherente con esta lectura: agregó otro valor absoluto, no la diferencia.

**Implementación.**
- Δ00(x) = x(t) − x(00 UTC del mismo día), para RH, T, U, V y los 5 cinemáticos. A las 00 UTC vale cero. Como la divergencia y la vorticidad son lineales, su incremento equivale a la divergencia y la vorticidad del incremento del viento.
- Estandarización por canal y **hora del día**, porque el tamaño del incremento crece con las horas desde el arranque.
- Solo en t: **9 canales**.
- Variante mínima: solo los 4 crudos (4 canales).

### 3.3 Sesgo estático como línea base de la salida (1c)

**Mecanismo.** La salida es GFS interpolado + residuo. El GFS interpolado tiene un sesgo fijo enorme frente al WRF (en T, RMSE/c de 1.75), y la red gasta capacidad y regularización en aprender un mapa que no cambia.

**Implementación.**
- sesgo(variable, celda, hora) = media en el train de (WRF en bloques − GFS interpolado en bloques).
- Salida = GFS interpolado + sesgo + residuo de la red (inicializado en cero).
- Se mantiene el GFS interpolado en la línea base para que el nivel estacional siga entrando por el GFS. Es más seguro para julio y agosto que usar la climatología del WRF.

**Expectativa baja:** la cabeza ya tiene mapa por celda y FiLM por hora. Lo incluyo porque es una línea de código.

### 3.4 Experimentos, compuertas y números

| # | Variante | Canales | Costo |
|---|---|---|---|
| 1.1 | 1a-reemplazo | 90 (igual que A''') | US$0.08 |
| 1.2 | 1a-reemplazo + 1a-suma | 94 | US$0.08 |
| 1.3 | A''' + Δ00 mínimo | 94 | US$0.08 |
| 1.4 | A''' + Δ00 completo | 99 | US$0.08 |
| 1.5 | A''' + 1c | 90 | US$0.08 |
| 1.6 | Lo que haya sumado, junto | | US$0.08 |
| Confirmación | La mejor, 5 semillas nuevas | | US$0.15 |
| Final | 8 semillas + B1 reentrenado + mezcla | | ~US$1.5 |

- **Compuerta de cribado (3 semillas, pareadas):** Δ ens + red ≥ +0.0010 contra la referencia de A''' con las mismas semillas, positivo en al menos 2 de 3 cortes y sin que ninguno baje más de 0.0010.
- **Compuerta de confirmación (5 semillas nuevas):** Δ L̂ ≥ +0.0008 y proxy ≥ +0.0005.
- **Ganancia esperada:** L̂ de +0.0005 a +0.0020 → CV de +0.0003 a +0.0013.
- **Probabilidad de completar sola el +0.003 sobre A':** ~20 %. De dar al menos +0.0005 de CV: ~35 %.
- **Aunque sola no gane,** una red con otra representación es buena candidata para combinar: ustedes vieron que combinar etapas 1 distintas siempre sumó.
- **Riesgo para el privado:** medio para 1a. En julio y agosto las anomalías contra la climatología de marzo a junio tendrán media distinta de cero en T y humedad. Eso es señal legítima, pero puede salirse de rango.
  - Chequeo: fracción de valores fuera de ±3 en cada canal, test contra validación.
  - Mitigación: aplicar 1a solo a los canales cinemáticos y a U y V, cuyo nivel casi no cambia con la estación, y dejar T y humedad como están.
  - El corte 3 es la mejor prueba disponible: si 1a gana en los cortes 1 y 2 y pierde en el 3, no se usa.
- **Producto:** μ y σ' son tablas fijas que van con los pesos. El costo en CPU es despreciable.

---

## 4. Propuesta 2: que las U-Net de B1 dejen pasar la mejora de L̂

### 4.1 Diagnóstico R (5 minutos, CPU, sin entrenar nada)

Con los OOF que ya tienen de A' y A''', para cada pieza de B1, variable y grupo de horas:

**respuesta = cov(ΔP, ΔL) / var(ΔL)**

- ΔL = L̂(A''') − L̂(A') en bloques de 15 km.
- ΔP = medias de bloque de la pieza en A''' − lo mismo en A'.
- Para el B1 lineal debe dar ~1. Predigo 0.3–0.6 para las U-Net.

Además, sobre las celdas y horas donde |ΔL| es grande: ¿el error de gran escala de la U-Net es mayor que el del B1 lineal? Eso mide cuánto cuesta la respuesta baja.

**Compuerta:** si las U-Net responden > 0.85, la Propuesta 2 se descarta y la diferencia de la tabla 1.3 tiene otra causa.

### 4.2 Dos arreglos, en orden de costo

**2a. Factor de ruido menor.**
- Hoy las U-Net se entrenan con 2σ del error real de la etapa 1. Ese factor se eligió con la etapa 1 vieja, cuando la curva era plana entre 1.5 y 2.
- Con una L̂ mejor, y con el B1 lineal ya por encima de las U-Net, vale la pena medir 1.0σ y 1.5σ.
- **Cambio de opinión:** el 28 puse este barrido entre lo que no haría, por esa curva plana. La tabla de la sección 1.3 es evidencia nueva en contra.
- Cribado con 3 semillas por tamaño de bloque: 2 tandas, ~US$1.2.

**2b. U-Net residual sobre el B1 lineal.**
- Salida = B1_lineal(ĉ) + δ(ĉ ruidosa, GFS en t−3, t, t+3), con δ inicializado en cero.
- La parte lineal deja pasar el 100 % de L̂ por construcción. La U-Net solo aprende la corrección no lineal y el detalle.
- En el entrenamiento, el término lineal recibe la **misma** entrada ruidosa que la red, para que δ aprenda también a limpiar.
- Solo aplica si hoy las U-Net no son ya residuales sobre el B1 lineal. Si lo son, se omite.
- Una tanda: ~US$0.6.

### 4.3 Números

- **Tope de la cuenta gruesa (Anexo A):** si las tres piezas ganaran lo que gana el B1 lineal, la mezcla subiría ~+0.0008 de CV.
- **Ganancia esperada realista:** de +0.0002 a +0.0006. Parte de lo que hoy «falta» en las U-Net lo compensa la mezcla subiendo el peso del B1 lineal.
- **Probabilidad de ≥ +0.0005 de CV:** ~25 %.
- **Compuerta:** las U-Net nuevas, solas, deben subir ≥ +0.0010 sobre las de A''' (0.5106 y 0.5098), y la mezcla ≥ +0.0004 en al menos 2 de 3 cortes.
- **Riesgo para el privado:** bajar el ruido hace a las U-Net más dependientes de L̂. Si en julio y agosto el error de la etapa 1 crece, pierden robustez. El corte 3 y la subida del público con A'' y A''' sugieren que L̂ aguanta la temporada seca. Con 1.5σ el riesgo es menor que con 1.0σ.
- **Producto:** mismo formato y mismo costo que hoy.

---

## 5. Propuesta 3: separación de Helmholtz y condicionamiento por régimen

### 5.1 Viento rotacional y divergente (3a)

**Mecanismo.**
- La divergencia y la vorticidad son derivadas: miran el viento a la escala de una celda. Sus contrapartes **integrales** son el viento divergente y el viento rotacional, que separan el campo completo en dos partes con significado físico distinto:
  - **rotacional:** el flujo de escala mayor, que el WRF hereda del GFS;
  - **divergente:** las circulaciones térmicas y orográficas, que el GFS resuelve mal con su relieve de 27 km y que el WRF reemplaza por las suyas.
- Es razonable que el WRF conserve una parte y corrija mucho la otra. Con U y V crudos, la red no puede tratarlas distinto sin aprender un operador que abarca toda la grilla y requiere cancelaciones exactas, el mismo problema de la sección 1.1 a mayor escala.

**Implementación.**
- Sobre la grilla de 17×13, en metros: resolver ∇²χ = divergencia y ∇²ψ = vorticidad, con χ = ψ = 0 en el borde.
- U_div = ∂χ/∂x, V_div = ∂χ/∂y; U_rot = −∂ψ/∂y, V_rot = ∂ψ/∂x.
- El resto (U − U_div − U_rot) es el flujo que atraviesa el dominio. La red lo obtiene de U crudo.
- El operador es una **matriz fija** de 221×221 que se calcula una vez (Anexo B.3).
- Canales: 4 (U_rot, V_rot, U_div, V_div) en t−3, t y t+3 → 12 canales. Variante mínima: solo en t.
- En un dominio limitado la separación no es única; depende de la condición de borde. No importa: es una transformación lineal fija y consistente.

### 5.2 FiLM por régimen de flujo (3b)

**Mecanismo.** Cómo responde el WRF al flujo depende del régimen: viento del este o del oeste frente a la cordillera, flujo fuerte o calma. Hoy el FiLM solo conoce la hora. Los canales concatenados entran sumando; el FiLM **multiplica**, y eso permite que el mismo rasgo espacial pese distinto según el régimen.

**Implementación.**
- Vector de régimen (7 números, promedios sobre el dominio en t): Ū, V̄, rapidez media, divergencia media, vorticidad media, y anomalías medias de T y de e.
- Se estandariza y se concatena al vector de FiLM (hora one-hot + seno y coseno), a través de una capa lineal chica (7 → 16) con dropout 0.2.
- Ruido suave en el entrenamiento: el vector se recalcula desde el GFS perturbado.

### 5.3 Números

| | Valor |
|---|---|
| Variantes | 3a mínima, 3a completa, 3b, 3a + 3b: ~US$0.35 |
| Compuertas | Las mismas de la sección 3.4 |
| Ganancia esperada | L̂ de 0 a +0.0010 → CV de 0 a +0.0006 |
| Probabilidad de ≥ +0.0005 de CV | ~15 % |
| Riesgo para el privado | Bajo en 3a (solo viento). Medio en 3b: los escalares de T y e se desplazan en la temporada seca. Variante segura: régimen solo con los 5 escalares de viento |
| Producto | Una multiplicación de matrices más. Despreciable |

---

## 6. Extras de bajo costo

Solo si sobra tiempo. Son extensiones de lo que ya funcionó como regularización.

### 6.1 Promedio sobre perturbaciones suaves en la inferencia
- El ruido suave funciona porque el GFS es una medición con error de la gran escala. Lo coherente es usarlo también al predecir: promediar la salida sobre K = 8 perturbaciones suaves del GFS (σ = 3 celdas, amplitud 0.1–0.2), con pares antitéticos (+ε y −ε).
- **No requiere reentrenar.** Se mide con los pesos de A''' en minutos.
- Esperado: de 0 a +0.0004 en L̂. Si da menos de +0.0003, se descarta.
- En el producto multiplica por K el costo de la etapa 1, que es la parte barata.

### 6.2 Mixup coherente entre horas vecinas
- La red está limitada por datos. Mezclar dos muestras del mismo día separadas por 1 a 3 horas, x = λ·x₁ + (1 − λ)·x₂ con el mismo λ para el objetivo, genera estados intermedios plausibles.
- Los canales no lineales (rapidez, advección, déficit de presión de vapor) se **recalculan** desde los campos mezclados, para que sean coherentes.
- λ ~ Beta(0.4, 0.4), aplicado al 50 % de los lotes. La hora del FiLM se mezcla igual (seno y coseno) o se toma la más cercana.
- Una variante: US$0.08. Esperado: de 0 a +0.0005 en L̂.

---

## 7. Protocolo: cómo no engañarse con mejoras de +0.0005

Ya van unas 40 variantes de etapa 1 evaluadas sobre los mismos 44 días. Con ruido entre semillas de ~±0.0005, **la mejor de muchas siempre parece mejor de lo que es**. Ustedes ya lo vieron con el «ruido 0.1».

1. **Cribado:** 3 semillas pareadas contra la referencia. Solo sirve para descartar.
2. **Confirmación:** 5 semillas **nuevas**, distintas de las del cribado, también pareadas. Una variante existe solo si pasa aquí.
3. **Estabilidad entre cortes:** positivo en al menos 2 de 3 cortes, y ninguno por debajo de −0.0010. Es la lección del Wiener.
4. **Promoción a final:** Δ CV ≥ +0.0005 sobre A''', con IC 90 % > 0 por bootstrap de días.
5. **Público:** un envío por cada paso confirmado, nunca para elegir entre variantes. Llevan tres pasos seguidos en que el público sube con el CV. Es buena señal y no hay que gastarla.
6. **Registro:** anotar cuántas variantes se probaron en cada familia. El repo será público y eso suma en reproducibilidad.

---

## 8. Lo que no haría

| Idea | Por qué |
|---|---|
| Más canales sin ablación | La ronda 2 mostró que 5 horas o las 00 UTC restan: cada canal con poca señal diluye. Cada grupo nuevo entra solo y se mide |
| Quitar las 00 UTC de la pérdida o cambiar los pesos por variable | −0.0009 medido (sección 1.2) |
| Cualquier cosa en las cabezas o con el DEM de 3 km en la etapa 1 | −0.0017 medido; el relieve fino ya lo ve la base |
| Calibración, Wiener o corrección por modo de la final | Las pendientes no son estables entre cortes |
| El corrector R del residuo grueso de la final (Terra) | Necesita OOF interiores del pipeline completo y cae en la atenuación que hundió al cross-fitting. Los errores de las piezas tienen correlación 0.90–0.99 |
| Canales físicos en las U-Net de B1 | −0.0008 medido; el fino está saturado |
| Más semillas o más hiperparámetros | 16 semillas: +0.0002. La búsqueda está saturada |
| Especialista U/V y cabezas auxiliares | Medidos: cero o negativo |
| Autoentrenamiento con pseudoetiquetas del test | No agrega información: el maestro es la misma L̂. Riesgo de reforzar sesgos de la temporada seca que no se pueden validar |
| Encoder preentrenado (ClimaX, Aurora) | El hallazgo va en la dirección contraria: rinde la representación física simple en una red chica. Un encoder grande no corre en el producto y requiere consulta. No mandaría la consulta |
| Penalización de dispersión | Con RMSE, la media condicional es lo óptimo, como ustedes dicen |

---

## 9. Opinión sobre las decisiones de la sección 8

### 9.1 Finales: A''' + A'

De acuerdo.
- **A''' es la mejor estimación:** +0.0019 con IC 90 % [+0.0011, +0.0028], 3 de 3 cortes, y el público subió en cada paso (+0.0021 y +0.0011).
- **A' es la cobertura correcta:** es la única candidata con otra etapa 1, sin canales nuevos. A'' es casi igual a A''' y no cubre nada.
- **Riesgo que vigilaría:** los canales de humedad (e, déficit de presión de vapor) son los más expuestos a salirse de rango en julio y agosto, y la ablación dice que casi no aportan (−0.0002 al quitarlos). El público dice que no hay problema, así que no los quitaría. Sí revisaría sus percentiles en el test (sección 11).
- Si algo de esta ronda se confirma, la pareja pasa a ser **la nueva mejor + A'**.

### 9.2 ¿Relajar la regla de +0.003?

**Para elegir finales, sí.** La regla se pensó para no perseguir ruido del tablero. La pregunta ahora es otra: ¿A''' es mejor que A'? El límite inferior del IC (+0.0011) está por encima de cero, mejora en los 3 cortes, y hay una confirmación independiente en julio y agosto (el público). Eso alcanza.

**Advertencia:** A''' es la ganadora de muchas variantes, así que su +0.0019 está algo inflado por selección. La subida del público (+0.0032 en total) es la evidencia que más pesa, porque esos días no participaron en la selección.

### 9.3 Modelo del producto

- La rúbrica no distingue entre 0.5179 y 0.5199: el producto puntúa por valor para el usuario, uso de punta a punta, originalidad, reproducibilidad y video. Las dos opciones cumplen la regla de usar los pesos de una final.
- **Recomendación:** no cambiar ahora. Cambiar **una sola vez**, el 2 o 3 de diciembre, al mejor modelo confirmado en ese momento, y **solo si** quien integra estima menos de medio día con la recalibración de heladas y estaciones incluida. Si cuesta más, el producto se queda con A', que sigue siendo final.
- **A favor del cambio:** el relato «el producto corre nuestro mejor modelo» es más limpio para el video, y los canales físicos son un buen punto de originalidad. Vale algo, no medio día de alguien en la última semana.

### 9.4 ¿Seguir o cerrar?

**Seguir hasta el lunes 30, con una persona.** Cambié de opinión porque cambió la evidencia: hay una veta que rinde, cada prueba cuesta centavos y el segundo cupo permite aprovechar una mejora sin tocar el producto. El resto del equipo, en el producto.

---

## 10. Calendario, costo y probabilidades

| Día | Qué | Costo |
|---|---|---|
| **Vie 27, tarde** | Diagnóstico R (CPU). Extra 6.1 (sin entrenar). Cribado de la Propuesta 1 (6 variantes) | ~US$0.5 |
| **Sáb 28** | Confirmación de lo que pase de la Propuesta 1. Propuesta 2 si R lo respalda. Cribado de la Propuesta 3 y del extra 6.2 | ~US$2.5 |
| **Dom 29** | Etapa 1 final con lo confirmado (8 semillas), B1 reentrenado, mezcla, evaluación completa | ~US$2 |
| **Lun 30** | Un envío público si hay paso confirmado. **Cierre de la métrica** | |
| 1 a 3 dic | Decisión única sobre el modelo del producto. Congelamiento | |

**Costo total:** ≤ US$6.

| Línea | Ganancia esperada de CV sobre A''' | P(≥ +0.0005) |
|---|---|---|
| Propuesta 1 | +0.0003 a +0.0013 | ~35 % |
| Propuesta 2 | +0.0002 a +0.0006 | ~25 % |
| Propuesta 3 | 0 a +0.0006 | ~15 % |
| Extras | 0 a +0.0003 | ~10 % |
| **Las tres juntas: P(llegar a +0.003 sobre A')** | | **25–30 %** |
| **Con su lista de la sección 6** | | **35–45 %** |

Las ganancias no se suman linealmente: las Propuestas 1 y 3 compiten por la misma señal. La Propuesta 2 es la más independiente, porque actúa en otra etapa.

---

## 11. Riesgos para el privado

| Riesgo | Chequeo | Acción |
|---|---|---|
| Canales fuera de rango en la temporada seca (los 14 actuales y los nuevos) | Para cada canal, fracción del test fuera de los percentiles 0.5 y 99.5 del train, comparada con la de validación | Recortar a esos percentiles. Si un canal de humedad supera el 5 %, considerar quitarlo (la ablación dice que cuesta ~0.0002) |
| Anomalías de 1a con media desplazada | Media y desvío de cada canal de anomalía en el test | Limitar 1a al viento y los cinemáticos |
| U-Net de B1 con menos ruido, más sensibles a L̂ | Comparar por corte; mirar el corte 3 | Preferir 1.5σ sobre 1.0σ si empatan |
| Derivadas en el borde de la grilla (unilaterales) | El dominio del WRF está en el centro; revisar que ninguna celda de borde tenga peso alto en la proyección | Ninguna, si se cumple |
| Selección sobre los mismos 44 días | Protocolo de la sección 7 | Semillas nuevas en la confirmación |

---

## Anexo A. Cuentas

```
Falta para +0.003 sobre A':   0.0030 − 0.0019 = 0.0011
Transferencia en A''':        ΔCV / ΔL̂ = 0.0019 / 0.0029 = 0.66
L̂ necesario:                  0.0011 / 0.66 = 0.0017   (0.6423 → ~0.6440)

Transferencia por pieza (A' → A'''):
  B1 lineal    0.5093 → 0.5125   +0.0032   (100 %)
  U-Net 15 km  0.5090 → 0.5106   +0.0016   ( 50 %)
  U-Net 21 km  0.5088 → 0.5098   +0.0010   ( 31 %)

Tope grueso de la Propuesta 2:
  La mezcla ganó +0.0019 con piezas que ganaron +0.0032 / +0.0016 / +0.0010.
  Si las tres ganaran +0.0032, la mezcla ganaría como mucho ~+0.0027 a +0.0030
  (la base y las 00 UTC no cambian). Diferencia: hasta ~+0.0008 a +0.0011.
  Realista: un tercio a la mitad de eso, porque la mezcla ya compensa
  dándole más peso al B1 lineal.
```

## Anexo B. Código de referencia (probado con datos sintéticos)

Bocetos para orientar. Ajusten nombres, orden de ejes (cuál de 17 y 13 es latitud) y reglas de horas faltantes a `scripts/etapa1_fisica.py`.

### B.1 Anomalías por celda y hora (1a)

```python
import numpy as np

def ajustar_clim(x, hora, mezcla=0.5):
    """x: (n, C, 17, 13) canales en unidades físicas, solo TRAIN del corte.
    hora: (n,) hora UTC 0..23. Devuelve mu y sigma de forma (24, C, 17, 13)."""
    C = x.shape[1]
    mu = np.zeros((24, C, 17, 13)); sg = np.ones((24, C, 17, 13))
    for h in range(24):
        m = hora == h
        if m.sum() < 5:
            continue
        mu[h] = x[m].mean(0)
        s2 = x[m].var(0)
        s2_medio = s2.mean(axis=(1, 2), keepdims=True)       # promedio sobre celdas
        sg[h] = np.sqrt(mezcla * s2 + (1 - mezcla) * s2_medio)
    return mu, np.maximum(sg, 1e-6)

def anomalia(x, hora, mu, sg, tope=5.0):
    return np.clip((x - mu[hora]) / sg[hora], -tope, tope)
```

### B.2 Incrementos desde las 00 UTC (1b)

```python
import numpy as np
import pandas as pd

def incremento_00(x, tiempos):
    """x: (n, C, 17, 13) horario y contiguo; tiempos: DatetimeIndex UTC.
    Devuelve x(t) − x(00 UTC del mismo día). Días sin su hora 00 quedan en 0."""
    dia = tiempos.floor("D")
    pos = pd.Series(np.arange(len(tiempos)), index=tiempos)
    out = np.zeros_like(x)
    for i, d in enumerate(dia):
        if d in pos.index:
            out[i] = x[i] - x[pos[d]]
    return out

def estandarizar_por_hora(d, hora, mask_train):
    """Un desvío por canal y hora del día, con el train."""
    out = np.zeros_like(d)
    for h in range(24):
        m = hora == h
        if (m & mask_train).sum() < 5:
            continue
        s = d[m & mask_train].std(axis=(0, 2, 3), keepdims=True)
        out[m] = d[m] / np.maximum(s, 1e-6)
    return out
```

### B.3 Separación de Helmholtz como operador fijo (3a)

```python
import numpy as np

def _inv_laplaciano(ny, nx, dy, dx):
    """Inversa del laplaciano de 5 puntos en el interior, con borde = 0."""
    idx = -np.ones((ny, nx), int)
    idx[1:-1, 1:-1] = np.arange((ny - 2) * (nx - 2)).reshape(ny - 2, nx - 2)
    A = np.zeros(((ny - 2) * (nx - 2),) * 2)
    for j in range(1, ny - 1):
        for i in range(1, nx - 1):
            k = idx[j, i]
            A[k, k] = -2 / dx**2 - 2 / dy**2
            for jj, ii, w in ((j, i - 1, 1 / dx**2), (j, i + 1, 1 / dx**2),
                              (j - 1, i, 1 / dy**2), (j + 1, i, 1 / dy**2)):
                if idx[jj, ii] >= 0:
                    A[k, idx[jj, ii]] = w
    return np.linalg.inv(A)

class Helmholtz:
    def __init__(self, ny=17, nx=13, dy=27750.0, dx=27400.0):
        self.ny, self.nx, self.dy, self.dx = ny, nx, dy, dx
        self.Ainv = _inv_laplaciano(ny, nx, dy, dx)

    def _poisson(self, f):
        p = np.zeros(f.shape)
        sol = f[..., 1:-1, 1:-1].reshape(*f.shape[:-2], -1) @ self.Ainv.T
        p[..., 1:-1, 1:-1] = sol.reshape(*f.shape[:-2], self.ny - 2, self.nx - 2)
        return p

    def __call__(self, u, v):
        """u, v: (..., ny, nx) en m/s. Devuelve u_rot, v_rot, u_div, v_div."""
        ddy = lambda a: np.gradient(a, self.dy, axis=-2)
        ddx = lambda a: np.gradient(a, self.dx, axis=-1)
        chi = self._poisson(ddx(u) + ddy(v))        # divergencia
        psi = self._poisson(ddx(v) - ddy(u))        # vorticidad
        return -ddy(psi), ddx(psi), ddx(chi), ddy(chi)
```

### B.4 Diagnóstico R: respuesta de cada pieza a la mejora de L̂ (Propuesta 2)

```python
import numpy as np

def respuesta(pieza_nueva, pieza_vieja, L_nueva, L_vieja):
    """Todo en bloques de 15 km: (n, 14, 7), una variable y un grupo de horas.
    Devuelve cuánto de cada cambio de L̂ aparece en la gran escala de la pieza."""
    dP = (pieza_nueva - pieza_vieja).ravel()
    dL = (L_nueva - L_vieja).ravel()
    dP -= dP.mean(); dL -= dL.mean()
    return float(dP @ dL / (dL @ dL))

# Esperado: B1 lineal ≈ 1.0. Si las U-Net dan > 0.85, se descarta la Propuesta 2.
```

### B.5 Ruido suave antitético para la inferencia (extra 6.1)

```python
import numpy as np
from scipy.ndimage import gaussian_filter

def ruido_suave(shape, sigma=3.0, rng=None):
    """shape: (C, 17, 13). Ruido con correlación espacial y desvío 1 por canal."""
    rng = rng or np.random.default_rng()
    e = gaussian_filter(rng.standard_normal(shape), sigma=(0, sigma, sigma), mode="nearest")
    return e / e.std(axis=(1, 2), keepdims=True)

def predecir_promediado(red, x_crudo, recalcular_fisicos, K=8, amp=0.15, seed=0):
    """Promedia la salida sobre K perturbaciones (K/2 pares +ε, −ε) de los canales crudos.
    recalcular_fisicos: función que arma la entrada completa desde los crudos, o None."""
    rng = np.random.default_rng(seed)
    salidas = []
    for _ in range(K // 2):
        e = amp * ruido_suave(x_crudo.shape, rng=rng)
        for s in (+1, -1):
            xp = x_crudo + s * e
            salidas.append(red(recalcular_fisicos(xp) if recalcular_fisicos else xp))
    return np.mean(salidas, axis=0)
```
