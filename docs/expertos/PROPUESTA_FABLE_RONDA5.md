# Propuesta de Opus · Ronda 5
**Equipo SciTeX · Hackathon IA PUCP 2026 · Downscaling GFS → WRF (3 km) en la Cordillera Blanca**
**Fecha:** sábado 28 de noviembre de 2026 (Lima)
**Responde a:** `RESPUESTA_EXPERTOS_28NOV_RONDA5.md`, sección 5
**Punto de partida:** P1LHT (CV 0.52362, público 0.52415)

---

## Índice

0. Resumen
- A. Diagnóstico
- B. Tres cambios de método
- C. Lista completa de todo lo demás
- D. Respuestas cortas
- E. Orden de trabajo para los 4 días
- Anexo A. Cuentas
- Anexo B. Código de referencia (probado con datos sintéticos)

---

## 0. Resumen

- **No veo un cambio de método que dé +0.005 con probabilidad razonable.** Para 0.53 en el público faltan +0.0058. Le doy **5–10 %**. Prefiero decirlo antes que venderles un salto.
- **Por qué:** +0.005 exige bajar ~3.3 % el error cuadrático de gran escala de la predicción final. Es tanto como todo lo ganado desde A' hasta hoy (2.7 %), y la etapa 1 ya no responde a nada con esta entrada.
- **La única apuesta con tamaño de salto** es cambiar otra vez el estado intermedio: en vez de bloques cuadrados, bloques separados por altura (B.1). El único salto grande del proyecto vino de cambiar el objetivo, y esta es la siguiente versión de esa idea. Tiene una compuerta **gratis, de 10 minutos en CPU**, que la mata o la deja viva hoy mismo.
- **Donde cada punto de CV sí llega al público** es el B1 lineal. Propongo tres formas de hacerlo más expresivo con la misma contracción que ya les funcionó (B.2). Solo CPU.
- **Tercera:** subir la otra mitad de la gran escala, la base, que quedó dos generaciones atrás (B.3). Es de su propia lista y no aparece corrida.
- **Suma realista de las tres:** +0.001 a +0.003 de CV.
- **Corrijo una afirmación mía del 26:** dije que el detalle fino estaba en su piso. Lo calculé con el oráculo de 0.675 que tenían entonces. Con el de hoy (0.7128), no lo está (sección A.2).

---

## A. Diagnóstico

### A.1 Cuánto vale cada parte

Con su sección 2 (P1LHT). «MSE» es el error cuadrático medio; lo separo en gran escala (bloques de 15 km) y detalle fino.

| | RH | T | U | V | Las cuatro |
|---|---|---|---|---|---|
| Ganancia de score por bajar 10 % el MSE de **gran escala** | +0.0028 | +0.0025 | +0.0034 | +0.0041 | **+0.0129** |
| Ganancia de score por bajar 10 % el MSE **fino** | +0.0012 | +0.0021 | +0.0036 | +0.0040 | **+0.0109** |

| Meta | Baja necesaria del MSE de gran escala de la final | Referencia |
|---|---|---|
| +0.003 | 2.0 % | |
| +0.005 | **3.3 %** | De A' a hoy bajó 2.7 % (0.6450 → 0.6498) |
| +0.0058 (0.53 en el público) | 3.8 % | |

Estas cifras ya incluyen que, cuando mejora la gran escala, el fino mejora un poco con ella (ver A.2). Sin ese arrastre, +0.005 pediría 3.9 %.

### A.2 Tres lecturas de sus techos

**1. El «techo de detalle fino» (0.6498) no es margen del paso a 3 km.**
- Con la gran escala verdadera, su B1 lineal llega a 0.7128. Eso deja un error fino de 0.287 (RMSE/c medio).
- El error fino actual es 0.321.
- Entonces, del MSE fino de hoy, **~80 % seguiría ahí aunque la gran escala fuera perfecta**, y ~20 % es error de gran escala que el B1 propaga al detalle.
- Ese 20 % solo baja mejorando la gran escala. El 80 % es detalle que los bloques cuadrados **no determinan**. Ahí apunta B.1.

**2. Casi todo el error aparece en las primeras 3 horas.**
- A las 00 UTC el error es 0.097. A las 03 UTC ya es 0.460, y después se queda entre 0.47 y 0.55.
- Si fuera caos que crece dentro del WRF, crecería de a poco durante el día. No lo hace: salta apenas el WRF se acomoda a su propio relieve.
- Mi lectura: lo que falta es el **estado en altura del GFS** (viento y estabilidad por niveles), que el WRF usa al arrancar y que la data oficial no trae. Por eso ninguna arquitectura lo recupera.

**3. La mezcla no tiene margen.** Los errores de las piezas tienen correlación de 0.90 a 0.99.

**Sobre el oráculo:** el 26 de noviembre era 0.675 y hoy es 0.7128. La diferencia es mucho mayor que lo que suman el mapa por hora y la antigüedad. Conviene confirmar cuál vale, porque toda la lectura 1 depende de eso. Un desglose del oráculo por variable y hora lo aclara.

### A.3 Respuesta: ¿dónde está el margen para +0.005?

| Lugar | ¿Hay margen? | Comentario |
|---|---|---|
| **Gran escala** (GFS → bloques) | Es donde está casi todo el error, pero **no responde** | Haría falta otro salto como el de A'. Siete arquitecturas, 33 configuraciones y el peso por antigüedad dieron ±0.0005. Falta información, no modelo |
| **Paso a 3 km** | **Sí, si cambia el estado intermedio** | El 80 % del error fino no depende de los bloques cuadrados. Parte puede depender de algo que sí se puede predecir: el contraste por altura dentro de cada bloque (B.1) |
| **B1 lineal** | Poco, pero se traslada | +0.0003 a +0.0012 más (B.2) |
| **Mezcla** | No | Correlación 0.90–0.99 |
| **Traslado a julio y agosto** | Hay +0.004 de CV que no llegó al público (A5) | No se arregla con otro método. Se decide en la elección de finales |

---

## B. Tres cambios de método

Ordenados por ganancia esperada sobre costo. Las probabilidades son estimaciones mías.

### B.1 Cambiar otra vez el estado intermedio: bloques separados por altura

**Mecanismo.**
- Un bloque de 15 o 21 km mezcla píxeles de cresta y de fondo de valle. Son dos regímenes distintos:
  - de noche, el valle se enfría y queda aislado (inversión), mientras la cresta sigue al aire libre;
  - el viento de cresta sigue al flujo de escala mayor, y el del valle a la circulación térmica.
- La media del bloque no distingue esos dos estados. El B1, que solo recibe la media, no puede reconstruir el contraste. Eso es parte del 80 % del error fino que no depende de la gran escala.
- Las U-Net de 3 km podrían aprenderlo, pero con una pérdida por píxel y poco dato no lo hacen. Es la misma situación que resolvió la etapa 1: **un agregado limpio, con una red dedicada, rinde más que esperar que lo aprenda una red de 3 km.**

**Hipótesis.** El contraste por altura dentro del bloque (a) explica una parte medible del detalle fino y (b) se puede predecir desde el GFS: una noche despejada y calmada, que el GFS sí ve, es una noche de inversión fuerte.

**El estado nuevo.** Para cada bloque de 21 km (10×5), dos números por variable: la media de los píxeles sobre la mediana de altura del bloque y la media de los que están debajo. Son 100 números por variable, casi lo mismo que la grilla de 15 km (98), así que la comparación es limpia.

**Implementación.**

| Paso | Archivo | Qué se hace | Costo |
|---|---|---|---|
| 0 | `presupuesto_error.py` | Fracción del MSE por tercil de altura, por variable y hora (B.3 del anexo). Si el error se concentra en un tercil, es buena señal | CPU, 5 min |
| 1 | `diag_b1hora.py` | **Oráculo** del B1 lineal con latentes verdaderos: 15 km (referencia 0.7128), 21 km × 2 bandas, 15 km × 2 bandas, y la cota con los 98 primeros componentes principales del campo de 3 km | CPU, 10 min |
| 2 | `etapa1_fisica.py` | La cabeza de 21 km predice 8 canales (4 variables × 2 bandas) en vez de 4. Se agregan dos matrices fijas de proyección (interpolación bilineal + media de cada banda), igual que la actual. Residuo sobre el GFS interpolado y promediado por banda. La cabeza de 15 km no se toca | 0.1 GPU-h (~US$0.10) |
| 3 | `eval_b1lin.py` | Piezas lineales nuevas sobre las bandas (global, por hora, temporal), como piezas extra de la mezcla | CPU |
| 4 | `run_b1.py` | U-Net de B1 con las bandas como entrada, solo si el paso 3 suma | 0.6 GPU-h |

Para la combinación de la gran escala, las bandas de la base se obtienen promediando sus predicciones de 3 km con las mismas matrices.

**Compuertas.**

| # | Mide | Pasa si |
|---|---|---|
| 1a | Cota con 98 componentes principales | Supera a 0.7128 por ≥ 0.02. Si no, ningún estado de ese tamaño puede sumar y **se cierra aquí** |
| 1b | Oráculo con bandas | 21 km × 2 bandas ≥ 0.7128 + 0.008, o 15 km × 2 bandas ≥ + 0.015, en los 3 cortes |
| 2 | Etapa 1 con bandas (5 semillas pareadas) | La cabeza de 15 km no empeora más de 0.0005, y el B1 lineal de bandas, solo y con las bandas predichas, supera al B1 lineal actual solo por ≥ 0.0015 |
| 3 | Mezcla | ≥ +0.0010 de CV, con el corte 3 a favor |

**Ganancia esperada.**
- Probabilidad de pasar 1a y 1b: ~35 %. De pasar además la 2: ~15 % en total.
- Si pasa: **+0.002 a +0.005 de CV.** Probabilidad de ≥ +0.005: 3–5 %.
- Traslado: la parte de B1 es una relación interna del WRF y debería trasladarse. La parte de etapa 1 conviene entrenarla en las dos representaciones (global y por celda y hora), para conservar la estructura de P1.

**Variante si 1b falla pero 1a pasa:** regiones coherentes en vez de bandas. Se agrupan los píxeles según cómo covarían sus anomalías (k-means, ~100 grupos por variable) y el estado es la media de cada grupo. Misma mecánica de matriz fija.

### B.2 B1 lineal más expresivo, con la misma contracción

**Mecanismo.** Lo que mejora el B1 lineal llega al público porque es una relación del WRF consigo mismo: no depende del GFS ni de la estación (D.2). Su mapa por hora funcionó porque es una corrección chica sobre un mapa global, muy contraída. Los coeficientes por régimen fallaron porque eran continuos y sin esa contracción. Propongo tres extensiones que respetan el molde que funcionó.

| | Qué es | Por qué tendría sentido | Parámetros nuevos |
|---|---|---|---|
| **a. Asimetría** | Agregar, como entradas, el valor absoluto de los 12 primeros modos de la gran escala de cada variable | Un mapa lineal obliga a que una anomalía positiva y una negativa produzcan patrones opuestos. No es cierto para RH (se satura en 100 %) ni para el viento (barlovento y sotavento no son simétricos) | 48 entradas |
| **b. Mapa por grupo discreto** | La misma fórmula del mapa por hora, con grupos = sector del viento medio del dominio (4), o día/noche × sector (8) | Es su «régimen», pero discreto y contraído hacia el global. Es exactamente el molde del mapa por hora | Los de un mapa por grupo, con λ alto |
| **c. Entre variables** | Si hoy cada variable se reconstruye solo desde su propia gran escala: agregar los 12 primeros modos de las otras tres | El detalle de T depende del viento (mezcla, föhn). El del viento depende del contraste térmico | 36 entradas |

**Implementación.** Todo en `diag_b1hora.py` y `eval_b1lin.py`, sobre el **residuo** del B1 lineal actual, de modo que si no suman dan cero. Código en B.2 del anexo.

**Compuerta**, la misma secuencia que usaron para el mapa por hora:
1. oráculo ≥ +0.0010 en los 3 cortes;
2. con la gran escala de A5 ≥ +0.0005;
3. en la mezcla ≥ +0.0002 con IC 90 % > 0.

**Ganancia esperada.** Oráculo +0.001 a +0.004. En la mezcla, **+0.0003 a +0.0012 de CV**, con traslado cercano al 100 %. Probabilidad de ≥ +0.0005: ~40 %.

**Costo.** Solo CPU.

### B.3 Una segunda familia fuerte para la gran escala

**Mecanismo.**
- La gran escala combina dos familias: la base (modelos de 3 km) y las redes de bloques.
- Con A', la base (0.6278) y la red (0.6330) juntas dieron 0.6394: **+0.0064 sobre la mejor de las dos**. Eso implica errores con correlación ~0.90.
- Hoy la red sola da 0.6445 y la combinación 0.6476: solo **+0.0031**. La red mejoró dos generaciones (canales físicos, ruido suave, celda y hora) y la base sigue donde estaba.
- Si la base sube, la combinación recupera parte de esa diferencia.

**Implementación.** En los scripts que entrenan las U-Net de la base (las que alimentan `eval_23dp.py`): agregar los 14 canales físicos con estandarización **global** y el ruido suave en los canales crudos. Solo lo que ya se trasladó al público, sin celda y hora. Se mide únicamente su gran escala (medias de bloque de su salida).

**Compuerta.**
1. Sonda barata: reentrenar **una** de las 4 U-Net (3 cortes). Sigue solo si su gran escala sube ≥ +0.005.
2. Las 4: la combinación de gran escala sube ≥ +0.0015 sobre 0.6476, en al menos 2 de 3 cortes.

**Ganancia esperada.** Gran escala +0.0007 a +0.0025 → **CV +0.0005 a +0.0016.** Depende de cuánto se parezcan los errores de las dos familias después de darles los mismos canales (Anexo A). Probabilidad de ≥ +0.001 de CV: ~30 %.

**Costo.** Sonda: ~1 GPU-h. Completo: 3 a 4.5 GPU-h (US$3–5, su estimación del 27).

**Advertencia.** Los canales físicos empeoraron las U-Net de B1, pero esas reciben la gran escala verdadera y casi no necesitan el GFS. Las de la base dependen del GFS para todo, como la etapa 1.

---

## C. Lista completa de todo lo demás

Una línea por idea. «Esperado» es CV sobre P1LHT, salvo indicación.

### C.1 Vale la pena, barato

| # | Idea | Esperado | Costo |
|---|---|---|---|
| 1 | Pieza temporal con mapa por hora y con ventana t−6…t+6, contraída hacia la actual | +0.0002 a +0.0005 | CPU |
| 2 | Pieza temporal y mapa por hora también sobre la gran escala de 21 km | +0.0001 a +0.0003 | CPU |
| 3 | τ de antigüedad distinto por variable en el B1 lineal, elegido en el oráculo | +0.0001 a +0.0003 | CPU |
| 4 | Pesos de la mezcla contraídos hacia iguales, o elegidos por el peor corte en vez del promedio | CV ≤ 0; posible ganancia en el público, como P1 | CPU |
| 5 | Comité con los pipelines que ya existen (A6, A5kin) como miembros de P1, con promedio simple | 0 a +0.0008 en el público | 0.7 GPU-h cada uno si falta su B1 |
| 6 | Objetivo de la etapa 1 suavizado en el tiempo: anomalías promediadas en t−1, t, t+1 | Gran escala 0 a +0.001 | 0.1 GPU-h |
| 7 | Bagging por bloques de días en la etapa 1, en vez de solo semillas | Gran escala 0 a +0.001 | 0.2 GPU-h |
| 8 | Mixup entre horas vecinas, recalculando los canales no lineales (mi extra del 29; no aparece corrido) | Gran escala 0 a +0.0005 | 0.1 GPU-h |
| 9 | U-Net de B1 con la gran escala en t−3 y t+3 (D.3) | +0.0002 a +0.0005 | 0.6 GPU-h |
| 10 | Modelo lineal de gran escala con τ = 60 como pieza extra de la combinación de gran escala | Gran escala 0 a +0.001 | CPU |

### C.2 Dudosas, pero baratas de descartar

| # | Idea | Esperado | Costo |
|---|---|---|---|
| 11 | Etapa 1 entrenada a través del B1 lineal congelado, con la pérdida de 3 km (Terra, Hydrogen; no corrida) | 0 a +0.0005 | 0.2 GPU-h |
| 12 | Tercera escala (~42 km o media del dominio) como cabeza y como entrada del B1 lineal | 0 a +0.0005 | 0.2 GPU-h |
| 13 | Declinación solar en el FiLM (D.1) | CV ~0; posible valor en el test | 0.1 GPU-h. Difícil de validar |
| 14 | Pseudoetiquetas del periodo objetivo: red entrenada con el train más el GFS del test, etiquetado por P1 | 0 a +0.001 | 0.3 GPU-h. Se puede emular por corte |
| 15 | Alinear las estadísticas de los rasgos internos entre train y test | 0 a +0.001 | 0.3 GPU-h. Inestable |
| 16 | Otra arquitectura de etapa 1 con los mismos canales, para combinar (su lista del 27) | 0 a +0.0005 | 1–2 GPU-h |
| 17 | Términos cuadráticos entre los 6 primeros modos del viento en el B1 lineal | 0 a +0.0003 | CPU |
| 18 | Corrección con kernel sobre los 12 primeros modos (se apaga sola lejos del train) | 0 a +0.0005 | CPU |

### C.3 Diagnósticos gratis

| # | Qué | Para qué |
|---|---|---|
| 19 | Oráculo por variable y hora | Saber dónde está el 0.287 de error fino que no depende de los bloques |
| 20 | MSE por tercil de altura | Decide si B.1 tiene sentido antes de programarlo |
| 21 | Saltos del GFS a las 00, 06, 12 y 18 UTC | Saber si la serie horaria viene de una sola corrida o de varias pegadas. El WRF usa una sola |
| 22 | Ganancia de cada cambio **solo en el corte 3** | Es el corte más parecido al test. Lo usaría como desempate |

### C.4 No repetir

| Idea | Por qué |
|---|---|
| Más semillas, hiperparámetros, ancho o profundidad | Saturado (16 ≈ 8; 33 configuraciones) |
| Arquitecturas de etapa 1: FNO, día completo, TCN, atención | −0.018 a +0.0001 |
| Peso por antigüedad en las redes | Medido: pierde |
| Pesos por parecido al test | Sin solape entre train y test (AUC 0.93–0.99) |
| Calibración, Wiener por modo, reconciliación, suavizado de la salida | Los coeficientes cambian entre cortes |
| Coeficientes por régimen continuos | −0.0014 a −0.053 |
| Climatologías fijas de nivel (humedad por celda y hora, sesgo estático, anomalías crudas) | Envejecen: fallan en el corte 3 o en el test |
| Memoria o historia del GFS | El error persiste, pero el GFS no lo anticipa |
| Especialista U/V, cabezas auxiliares, pérdida alineada | Cero o negativo |
| Cross-fit de B1, ruido 1.0–1.5σ, refinador, canales físicos en las U-Net de B1 | Cero o negativo |
| GBM, ridge en componentes principales, TabPFN para la gran escala | 0.50 a 0.56 contra 0.64 |
| Encoder preentrenado (ClimaX, Aurora) | Ve las mismas 4 variables; no corre en el producto; requiere consulta |
| Modelos generativos o de difusión | La métrica es RMSE: pide la media, no muestras |
| Análogos o vecinos más cercanos | ~130 días no alcanzan |
| Ajustar algo con el tablero | Fuera de la regla 7d |

### C.5 No es método, pero pesa más que varias de arriba

**Finales:** P1LHT (o su sucesora) + la mejor versión única en CV (A5 + B' con las piezas lineales nuevas, 0.52519). Cubren la misma duda de la ronda 4: si lo de celda y hora no se traslada, gana el promedio; si se traslada, gana la versión única.

---

## D. Respuestas cortas

### D.1 ¿Qué señal de la data oficial queda sin usar?

Ninguna que agregue un **predictor** nuevo: el estado en altura no está. Lo que queda son formas más eficientes de usar lo mismo.

| Señal | Estado | Valor |
|---|---|---|
| **Estructura interna del WRF:** altura dentro del bloque (DEM de 3 km), asimetrías, relación entre variables | Sin usar en el estado intermedio | La más valiosa (B.1, B.2) |
| **GFS del test, sin etiquetas** | Sin usar | Bajo. Sirve para adaptar, no para predecir mejor. P1 ya hace la parte robusta. Los pesos por parecido fallan porque train y test no se superponen |
| **Geometría solar** | Sin usar | Incierto. Es un dato exacto, sin data externa. Respecto del solsticio, **el test es el espejo de mayo**: el 2 de julio equivale al 8 de junio y el 4 de agosto al 6 de mayo. Para lo que depende del sol, el test cae dentro del train |
| **Corrida del GFS** (saltos cada 6 h) | Sin revisar | Diagnóstico gratis |
| **Persistencia del error de un día al siguiente** | No se puede usar | Necesita etiquetas del día anterior |

### D.2 ¿Por qué se traslada el B1 lineal y no la estandarización por celda y hora?

Tres razones que se suman:

1. **Qué relación aprende cada uno.**
   - El B1 lineal aprende WRF grueso → WRF fino. Es una relación del WRF con su propio relieve, entrenada con la verdad. En julio el relieve es el mismo.
   - La etapa 1 aprende GFS → WRF, que sí cambia con la estación. Su propia prueba lo muestra: el peso por antigüedad da +0.0037 en el modelo lineal de gran escala, y crece en los cortes tardíos.
2. **Cuánto se buscó.** Los cambios del B1 lineal son tres decisiones de poca capacidad. A5 es la ganadora de decenas de variantes de etapa 1 evaluadas sobre los mismos 44 días.
3. **Qué pasa en el corte 3.** El mapa por hora gana en los tres cortes (+0.0014, +0.0001, +0.0009). La etapa 1 por celda y hora gana +0.0060 y +0.0083 en los dos primeros y **−0.0001 en el tercero**, que es el más cercano al test.

**Implica:** invertir en relaciones del WRF consigo mismo (B.1 y B.2) y, para cualquier cambio de etapa 1, exigir ganancia en el corte 3 y en la versión con estandarización global.

*Corrección de fechas:* en la ronda 4 calculé la antigüedad de la climatología suponiendo un test hasta el 31 de agosto. Con sus fechas (train 18 feb–30 jun, test 2 jul–4 ago) es de 68 a 101 días en el test contra 51 a 67 en los cortes. El argumento se mantiene, con menos distancia.

### D.3 ¿Gran escala en t−3 y t+3 para las U-Net? ¿Un paso que vea el día?

- **t−3 y t+3 en las U-Net: sí, una sola tanda** (0.6 GPU-h), con expectativa baja: +0.0002 a +0.0005. Las U-Net solo dejan pasar entre 0.3 y 0.5 de lo que mejora su entrada, y la mezcla ya compensa con las piezas lineales.
- **Un paso que vea la secuencia del día: no.** El error se renueva en ~6 horas (correlación 12→21 UTC de 0.05 a 0.15 en el viento) y el día completo falló dos veces en la etapa 1.
- **Lo que haría antes:** la pieza lineal temporal con mapa por hora y con t−6…t+6 (C.1, ideas 1 y 2). Es CPU y es la familia que se traslada.

### D.4 ¿Qué mapeo gran escala → 3 km más expresivo pero controlado?

En este orden (detalle en B.2):
1. **Asimetría:** valor absoluto de los primeros modos. Es la extensión más chica posible y tiene razón física clara en RH y viento.
2. **Mezcla de expertos lineales, pero discreta:** un mapa por sector de viento, con la misma contracción del mapa por hora. Sus coeficientes por régimen fallaron por ser continuos y libres, no por la idea.
3. **Kernel sobre pocos modos**, como corrección del lineal. Su ventaja es que lejos de los datos del train la corrección tiende a cero y queda el mapa lineal.

**No haría rango reducido por hora:** restringe en vez de ampliar, y la contracción con λ = 3000 ya cumple ese papel.

**El cambio mayor no es el mapa sino su entrada** (B.1): ningún mapa puede sacar de la media de un bloque el contraste entre su cresta y su valle.

### D.5 ¿Es alcanzable el viento de la tarde?

**En su mayor parte, no.**
- V entre 12 y 21 UTC es el 62 % del MSE de V, y las 21 UTC solas el 21 %. Ahí el RMSE/c es 0.84, casi lo que da la climatología.
- A esa hora (16:00 local) mandan la circulación térmica de los valles, la mezcla del viento de altura y, cuando hay, la convección. Las tres dependen del estado en altura y de la nubosidad que simula el WRF.
- U sí se recupera de día (R² 0.56–0.63) porque la mezcla baja el flujo de escala mayor, que el GFS conoce. V va a lo largo del eje de los valles y no se recupera.

**Cuánto se puede aspirar:** subir el R² de V en 0.05 entre las 12 y las 21 UTC daría **+0.0017**. La única vía que le veo es B.1: separar cresta y valle, porque hoy la media del bloque mezcla dos vientos con causas distintas, y cada uno por separado puede ser más predecible que su promedio.

**A favor en el test:** julio es más seco y con menos tardes convectivas, así que esa hora puede pesar menos que en mayo y junio.

---

## E. Orden de trabajo para los 4 días

| Día | Qué | Costo |
|---|---|---|
| **Sáb 28** | Diagnósticos gratis (C.3). Compuertas 1a y 1b de B.1. Oráculos de B.2 (a, b, c) | CPU |
| **Dom 29** | B.2 dentro de la mezcla. Etapa 1 con bandas si B.1 pasó. Sonda de una U-Net para B.3. Ideas 1 a 4 de C.1 | ~1.5 GPU-h |
| **Lun 30** | Pipeline completo con lo que pasó. B.3 completo si la sonda pasó | 1 a 5 GPU-h |
| **Mar 1** | Confirmación con semillas nuevas. Un envío por paso confirmado | ~1 GPU-h |
| **Mié 2** | Elegir finales. Congelar | |

**Regla de parada:** si el sábado B.1 no pasa sus compuertas de oráculo, lo que queda son ajustes de +0.0003 a +0.001 cada uno. En ese caso haría B.2 y las ideas 1 a 4 de C.1, que son CPU y se trasladan, y cerraría el lunes.

---

## Anexo A. Cuentas

```
P1LHT (su sección 2):
  RMSE/c final r = (0.3233, 0.3692, 0.5597, 0.6532)        score = 0.5236
  fracción de gran escala f = (0.700, 0.549, 0.492, 0.504)

Sensibilidad (Δscore por reducción relativa x del MSE):
  gran escala: r·f/8     = (0.0283, 0.0253, 0.0344, 0.0412)   suma 0.129
  fino:        r·(1−f)/8 = (0.0121, 0.0208, 0.0355, 0.0405)   suma 0.109

Fino propagado:
  solo fino actual: mean(√F/c) = 0.3209      oráculo: 1 − 0.7128 = 0.2872
  fracción del MSE fino que viene de la gran escala ≈ 1 − (0.2872/0.3209)² = 0.20

Con arrastre: Δscore ≈ (0.129 + 0.20·0.109)·x = 0.151·x
  +0.003 → x = 2.0 %     +0.005 → x = 3.3 %     +0.0058 → x = 3.8 %
De A' a hoy, gran escala de la final: 0.6450 → 0.6498  ⇒  MSE −2.7 %

Horas del viento (cuadrados de RMSE/c):
  V: 21 UTC = 20.6 % del MSE de V; 12–21 UTC = 62 %
  U: 21 UTC = 16.6 %;              12–21 UTC = 56 %
  V: +0.05 de R² en 12–21 UTC ⇒ 0.0412 · 0.62 · (0.05/0.75) = +0.0017

Dos familias (B.3), aproximando la combinación como promedio de dos errores
con correlación ρ:  RMSE_comb ≈ RMSE_medio · √((1+ρ)/2)
  base 0.6278 + red 0.6330 → 0.6394   ⇒ ρ ≈ 0.90
  gran escala vieja 0.6394 + red nueva 0.6445 → 0.6476   ⇒ ρ ≈ 0.94
  si la familia vieja subiera a 0.645:  ρ = 0.94 → 0.6501 (+0.0025)
                                        ρ = 0.96 → 0.6483 (+0.0007)
```

## Anexo B. Código de referencia (probado con datos sintéticos)

Ajusten nombres y formas a sus scripts. Todo trabaja por variable, con el campo de 3 km aplanado a 2,450 columnas.

### B.1 Estados intermedios alternativos y su oráculo

```python
import numpy as np

def matriz_bloques(ny=70, nx=35, b=5):
    """(n_bloques, ny*nx): media de cada bloque de b×b píxeles."""
    idx = np.arange(ny * nx).reshape(ny, nx)
    P = np.zeros(((ny // b) * (nx // b), ny * nx))
    for j in range(ny // b):
        for i in range(nx // b):
            px = idx[j*b:(j+1)*b, i*b:(i+1)*b].ravel()
            P[j * (nx // b) + i, px] = 1 / px.size
    return P

def matrices_bandas(dem, b=7):
    """dem: (ny, nx). Devuelve (P_alta, P_baja): medias de los píxeles por encima
    y por debajo de la mediana de altura de cada bloque de b×b."""
    ny, nx = dem.shape
    idx = np.arange(ny * nx).reshape(ny, nx)
    z = dem.ravel()
    n = (ny // b) * (nx // b)
    P_alta, P_baja = np.zeros((n, ny * nx)), np.zeros((n, ny * nx))
    for j in range(ny // b):
        for i in range(nx // b):
            px = idx[j*b:(j+1)*b, i*b:(i+1)*b].ravel()
            alta = z[px] >= np.median(z[px])
            k = j * (nx // b) + i
            P_alta[k, px[alta]] = 1 / alta.sum()
            P_baja[k, px[~alta]] = 1 / (~alta).sum()
    return P_alta, P_baja

def ridge(Z_tr, Y_tr, Z_va, lam):
    """Ridge con intercepto. Z: (n, d) estado; Y: (n, p) campo de 3 km."""
    mz, my = Z_tr.mean(0), Y_tr.mean(0)
    Zc = Z_tr - mz
    B = np.linalg.solve(Zc.T @ Zc + lam * np.eye(Zc.shape[1]), Zc.T @ (Y_tr - my))
    return (Z_va - mz) @ B + my

def rmse_oraculo(P, Y_tr, Y_va, lam):
    """Oráculo de una variable: estado verdadero (Y·Pᵀ) → 3 km. Devuelve el RMSE."""
    pred = ridge(Y_tr @ P.T, Y_tr, Y_va @ P.T, lam)
    return float(np.sqrt(((pred - Y_va) ** 2).mean()))

def rmse_cota_pca(Y_tr, Y_va, K):
    """Cota: lo mejor que puede reconstruir CUALQUIER estado lineal de K números."""
    my = Y_tr.mean(0)
    _, _, vt = np.linalg.svd(Y_tr - my, full_matrices=False)
    rec = (Y_va - my) @ vt[:K].T @ vt[:K] + my
    return float(np.sqrt(((rec - Y_va) ** 2).mean()))

# Comparación de la compuerta 1 (por variable y corte; luego score = 1 − mean(RMSE/c)):
#   P15 = matriz_bloques(b=5)                         # 98 números (referencia)
#   Pa, Pb = matrices_bandas(dem, b=7)                # 100 números
#   rmse_oraculo(P15, ...), rmse_oraculo(np.vstack([Pa, Pb]), ...), rmse_cota_pca(..., 98)
```

### B.2 B1 lineal más expresivo, con contracción

```python
import numpy as np

def modos(Z_tr, K):
    mu = Z_tr.mean(0)
    _, _, vt = np.linalg.svd(Z_tr - mu, full_matrices=False)
    return mu, vt[:K]

def correccion_asimetrica(Z_tr, R_tr, Z_va, K=12, lam=1000.0):
    """Z: estado (n, d). R_tr: residuo del B1 lineal actual en train (n, p).
    Agrega |z_k| de los K primeros modos: deja que la respuesta a una anomalía
    positiva sea distinta de la respuesta a una negativa. Devuelve la corrección."""
    mu, V = modos(Z_tr, K)
    rasgos = lambda Z: np.abs((Z - mu) @ V.T)
    return ridge(rasgos(Z_tr), R_tr, rasgos(Z_va), lam)      # ridge de B.1

def correccion_por_grupo(Z_tr, R_tr, g_tr, Z_va, g_va, lam=3000.0):
    """La misma contracción del mapa por hora, para cualquier grupo discreto
    (sector del viento, día/noche × sector). R_tr: residuo del mapa global."""
    out = np.zeros((len(Z_va), R_tr.shape[1]))
    for g in np.unique(g_va):
        a, b = g_tr == g, g_va == g
        if a.sum() < 30:
            continue
        Zg = Z_tr[a]
        B = np.linalg.solve(Zg.T @ Zg + lam * np.eye(Zg.shape[1]), Zg.T @ R_tr[a])
        out[b] = Z_va[b] @ B
    return out

def sector_viento(u_medio, v_medio, n=4):
    """Grupo discreto por dirección del viento medio del dominio (gran escala)."""
    ang = np.arctan2(v_medio, u_medio)
    return np.floor((ang + np.pi) / (2 * np.pi) * n).astype(int) % n
```

En el oráculo, el grupo se calcula con la gran escala verdadera. En la predicción, con la gran escala predicha: conviene medir cuántas filas cambian de grupo.

### B.3 Dónde está el error: MSE por tercil de altura

```python
import numpy as np

def mse_por_altura(err, dem, n=3):
    """err: (n_horas, ny, nx) error de una variable. Devuelve, por tercil de altura
    (de menor a mayor), la fracción del MSE total que aporta."""
    q = np.quantile(dem, np.linspace(0, 1, n + 1))
    banda = np.clip(np.searchsorted(q, dem, side="right") - 1, 0, n - 1)
    total = (err ** 2).sum()
    return [float((err[:, banda == k] ** 2).sum() / total) for k in range(n)]
```
