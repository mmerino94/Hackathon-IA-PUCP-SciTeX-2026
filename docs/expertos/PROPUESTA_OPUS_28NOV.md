# Propuesta de Opus · Respuesta a la segunda ronda
**Equipo SciTeX · Hackathon IA PUCP 2026 · Downscaling GFS → WRF (3 km) en la Cordillera Blanca**
**Fecha:** 27 de noviembre de 2026 (Lima)
**Responde a:** `RESPUESTA_EXPERTOS_27NOV.md`, sección 9

---

## Índice

0. Veredicto
1. Diagnóstico
2. Respuestas a sus preguntas
3. Propuesta principal: un lote único sobre la gran escala de la predicción final
4. Alternativa 1: etapa 1 alineada y con canales de flujo × relieve
5. Alternativa 2: encoder preentrenado, solo para el segundo cupo (no recomendada)
6. Modelos preentrenados: qué cambia con la corrección de reglas
7. Lo que no haría
8. Las finales y el segundo cupo
9. Calendario y compuertas
10. Riesgos para el privado
- Anexo A. Cuentas
- Anexo B. Código de referencia

---

## 0. Veredicto

- **No veo una ruta con probabilidad razonable (≥ 30 %) de +0.003 de CV.** Mi estimación para todo lo que propongo junto es de **10 a 15 %**, y ninguna pieza sola pasa de 10 %.
- **Recomendación: congelen A' hoy** como modelo del producto y como final-1. El producto ya lo corre, con las heladas y las estaciones calibradas.
- **El segundo cupo de finales no tiene que correr en la app.** El producto debe usar los pesos de *una* de las dos finales, no de las dos. Ese cupo puede quedar como laboratorio acotado hasta el 6 de diciembre, sin tocar el producto. Por defecto, B'.
- **Si quieren un último intento:** un único lote el sábado 28, sobre todo en CPU (≤ US$2), con compuertas estrictas. Si no pasa el domingo 29, se cierra la métrica.
- **Los modelos preentrenados no cambian mi recomendación.** No traen información nueva, no encajan con 4 variables de superficie en 17×13 y no pueden correr en el producto (sección 6).
- **En puntos:** según su propia cuenta, quedar 2.º por 0.005 cuesta ~0.3 de 100. Cada hora del equipo rinde más en el producto (65 puntos) que en la métrica.

---

## 1. Diagnóstico

### 1.1 Cuánto hace falta, medido donde importa

Con las cuentas que verificaron (sección 4.2 de su documento):

- **ΔS_final ≈ 0.74 × Δ(score grueso de la predicción final)**, si solo cambia la gran escala. Por variable, el factor va de 0.70 (U) a 0.84 (RH).
- Cuando la mejora viene de una mejor entrada a B1, como en A', el fino la acompaña y la ganancia total es ~1.45 veces la de la gran escala sola.
- La gran escala de la final solo recoge ~38 % de lo que mejora L̂ (+0.0044 de +0.0116).

| Meta en la final | Score grueso **de la final** necesario | L̂ necesario (con el 38 %) | Lo mejor que dio cualquier prueba en L̂ |
|---|---|---|---|
| +0.003 | +0.0028 a +0.0041 (0.6450 → ~0.648–0.649) | **+0.0074 a +0.0107** | +0.0017 (ensamble de configuraciones) |
| +0.005 | +0.0047 a +0.0068 | **+0.012 a +0.018** | |

**Lectura:** para pasar la regla actuando sobre L̂ hace falta otro salto del tamaño del de A' (+0.0116). En dos días, siete cambios de estructura o familia dieron entre −0.018 y +0.0001. Lo único que queda razonable es actuar **directamente sobre la gran escala de la predicción final**, que no sufre la dilución del 38 %. Ahí el margen también es chico.

**Nota de unidades:** sus valores por variable (0.00115, 0.00104, 0.00139 y 0.00167 por 1 %) son el cambio del RMSE/c **de esa variable**. En score, si solo baja una variable, es ¼ de eso: 0.00029, 0.00026, 0.00035 y 0.00042. El +0.0013 por 1 % vale para una baja pareja en las cuatro.

### 1.2 Por qué no funcionó lo que no funcionó

| Prueba | Causa más probable | Evidencia |
|---|---|---|
| Memoria (historia del GFS) | El error persiste, pero lo que persiste es un estado interno del WRF (suelo, nubes, régimen en altura) que las 4 variables de superficie no muestran | Rezago 1 de +0.34 a +0.50, pero fracción explicada negativa. El nivel medio del error cambia entre cortes: la sonda aprende un sesgo que en el corte siguiente ya es otro |
| Día completo y trayectoria | El error del viento se renueva cada ~6 h. No hay un "estado del día" que una ventana más larga pueda capturar | Correlación 12→21 UTC de 0.05–0.15 en U y V |
| FNO | El tronco ya ve todo el dominio (campo receptivo de 17×17 sobre 17×13). La mezcla espectral en un dominio chico y no periódico agrega artefactos de borde, no alcance | −0.014 a −0.018 sola |
| TabPFN, ridge, LightGBM | Resumir el campo en PCs globales pierde la estructura espacial que la convolución aprovecha | 0.50–0.56 sola, contra 0.633 de la red |
| α por hora | La combinación ya está en su óptimo: las dos gran escalas mantienen una calidad relativa casi constante a lo largo del día | 0.6394 → 0.6395 |
| Cross-fitting de B1 | Ver 1.3 | 0.448–0.468 solo, contra 0.509 |

**El patrón común:** con la información disponible, el error de gran escala que queda (sobre todo en el viento entre las 03 y las 21 UTC) se comporta como variabilidad interna del WRF. No es un problema de arquitectura.

### 1.3 Mi error con el cross-fitting

En mi respuesta en el chat del 26 de noviembre, a su primer documento (pregunta 3, sobre Berkson), escribí que **para un B1 lineal lo óptimo es entrenar con la gran escala limpia y aplicarlo a ĉ**: si ĉ se comporta como E[c | GFS], entonces A·ĉ ya es el mejor estimador lineal. Un día después, en la propuesta, puse el cross-fitting como la línea más prometedora. **Las dos cosas se contradicen, y su resultado le dio la razón a la primera.**

**Lo que pasó, en términos de regresión:**
- El ridge ajustado sobre ĉ_cross-fit aprende A multiplicado por la pendiente de c sobre ĉ_cross-fit.
- Esa ĉ es peor que la de validación (0.61–0.62 contra 0.639), porque sale de modelos con el 80 % de los datos y extrapola hacia atrás. Su pendiente es menor que 1, así que los coeficientes quedan **atenuados** (dilución por regresión).
- En validación, la ĉ buena y bien calibrada pasa por un A atenuado, y el detalle fino sale apagado.
- La *perfect prognosis* no tiene ese problema: aprende A con la verdad, y A·ĉ es correcto cuando ĉ está calibrada.

**Corolario:** hacer cross-fitting de las U-Net o usar *scheduled sampling* tendría el mismo problema. No lo haría.

### 1.4 Dónde queda margen

Solo en efectos de segundo orden **a nivel de la predicción final**:
1. **Escala de entrada de B1.** Para el viento, la mezcla ya prefiere la U-Net de 21 km (peso 0.54 en V, 0 para la de 15 km). Eso dice que el detalle de 15 km de L̂ en el viento es sobre todo ruido. Una pieza con entrada todavía más suave podría quitar algo de ese ruido.
2. **Filtrado por modos.** El R² de anomalías puede subir hasta corr² con una recalibración (punto de Terra). La versión por celda empeoró, pero el error de gran escala vive en pocos modos (n efectivo 7–20), y un ajuste por modo es otra cosa.
3. **Pesos de la mezcla por zona.** Las piezas podrían rendir distinto en el fondo del valle y en las cumbres.

Ninguno de los tres es una idea con fuerza propia. Son baratos, y por eso forman el lote único de la sección 3.

---

## 2. Respuestas a sus preguntas

### 2.1 ¿Puede la final ganar más gran escala de la que recibe de la etapa 1?

**Un B1 que preserve la media de bloque: no.** Hoy la final mejora a su propia entrada (0.6450 contra 0.6394) porque:
- mezcla estimaciones que parten de escalas distintas (15 y 21 km);
- las U-Net de B1 usan el GFS en t−3, t y t+3, y eso aporta gran escala propia;
- la base aporta algo de U.

Forzar que la media de bloque de B1 sea igual a su entrada llevaría la gran escala de la final hacia ~0.6394, es decir, **perdería +0.0056 de score grueso, ≈ −0.004 en la final**.

**Reconciliar hacia L̂: tampoco,** por la misma razón (la final ya está por encima de L̂).

**Lo que sí podría sumar algo:** más **diversidad de escala** en las piezas de la final y **filtrado por modos** de su gran escala (secciones 3.1 y 3.2). Antes de construir nada, el diagnóstico D (sección 3.0) mide cuánto aporta cada pieza a la gran escala de la final. Si la U-Net de 21 km, sola, ya le gana a L̂ en 15 km, vale la pena probar una pieza más gruesa.

### 2.2 De dónde salió «reconciliar la gran escala de la final hacia L̂»

Estaba en mi **respuesta en el chat** al documento del 26 de noviembre (sección «5. La transferencia del 44 %»), no en un archivo. Proponía:

`Ŷ' = Ŷ_A' + β_v · I(L̂ − P15(Ŷ_A'))`

donde P15 son las medias de bloque de 15 km, I la interpolación bilineal a 3 km y β_v se ajusta de forma honesta. La retiré en la propuesta del 26 en la noche, después de calcular con su Anexo A.3 que la gran escala de la final (≈ 0.645) ya superaba a L̂ (0.6394). Su sección 4.2 lo confirma. Queda descartada.

---

## 3. Propuesta principal: un lote único sobre la gran escala de la predicción final

**Idea:** no tocar L̂ (que se diluye al 38 %), sino la gran escala **de la predicción final**, con tres ajustes baratos en CPU que se evalúan juntos.

### 3.0 Diagnóstico D (10 minutos, CPU): va antes que todo

Sobre el OOF honesto de A' (351 horas, 3 cortes):
1. **Score grueso (15 km) de las medias de bloque de cada pieza sola:** base, B1 lineal, U-Net de 15 km, U-Net de 21 km y la final. Por variable y por grupo de horas (03–09, 12–21).
2. **Correlación entre los errores de gran escala de las piezas,** por variable.
3. **Pendiente honesta por modo:** en los EOF de la gran escala verdadera, la pendiente de z sobre ẑ de la final, por variable y modo (los primeros 20).

**Compuertas:**
- **3.1** sigue solo si la gran escala de la U-Net de 21 km **le gana** a la del B1 lineal de 15 km en U o en V (señal de que la entrada gruesa limpia ruido).
- **3.2** sigue solo si hay modos con pendiente honesta fuera de [0.9, 1.1] que juntos tengan más del 10 % de la varianza de la anomalía en U o V.
- **Si ninguna de las dos se cumple, se cierra la métrica el mismo sábado.**

### 3.1 Piezas B1 lineal de escala gruesa (*perfect prognosis* truncada por modos)

**Mecanismo.** El B1 lineal toma la gran escala de 15 km completa (98 celdas por variable). En el viento, los modos chicos de L̂ son casi todo ruido (R² de gran escala de V ≈ 0.2) y el B1 lineal los propaga al 3 km. Truncar la entrada a los K primeros modos (EOF de la gran escala **verdadera**) es un pasa bajos que se adapta a los datos. Se mantiene la *perfect prognosis*: se entrena con la verdad truncada, que es lo que funciona.

**Implementación:**
- **Base:** la gran escala verdadera de 15 km, en anomalía contra la climatología de celda y hora. Se calculan sus EOF por variable con el train de cada corte.
- **Entrada:** los coeficientes de los primeros K modos de cada variable (4·K números). Mismo esquema de horas y mismas entradas extra que el B1 lineal actual.
- **Salida:** el campo de 3 km, igual que el B1 lineal actual.
- **Modelo:** ridge, con el mismo α que el B1 lineal actual y un barrido corto.
- **Inferencia:** se proyecta la anomalía de L̂ (15 km) sobre los mismos EOF y se trunca en K.
- **K:** {4, 8, 16, 32}. Se agregan a la mezcla como piezas nuevas (la mezcla elige). Variante: un B1 lineal con entrada de 21 km (10×5), que hoy no existe; solo hay U-Net en 21 km.
- **Lugar en el pipeline:** B1 (piezas nuevas en la mezcla).

**Ganancia esperada:** de +0.0002 a +0.0010 en la final. Probabilidad de pasar la regla sola: < 5 %.
**Costo:** CPU, ~1 hora de trabajo. US$0.

### 3.2 Filtro de Wiener por modos sobre la gran escala de la final (posproceso)

**Mecanismo.** La calibración a + b·ĉ por celda empeoró. Pero el error de gran escala está concentrado en pocos modos, y cada modo puede tener una relación señal/ruido distinta. Un factor por modo, ajustado de forma honesta, atenúa los modos ruidosos y deja intactos los buenos. Es el óptimo lineal (Wiener) en la base de EOF.

**Implementación:**
- **Datos:** anomalía de gran escala (15 km) de la final A', â, y de la verdad, a, en el OOF; EOF de la verdad calculados con el train.
- **Coeficientes:** ẑ = Eᵀâ y z = Eᵀa.
- **Factor por modo, variable y grupo de horas:** b_m = Σ ẑ·z / Σ ẑ². Se ajusta con 2 cortes y se aplica al tercero. Se recorta a [0, 1.2], y a [0, 1] fuera de los primeros 20 modos.
- **Corrección:** δ = E(b ⊙ ẑ) − â en 15 km → interpolación bilineal a 3 km → se suma a la final. El fino no cambia.
- **Lugar en el pipeline:** posproceso, después de la mezcla y fuera de las 00 UTC.

**Ganancia esperada:** de 0 a +0.0010. Probabilidad de pasar la regla sola: < 5 %.
**Costo:** CPU, ~1 hora. US$0.

### 3.3 Pesos de la mezcla por grupo de horas y zona de relieve

**Mecanismo.** Los pesos de la mezcla son iguales en todo el dominio. Las piezas de 21 km podrían ganar en las cumbres y las de 15 km en el fondo del valle.

**Implementación:**
- **Zonas:** 3 a 4 grupos de píxeles según la altura del DEM de 3 km (terciles) o un k-means sobre (altura, pendiente).
- **Pesos:** convexos por variable, zona y grupo de horas (03–09, 12–21). Las 00 UTC aparte, como hoy.
- **Ajuste:** honesto, con el mismo QP de la mezcla actual.
- **Lugar en el pipeline:** mezcla.

**Ganancia esperada:** de +0.0002 a +0.0008. Probabilidad de pasar la regla sola: < 3 %.
**Costo:** CPU, ~1 hora. US$0.

### 3.4 El lote completo

| | Valor |
|---|---|
| Ganancia esperada conjunta | +0.0005 a +0.0025 |
| Probabilidad de pasar la regla | **5–10 %** |
| Costo | CPU, 3 a 4 horas de una persona, US$0 |
| Compuerta de cribado | Ganancia honesta conjunta ≥ +0.002 en el CV y en los 3 cortes, antes de la evaluación completa |
| Compuerta final | La regla de siempre: ΔCV ≥ +0.003, IC 90 % > 0, los 3 cortes y el corte 3 sin empeorar más de 0.005 |
| Destino si pasa | **Segundo cupo**, en lugar de B'. El producto sigue con A' |

**Riesgos para el privado:** los factores de 3.2 y los pesos de 3.3 se ajustan con mayo y junio. En la temporada seca la relación señal/ruido de cada modo puede cambiar. Mitigación: recortar los factores, acercarlos a 1 (factor final = 0.5·b + 0.5) y comparar la distribución de δ en el test contra la validación antes de subir.

---

## 4. Alternativa 1: etapa 1 alineada y con canales de flujo × relieve

**Mecanismo.** Dos ajustes que no se probaron, combinados en una sola corrida:
1. **Pérdida alineada con la final:** pesos por variable √f normalizados (RH 1.12, T 0.99, U 0.94, V 0.95) y peso 0 para las 00 UTC en la red, porque la final usa el modelo de arranque a esa hora.
2. **Canales de flujo × relieve en las cabezas de bloque.** La red ve el relieve solo como un mapa aprendible por celda, que entra sumando. La canalización del viento depende del **producto** entre el viento del GFS y la orientación del relieve **dentro** de cada bloque, que a 17×13 no se ve. Con el DEM de 3 km se calculan, por bloque:
   - la media de w_oro = U·∂z/∂x + V·∂z/∂y (ascenso orográfico) y la de su valor absoluto;
   - el viento del GFS proyectado sobre el eje principal del relieve del bloque (tensor de estructura del DEM): componente a lo largo del valle y componente transversal.

   Son 4 canales por hora, que entran en las cabezas de 15 y 21 km junto a gi.

**En B1 las capas físicas dieron 0, pero allí la gran escala era la verdadera.** En la etapa 1 es donde está el error. Aun así, mi expectativa es baja: los U-Net del ensamble base ya trabajan a 3 km con relieve, y su gran escala entra a L̂ con α ~0.5.

| | Valor |
|---|---|
| Lugar en el pipeline | Etapa 1 |
| Ganancia esperada | L̂ de +0.000 a +0.003 → final de 0 a +0.0012 |
| Probabilidad de pasar la regla | **3–5 %** (necesita +0.0074 en L̂) |
| Costo | 2 variantes (solo la pérdida; pérdida + canales), 3 cortes × 3 semillas, ~10 min en A10, **< US$1** |
| Compuerta | L̂ ≥ +0.004 sobre la referencia de 3 semillas (0.6386) y proxy ≥ +0.0015. Si no, se para |
| Riesgo para el privado | Los canales dependen del viento del GFS, no del nivel de humedad, así que el riesgo de extrapolar a la temporada seca es bajo. Revisar los percentiles de w_oro en el test contra el train |

---

## 5. Alternativa 2: encoder preentrenado, solo para el segundo cupo (no recomendada)

Solo la incluyo porque la piden explícitamente (sección 9.3) y porque el cómputo no tiene tope.

**Mecanismo.** Usar un encoder meteorológico público como extractor de rasgos del GFS de 17×13, congelado o con ajuste fino ligero, y entrenar con nuestra data solo una cabeza que prediga las medias de bloque. La hipótesis sería que el preentrenamiento sabe inferir el estado oculto (en altura, del suelo) a partir de patrones de superficie.

**Por qué espero poco:**
- **No hay información nueva:** el encoder ve las mismas 4 variables. Solo aporta una *prior*, y la sonda de memoria dice que el estado oculto que importa no se lee en la superficie.
- **Desajuste de entrada:** se preentrenaron con decenas de variables y niveles. Las que faltan habría que enmascararlas o ponerlas en cero, lo que está fuera de la distribución de su entrenamiento.
- **Desajuste de dominio:** nuestro dominio (17×13 a 0.25°) son unos pocos *patches* para modelos pensados para el globo o continentes.
- **Producto:** son del orden de 10⁸ a 10⁹ parámetros. No corren 108 horas en segundos en CPU. Por eso **solo podría ir al segundo cupo**.
- **Reglas:** hay que confirmar con los organizadores que unos pesos aprendidos de reanálisis no cuentan como «otro dataset» (7d) **antes** de gastar.

**Si igual quieren probar, una compuerta de 1 día:**
1. Consultar la regla en el grupo. Si la respuesta es ambigua, se para.
2. Encoder congelado y una cabeza lineal o pequeña para las anomalías de bloque en U y V, con 3 cortes.
3. **Se para si**, solo, queda por debajo de 0.62 en 15 km, o si sumado a ensamble + red no aporta ≥ +0.004 en la grilla gruesa.

| | Valor |
|---|---|
| Probabilidad de pasar la regla | **< 5 %** |
| Costo | 1 a 2 días de una persona y US$10–30 en A100 |
| Riesgo para el privado | Alto e imposible de medir con nuestros cortes: el comportamiento de un encoder fuera de su distribución en julio y agosto es impredecible |

---

## 6. Modelos preentrenados: qué cambia con la corrección de reglas

**Nada en lo esencial.** En mi plan del 25 de noviembre los puse entre lo que no haría por la regla que ustedes nos dieron. Ahora los descarto por razones técnicas:

1. **El cuello de botella es información, no capacidad ni *prior*.** Siete arquitecturas y familias distintas dieron lo mismo o peor, y la sonda de memoria no encuentra señal en la historia del GFS. Un preentrenado ve la misma entrada.
2. **TabPFN ya cubrió el caso «fundacional + nuestra data»** en su versión más barata y dio −0.0012.
3. **El producto exige los mismos pesos en CPU.** Un preentrenado grande solo puede ir al segundo cupo, donde el valor esperado de cualquier cambio es muy bajo.
4. **Reglas:** «cualquier modelo de IA disponible públicamente» (7a) convive con «solo la data oficial» (7d). Si se usa, hay que consultarlo antes.

Un preentrenado *chico* y genérico (un encoder de visión, por ejemplo) no tiene una *prior* meteorológica que aportar sobre una grilla de 17×13. No lo probaría.

---

## 7. Lo que no haría

| Idea | Por qué, con la evidencia nueva |
|---|---|
| Más arquitecturas para la etapa 1 (FNO, TCN, día completo, tercera cabeza en la red) | Siete variantes dieron entre −0.018 y +0.0001, y lo que gane L̂ llega al 38 % |
| Memoria o historia del GFS | Persistencia sin predictibilidad (4.1b) |
| Cross-fitting o *scheduled sampling* de B1, incluidas las U-Net | Dilución por regresión; la *perfect prognosis* gana (sección 1.3) |
| Berkson por hora | Para el B1 lineal la entrada limpia ya es lo óptimo, y las U-Net son insensibles al ruido |
| Barrido del factor de ruido de B1 | La curva fue plana entre 1.5 y 2σ (0.5034–0.5038) |
| Especialista U/V | Aun con un salto grande de R² en V, la cuenta da ~+0.0015 |
| q, θ, punto de rocío | RH ya tiene R² de anomalías de 0.86; el margen está en el viento |
| B1 que preserve la media de bloque, o reconciliar hacia L̂ | Pierde los +0.0056 de gran escala que agrega la mezcla (2.1) |
| AdaBN o ajuste con el GFS del test | No se puede validar con los cortes, y el público (temporada seca) ya responde bien |
| Ponderación por régimen seco o por antigüedad | No ayudó en el CV y no se puede validar para julio y agosto |
| Segunda final más distinta pero peor | Su bootstrap: valor ≈ 0 |
| Preentrenados meteorológicos en el producto | No corren en CPU en segundos (sección 5) |

---

## 8. Las finales y el segundo cupo

- **Final-1: A'.** Es el modelo del producto y se congela hoy.
- **Final-2: B' por defecto.** Su bootstrap lo pone como la mejor pareja (+0.00024 a +0.00030 centrado en la diferencia del público).
- **El segundo cupo como laboratorio:** cualquier cosa que pase la regla después del congelamiento puede reemplazar a B' sin reintegrar la app, sin recalibrar las heladas y sin tocar la corrección con estaciones. Requisitos:
  - un notebook de Kaggle o Colab que reproduzca esa submission solo con la data oficial;
  - pesos publicados;
  - tag `final-2` en el commit exacto.
- **Fecha límite práctica:** el 6 de diciembre, para tener 2 días de margen antes del cierre del 8.
- **Condición:** que no le quite horas al producto. Si el lote del sábado no pasa, el cupo queda con B' y la métrica se cierra.

---

## 9. Calendario y compuertas

| Día | Qué | Compuerta |
|---|---|---|
| **Vie 27** | Congelar A' para el producto. Correr el diagnóstico D (10 min, CPU) | D decide si van 3.1 y 3.2 |
| **Sáb 28** | Lote de la sección 3 (CPU) y Alternativa 1 (GPU, < US$1) | Cribado: ≥ +0.002 honesto conjunto en los 3 cortes |
| **Dom 29** | Si algo pasó el cribado: evaluación completa con la regla. Si no: **cierre de la métrica** | La regla |
| 30 nov a 6 dic | Solo si pasó: notebook reproducible, pesos, envío público, tag `final-2` | |
| 8 dic | Cierre | |

**Quién:** una sola persona (por ejemplo, Manuel con Claude Code). Jorge, Jamir y Alondra siguen en el producto.

**Costo total:** ≤ US$2. La Alternativa 2 solo si la consulta de reglas sale clara y alguien tiene 2 días libres, cosa que no recomiendo.

---

## 10. Riesgos para el privado (con A' congelado)

- **Sesgo que cambia con el tiempo.** Su diagnóstico 4.1b muestra que el nivel medio del error de gran escala cambia entre cortes. En julio y agosto habrá otro sesgo, que no se puede predecir sin etiquetas. Ningún cambio de modelo lo corrige; solo conviene saberlo al leer el privado.
- **Pocos días efectivos.** Con la persistencia de un día a otro (rezago 1 de ~0.4), los 23 días del privado equivalen a menos días independientes. El privado será más ruidoso de lo que sugiere su tamaño. Su bootstrap por bloques ya lo considera.
- **Chequeos que sí recomiendo antes del 8 de diciembre, aunque no cambien el modelo:**
  - percentiles de |red − GFS interpolado| en el test contra la validación;
  - cuántas predicciones de RH se recortan en 0;
  - que el notebook de reproducción genere la submission idéntica byte a byte.

  Si alguno sale anómalo, mejor saberlo y documentarlo en el repo antes del cierre.

---

## Anexo A. Cuentas

```
Con A' (Anexo A.3 del 26 nov):
  r = RMSE/c final       = (0.3278, 0.3762, 0.5644, 0.6598)
  f = L/(L+F)            = (0.703,  0.552,  0.493,  0.506)
  g = √L/c (grueso final) = (0.2748, 0.2795, 0.3963, 0.4695)   → score grueso 0.6450

ΔS por reducción relativa x de L (pareja):    Σ r·f/8 · x = 0.1313·x
Δ(score grueso de la final) por x (pareja):   Σ g/8   · x = 0.1775·x
→ ΔS ≈ 0.74 · Δgrueso_final   (por variable: 0.84, 0.74, 0.70, 0.71)

A': Δgrueso_final = +0.0044 → 0.74·0.0044 = +0.0033 por gran escala; +0.0015 por fino; total +0.0048 ✓
Arrastre del fino en A': 0.0048/0.0033 ≈ 1.45

Meta +0.003: Δgrueso_final = 0.003/0.74 = 0.0041 (sin arrastre) o 0.003/(0.74·1.45) = 0.0028 (con arrastre)
             ΔL̂ con el 38 %: 0.0107 o 0.0074
Meta +0.005: Δgrueso_final = 0.0068 o 0.0047;  ΔL̂ = 0.018 o 0.012
```

## Anexo B. Código de referencia

Bocetos para orientar. Ajusten el orden de los ejes (cuál de 70 y 35 es x) y los nombres a su repo.

### B.1 B1 lineal truncado por modos (3.1)

```python
import numpy as np
from sklearn.linear_model import Ridge

def eofs(a):
    """a: (n, 98) anomalía verdadera de gran escala de UNA variable (train del corte)."""
    mu = a.mean(0)
    _, _, vt = np.linalg.svd(a - mu, full_matrices=False)
    return mu, vt                                   # vt: (98, 98), filas = modos

def coeficientes(a, mu, vt, K):
    return (a - mu) @ vt[:K].T                      # (n, K)

def b1_truncado(a_true, x_extra, y_3km, a_hat_val, x_extra_val, K, alpha):
    """a_true: (n, 4, 98) verdad 15 km; y_3km: (n, 4*2450) objetivo; a_hat_val: (m, 4, 98) L̂.
    x_extra: las mismas entradas extra que usa el B1 lineal actual (o None)."""
    base = [eofs(a_true[:, v]) for v in range(4)]
    def X(a, extra):
        z = np.concatenate([coeficientes(a[:, v], *base[v], K) for v in range(4)], axis=1)
        return z if extra is None else np.concatenate([z, extra], axis=1)
    m = Ridge(alpha=alpha).fit(X(a_true, x_extra), y_3km)
    return m.predict(X(a_hat_val, x_extra_val))

# Para K en (4, 8, 16, 32): agregar la salida como pieza nueva de la mezcla honesta.
```

### B.2 Filtro de Wiener por modos sobre la final (3.2)

```python
import numpy as np
from scipy.ndimage import zoom

def wiener_por_modo(a_hat, a_true, vt, cortes, k_libre=20, encoger=0.5):
    """a_hat: (n, 98) anomalía de gran escala de la FINAL; a_true: (n, 98) verdad; una variable
    y un grupo de horas. vt: EOF de la verdad (train). Devuelve a_hat corregida, honesta."""
    zh, z = a_hat @ vt.T, a_true @ vt.T
    out = a_hat.copy()
    for c in np.unique(cortes):
        tr, te = cortes != c, cortes == c
        b = (zh[tr] * z[tr]).sum(0) / np.maximum((zh[tr] ** 2).sum(0), 1e-12)
        b[:k_libre] = np.clip(b[:k_libre], 0.0, 1.2)
        b[k_libre:] = np.clip(b[k_libre:], 0.0, 1.0)
        b = encoger * b + (1 - encoger) * 1.0       # prudencia para la temporada seca
        out[te] = (zh[te] * b) @ vt
    return out

def a_3km(delta_15):
    """delta_15: (14, 7) corrección en bloques de 15 km → (70, 35) con interpolación bilineal."""
    return zoom(delta_15, 5, order=1, mode="nearest")

# final_corr = final + a_3km((a_corr - a_hat).reshape(14, 7))   # fuera de las 00 UTC
```

### B.3 Canales de flujo × relieve (Alternativa 1)

```python
import numpy as np

def canales_relieve(dem3, u3, v3, b=5, dx=3000.0):
    """dem3: (70, 35) DEM a 3 km; u3, v3: (T, 70, 35) viento del GFS interpolado a 3 km.
    Devuelve (T, 4, 70//b, 35//b): media de w_oro, media de |w_oro|, viento a lo largo
    y a través del eje principal del relieve de cada bloque."""
    gx, gy = np.gradient(dem3, dx)                  # ajustar al orden real de ejes
    w_oro = u3 * gx + v3 * gy

    def media_bloque(x):
        t = x.reshape(*x.shape[:-2], 70 // b, b, 35 // b, b)
        return t.mean(axis=(-3, -1))

    jxx, jyy, jxy = media_bloque(gx * gx), media_bloque(gy * gy), media_bloque(gx * gy)
    theta = 0.5 * np.arctan2(2 * jxy, jxx - jyy) + np.pi / 2    # eje del valle
    th3 = np.kron(theta, np.ones((b, b)))                        # de vuelta a 3 km
    a_lo_largo = u3 * np.cos(th3) + v3 * np.sin(th3)
    a_traves = -u3 * np.sin(th3) + v3 * np.cos(th3)
    return np.stack([media_bloque(w_oro), media_bloque(np.abs(w_oro)),
                     media_bloque(a_lo_largo), media_bloque(a_traves)], axis=1)
```

### B.4 Pérdida alineada (Alternativa 1)

```python
import torch

C = torch.tensor([25.360, 2.0652, 2.6776, 2.0876])
W_VAR = torch.tensor([1.12, 0.992, 0.938, 0.950])

def perdida_gruesa(pred, obj, horas):
    """pred, obj: (B, 4, H, W) en una grilla de bloques; horas: (B,) hora UTC."""
    w_h = (horas != 0).float()                                       # 00 UTC: peso 0
    err2 = ((pred - obj) ** 2).mean(dim=(2, 3))                      # (B, 4)
    mse = (w_h[:, None] * err2).sum(0) / w_h.sum().clamp_min(1)
    return (W_VAR.to(pred) * mse.sqrt() / C.to(pred)).mean()
```
