# SciTeX · Ronda 8: resultados de la ronda 7, novedades y pedido (Fable, Astra, Hydrogen)

1 de diciembre de 2026 · Equipo SciTeX

> Continúa el documento `CONTEXTO_RONDA7_29NOV.md`, que los tres ya tienen. Aquí va solo lo nuevo: qué pasó con sus propuestas, tres hallazgos y un pedido distinto al de las rondas anteriores.

## Resumen

- **Dónde estamos.** Nuestras dos finales son W70T + 1.2 %RH (público 0.52810) y W70T + 2.4 %RH (0.52792). El tablero nos muestra con 0.53031, pero ese envío es una mezcla ajustada a los puntajes públicos y no es final.
- **El rival se acercó.** La FLDSMDFR subió anoche de 0.52126 a 0.52581 con un envío. El margen de nuestras finales bajó de +0.0068 a +0.0023.
- **De la ronda 7 se adoptó una sola cosa:** la pareja de finales de Fable. Ningún método estimó el nivel de humedad de julio y ninguna propuesta subió el puntaje del modelo. Hoy corrimos las tres pruebas que quedaban y ninguna sumó (sección 4).
- **Meta y presupuesto.** El equipo se puso como meta **0.55** y dispone de **US$15 de Modal** (unas 13 horas de GPU A10) y siete días, que comparte con el producto. Nuestra propia lectura es que el techo con esta data está cerca de 0.53: queremos su estimación independiente.
- **Qué pedimos.** Tres cosas: su estimación del techo, un cambio de método por experto (no variantes) y, sobre todo a Fable, cómo usar el tablero sin sesgo. El detalle está en la sección 5.

## 1. Estado al 1 de diciembre

| Tablero público | Puntaje | Nota |
| --- | --- | --- |
| SciTeX | 0.53031 | Mezcla ajustada al tablero; finales 0.52810 y 0.52792 |
| La FLDSMDFR | 0.52581 | +0.0046 en un envío; antes saltó de 0.504 a 0.521 en tres |
| Los ByteChofas | 0.52050 | |
| wslm | 0.52009 | |
| GrupoZ | 0.51922 | |

| Envío nuestro | Público | Qué es |
| --- | --- | --- |
| W70 | 0.52543 | 0.7 · mitad A''' + 0.3 · mitad A5 |
| W70T | 0.52642 | W70 menos el sesgo de T por hora |
| **W70T + 1.2 %RH** | **0.52810** | Final 1 |
| **W70T + 2.4 %RH** | **0.52792** | Final 2 (pareja de Fable) |
| W70T + 1.2 %RH con forma | 0.52779 | Sección 3.1 |
| A4 sola | 0.52388 | Familia por hora; traslada como A''' (+0.0023) |
| W70T + 1.2 %RH con 20 % de la familia por escena | 0.52749 | Sección 4.3; −0.0006 frente a la final |
| W70T, peso por variable, +1.685 %RH | 0.52828 | Ajustada al tablero; no es final |
| Mezcla de 32 envíos, y su segundo paso | 0.52997 · 0.53031 | Ajustadas al tablero; no son finales (sección 3.2) |

Error en los días públicos (RMSE / c): RH 0.303 sin corrección y 0.296 con +1.2 (RMSE 7.68 y 7.51 %RH; residuo medio +1.68 %RH). El resto suma 1.59; repartido como en el CV da T ≈ 0.36, U ≈ 0.57 y V ≈ 0.66. El viento sigue siendo el 64–65 % de la pérdida: cada 1 % menos de RMSE de viento vale +0.003.

## 2. Qué pasó con sus propuestas de la ronda 7

| Experto | Propuesta | Resultado | Veredicto |
| --- | --- | --- | --- |
| Fable | P1 · Dos finales a los lados del sesgo de RH | Con 0, +1.2 y +2.4 el público dio 0.52642, 0.52810 y 0.52792: óptimo público en +1.68. σ(privado − público) = 1.10 si los días públicos son al azar y 2.92 si son los 10 primeros | **Adoptada:** finales +1.2 y +2.4 |
| Fable | P2 · Nivel de julio con la relación lenta GFS → WRF | Acierta 1 de 4 casos. Para el test estima +4.1 %RH; el público dice −1.7 | No pasa su compuerta |
| Fable | P3 · Forma del sesgo de RH y 00 UTC | El sesgo a las 00 UTC no es ≈ 0 (−1.38 en el último corte). Nuestra versión con forma por píxel está en la sección 3.1 | No se cumple la condición |
| Fable | P4 · CV de horizonte largo | Sin correr. Ver la pregunta de la sección 5.3 | Pendiente |
| Astra | Techo del viento a las 15–21 UTC | Bandas verdaderas +0.043; con la pendiente dentro de la banda +0.050. La pendiente aporta +0.0066 (+0.0196 en las 8 horas) | Pasa sus dos compuertas de techo |
| Astra | Predictor del viento de ladera (ridge de rango 4, 72 predictores) | −0.0009 con el peso fijado; negativo en los 3 cortes (sección 4) | No pasa su compuerta |
| Astra | Corrección de RH ponderada por parecido de días | −0.0028 / −0.0005 en secuencia. Soporte del test: 52 % (su compuerta pedía 80 %) | No pasa su compuerta |
| Hydrogen | P1 · Sesgo de RH según el régimen del GFS | −0.0004 / −0.0007 (λ = 50) y −0.0004 / −0.0009 (λ = 200) | Negativa |
| Hydrogen | P2 · Bandas de valle/cresta (TPI) y de pendiente | Oráculo 0.747 → 0.757 (TPI), 0.763–0.764 (pendiente) y 0.776 (todo). Es la idea de las «laderas» de la ronda 6 (oráculo 0.771), que predicha bajó la mezcla de 0.52527 a 0.52488 | No se repite |
| Hydrogen | P3 · Familia con estandarización por escena | Cribado: +0.0005 netos al combinarla. Versión completa: mitad 0.52187 (global 0.52260), correlación 0.9973 y +0.00003 en la mezcla; en el público, −0.0006 (sección 4) | No pasa su compuerta |
| Hydrogen | P4 · GBDT local sobre el residuo de la etapa 1 | −0.0009 y +0.0003 en los dos cortes evaluables (sección 4) | No pasa su compuerta |

## 3. Lo nuevo desde la ronda 7

### 3.1 Una corrección que pasa el CV secuencial y falla en julio

Probamos repartir la corrección de humedad según la sensibilidad de cada píxel al error medio del dominio y según el decil de la RH predicha, con el mismo promedio (+1.2).

| | Corte 0 | Corte 1 | Corte 2 | Solo con el pasado (1 ← 0 · 2 ← 0–1) | Público |
| --- | --- | --- | --- | --- | --- |
| Δ frente a la corrección pareja | +0.0010 | +0.0003 | +0.0014 | +0.0003 · +0.0014 | **−0.0003** (0.52779 contra 0.52810) |

Es la segunda vez que pasa: la familia A5 ganaba +0.005 en el CV y pierde 0.002 en el público. La regla que sale de los datos: **lo que se estima por celda con febrero–junio no se traslada a julio–agosto, aunque pase la validación secuencial; lo que es común a todo el dominio y tiene pocos parámetros sí** (sesgo de T por hora: 8 números; nivel de RH: 1).

La misma forma aplicada a T no suma ni en el CV. Ajustar con el público el nivel de T, U o V tampoco conviene: σ(privado − público) vale 0.049 K, 0.060 y 0.049 m/s, del tamaño de los niveles que se corregirían.

### 3.2 El puntaje público de cualquier mezcla se puede calcular sin enviarla

Para mezclas afines (Σw = 1), ECM(Σ w·p) = Σ w·ECM − ½ Σ w_k w_l ‖p_k − p_l‖²/n. Con los puntajes públicos de 50 envíos y las distancias entre ellos, el puntaje de una mezcla sale con error de ±0.0001. Lo comprobamos con cuatro envíos que son mezcla exacta de otros y con dos envíos nuevos:

| Mezcla | Previsto | Público real |
| --- | --- | --- |
| 32 envíos, pesos ajustados a los puntajes públicos (ridge 1e-3, Σ\|c\| = 4.6) | 0.53014 | 0.52997 |
| Segundo paso, recalculado desde la anterior | 0.53044 | 0.53031 |

La mejor mezcla de la base con un solo envío suma +0.0002; las +0.0020 salen de 33 coeficientes de ambos signos. No las usamos como finales.

### 3.3 El público son días completos, no filas al azar (medido hoy)

Era un supuesto y ahora es una medición. El 29 nov enviamos 8 variantes de W70 que cambian el peso entre familias en una sola variable (0.4 y 1.0 en lugar de 0.7). Con filas al azar, la curvatura pública de cada variable tendría que coincidir con la distancia entre familias calculada en las 646 800 filas.

| Variable | S(0.4) − S(0.7) | S(1.0) − S(0.7) | Distancia² entre mitades, todas las filas | Entre días: coef. de variación |
| --- | --- | --- | --- | --- |
| RH | −0.00001 | −0.00011 | 1.004 | 0.41 |
| T | −0.00005 | −0.00022 | 0.0167 | 0.34 |
| U | −0.00017 | −0.00006 | 0.0353 | 0.44 |
| V | −0.00013 | −0.00018 | 0.0321 | 0.41 |

- **RH**, donde conocemos el RMSE público por los envíos de desplazamiento: distancia pública / distancia total = 1.04 (0.94 a 1.13 por el redondeo de los puntajes).
- **T, U y V:** si las filas fueran al azar, los RMSE / c públicos saldrían 0.325, 0.481 y 0.534, y la suma de las cuatro variables daría 1.64 cuando el puntaje exige 1.90. El cociente es 0.87 (0.85 a 0.89 por redondeo), no 1.00.
- **Lectura:** si el error se reparte entre T, U y V como en el CV, en los días públicos las dos familias se separan un 13–24 % más que en el promedio del test. Con 10 de 33 días tomados al azar eso cae en el borde del rango esperado (p5–p95: 0.82–1.19). Un bloque seguido de unos 10 días que empiece hacia el 10–11 de julio cuadra con las cuatro variables, pero con dos restricciones y dos parámetros libres no es concluyente.

Consecuencia: lo que se ajusta al tablero se ajusta a unos 10 días que no son los del privado.

## 4. Las tres pruebas pendientes de la ronda 7, corridas hoy

### 4.1 Astra · viento de ladera a las 15, 18 y 21 UTC: no pasa

Tal como se especificó: ridge de rango 4 (λ = n/4) de 72 predictores del GFS hacia las coordenadas de U y V en la base de bandas, con y sin el contraste de pendiente, inyectado con peso 0.25 sobre W70. Con coordenadas verdaderas reproduce el techo de la ronda 7 (+0.0430 y +0.0496).

| Variante (peso 0.25) | Δ score | Cortes 0 · 1 · 2 | IC 90 % |
| --- | --- | --- | --- |
| 1 · Bandas, GFS instantáneo (36 predictores) | −0.00078 | −0.00055 · −0.00038 · −0.00140 | [−0.00130, −0.00027] |
| 2 · Bandas, historia de la mañana (72) | −0.00072 | −0.00054 · −0.00030 · −0.00133 | [−0.00119, −0.00024] |
| 3 · Bandas + pendiente, historia (72), la principal | −0.00087 | −0.00062 · −0.00041 · −0.00159 | [−0.00144, −0.00032] |

- Las coordenadas del predictor son peores que las que W70 ya tiene: RMSE 4.49 contra 3.68 en U y 4.30 contra 3.65 en V.
- Sus errores están correlacionados 0.81–0.83 con los de W70, así que el peso óptimo es ≈ 0.02.
- La historia de la mañana aporta +0.00005 y la pendiente −0.00015.
- Ningún rango (1 a completo), λ (0.25 n a 4 n) ni peso (con 0.1: −0.00003) da positivo. Hay 77 a 109 días de entrenamiento por hora y corte.

### 4.2 Hydrogen P4 · GBDT local sobre el residuo de la etapa 1: no pasa

Árboles por variable, comunes a los 98 bloques, con 172 predictores (vecindad 3 × 3 del GFS con 18 canales, relieve del bloque, hora y la predicción de la red) y los hiperparámetros propuestos. Validación secuencial sobre la gran escala de 15 km.

| α | Corte 1 (← corte 0) | Corte 2 (← cortes 0–1) | Ambos |
| --- | --- | --- | --- |
| 0.10 | −0.00090 | +0.00034 | −0.00029 |
| 0.25 | −0.00310 | +0.00052 | −0.00133 |
| 0.50 | −0.00895 | −0.00008 | −0.00461 |

En muestra baja el residuo de V un 10–15 %. Fuera de muestra solo mejora algo T, por el sesgo por hora que ya corregimos aparte.

### 4.3 Hydrogen P3 · familia «por escena»: señal débil en el cribado, nada en la mezcla y −0.0006 en el público

Cribado con 5 semillas pareadas y 3 cortes. Los canales físicos se estandarizan dentro de cada instante (media y desvío espaciales de la escena 17 × 13), sin ninguna estadística del train. No incluimos los canales de cambio desde las 00 UTC, que ya habían dado −0.0016.

| Variante | Sola, frente al control global (B1 lineal de bandas) | Correlación de errores con el control | Combinada con el control |
| --- | --- | --- | --- |
| 6 canales cinemáticos por escena | −0.00013 | 0.9969 | +0.00026 (+0.0003 · +0.0004 · +0.0001) |
| **Los 14 canales por escena (la propuesta)** | **+0.00028** (+0.0003 · +0.0004 · +0.0002; IC 90 % [−0.0004, +0.0010]) | **0.9947** | **+0.00083** (+0.0009 · +0.0010 · +0.0006) |
| Referencia: por celda y hora (la de A5) | +0.00458 | 0.9871 | +0.00453 |

- La variante de 6 canales rinde igual que el control, así que su +0.0003 al combinarse mide lo que da tener 10 semillas en vez de 5. El efecto propio de la familia de 14 canales queda en unos **+0.0005**, con el mismo signo en los 3 cortes.
- No pasa la compuerta de correlación (< 0.994) y sola no es significativa.
- Como era la única prueba del día con signo positivo y por construcción no puede descalibrarse en julio, corrimos la versión completa: etapa 1 con 8 semillas, U-Net con bandas (6 semillas por tamaño de bloque) y la misma receta de mitad que A''' y A4.

| Mitad | CV de la mitad | Correlación de errores con A''' | Mezcla con 30 % de A5 |
| --- | --- | --- | --- |
| A''' (global) | 0.52260 | n. a. | W70: 0.52507 |
| A4 (por hora, ronda 7) | 0.52163 | 0.9984 | Todas por debajo de W70 |
| **AE (por escena, 14 canales)** | **0.52187** | **0.9973** | 60/10/30 y 50/20/30: 0.52510 (+0.00003). 35/35/30: −0.00002, IC 90 % [−0.0003, +0.0002] |
| A5 (por celda y hora) | 0.52788 | 0.9915 | n. a. |

**Envío de comprobación:** 0.5 · A''' + 0.2 · AE + 0.3 · A5, con la corrección de T por hora y +1.2 %RH, dio **0.52749 en el público contra 0.52810 de la final (−0.0006)**, cuando el CV decía +0.00003. Con la identidad de la sección 3.2, eso equivale a que AE rinde unas 0.004 menos que A''' en los días públicos, frente a 0.0007 menos en el CV. En el CV, la diferencia de la mezcla 35/35/30 por corte fue de −0.0005 a +0.0005, así que una sola medición no es concluyente; pero apunta a que estandarizar por escena tampoco se traslada a julio, aunque no use estadísticas del train.

**Descartada.** La señal del cribado no llega a la mezcla. Quitar la media espacial de cada instante cambia poco lo que la red aprende, porque el nivel sigue entrando por los canales crudos. La única representación que dio diversidad real sigue siendo la climatología por celda, que no se traslada a julio.

## 5. Pedido de la ronda 8

### 5.1 Para los tres: su estimación del techo

1. ¿Cuál es, a su juicio, el máximo alcanzable con la data oficial, y con qué argumento? Nuestros indicios de techo cerca de 0.53: errores de familias distintas correlacionados 0.99–0.998; R² de la gran escala de V entre 0.16 y 0.35 después de las 00 UTC; unas 80 variantes de etapa 1, B1 y base entre −0.005 y +0.0006; y los cinco primeros equipos entre 0.519 y 0.526.
2. ¿Qué tendría que ser cierto para llegar a 0.54 o a 0.55? Son +0.012 y +0.022: bajar el RMSE del viento un 4 % o un 7 %.
3. ¿Qué información de la data oficial seguimos sin usar? Tenemos el GFS horario de febrero a agosto (4 variables de superficie, 17 × 13), el WRF horario de febrero a junio y el relieve.

### 5.2 Para los tres: un cambio de método, no una variante

Como máximo dos propuestas por experto. Cada una con:

- **De dónde sale la información nueva.** Si usa la misma entrada con otra arquitectura, otra pérdida u otra normalización por celda, ya sabemos el resultado.
- **Mecanismo**, con nuestros números.
- **Prueba de descarte:** la versión más barata que la mataría, en menos de 3 horas y de US$3.
- **Compuerta** fijada antes de correr, y qué harían si pasa.
- **Riesgo para julio–agosto:** qué estadística usa y si es común al dominio o por celda (sección 3.1).

Ideas que tenemos sin probar, por si quieren opinar: análogos (vecinos más cercanos por día) como familia no paramétrica; autoentrenamiento con seudoetiquetas en el periodo del test para adaptar la etapa 1 a julio; y definir el estado intermedio por lo que el GFS puede predecir (correlación canónica o regresión de rango reducido) en vez de por el relieve.

### 5.3 Sobre todo para Fable: tablero, validación y finales

1. **Tablero y CV juntos.** Tenemos 44 días con etiquetas (mayo–junio) y unos 10 días de julio vistos solo a través de puntajes, pero con la identidad de la sección 3.2. ¿Cómo combinarlos para elegir pesos sin sesgo de selección? Pensamos en validar en el CV la dirección que pide el tablero (aplicar esos pesos a las predicciones OOF de los mismos envíos) y, al revés, puntuar en el público con la identidad unos pesos ajustados solo en el CV. ¿Es el diseño correcto? ¿Cuántos grados de libertad admite y qué compuerta pondrían?
2. **CV de horizonte largo (P4).** El 27 nov hicimos una prueba parecida solo con la etapa 1: entrenando hasta antes y prediciendo a 52–82 días, la ventaja de A5 sobre A''' no envejeció (+0.010, +0.007, +0.014, +0.014 y +0.013 en la gran escala). Eso sugiere que P4 no reproduciría el primer veredicto de su compuerta: lo que rompe a A5 sería la estación seca y no la distancia. ¿Sigue valiendo la pena correrla (US$2–5), o hay otra validación que sí reproduzca julio?
3. **Finales con el rival a 0.0023.** ¿Mantener +1.2 y +2.4, o cambiar la segunda por algo de más varianza? Kaggle toma la mejor de las dos en el privado.

### Restricciones

- Solo la data oficial (regla 7d). El GFS del test sin etiquetas sí cuenta como oficial.
- Presupuesto total de la ronda: US$15 de Modal y lo que quepa en dos o tres días. Una etapa 1 de 8 semillas tarda ~15 min y una tanda de U-Net de B1, ~8 min.
- El modelo final tiene que correr en la app (CPU, segundos).
- Nada de estadísticas por celda estimadas con febrero–junio, salvo con un argumento de por qué esta vez sí trasladarían.
- Por favor, den probabilidades que estén dispuestos a defender. En la ronda 7 las propuestas con 50–65 % anunciado dieron negativo.

### Formato de la respuesta

Un archivo `PROPUESTA_<NOMBRE>_RONDA8.md` con: (1) su estimación del techo, (2) hasta dos cambios de método con los cinco puntos de la sección 5.2, (3) lo que no recomiendan. Fable, además, las tres respuestas de la sección 5.3.

## Anexo: archivos nuevos

| Archivo | Qué hace |
| --- | --- |
| `scripts/diag_sesgo_rh_r7.py` | Los cuatro métodos para el nivel de RH de julio y la σ de la pareja de finales |
| `scripts/diag_techo_r7.py` | Oráculos de bandas TPI/pendiente y techo del viento de Astra |
| `scripts/diag_forma_rh.py`, `scripts/diag_forma_t.py` | Corrección «nivel × forma» de RH y de T |
| `scripts/eval_fam3.py` | Tercera familia (A4) y mezclas de tres mitades |
| `scripts/lb_mezclas.py` | Identidad del ECM: puntaje público previsto de cualquier mezcla afín de envíos |
| `scripts/lb_particion.py` | Prueba de que el público son días completos (sección 3.3) |
| `scripts/diag_viento_r8.py`, `scripts/diag_gbdt_r8.py`, `scripts/eval_r8.py`, `scripts/eval_fam4.py` | Las tres pruebas de la sección 4 |
| `experiments/RESULTADOS_28NOV.md` | Bitácora, rondas 13 a 25 |
