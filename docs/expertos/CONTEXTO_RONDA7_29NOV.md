# SciTeX · Contexto completo y ronda 7 de propuestas (Astra, Fable, Hydrogen)

29 de noviembre de 2026 · Equipo SciTeX

> Versión en Markdown del documento compartido. Las tres figuras del documento van aquí como tablas o texto.

## Resumen

Somos SciTeX, primeros en el tablero público de la Hackathon IA PUCP 2026 con **0.52810** (segundo: 0.52126). Queremos llegar a **0.53 o más en el privado** antes del cierre: 8 de diciembre, 23:59 de Lima.

- **Dónde estamos:** W70T + RH = 70 % de la familia global (A''') + 30 % de la familia por celda y hora (A5), con dos correcciones de sesgo: temperatura por hora y +1.2 %RH.
- **Qué nos limita:** la información. El paso de la gran escala a 3 km funciona bien; lo difícil es predecir el estado intermedio (medias de 15 km y bandas de altura) desde 4 variables de superficie del GFS.
- **Qué les pedimos:** ideas nuevas, ordenadas por ganancia esperada, con costo, validación y riesgo para el privado (última sección). Desde W70 (29 nov) probamos unas 20 ideas y solo dos correcciones de sesgo subieron el puntaje.
- **Para Astra:** el documento es autocontenido. Fable y Hydrogen pueden ir directo a «Lo que aprendimos», «Lo que ya probamos» y «Lo que les pedimos»; lo nuevo desde la ronda 6 va marcado como (nuevo).

## El reto

Hay que bajar la escala del pronóstico global GFS a la salida del modelo regional WRF de 3 km, en una zona andina del Perú (centro del dominio cerca de 9.3° S y 77.6° O).

| | Detalle |
| --- | --- |
| Entrada | GFS de 0.25° en 17 × 13 puntos, cada hora: RH (%), T (K), U y V (m/s) de superficie; más el relieve y campos estáticos |
| Salida | WRF de 3 km en 70 × 35 píxeles (2450), las mismas 4 variables |
| Entrenamiento | Febrero a junio de 2024, cada hora. El WRF se reinicia cada día a las 00 UTC |
| Test | 33 días de julio–agosto de 2024 (2 de julio a 3 de agosto), 8 horas por día (00, 03 … 21 UTC): 646 800 filas |
| Público / privado | ~30 % de los días (~10) / ~70 % (~23); el privado define el resultado |
| Envíos | 10 por día; elegimos 2 finales y Kaggle toma la mejor en el privado |
| Cierre | 8 de diciembre, 23:59 de Lima |
| Puntaje del equipo | Kaggle: 35 puntos, proporcionales al score privado frente al mejor. Producto: 65 puntos (app «Qasa», corre en CPU) |
| Reglas | 7a: se permite cualquier modelo público de IA. 7d: solo la data oficial para entrenar y predecir |

La métrica promedia los cuatro RMSE normalizados, con c = 25.360 (RH), 2.0652 (T), 2.6776 (U) y 2.0876 (V):

```latex
\text{score} = 1 - \frac{1}{4} \sum_{k \in \{RH,\,T,\,U,\,V\}} \frac{\mathrm{RMSE}_k}{c_k}
```

Por la escala de c, 0.1 K de error en T pesa en la métrica como ~1.2 %RH, ~0.13 m/s de U o ~0.10 m/s de V.

## Cómo validamos

Usamos un CV honesto de origen móvil: 3 cortes al final del entrenamiento (351 horas evaluadas, ~44 días de mediados de mayo a fines de junio), y cada corte entrena solo con su pasado.

- **Mezclas:** pesos convexos por variable (NNLS), con 00 UTC aparte, ajustados con los otros dos cortes.
- **Cuándo adoptamos un cambio:** IC 90 % de la diferencia sobre 0 (bootstrap por bloques de días) y a favor en al menos 2 de 3 cortes.
- **Correcciones de sesgo:** validación secuencial con solo el pasado: el corte 1 se corrige con el sesgo del corte 0, y el corte 2 con el de los cortes 0–1.
- **Traslado al público:** depende de la familia, no del tipo de cambio. La global sube del CV al público (+0.0023 en A''' y en A4); la de celda y hora cae (−0.0046 en A5). Por eso el peso entre familias lo fijó el público.
- **Ruido del público:** con ~10 días, el score de un mismo modelo varía ~0.017 y la diferencia entre dos ensambles parecidos ~0.002–0.003. No distinguimos cambios menores a ~0.001.

## El sistema actual

Las dos familias recorren la misma cadena; solo cambia cómo la etapa 1 estandariza los canales físicos del GFS.

```text
GFS 0.25°, 17 × 13 puntos, cada hora (RH, T, U y V de superficie + relieve)
│
├─ Etapa 1 · familia A''' (canales físicos, estandarización global)
│    → estado intermedio: medias de 15 y 21 km y bandas de altura, combinado con la gran escala de la base
│    → B1, paso a 3 km: mapas lineales + U-Net con bandas
│    → mitad A''' (CV 0.5226 · público 0.52486) ............................ × 0.7
│
└─ Etapa 1 · familia A5 (canales cinemáticos por celda y hora)
     → estado intermedio → B1, paso a 3 km
     → mitad A5 + B' (CV 0.5279 · se cae en julio–agosto) .................. × 0.3

→ W70 = 0.7 · A''' + 0.3 · A5 (público 0.52543)
→ correcciones de sesgo: T por hora, −0.26 K a las 12 UTC (+0.0010); RH +1.2 %RH como cobertura (+0.0017)
→ W70T + RH (público 0.52810)
```

| Componente | Qué hace | Puntaje (CV) |
| --- | --- | --- |
| Base liviana | 6 modelos a 3 km (2 MOS lineales y 4 U-Net residuales); aporta su gran escala a la etapa 1 y entra como pieza en cada mitad | 0.470–0.477 cada U-Net |
| Etapa 1 | Red FiLMRes sobre el GFS 17 × 13 y sus canales físicos en t − 3, t y t + 3; predice medias de 15 y 21 km, bandas y contrastes (x, y, valle); 8 semillas | Gran escala de 15 km: 0.644 (A''') y 0.649 (A5) |
| B1 lineal | Ridge de la gran escala a 3 km (λ = 100); en A5, por hora (λ_h = 3000) y con peso por antigüedad (τ = 60 días); piezas temporal (t ± 3), de bandas y secuencial con contrastes | 0.513–0.517 cada pieza |
| U-Net de B1 | Entrenadas con la gran escala verdadera más ruido de 2σ del error de la etapa 1; ven también el campo de bandas; 6 semillas por tamaño de bloque (5 y 7) | 0.517, la mejor pieza |
| Mezcla de cada mitad | NNLS convexo por variable, con 00 UTC aparte | A''' 0.5226 · A5 0.5279 |
| Correcciones | T: se resta el sesgo OOF de cada hora. RH: +1.2 %RH | W70T: 0.5258 |

## Historia del puntaje

Las dos correcciones de sesgo aportaron casi un tercio de la subida: 2.67 de 8.72 milésimas.

| Paso (envío) | Fecha (UTC) | Público | Aporte (milésimas) |
| --- | --- | --- | --- |
| Inicio (A' + B') | 27 nov | 0.51938 | |
| Canales físicos y dos familias (P1) | 27 nov | 0.52340 | +4.02 |
| Mapas lineales por hora y temporal (P1LHT) | 28 nov | 0.52415 | +0.75 |
| Bandas, contrastes y valle (X2V) | 28 nov | 0.52529 | +1.14 |
| Peso 70/30 entre familias (W70) | 29 nov | 0.52543 | +0.14 |
| Sesgo de T por hora (W70T) | 30 nov | 0.52642 | +0.99 |
| Humedad +1.2 %RH (W70T + RH) | 30 nov | 0.52810 | +1.68 |

El CV no ordena igual que el público: X2V tiene el mejor CV de estos envíos (0.5263) y W70 le gana en el público. Por eso el peso entre familias lo fija el público y las correcciones se validan solo con el pasado.

Tablero público el 29 nov por la noche: SciTeX 0.52810, La FLDSMDFR 0.52126, wslm 0.52002 y Los ByteChofas 0.51879.

## Lo que aprendimos

La ganancia vino de cambiar el estado intermedio y la representación de la entrada, y de corregir errores sistemáticos; las arquitecturas casi no importan.

1. **El cuello de botella es el estado intermedio.** Con el estado verdadero, el paso a 3 km llega a 0.71–0.80; con el predicho, a ~0.526 (detalle en «Dónde está el error hoy»).
2. **Los canales físicos del GFS en la etapa 1 dieron el mayor salto:** gradientes de T, divergencia, vorticidad, deformaciones, rapidez, advección de T y déficit de presión de vapor. De A' a A''': 0.51938 → 0.52254 en el público.
3. **Las bandas de altura son el estado intermedio más útil:** dentro de cada bloque de 15 km, la media de los píxeles sobre y bajo la mediana del DEM. Dieron +0.0025 de CV y +0.0010 en el público.
4. **Los contrastes este–oeste, norte–sur y de valle sirven como tareas auxiliares de la etapa 1**, no como entradas: +0.0013 en la gran escala de 15 km.
5. **La estandarización por celda y hora (A5) gana en CV y no se traslada a julio–agosto.** Una climatología móvil de 21 días fue peor (0.52131). (nuevo) La estandarización por hora, común a todas las celdas (A4), se traslada igual que la global: lo que falla es la climatología por celda.
6. **Los errores de todos los modelos están muy correlacionados:** ~0.99 entre arquitecturas, 0.9915 entre A''' y A5, y (nuevo) 0.998 entre A''' y A4. La diversidad útil viene de representaciones distintas, no de arquitecturas.
7. **(nuevo) Hay un sesgo fijo de temperatura por hora:** T sale 0.26–0.27 K más caliente a las 12 UTC (07 h local) en los 3 cortes. Restarlo por hora dio +0.0010 en el público (CV secuencial: +0.0008).
8. **(nuevo) El sesgo de humedad deriva con la estación:** +1.3, −0.5 y −2.4 %RH en los 3 cortes, y unos −1.7 en los días públicos según el envío. Sumar +1.2 %RH dio +0.0017 en el público, pero el CV no lo puede validar.
9. **El ensamble está saturado:** 12 semillas en vez de 6 suman +0.00003, y repartir los pesos por variable, hora o altitud no suma.

## Lo que ya probamos y no funcionó

Nada de esto sumó; incluye ideas de las rondas anteriores de Fable, Terra y Hydrogen. Por favor, no lo repitan salvo con un cambio de fondo.

| Área | Prueba | Resultado |
| --- | --- | --- |
| Etapa 1 | Otras arquitecturas (FNO, día completo, 5 horas) | −0.0007 a +0.0001 como pieza extra |
| Etapa 1 | Semi-lagrangiano de 3 h, líneas de corriente, Helmholtz, FiLM por régimen | −0.0002 a −0.0008 |
| Etapa 1 | Incrementos desde las 00 UTC | −0.0016 |
| Etapa 1 | Huella del dominio WRF y T media de las 12 UTC | −0.0020 |
| Etapa 1 | Sesgo estático (variable, celda, hora) como línea base | −0.0050 |
| Etapa 1 | Anomalías crudas y cinemáticas como canales aparte | +0.0023 de CV, pero el corte 3 cae −0.0031 |
| Etapa 1 | Normalización transductiva y climatología móvil de 21 días | CV −0.02 a −0.07; mitad A5 móvil 0.52131 en el público |
| Etapa 1 | Objetivos suavizados, mixup por hora, bagging por días, peso ×3 a horas evaluadas, geometría solar | −0.0022 a +0.0006 |
| Etapa 1 | Más tareas auxiliares (terciles, laderas) | −0.0004 a +0.0001 |
| Etapa 1 | TAS-L: pérdida a 3 km a través del B1 congelado | +0.00001 |
| Etapa 1 | Peso por antigüedad en las redes | −0.0003 a −0.0048 |
| Etapa 1 | (nuevo) Tercera familia por hora (A4) | CV −0.001; 0.52388 sola en el público; toda mezcla baja el CV |
| B1 y base | U-Net con la gran escala en t − 3, t y t + 3 | −0.0017 a −0.0031 cada una |
| B1 y base | B1 lineal con asimetría, sector de viento, t ± 6, armónicos por hora o régimen continuo | −0.053 a +0.0001 |
| B1 y base | GFS 17 × 13 completo en el B1 lineal | −0.0048 a −0.0001 en el oráculo |
| B1 y base | RH vía presión de vapor; λ < 100 en el ridge | 0.0000; −0.0001 a −0.0010 |
| B1 y base | (nuevo) U-Net especialistas por franja horaria (noche y día) | −0.001 a −0.004 en sus horas; ±0.00002 en la mezcla |
| B1 y base | (nuevo) Base con canales físicos (U-Net GRU y CNN) | −0.0001 a −0.0002 en la mezcla; errores 0.94 correlacionados con las originales |
| Mezcla | 12 semillas en las U-Net con bandas | +0.00003 |
| Mezcla | Bandas promediadas de 3 redes, o como 3 piezas | −0.0001 / −0.0002 |
| Mezcla | (nuevo) Pesos de la mezcla por hora, altitud o banda | −0.0001 a −0.0005 |
| Mezcla | (nuevo) Peso entre familias distinto por variable (8 envíos públicos) | +0.00003 |
| Posproceso | (nuevo) Recalibración de amplitud, patrón espacial del sesgo, rotación del viento, deciles, sesgo de T condicionado | todas ≤ 0 en la validación secuencial |
| Posproceso | (nuevo) Corrección de RH estimada con los cortes anteriores | −0.0006 a −0.0017 (el sesgo cambia de signo) |
| Posproceso | Suavizado temporal de la salida; reconciliación hacia la etapa 1; corrector de residuos tras la mezcla | −0.00025; −0.0001; negativo |
| Otros | TabPFN | −0.0012 en la mezcla |
| Otros | Modelos meteorológicos preentrenados (Aurora, Prithvi, ClimaX) | No probados: piden variables en altura (regla 7d) y no correrían en el producto |

## Dónde está el error hoy

El viento pesa casi dos tercios del error, y lo peor es V a las 21 UTC. RMSE / c por hora UTC en el CV de W70T (menos es mejor; a las 00 UTC el WRF parte del GFS):

| Hora UTC | RH | T | U | V |
| --- | --- | --- | --- | --- |
| 00 | 0.157 | 0.096 | 0.067 | 0.075 |
| 03 | 0.294 | 0.358 | 0.591 | 0.589 |
| 06 | 0.348 | 0.428 | 0.615 | 0.666 |
| 09 | 0.390 | 0.452 | 0.605 | 0.705 |
| 12 | 0.399 | 0.390 | 0.610 | 0.705 |
| 15 | 0.313 | 0.348 | 0.540 | 0.669 |
| 18 | 0.282 | 0.333 | 0.550 | 0.682 |
| 21 | 0.334 | 0.389 | 0.645 | 0.839 |

En todo el CV, RMSE / c vale 0.322 en RH, 0.364 en T, 0.557 en U y 0.653 en V: U y V suman el 64 % de la pérdida.

El techo está en la información del estado intermedio, no en el último paso:

| Lo que recibe el paso a 3 km (B1 lineal) | Score |
| --- | --- |
| Medias de 15 km verdaderas | 0.713 |
| Bandas de altura verdaderas | 0.747 |
| 98 modos PCA verdaderos | 0.750 |
| 196 modos PCA verdaderos | 0.804 |
| Estado predicho (W70T) | ~0.526 |

Entre 28 % y 45 % del error es un sesgo que dura todo el día en cada píxel: cada corrida del WRF deriva a su manera, y el GFS de superficie no lo muestra.

## Restricciones

Toda propuesta tiene que caber en estas condiciones.

| Restricción | Detalle |
| --- | --- |
| Datos | Solo la data oficial (regla 7d): nada de ERA5, estaciones ni otros pronósticos. El GFS del test, sin etiquetas, sí es data oficial |
| Modelos externos | Se permiten modelos públicos (7a), pero los meteorológicos piden variables en altura que no tenemos; ajustarlos solo con la data oficial es zona gris |
| Tiempo | 9 días hasta el cierre; el producto también necesita parte de ese tiempo |
| Cómputo | Modal: GPU A10 (~US$1.10 por hora) y CPU de 8 núcleos; llevamos ~US$20–25 en noviembre. Una etapa 1 de 8 semillas tarda ~15 min y una tanda de U-Net de B1, ~8 min |
| Producto | La app corre en CPU en segundos (~14 s para 108 horas, 1.15 GiB de RAM); lo que no corra así solo sirve para Kaggle |
| Envíos | 10 por día (~95 hasta el cierre) y 2 finales |
| Uso del público | No ajustamos parámetros contra el tablero: una variante con motivo previo, un envío |

## Lo que les pedimos

Buscamos propuestas que lleven el privado a 0.53 o más (unas +0.002 sobre el público de hoy) en los 9 días que quedan, sin data externa.

1. **Sesgo de temporada sin sondear el público.** ¿Cómo estimar el sesgo de RH, y de otras variables, en los 23 días privados con lo que sí vemos del test (el GFS de julio–agosto)? Por ejemplo, ponderando los residuos OOF por parecido con el test o modelando el sesgo con variables del GFS. Hoy lo cubrimos con +1.2 %RH y dos finales.
2. **Un nuevo estado intermedio.** ¿Qué otra variable, como fueron las bandas de altura, podría predecirse desde el GFS y mejorar el paso a 3 km? ¿Qué información del GFS seguimos sin usar (ciclo del día, evolución desde las 00 UTC, contexto completo de 17 × 13)?
3. **El viento de la tarde.** U y V suman ~64 % de la pérdida, y V a las 21 UTC es la peor celda (RMSE / c 0.84). ¿Qué representación lo mejoraría, por ejemplo ligada a los valles o al calentamiento del día?
4. **Familias que se trasladen.** ¿Qué representación daría diversidad real (correlación de errores < 0.99 con A''') sin depender de climatologías por celda?
5. **Validar para julio–agosto.** El CV de mayo–junio premia a A5 y el público no. ¿Cómo medir mejor el traslado al privado antes de enviar?
6. **Las dos finales.** Hoy pensamos en W70T + RH y W70T. ¿Otra pareja cubre mejor el riesgo del privado?

Por cada propuesta, ordenadas por valor esperado:

- Mecanismo: por qué funcionaría aquí, con nuestros números.
- Ganancia esperada en CV y en el público, y probabilidad de éxito realista.
- Costo en horas, en US$ de Modal y en envíos.
- Cómo validarla (la compuerta exacta) y el riesgo para el privado.
- Pasos concretos de implementación (archivos y funciones del anexo).
- Lo que no recomiendan y por qué.

## Anexo: glosario y archivos

| Nombre | Qué es |
| --- | --- |
| Base liviana | 6 modelos a 3 km del 24–25 nov: 2 MOS lineales y 4 U-Net residuales sobre el MOS, que leen el GFS con un GRU o una CNN |
| Etapa 1 | Red FiLMRes sobre el GFS 17 × 13 y sus canales físicos; predice las medias de 15 y 21 km, las bandas de altura y los contrastes |
| Bandas de altura | En cada bloque de 15 km (5 × 5 píxeles), la media de los píxeles sobre y bajo la mediana del DEM |
| B1 | Paso de la gran escala a 3 km: mapas lineales ridge y U-Net entrenadas con la gran escala verdadera más ruido |
| A''' / A5 / A4 | Familias de etapa 1 según cómo se estandarizan los canales: global / por celda y hora / por hora |
| B' | Piezas de una segunda base («23 libre») que entran en la mitad A5 |
| X2V | Mezcla 50/50 de las mitades A''' y A5 (público 0.52529) |
| W70 | 0.7 · mitad A''' + 0.3 · mitad A5 (público 0.52543) |
| W70T | W70 con la corrección de T por hora (público 0.52642) |
| W70T + RH | W70T + 1.2 %RH (público 0.52810) |
| OOF | Predicciones fuera de muestra de los 3 cortes (351 horas) |

| Archivo | Qué hace |
| --- | --- |
| `scripts/etapa1_fisica.py` | Etapa 1 y sus variantes (bm3, bmv3, bmv5, bmvh, …), canales físicos y estandarizaciones |
| `scripts/etapa1_bandas_final.py`, `scripts/combinar_e1.py` | Corridas finales de la etapa 1 y su combinación con la gran escala de la base |
| `scripts/run_b1.py`, `scripts/modal_b1.py` | U-Net de B1 y tandas en Modal |
| `scripts/eval_b1lin.py`, `scripts/eval_secuencial.py` | Piezas lineales, de bandas y secuencial |
| `scripts/eval_pesos_mitades.py` | Arma las dos mitades de X2V y las mezclas w · A''' + (1 − w) · A5 |
| `scripts/eval_sesgo.py`, `scripts/diag_sesgo_t.py` | Sesgo por corte, variable y hora; corrección de T |
| `scripts/eval_fam3.py` | Tercera familia (A4) |
| `experiments/RESULTADOS_28NOV.md` | Bitácora de todas las rondas con sus números |
