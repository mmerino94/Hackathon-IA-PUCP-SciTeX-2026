# Propuesta de Opus · Cuarta ronda: respuestas a las 5 preguntas
**Equipo SciTeX · Hackathon IA PUCP 2026 · Downscaling GFS → WRF (3 km) en la Cordillera Blanca**
**Fecha:** 27 de noviembre de 2026 (Lima)
**Responde a:** `RESPUESTA_EXPERTOS_27NOV_RONDA4.md`, sección 5

Si solo leen una sección, que sea la 0. El resto es el respaldo de cada respuesta.

---

## Índice

0. Respuestas en una página
1. ¿Ruido o estación?
2. Validación para julio y agosto sin etiquetas
3. Normalización que siga a la estación, y mi única propuesta (A6)
4. Finales
5. ¿Seguir o cerrar? Y el modelo del producto
6. Qué pasó con mis propuestas del 29 y qué lectura dejan
- Anexo A. Cuentas
- Anexo B. Código de referencia (probado con datos sintéticos)

---

## 0. Respuestas en una página

| Pregunta | Respuesta |
|---|---|
| **1. ¿Ruido o estación?** | **Casi seguro no es solo ruido.** Con su propio IC, que A5 quede 0.0043 por debajo de lo esperado en 10 días de público es un resultado de 1.8 a 2.7 desvíos (probabilidad de 0.5 a 4 %). Mi estimación de la ganancia real de A5 sobre A''' en julio y agosto: **entre 0 y +0.002**, no +0.004. Hay una prueba que lo decide sin envíos y por ~US$0.3: evaluar las redes del corte 1 y del corte 2 sobre los cortes posteriores (sección 1.4) |
| **2. ¿Tercio parecido al test?** | **No como criterio de decisión.** 9 de sus 14 días son una sola racha (1 al 9 de junio) dentro del corte donde A5 más ganó, así que repite el CV en vez de contradecirlo. Lo reemplazaría por dos cosas: la prueba de edad (pregunta 1) y un **veto por desplazamiento de las entradas**, que habría frenado a A4 antes de enviarlo |
| **3. ¿Normalización móvil?** | **Sí, pero no para recuperar la humedad.** En CV los canales de humedad por celda y hora no aportaron nada (9 canales +0.0040, 14 canales +0.0035, A5 con 6 es el mejor), así que ahí el techo es cero. La haría para que los 6 canales de A5 **no envejezcan** entre junio y agosto, y solo si la prueba de edad muestra que envejecen. No hay fuga de etiquetas. Diseño y compuertas en la sección 3 |
| **4. Finales** | **A5 + A'''.** De acuerdo. Cubren justo la duda: si fue ruido, A5 gana por ~0.004; si es la estación, empatan |
| **5. ¿Seguir o cerrar?** | **Cerrar el lunes 30** todo lo nuevo. Única excepción: A6, con fecha límite el 2 de diciembre y solo para Kaggle. **Ojo:** con A5 + A''' de finales, A' deja de ser final y el producto tiene que migrar. Migraría una sola vez, a **A'''** |

---

## 1. ¿Ruido o estación?

### 1.1 Cuánto ruido cabe en el público

Su IC 90 % de A5 − A''' es [+0.0030, +0.0055] sobre 44 días. De ahí sale un error estándar de 0.00076, que se escala con la raíz del número de días:

| Supuesto sobre el público | Error estándar de A5 − A''' | Distancia entre lo esperado (+0.0042) y lo observado (−0.0001) | Probabilidad si fuera solo ruido |
|---|---|---|---|
| 10 días independientes | 0.0016 | 2.7 desvíos | ~0.4 % |
| 10 días, con errores correlacionados entre días vecinos | 0.0021 a 0.0024 | 1.8 a 2.1 desvíos | 2 a 4 % |
| 30 % de las filas de los 33 días | 0.0009 | 4.9 desvíos | < 0.01 % |

Aun descontando que el +0.0042 está algo inflado por selección (A5 es la mejor de varias variantes), **el ruido solo no alcanza**.

### 1.2 Lo que dicen sus envíos anteriores

| Paso | ΔCV | Δ público | Público / CV |
|---|---|---|---|
| final-2 → A' (etapa 1 profunda) | +0.0048 | +0.0040 | 83 % |
| A' → A'' (canales físicos) | +0.0013 | +0.0021 | 160 % |
| A'' → A''' (ruido suave) | +0.0006 | +0.0011 | 180 % |
| A''' → A4 (14 canales por celda y hora) | +0.0035 | −0.0010 | negativo |
| A4 → A5 (humedad de vuelta a global) | +0.0007 | +0.0009 | 130 % |
| **A''' → A5** | **+0.0042** | **−0.0001** | **0 %** |

Un cambio del mismo tamaño (final-2 → A', +0.0048) transfirió 83 %. Los pasos con estandarización global transfirieron de más. **El único paso que no transfiere es el que introduce una climatología fija por celda y hora.** Eso apunta al mecanismo, no al azar.

### 1.3 Una explicación que el CV no puede ver: la edad de la climatología

Llamo **edad** a los días que pasan entre el punto medio del periodo con que se calculó μ(canal, celda, hora) y el día que se predice. Con el train desde el 27 de febrero:

| Quién predice | Qué días | Edad de μ (días) |
|---|---|---|
| Corte 1 | 16–31 may | ~47 |
| Corte 2 | 1–15 jun | ~55 |
| Corte 3 | 16–30 jun | ~62 |
| **Modelo final** | **jul–ago** | **63 a 124, media ~94** |

**El CV solo mide edades de 47 a 62 días. El test empieza donde el CV termina y llega al doble.** Una climatología fija se va quedando vieja a medida que avanza la estación seca, y el CV de origen móvil, por construcción, casi no lo registra. El corte 3 es el de mayor edad y es justo donde la etapa 1 por celda y hora no mejora.

Hay un segundo síntoma, en su sección 2.3: el desvío de los canales por celda y hora sube de ~0.9 en validación a 1.05–1.15 en el test. La red recibe en julio y agosto anomalías entre 15 y 25 % más grandes que las que vio al validar, aunque su media casi no se mueva.

### 1.4 Cinco pruebas sin gastar envíos, de menor a mayor costo

**A. Preguntar a los organizadores** si el público se reparte por días o por filas. Gratis. Si es por filas, el público mide casi los mismos días que el privado, y el empate A5 = A''' vale también para el privado.

**B. La probabilidad exacta del ruido** (5 minutos, CPU). Con las contribuciones diarias de A5 − A''' en los 44 días, remuestrear 10 días en bloques de 3 y contar cuántas veces sale ≤ −0.0001. Es mi tabla 1.1 con sus datos en vez de mi aproximación. Código en B.1.

**C. Desacuerdo entre A5 y A''' en el test, por fecha** (CPU). Calcular |A5 − A'''| medio por día del test y compararlo con el de validación.
- Si es parecido al de validación y plano en el tiempo, los canales se comportan igual que en el CV.
- Si es mayor, o crece hacia fines de agosto, la red está corrigiendo más de lo que aprendió a corregir: señal de envejecimiento.

**D. Ganancia diaria contra el calendario** (CPU). Regresión de la contribución diaria de A5 − A''' sobre el día dentro del corte (1 a 15) y sobre la humedad media del GFS de ese día, con un efecto fijo por corte. Tiene poca potencia con 44 días, pero es gratis. Pendiente negativa: apoya la estación.

**E. La prueba de edad** (~US$0.3). **Es la que decide.**
- Reentrenar, o reutilizar si guardaron los pesos, las redes de etapa 1 del **corte 1** y del **corte 2**, en las configuraciones de A''' y de A5, con 3 semillas.
- Predecir con ellas los cortes **posteriores**, usando la μ y la σ' de su propio train:

| Redes de | Predicen | Edad de μ |
|---|---|---|
| Corte 1 | 1–15 jun | ~63 |
| Corte 2 | 16–30 jun | ~70 |
| Corte 1 | 16–30 jun | ~78 |
| (opcional) train hasta el 30 de abril | 16–30 jun | ~85 |

- Medir la ganancia de A5 sobre A''' en gran escala (red sola, 15 km) a cada edad, y compararla con la de las edades 47–62 (+0.0053 con 5 semillas: 0.6427 contra 0.6374).
- **Segunda parte, sin entrenar nada:** repetir la predicción de edad larga recalculando la normalización con el GFS de los 30 días previos al periodo que se predice. Tres variantes: solo la media, solo el desvío, ambos. Si alguna recupera la ganancia perdida, queda identificado qué envejece.

### 1.5 Cómo leer la prueba de edad

| Resultado | Lectura | Qué hacer |
|---|---|---|
| A edad 63–85, la ganancia es ≥ 75 % de la de edad 47–62 | No envejece. El público fue ruido, o un efecto propio de julio y agosto que no se puede medir con etiquetas | Finales A5 + A'''. Cerrar |
| Cae a < 50 % **y** la renormalización la recupera | Envejece la normalización, no la señal | Entrenar A6 (sección 3) |
| Cae a < 50 % **y** la renormalización no la recupera | La señal de esos canales depende del régimen de mayo y junio | Finales A5 + A'''. Cerrar. No hay arreglo barato |

**Límite de la prueba:** cada punto son 15 días, con un error de ~0.002 en gran escala. Juntando las tres edades largas se distingue una caída a la mitad, no una caída de 20 %. Es indicativa, no concluyente.

### 1.6 Mi estimación hoy, antes de las pruebas

| Escenario | Probabilidad | A5 − A''' en el privado |
|---|---|---|
| Fue ruido; la ganancia del CV es real en julio y agosto | 10–15 % | ~+0.004 |
| La ganancia se reduce a menos de la mitad | 65–70 % | 0 a +0.002 |
| A5 queda algo por debajo de A''' | 15–20 % | −0.002 a 0 |

Valor esperado: **~+0.001 a favor de A5.**

---

## 2. Validación para julio y agosto sin etiquetas

### 2.1 Por qué el tercio parecido no me convence como criterio

1. **No es evidencia independiente.** 9 de los 14 días son del 1 al 9 de junio: una racha continua, que equivale a 2 o 3 situaciones meteorológicas, dentro del corte 2, donde A5 más gana (+0.0054). El +0.0048 del tercio repite el resultado de ese corte.
2. **El clasificador separa casi perfecto** (0.02 contra 0.95). Eso significa que train y test no se superponen. El «tercio parecido» son los días menos distintos, que pueden seguir estando lejos. Los pesos p/(1 − p) quedan dominados por pocos días; por eso el ensamble ponderado salió peor (−0.0010).
3. **Mide parecido en el nivel del GFS, no la edad.** Un día seco de junio se predice con una climatología de 55 días de edad; uno de agosto, con una de 120.
4. **Ya falló una vez:** favorece a A5 con más fuerza que el CV completo, y el público no acompañó.

### 2.2 Lo que usaría en su lugar

| Herramienta | Para qué | Estado |
|---|---|---|
| **Prueba de edad** (1.4 E) | Única validación con etiquetas que se acerca al horizonte del test | Por correr |
| **Veto por desplazamiento de las entradas** | Frenar una candidata antes de enviarla | Ya tienen el script (`diag_desplazamiento.py`) |
| Tercio parecido | Descripción, no decisión | Hecho |

**El veto, con umbrales sacados de su tabla 2.3.** Una candidata no se envía si alguno de sus canales, entre validación y test:
- desplaza su media más de **0.25** desvíos, o
- tiene más de **2 %** de valores fuera de ±3.

| Canal por celda y hora | Desplazamiento de la media | Fuera de ±3 | Veto |
|---|---|---|---|
| Presión de vapor | 0.64 | 3.8 % | Sí |
| Déficit de presión de vapor | 0.34 | 3.2 % | Sí |
| Rapidez | 0.33 | 2.1 % | Sí |
| Advección de T | 0.12 | 1.6 % | No, al límite |
| ∂T/∂x, ∂T/∂y y cinemáticos (A5) | ≤ 0.05 | ~1 % | No |

Con esta regla, A4 no se habría enviado y A5 sí. Los umbrales están ajustados a un solo caso; son una guía, no una ley. Agregaría un tercero para el síntoma de 1.3: **cociente de desvíos test / validación mayor que 1.2.**

**Si quieren conservar el tercio parecido:** compararlo contra el resto **dentro de cada corte** (efecto fijo por corte), contar rachas y no días, y reportar el tamaño efectivo de la muestra ponderada.

---

## 3. Normalización que siga a la estación, y mi única propuesta (A6)

### 3.1 ¿Lo haría?

**Para recuperar la humedad, no.** No hay nada que recuperar. En la confirmación, quitar la humedad no costó nada (9 canales +0.0040 contra 14 canales +0.0035), y la ablación anterior daba −0.0002. Aun con una normalización perfecta, el techo de esos canales es cero.

**Para que los canales de A5 no envejezcan, sí, con condición.** Una referencia móvil tiene la misma edad en el CV y en el test, cerca de W/2 días. Su mayor valor no es subir el CV sino **volver a hacerlo creíble para julio y agosto**. Solo vale la pena si la prueba de edad muestra que la ganancia cae y que renormalizar la recupera.

### 3.2 Diseño de A6

**Qué cambia:** en los 6 canales de A5, la media fija μ(canal, celda, hora) se reemplaza por una referencia móvil. Todo lo demás, igual que A5.

| Elemento | Propuesta | Por qué |
|---|---|---|
| Referencia | Media exponencial de los **días anteriores**, por celda y hora del día | Solo mira hacia atrás; se puede calcular igual en train y test |
| Vida media | 15 días (probar 10 y 30) | Con 10 la referencia es ruidosa; con 30 sigue a la estación con más retraso |
| Suavizado entre horas | Promediar con las horas vecinas (0.25, 0.5, 0.25) | Triplica las muestras; el ciclo diario es suave |
| Encogimiento | Mezclar con la μ fija con un peso equivalente a 3 días | Protege los primeros días y los tramos con poca historia |
| Desvío | σ' fija de A5. Variante: reescalarla con el desvío móvil | La media y el desvío se prueban por separado (1.4 E dice cuál importa) |
| Canales | Los 6 de A5. **Sin humedad** | Techo cero y riesgo conocido |
| Variante de mayor potencial | Agregar las anomalías crudas de T, U y V en t, con referencia móvil | Con la μ fija dieron +0.0047 y +0.0052 en los cortes 1 y 2 y −0.0031 en el corte 3. Es el patrón de algo que envejece |

**Requisito previo, gratis:** revisar que el GFS del test tenga historia. Si los 33 días no son contiguos, contar cuántos días anteriores hay disponibles en la ventana de cada día. A inicios de julio la ventana entra en junio, que es GFS oficial del train y está permitido. Si en el test faltan días, hay que imitar esos huecos al entrenar.

### 3.3 Validación y compuertas

| # | Qué se mide | Pasa si | Costo |
|---|---|---|---|
| 0 | Cobertura en el test | ≥ 90 % de las horas del test tienen ≥ 10 días previos en la ventana | Gratis |
| 1 | Renormalizar sin reentrenar, a edad 63–85 (1.4 E) | Recupera ≥ +0.0015 de gran escala frente a la μ fija | Incluido en E |
| 2 | A6 entrenado: 3 semillas, luego 5 nuevas | A edad larga, ≥ +0.0015 sobre A5. En el CV normal, no peor que A5 − 0.0005 | ~US$0.5 |
| 3 | Veto por desplazamiento en el test | Todos los canales pasan (sección 2.2) | Gratis |
| 4 | Pipeline completo | CV ≥ A5 − 0.0005 y ningún corte por debajo de −0.0010 | ~US$2 |

Si pasa las cinco, las finales son **A6 + A'''**, con un solo envío público.

**Probabilidades:** que la prueba de edad muestre caída, ~55 %. Que A6 pase sus compuertas si hay caída, ~40 %. En total, **~20–25 %**. Si entra, espero entre +0.001 y +0.003 sobre A5 **en el privado**. En el CV puede no notarse.

### 3.4 ¿Hay riesgo de fuga?

**De etiquetas, no:** la referencia solo usa el GFS. Cuidados prácticos:
1. **Solo hacia atrás.** Una ventana centrada también sería legal en Kaggle (las horas futuras del GFS están permitidas), pero haría que los últimos días del train dependan del GFS del test.
2. **Misma disponibilidad en train y test.** Si en el test faltan días y en el train no, la referencia tiene otra calidad. Eso es un desajuste, no una fuga, pero cuesta igual.
3. **No elegir la vida media con el público.** Se elige con la prueba de edad.
4. **Lo que se pierde:** la referencia móvil borra de esos canales todo lo que varía más lento que ~2 semanas. Esa información sigue entrando por los 48 canales crudos, que no cambian.
5. **Reproducibilidad:** el notebook debe calcular la referencia solo con la data oficial, en orden temporal.

---

## 4. Finales

**A5 + A'''.** De acuerdo.

- **Son complementarias frente a la única duda que queda.** Si fue ruido, A5 gana por ~0.004. Si es la estación, empatan. La regla de «la mejor de las dos en el privado» cobra en ambos casos.
- **A''' es mejor cobertura que A':** la supera por 0.003 en el público y por 0.002 en CV, y su normalización global no envejece.
- **A4 queda descartada** por el veto de la sección 2.2.
- **Si A6 pasa sus compuertas:** A6 + A'''.
- **Si el producto no puede migrar** (sección 5): A5 + A'. A' queda ~0.003 por debajo como respaldo, pero incluso en el escenario malo A5 seguiría por encima de A'.

---

## 5. ¿Seguir o cerrar? Y el modelo del producto

### 5.1 Cerrar el lunes 30

- **Este fin de semana:** solo las pruebas de la sección 1.4 (~US$0.3). Caben en lo que queda de crédito.
- **Lunes 30:** se cierra todo lo nuevo. Finales provisionales: A5 + A'''.
- **Única excepción:** A6, si pasa las compuertas 0 y 1. Se entrena el 1 de diciembre con el crédito nuevo, se envía el 2 y se congela el 3. Va solo a Kaggle.
- **Por qué cerrar:** llevan +0.0062 de CV y +0.0031 de público sobre A', y 0.0075 de ventaja sobre el segundo. Lo que queda por ganar es que la mejora se sostenga en el privado, y eso no se resuelve con más variantes.

### 5.2 El producto tiene que migrar, una sola vez

Con finales A5 + A''', **A' deja de ser final**, y el producto debe usar los pesos de una de las dos.

**Migraría a A'''**, no a A5:

| Criterio | A''' | A5 |
|---|---|---|
| Público | 0.52254 | 0.52246 |
| Normalización | Global: no envejece | Climatología fija de febrero a junio |
| Piezas extra en el motor | 14 canales y 8 redes | Lo mismo, más las tablas de μ y σ' |
| Fuera de temporada | Menos supuestos | El jurado lo verá en **diciembre**, fuera del train y del test |

- La rúbrica del producto no distingue 0.5199 de 0.5241.
- **Un chequeo que sí haría antes de la demo del 12 de diciembre:** correr `diag_desplazamiento.py` sobre el GFS de Open‑Meteo de los últimos 15 días. El producto va a operar en plena temporada de lluvias, una época que el modelo no vio completa. Si algún canal sale del rango, conviene saberlo antes que el jurado.
- **Si la migración cuesta más de medio día** con heladas y estaciones recalibradas: el producto se queda con A' y las finales pasan a A5 + A'.

---

## 6. Qué pasó con mis propuestas del 29 y qué lectura dejan

| Propuesta | Resultado | Comentario |
|---|---|---|
| 1a: canales por celda y hora | ✅ +0.0042 de CV | Le daba 35 % de llegar a +0.0005. Subestimé el tamaño. El aviso sobre la humedad y la salida de limitarla a los cinemáticos resultaron correctos |
| 1a-suma: anomalías crudas | ❌ cae el corte 3 | Ver abajo |
| 1b: incrementos desde las 00 UTC | ❌ −0.0016 | Equivocado |
| 1c: sesgo estático en la salida | ❌ −0.0050 | Equivocado, y es el peor resultado del lote |
| 2: U-Net con menos ruido | Diagnóstico acertado (0.3–0.5), arreglo nulo | La mezcla ya compensaba con el B1 lineal. Lo había puesto como el caso realista |
| 3a, 3b, 6.1: Helmholtz, régimen, promedio de perturbaciones | ❌ | Equivocado |

**Lectura que une los resultados.** Todo lo que fija el **nivel** de una variable con una climatología del train falla, y falla antes cuanto más depende de la estación:
- el sesgo estático GFS → WRF: −0.0050 en todos los cortes;
- las anomalías crudas: bien en los cortes 1 y 2, mal en el 3;
- la humedad por celda y hora: bien en el CV, mal en el test.

Lo que mide **diferencias espaciales** (gradientes de T, divergencia, vorticidad, deformación) no desplaza su media. Pero su amplitud sí crece en el test, y esa es la pista que seguiría con la prueba de edad.

**Regla que me llevo:** antes de dar una climatología fija a la red, preguntar qué edad tendrá en el test, no solo en el CV.

---

## Anexo A. Cuentas

```
IC 90 % de A5 − A''' en 44 días: [+0.0030, +0.0055]
  error estándar = (0.0055 − 0.0030) / (2 · 1.645) = 0.00076

En n días:  EE(n) = 0.00076 · √(44/n)
  n = 10:  0.0016      con correlación entre días (×1.3 a ×1.5): 0.0021 a 0.0024
  n = 33:  0.0009      (reparto por filas: participan los 33 días)

Brecha: observado − esperado = −0.0001 − 0.0042 = −0.0043
  −0.0043 / 0.0016 = −2.7      −0.0043 / 0.0024 = −1.8      −0.0043 / 0.0009 = −4.9

Edad de μ (train desde el 27 feb; edad = día predicho − punto medio del train):
  corte 1: train 27 feb–15 may, medio  6 abr → 16–31 may (medio 23 may): 47 días
  corte 2: train 27 feb–31 may, medio 14 abr →  1–15 jun (medio  8 jun): 55 días
  corte 3: train 27 feb–15 jun, medio 22 abr → 16–30 jun (medio 23 jun): 62 días
  final:   train 27 feb–30 jun, medio 29 abr →  1 jul–31 ago: 63 a 124, media ~94
  corte 1 → 1–15 jun: 63     corte 2 → 16–30 jun: 70     corte 1 → 16–30 jun: 78
  train hasta 30 abr (medio 30 mar) → 16–30 jun: 85

Supuestos: el train empieza el 27 de febrero (79 días antes del 16 de mayo)
y el test cubre del 1 de julio al 31 de agosto.
```

## Anexo B. Código de referencia (probado con datos sintéticos)

Ajusten nombres y formas a sus scripts.

### B.1 Probabilidad de que el público sea solo ruido (prueba B)

```python
import numpy as np

def contribucion_diaria(sse_a, sse_b, n_obs, rmse_ref, c):
    """sse_a, sse_b: (n_dias, 4) suma de errores al cuadrado por día y variable.
    n_obs: observaciones por variable en toda la validación.
    rmse_ref: (4,) RMSE del modelo de referencia; c: (4,) denominadores oficiales.
    Devuelve (n_dias,): su suma aproxima score_a − score_b."""
    d_mse = (sse_a - sse_b) / n_obs
    return -(d_mse / (2 * rmse_ref * c)).mean(axis=1)

def p_ruido(contrib, n_pub, observado, bloque=3, reps=20000, seed=0):
    """P(diferencia en n_pub días ≤ observado) si la ganancia real fuera la del CV.
    Remuestreo por bloques de días consecutivos. Devuelve (probabilidad, desvío)."""
    rng = np.random.default_rng(seed)
    n = len(contrib)
    sims = np.empty(reps)
    for i in range(reps):
        ini = rng.integers(0, n, size=int(np.ceil(n_pub / bloque)))
        idx = (ini[:, None] + np.arange(bloque)[None]).ravel()[:n_pub] % n
        sims[i] = contrib[idx].sum() * n / n_pub
    return float((sims <= observado).mean()), float(sims.std())

# p, de = p_ruido(contrib_A5_menos_A3, n_pub=10, observado=-0.0001)
```

### B.2 Referencia móvil hacia atrás (A6, y la segunda parte de la prueba de edad)

```python
import numpy as np
import pandas as pd

def referencia_movil(x, tiempos, mu_fija, vida_media=15.0, kappa=3.0):
    """x: (n, C, ny, nx) canales en unidades físicas, en orden temporal.
    tiempos: DatetimeIndex UTC horario; puede tener huecos.
    mu_fija: (24, C, ny, nx) climatología fija del train, como respaldo.
    Devuelve (n, C, ny, nx): media exponencial de los días ANTERIORES por hora del día,
    suavizada entre horas vecinas y encogida hacia mu_fija con kappa días de peso."""
    dias = tiempos.floor("D")
    i_dia = ((dias - dias.min()) / pd.Timedelta(days=1)).astype(int).to_numpy()
    hod = tiempos.hour.to_numpy()
    D, forma = i_dia.max() + 1, x.shape[1:]
    suma = np.zeros((D, 24) + forma)
    cuenta = np.zeros((D, 24))
    np.add.at(suma, (i_dia, hod), x)
    np.add.at(cuenta, (i_dia, hod), 1.0)

    def suavizar(a):                                  # horas vecinas, circular
        return 0.25 * np.roll(a, 1, axis=1) + 0.5 * a + 0.25 * np.roll(a, -1, axis=1)

    suma, cuenta = suavizar(suma), suavizar(cuenta)
    r = 0.5 ** (1.0 / vida_media)
    S, W = np.zeros((24,) + forma), np.zeros(24)
    mu_dia = np.empty((D, 24) + forma)
    for d in range(D):                                # el día d solo ve días < d
        w = W.reshape((24,) + (1,) * len(forma))
        mu_dia[d] = (S + kappa * mu_fija) / (w + kappa)
        S, W = r * (S + suma[d]), r * (W + cuenta[d])
    return mu_dia[i_dia, hod]

def normalizar_movil(x, tiempos, mu_fija, sigma_fija, tope=5.0, **kw):
    mu = referencia_movil(x, tiempos, mu_fija, **kw)
    return np.clip((x - mu) / sigma_fija[tiempos.hour.to_numpy()], -tope, tope)
```

### B.3 Veto por desplazamiento de las entradas (sección 2.2)

```python
import numpy as np

def veto(z_val, z_test, max_media=0.25, max_fuera=0.02, max_razon=1.2):
    """z_val, z_test: (n, C, ny, nx) canales ya normalizados, como entran a la red.
    Devuelve por canal: desplazamiento de la media, fracción fuera de ±3 en el test,
    cociente de desvíos y si el canal queda vetado."""
    ejes = (0, 2, 3)
    d_media = np.abs(z_test.mean(ejes) - z_val.mean(ejes))
    fuera = (np.abs(z_test) > 3).mean(ejes)
    razon = z_test.std(ejes) / z_val.std(ejes)
    vetado = (d_media > max_media) | (fuera > max_fuera) | (razon > max_razon)
    return d_media, fuera, razon, vetado
```
