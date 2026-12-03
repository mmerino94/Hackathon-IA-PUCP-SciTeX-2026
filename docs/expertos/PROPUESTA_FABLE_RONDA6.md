# Propuesta de Fable · Ronda 6
**Equipo SciTeX · Hackathon IA PUCP 2026 · Downscaling GFS → WRF (3 km) en la Cordillera Blanca**
**Fecha:** sábado 28 de noviembre de 2026 (Lima)
**Responde a:** `RESPUESTA_EXPERTOS_28NOV_RONDA6`, sección 5
**Punto de partida:** X2 (CV 0.52609, público 0.52518)

---

## Índice

0. Resumen
- A. Lectura: por qué cae el traslado y cómo distinguirlo
- B. Dos propuestas sobre esta base
- C. Finales y producto
- D. Respuestas cortas
- E. Orden de trabajo
- Anexo A. Cuentas
- Anexo B. Código de referencia (probado con datos sintéticos)

---

## 0. Resumen

- **El traslado.** Los pasos lineales llevaron al público el 87 % de su CV (+0.0016 → +0.0014). Los pasos con redes, el 23 % (+0.0017 → +0.0004). Esta vez **el ruido solo sí alcanza para explicarlo**: la caída está entre 0.9 y 1.6 desvíos (probabilidad de 5 a 18 %). Mi estimación: 60 % a que las redes de verdad trasladan menos, 40 % a ruido. Hay cuatro pruebas sin envíos para acercarse (sección A.3).
- **No veo otro salto en el estado intermedio.** Las bandas convirtieron +0.034 de oráculo en +0.0007 de mezcla (+0.0025 con todas sus extensiones). Lo que queda de oráculo por encima de las bandas, a esa tasa, vale como mucho +0.002.
- **Dos propuestas, ambas de tamaño moderado:**
  1. **Estado a la carta** (CPU, sin entrenar nada): usar cada componente del estado según lo predecible que es. Explica por qué los contrastes empeoraron el B1 lineal y cómo usarlos donde sí se predicen. Es lineal, así que debería trasladarse.
  2. **La base como segunda fuente de estados** (mi B.3 de la ronda 5): la base vieja predice el contraste entre bandas casi tan bien como la red nueva. Ahora vale más que antes.
- **Finales:** X2 + una **versión liviana que sea el modelo del producto**. Las piezas pesadas para el producto (las U-Net) son justo las que menos se trasladaron, así que la versión liviana pierde poco donde cuenta.
- **Cierre:** lunes 30. Llegar a 0.53 (+0.0048 en el público) pediría entre +0.006 y +0.02 de CV según cuánto se traslade. No lo veo.

---

## A. Lectura: por qué cae el traslado y cómo distinguirlo

### A.1 Los números, agrupados

| Tipo de paso | Pasos | Δ CV | Δ público | Traslado |
|---|---|---|---|---|
| **Lineales** (B1 lineal: antigüedad, hora, temporal, bandas) | P1 → P1LHTB | +0.0016 | +0.0014 | **87 %** |
| **Con redes** (etapa 1 con contrastes, U-Net con bandas) | P1LHTB → X2 | +0.0017 | +0.0004 | **23 %** |

**Cuánto ruido cabe.** Con sus IC, el error estándar de X2 − P1LHTB en 10 días de público queda entre 0.0009 y 0.0015. La caída respecto de un traslado completo es 0.0014: entre 0.9 y 1.6 desvíos. Con A5 fueron entre 1.8 y 2.7. **Esta evidencia es más débil que la de A5.**

Consecuencia práctica: una diferencia de público menor que 0.0005 entre dos versiones no dice nada.

### A.2 Por qué caería justo en las redes: tres causas que se suman

1. **Selección.** Las redes se eligieron entre varias variantes sobre los mismos 44 días (bandas solas, con contrastes, con terciles y laderas, TAS-L, 6 o 12 semillas, dos valores de λ). La mejor de varias siempre se ve mejor de lo que es. Con ruido de ~0.0003 por evaluación, eso infla cada paso entre +0.0002 y +0.0004. Los pasos lineales tuvieron pocas variantes.
2. **Qué hace cada pieza con el error del estado.**
   - El B1 lineal pasa el error de las bandas predichas tal cual: si en julio las bandas salen algo peores, la pieza empeora en proporción.
   - Las U-Net con bandas se entrenaron con bandas verdaderas más un ruido calibrado con el error de mayo y junio. Si el error de julio tiene otro tamaño u otra forma, la red confía de más o de menos, y una red puede amplificar.
3. **Deriva.** Todo lo que cambia la etapa 1 (GFS → WRF) hereda la deriva estacional que ustedes midieron con el peso por antigüedad. El B1 lineal es WRF → WRF y deriva menos.

No creo que haya una causa única. La primera y la segunda son las que más pesan en mi estimación.

### A.3 Cómo distinguirlo sin gastar envíos

| # | Prueba | Qué responde | Costo |
|---|---|---|---|
| 1 | **Probabilidad exacta del ruido.** Remuestrear 10 días en bloques de 3 con las contribuciones diarias de X2 − P1LHTB y contar cuántas veces el resultado es ≤ +0.0004 (código de la ronda 4, B.1) | Reemplaza mi rango de 5–18 % por su número | CPU, 5 min |
| 2 | **Tamaño del cambio.** RMS de (X2 − P1LHTB) en el test dividido por el mismo RMS en validación, por variable y hora | Si el cociente pasa de 1.2, las redes se comportan distinto en julio. Si es ~1, apunta a ruido | CPU, 5 min |
| 3 | **Prueba de estrés de las U-Net con bandas.** En validación, multiplicar el error de las bandas predichas por 1.25 y 1.5 y volver a predecir. Comparar la caída con la del B1 lineal de bandas | Si la ventaja de la U-Net sobre el lineal desaparece con 1.25, la pieza es frágil (causa 2) | Solo inferencia |
| 4 | **Prueba de horizonte.** Con los modelos del corte 1 y del corte 2, predecir los cortes posteriores (16 a 45 días después del fin de su train) y medir la ganancia de cada pieza **sola**: bandas contra bloques, red con contrastes contra red sin ellos, U-Net con bandas contra sin bandas | Es la única evidencia **con etiquetas** a un horizonte como el del test (2 a 35 días). El CV solo mide 1 a 15 | ~1 GPU-h si hay que reentrenar por corte |

**Cómo usar el resultado:**

| Si las pruebas 2 a 4 dicen | Entonces |
|---|---|
| Las redes se comportan igual en el test y aguantan el estrés y el horizonte | Fue ruido. X2 queda como está |
| Las U-Net con bandas son frágiles | Limitar su peso en la mezcla. La versión liviana del producto (sección C) gana valor como final |
| La ganancia de la red con contrastes cae con el horizonte | Usar la red de bandas sin contrastes en la versión liviana |

---

## B. Dos propuestas sobre esta base

### B.0 Cuánto queda en el estado intermedio

| | Oráculo | Lo que rindió |
|---|---|---|
| Bloques de 15 km → 2 bandas | +0.034 | B1 lineal solo +0.0032. Mezcla +0.0007. Con contrastes auxiliares y U-Net: +0.0025 de CV y +0.0010 de público |
| 2 bandas → 2 bandas + 2 contrastes | +0.031 | Por medir |
| 2 bandas → cota con 196 componentes | +0.057 | Inalcanzable en la práctica |

Cada 0.01 de oráculo rindió entre 0.0002 y 0.0007 en la mezcla. A esa tasa, **lo que queda vale entre +0.0006 y +0.002 de CV.**

**Su pregunta: ¿qué estado es a la vez informativo y predecible?** Con sus resultados:
- **Se predicen las medias** sobre grupos de píxeles que comparten régimen físico y son suficientemente grandes: bloques, bandas.
- **No se predicen las diferencias** dentro del bloque que no siguen una variable física fuerte: contrastes este-oeste y norte-sur.
- **La excepción es el contraste por altura**, que es una diferencia pero se predice bien (R² 0.44 a 0.85), porque la altura organiza todo.
- **El valor de un componente es información × fiabilidad**, y cambia por variable. T alta − baja tiene R² 0.85; V, 0.44. Decidir «contrastes sí o no» para las cuatro variables a la vez mezcla casos muy distintos.

### B.1 Estado a la carta: cada componente según lo predecible que es

**El problema que resuelve.** Cuando los contrastes entraron al B1 lineal junto con las bandas, la pieza empeoró (0.513 contra 0.523). Si las predicciones de los contrastes fueran medias condicionales bien calibradas, agregarlas no podría empeorar. Empeoró por dos razones:

1. **El mapa se reparte mal.** Entrenado con bandas y contrastes verdaderos a la vez, el ridge le quita peso a las bandas, porque los contrastes verdaderos explican mejor el detalle. Al predecir, los contrastes no están, y las bandas quedan con coeficientes que ya no son los mejores para ellas solas.
2. **Las predicciones de los contrastes están sobredispersas.** Con un score de 0.06, una predicción calibrada casi no se movería de la media. La de la red se mueve mucho más, y el mapa trata ese movimiento como señal.

Reproduje el efecto con datos sintéticos (Anexo B): con un componente extra mal predicho, el ajuste conjunto empeora 49 % frente a usar solo las bandas, y el arreglo de abajo mejora 4 %.

**El arreglo, en tres piezas:**

| Pieza | Qué hace |
|---|---|
| **Tabla de fiabilidad** | Para cada variable × tipo de componente (banda alta, banda baja, contraste x, contraste y, terciles, laderas) × grupo de horas: R² honesto y pendiente de la verdad sobre la predicción, por corte. Ya tienen las predicciones OOF de las redes `bm` y `bmx` |
| **Encogimiento** | Cada predicción se multiplica por su pendiente, una por variable × tipo, ajustada con los otros cortes. Lo que no se predice queda en cero por sí solo |
| **Ajuste secuencial** | Primero bandas → 3 km, con la verdad. Después, componentes extra → **residuo** de ese mapa. El mapa de las bandas no cambia por la presencia de componentes que luego no se predicen |

**Qué espero encontrar en la tabla:** contrastes y terciles útiles en T y quizá en RH; inútiles en U y V. Eso daría un estado distinto por variable.

**Extensión barata, del mismo tipo:** una pieza temporal de bandas (bandas en t−3, t y t+3 → 3 km). La pieza temporal de bloques dio +0.0005 y se trasladó completa.

**Implementación.**
- `diag_estados.py`: la tabla de fiabilidad.
- `eval_estados_final.py`: piezas lineales nuevas por variable con el ajuste secuencial y el encogimiento.
- `eval_temporal.py`: la pieza temporal de bandas.
- No se entrena ninguna red.

**Compuertas.**
1. Las pendientes por variable × tipo tienen el mismo signo y un tamaño parecido en los 3 cortes. Si cambian de signo, es ruido, como pasó con el Wiener por modo.
2. B1 lineal solo, por variable: no empeora en ninguna y mejora ≥ +0.0010 en el promedio, en los 3 cortes.
3. Mezcla: ≥ +0.0003 con IC 90 % > 0.

**Ganancia esperada.** +0.0003 a +0.0010 de CV. Por ser lineal, espero un traslado alto. Probabilidad de ≥ +0.0005: ~35 %.

**Costo.** Solo CPU.

### B.2 La base como segunda fuente de estados

**Por qué vale más que en la ronda 5.** Su tabla del contraste alta − baja:

| R² | RH | T | U | V |
|---|---|---|---|---|
| Base (sin canales físicos ni ruido suave) | 0.53 | 0.81 | 0.44 | 0.39 |
| Red de etapa 1 con cabezas de bandas | 0.54 | 0.85 | 0.45 | 0.42 |
| Combinadas | 0.56 | 0.85 | 0.47 | 0.44 |

La base, que está dos generaciones atrás, predice el contraste **casi igual** que la red nueva, y combinarlas suma. Tiene sentido: la base trabaja a 3 km con el relieve y ve la diferencia entre cresta y valle directamente. Es la otra mitad de cada estado, de la gran escala y de las bandas.

**Implementación.** En el entrenamiento de las U-Net de la base: agregar los 14 canales físicos con estandarización **global** y el ruido suave en los canales crudos. Sin celda y hora. Después, sus bandas y su gran escala se combinan con las de la red como hoy.

**Compuertas.**

| # | Mide | Pasa si | Costo |
|---|---|---|---|
| 1 | Sonda: **una** U-Net de la base, 3 cortes | Su gran escala sube ≥ +0.005 **o** su R² del contraste sube ≥ +0.03 en al menos 2 variables | ~1 GPU-h |
| 2 | Las 4 U-Net de la base liviana | Gran escala combinada ≥ +0.0015 sobre 0.6489, o B1 lineal de bandas solo ≥ +0.0010 sobre 0.5228 | 3 a 4.5 GPU-h |
| 3 | Mezcla | ≥ +0.0005 con IC 90 % > 0 | ~1 GPU-h |

**Ganancia esperada.** +0.0007 a +0.0020 de CV. El traslado es incierto, porque son redes. A favor: los canales físicos globales y el ruido suave son los cambios de red que mejor llegaron al público (A' → A''': +0.0019 de CV y +0.0032 de público). Probabilidad de ≥ +0.001 de CV: ~30 %.

**Advertencia.** Cambia la base, así que obliga a rehacer todo lo que depende de ella. Solo tiene sentido si la sonda del domingo pasa con claridad.

---

## C. Finales y producto

### C.1 La pareja

**X2 + la versión liviana que correrá el producto.**

**Por qué no las otras candidatas como segunda final:**

| Segunda final | Qué cubre | Cuánto vale |
|---|---|---|
| P1LHTB | Que las piezas con redes **resten** en el privado | Poco. El público dice que suman +0.0004. Tendría que invertirse el signo |
| Mejor versión única en CV (~0.5275) | Que el CV tuviera razón y el promedio sobrara | Poco. El público ya contradijo eso una vez: el CV ponía a A5 + B' 0.0015 por encima de P1 y el público la dejó 0.0007 por debajo |
| **Versión liviana del producto** | Lo mismo que P1LHTB, y además define qué corre la app | Para Kaggle, casi igual que las otras. Para el producto, mucho |

Cualquier segunda final vale como mucho ~+0.0003 para Kaggle. La regla dice que el producto debe usar los pesos de una de las dos finales. Entonces el segundo cupo rinde más si es el modelo del producto.

### C.2 Qué conservaría en la versión liviana

**La observación que ordena todo:** las piezas más pesadas para el producto son las que menos se trasladaron al público.

| Pieza | Traslado al público | Peso en el producto | Versión liviana |
|---|---|---|---|
| Base liviana (6 piezas) | Necesaria: las 00 UTC y la mitad de cada estado | Ya está en la app | **Sí** |
| Etapa 1 con cabezas de bandas, dos representaciones (global, y celda y hora) | El promedio de las dos fue lo que el público premió (P1) | Redes chicas en 17×13: despreciable | **Sí** |
| B1 lineal por hora y antigüedad, pieza temporal, B1 lineal de bandas | 87 % | Multiplicar matrices | **Sí** |
| Contrastes como tarea auxiliar en la etapa 1 | 30 % | Ninguno al predecir | Según la prueba 4 de A.3. Si no se corre, sí |
| U-Net de B1 sin bandas (24 redes) | Ya estaban | El grueso del cómputo | **No** |
| U-Net de B1 con bandas (24 redes) | 14 % | El grueso del cómputo | **No** |
| Base 23 libre (23 piezas) | +0.0001 de CV | Alto | **No** |

Queda: **promedio de dos mitades, cada una con base liviana + etapa 1 con bandas + piezas lineales.** Sin ninguna U-Net de B1.

**Lo que hay que medir antes de fijarla** (CPU: todas las piezas ya existen, solo se rehace la mezcla):

| Versión | Piezas |
|---|---|
| X2 | Todo |
| X2 sin la base 23 libre | |
| Lineal, dos mitades | Sin U-Net de B1 |
| Lineal, solo la mitad global | La más robusta fuera de temporada |
| Lineal + U-Net con bandas, 3 semillas | Punto intermedio |

**Regla que usaría:** la más liviana cuyo CV no esté más de 0.002 por debajo de X2. La rúbrica del producto no distingue esa diferencia, y seguiría ~0.004 por encima de A'.

**Tres cuidados para el producto:**
1. **Diciembre.** El jurado verá la app fuera de la temporada del train y del test. Antes de fijar la versión, correr `diag_desplazamiento.py` sobre el GFS de Open‑Meteo de los últimos 15 días. Si los canales por celda y hora se salen de rango, la versión liviana usa solo la mitad global.
2. **Tamaño de los mapas por hora.** Un mapa de 784 entradas a 9,800 salidas por cada una de 24 horas son ~740 MB en 32 bits. Si la app predice las 24 horas, conviene guardar el mapa global más una corrección por hora comprimida.
3. **Una sola migración.** Heladas y corrección con estaciones se recalibran una vez, sobre la versión liviana ya fijada.

### C.3 Si prefieren que el producto corra X2

Es posible en CPU (del orden de 1 a 2 minutos para 108 horas, a ojo, por las ~50 U-Net), pero la integración es la más larga. En ese caso, la segunda final sería la mejor versión única en CV, que cubre el escenario de mayor ganancia.

---

## D. Respuestas cortas

### D.1 ¿Vale la pena la base de 3 km con canales físicos ahora?

**Sí, más que antes, pero solo con sonda.** Es la propuesta B.2. La razón nueva es la tabla del contraste: la base vieja ya iguala a la red en bandas. La sonda de una U-Net (~1 GPU-h) decide el domingo. Si no pasa con claridad, no se hace.

### D.2 ¿Cerrar el lunes 30 o el martes 1?

**El lunes 30.**
- Los últimos pasos llevaron al público entre +0.0001 y +0.0003 cada uno. Un día más de métrica vale eso.
- El martes 1 hace falta para lo que sí pesa: fijar la versión liviana, su notebook de reproducción, los tags `final-1` y `final-2`, y empezar la migración del producto.
- La ventaja sobre el segundo es 0.0039. No está en riesgo por un día.

---

## E. Orden de trabajo

| Día | Qué | Costo |
|---|---|---|
| **Sáb 28, tarde** | Pruebas 1 a 3 de A.3. Tabla de fiabilidad (B.1). Tabla de versiones livianas (C.2) | CPU e inferencia |
| **Dom 29** | B.1 en la mezcla. Sonda de la base (B.2). Prueba de horizonte (A.3, 4). Chequeo de diciembre | ~2 GPU-h |
| **Lun 30** | B.2 completo solo si la sonda pasó. Un envío por paso confirmado. **Cierre de la métrica** | 0 a 5 GPU-h |
| **Mar 1** | Fijar X2 (o su sucesora) y la versión liviana. Notebooks, pesos, tags. Empieza la migración del producto | |

---

## Anexo A. Cuentas

```
Traslado por tipo de paso (su sección 4):
  lineales:  CV 0.0001 + 0.0006 + 0.0002 + 0.0007 = 0.0016   público 0.00139   (87 %)
  con redes: CV 0.0009 + 0.0008              = 0.0017   público 0.00039   (23 %)

Ruido en 10 días de público (EE en 44 días = ancho del IC 90 % / 3.29; × √(44/10)):
  bandas:           IC [0.0004, 0.0011] → EE44 0.00021 → EE10 0.00045
  P1LHTBM − P1LHT:  IC [0.0011, 0.0022] → EE44 0.00033 → EE10 0.00070
  X2 − P1LHTBM:     IC [0.0004, 0.0013] → EE44 0.00027 → EE10 0.00057
  X2 − P1LHTB (dos pasos): EE10 ≈ 0.0009 a 0.0015, según cuánto se correlacionen
                           los dos pasos y los días vecinos
  caída = 0.00175 − 0.00039 = 0.00136 → 0.9 a 1.6 desvíos → probabilidad 5 a 18 %

Para 0.53 en el público faltan +0.0048:
  con traslado de 87 % → +0.0055 de CV     con traslado de 23 % → +0.021 de CV

Dónde está el error que viene del GFS (P1LHT menos oráculo de 15 km, por tercil de altura):
                 bajo   medio   alto
  RH             0.30   0.31    0.39
  T              0.44   0.27    0.28
  U              0.45   0.25    0.28
  V              0.42   0.27    0.32
  (medido antes de las bandas; conviene repetirlo con X2)
```

## Anexo B. Código de referencia (probado con datos sintéticos)

Ajusten nombres y formas a sus scripts.

### B.1 Fiabilidad, encogimiento y ajuste secuencial

```python
import numpy as np

def ridge(Z_tr, Y_tr, Z_va, lam):
    mz, my = Z_tr.mean(0), Y_tr.mean(0)
    Zc = Z_tr - mz
    B = np.linalg.solve(Zc.T @ Zc + lam * np.eye(Zc.shape[1]), Zc.T @ (Y_tr - my))
    return (Z_va - mz) @ B + my

def fiabilidad(z_true, z_pred, cortes):
    """z_true, z_pred: (n, d) estado verdadero y predicho (OOF honesto).
    Devuelve por columna el R² y la pendiente (verdad sobre predicción) de cada corte,
    con forma (n_cortes, d). Sirve para ver si las pendientes son estables."""
    r2, pend = [], []
    for c in np.unique(cortes):
        m = cortes == c
        t = z_true[m] - z_true[m].mean(0)
        p = z_pred[m] - z_pred[m].mean(0)
        r2.append(1 - ((z_true[m] - z_pred[m]) ** 2).sum(0) / (t ** 2).sum(0))
        pend.append((t * p).sum(0) / np.maximum((p ** 2).sum(0), 1e-12))
    return np.array(r2), np.array(pend)

def encoger(z_true, z_pred, cortes, grupos):
    """Encoge la predicción con una pendiente por GRUPO de columnas (variable × tipo),
    ajustada con los otros cortes. grupos: (d,) etiqueta de cada columna."""
    out = np.empty_like(z_pred)
    for c in np.unique(cortes):
        tr, te = cortes != c, cortes == c
        mp, mt = z_pred[tr].mean(0), z_true[tr].mean(0)
        for g in np.unique(grupos):
            col = np.where(grupos == g)[0]
            p = z_pred[tr][:, col] - mp[col]
            t = z_true[tr][:, col] - mt[col]
            s = float(np.clip((p * t).sum() / max((p * p).sum(), 1e-12), 0.0, 1.0))
            out[np.ix_(np.where(te)[0], col)] = mt[col] + s * (z_pred[te][:, col] - mp[col])
    return out

def b1_secuencial(Zb_tr, Zx_tr, Y_tr, Zb_pred, Zx_pred, lam_b=100.0, lam_x=300.0):
    """Perfect prognosis en dos pasos. Zb: bandas; Zx: componentes extra.
    *_tr: estados VERDADEROS del train. *_pred: estados predichos (Zx ya encogida).
    Primero bandas → 3 km; después extra → residuo. El mapa de las bandas no cambia
    por la presencia de componentes que luego no se predicen bien."""
    base_tr = ridge(Zb_tr, Y_tr, Zb_tr, lam_b)
    return ridge(Zb_tr, Y_tr, Zb_pred, lam_b) + ridge(Zx_tr, Y_tr - base_tr, Zx_pred, lam_x)
```

Resultado con datos sintéticos (bandas bien predichas; un componente extra con pendiente 0.26 y sobredisperso), RMSE en validación:

| Ajuste | RMSE |
|---|---|
| Solo bandas | 3.44 |
| Conjunto, extra sin encoger | 5.14 |
| Conjunto, extra encogido | 3.62 |
| **Secuencial, extra encogido** | **3.31** |

### B.2 Pruebas sin envíos (A.3)

```python
import numpy as np

def razon_de_cambio(a_val, b_val, a_test, b_test):
    """a_*, b_*: predicciones de dos versiones, (n_horas, 4, ny, nx).
    Devuelve por variable: RMS del cambio en el test / RMS del cambio en validación."""
    rms = lambda x, y: np.sqrt(((x - y) ** 2).mean(axis=(0, 2, 3)))
    return rms(a_test, b_test) / rms(a_val, b_val)

def degradar(z_pred, z_true, factor):
    """Prueba de estrés en validación: multiplica el error del estado predicho por `factor`
    (1.25, 1.5) antes de pasarlo a la pieza de B1 que se quiere probar."""
    return z_true + factor * (z_pred - z_true)
```
