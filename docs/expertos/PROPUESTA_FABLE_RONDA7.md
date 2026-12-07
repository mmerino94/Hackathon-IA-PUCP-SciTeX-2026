# Propuesta de Fable · Ronda 7
**Equipo SciTeX · Hackathon IA PUCP 2026 · Downscaling GFS → WRF (3 km)**
**Fecha:** 29 de noviembre de 2026 (Lima)
**Responde a:** `CONTEXTO_RONDA7_29NOV.md`, sección «Lo que les pedimos»
**Punto de partida:** W70T + RH (público 0.52810)

---

## Índice

0. Resumen
1. Lectura: qué cambió y qué no se puede controlar
2. Propuestas, ordenadas por valor esperado
3. Respuestas a las seis preguntas
4. Lo que no recomiendo
5. Plan y costos
- Anexo A. Cuentas
- Anexo B. Código de referencia (probado con datos sintéticos)

---

## 0. Resumen

- **Dónde está el valor que queda:** en el **nivel** de las predicciones (sesgos), no en las redes ni en el estado intermedio. Sus dos correcciones de sesgo dieron casi un tercio de toda la subida, y las ~20 ideas de redes y estados probadas desde W70 dieron cero.
- **Cuatro propuestas, todas en CPU salvo la última:**
  1. **Elegir las dos finales para encerrar el sesgo de RH**, en vez de «sin corrección» y «+1.2». Con sus números, vale entre +0.0004 y +0.0008 esperados en el privado y no cuesta nada.
  2. **Estimar el nivel de julio desde la data oficial**, con la relación lenta GFS → WRF de todo el train. Responde a su pregunta 1 y hace que la corrección se pueda reproducir sin el tablero.
  3. **Darle forma al sesgo de RH:** no corregir las 00 UTC y repartirlo por hora según el CV. +0.0001 a +0.0004.
  4. **Un CV de horizonte largo** (modelos de un corte prediciendo los cortes siguientes) como validación para julio y agosto, y para fijar el peso entre familias sin el público.
- **Suma esperada:** +0.001 a +0.002 en el privado.
- **Sobre la meta de 0.53 en el privado:** depende sobre todo de qué días cayeron en el privado. Con su propio dato de ruido, el score de 23 días varía ±0.011. Hoy la probabilidad de pasar 0.53 ronda el 40 %; con +0.002 sube a ~46 %. Lo que sí se controla es la diferencia frente a las alternativas y frente a los rivales, que tienen los mismos días.
- **Una advertencia:** las dos decisiones que más pesan hoy (el 70/30 y el +1.2 %RH) salieron del público. Las propuestas 2 y 4 permiten volver a derivarlas solo con la data oficial.

---

## 1. Lectura: qué cambió y qué no se puede controlar

### 1.1 El error que queda por nivel

| Corrección | Público | Cómo se validó |
|---|---|---|
| T por hora (−0.26 K a las 12 UTC) | +0.0010 | CV secuencial: estable en los 3 cortes |
| RH +1.2 | +0.0017 | No se pudo: el sesgo cambia de signo entre cortes |

El sesgo de T es estable y ya está cobrado. El de RH **deriva con la estación**, y de ahí salen las tres primeras propuestas: cuánto vale en los días privados, con qué forma y cómo cubrirse.

### 1.2 Cuánto pesa la suerte en el privado

| | Valor |
|---|---|
| Variación del score de un modelo en 10 días (su dato) | ±0.017 |
| En 23 días | ±0.011 |
| Mejora que buscan | +0.002 |

El score privado puede salir 0.516 o 0.538 sin que cambie nada en el modelo. La regla de Kaggle premia el score **frente al mejor**, y hoy llevan 0.0068 de ventaja. Las propuestas de abajo suben el valor esperado; ninguna puede asegurar un número.

### 1.3 El «sesgo que dura todo el día» probablemente no es tal

El documento dice que entre 28 % y 45 % del error es un sesgo de todo el día en cada píxel. Antes de perseguirlo, conviene compararlo con lo que saldría sin ningún efecto de día:

| Correlación del error entre horas evaluadas vecinas | Fracción del MSE que explica la media diaria |
|---|---|
| 0 (errores independientes) | 12.5 %, solo por promediar 8 horas |
| 0.40 | 26 % |
| 0.50 | 31 % |
| 0.60 | 39 % |
| 0.70 | 48 % |

Sus correlaciones medidas entre horas vecinas (ronda 2) iban de 0.33 a 0.74. **El 28–45 % es lo que produce esa correlación de pocas horas, sin sesgo de día.** Coincide con lo que ya sabían: el error se renueva cada ~6 horas, y entre las 12 y las 21 UTC casi no se parece (0.05 a 0.35). No hay ahí una palanca nueva.

### 1.4 Dos decisiones que hoy dependen del tablero

El peso 70/30 lo fijó el público, y el −1.7 %RH salió de un envío. Su propia restricción dice que no ajustan parámetros contra el tablero, y la regla 7d pide que la submission se reproduzca solo con la data oficial. Una constante escrita a mano se reproduce, pero su origen no. Dos salidas:
- **derivar las dos con la data oficial** (propuestas 2 y 4) y ver si coinciden;
- si quedan dudas, **preguntar a los organizadores** antes de elegir finales.

---

## 2. Propuestas, ordenadas por valor esperado

### Propuesta 1 · Dos finales que encierren el sesgo de RH

**Mecanismo.**
- Lo que saben del sesgo de RH en el privado es una estimación (≈ −1.7 en los días públicos) con incertidumbre: los 23 días privados son otros días.
- Kaggle toma la mejor de las dos finales. Para un valor incierto, las dos apuestas que minimizan el error esperado se ponen **a los dos lados** de la estimación, a 0.8 desvíos cada una.
- Su pareja actual (sin corrección y +1.2) deja las dos apuestas **del mismo lado**. Solo cubre el caso de que el sesgo privado sea menor que el público. No cubre que sea igual o mayor, y los cortes muestran que puede serlo (−2.4 en el último).

**Con números** (sesgo estimado −1.7; σ es la incertidumbre del sesgo medio de los días privados):

| σ (%RH) | Pareja óptima | Error extra esperado: pareja actual | Pareja óptima | Ganancia esperada en el privado |
|---|---|---|---|---|
| 0.8 | +1.1 y +2.3 | 0.82 | 0.23 | +0.0004 |
| 1.3 | +0.7 y +2.7 | 1.59 | 0.61 | +0.0006 |
| 1.6 | +0.4 y +3.0 | 2.25 | 0.93 | +0.0008 |

El error extra está en %RH². Cada unidad vale 0.0006 de score.

**Cómo obtener σ sin envíos.** Con la serie OOF del sesgo diario de RH (media del dominio, 44 días): tomar ventanas de 33 días seguidos, repartir 10 y 23 días al azar y medir cuánto difieren sus medias (función `sigma_privado`, Anexo B). Mi estimación a ojo es entre 1.0 y 1.4. Si el público no fueran días al azar sino los primeros 10, σ sería mayor y la pareja, más ancha. Vale la pena preguntarlo a los organizadores.

| | |
|---|---|
| **Ganancia esperada** | CV: no medible. Público: cada final quedaría ~0.0005 **por debajo** de 0.52810. Privado: +0.0004 a +0.0008 en la mejor de las dos |
| **Probabilidad** | Alta de que el valor esperado sea positivo. No es una apuesta a un resultado sino un mejor reparto de las dos |
| **Costo** | 1 hora. US$0. 2 envíos, para que existan como finales |
| **Compuerta** | Calcular σ. Si sale menor que 0.5, la pareja actual ya es razonable y no se cambia |
| **Riesgo** | Si el sesgo privado resulta casi exactamente −1.7, la pareja óptima pierde ~0.0005 frente a +1.2. Es el precio de la cobertura |
| **Pasos** | `eval_sesgo.py`: serie diaria del sesgo OOF de RH → `sigma_privado` → `pareja_optima`. Centrar en la mezcla de esta estimación y la de la propuesta 2 |

**Requiere aceptar** que las finales no sean los envíos de mejor público.

### Propuesta 2 · El nivel de julio desde la data oficial: la relación lenta GFS → WRF

**Mecanismo.**
- Las redes aprenden sobre todo de la variación de un día a otro. Cuando la estación mueve el nivel medio, lo trasladan con la misma pendiente, a través del residuo sobre el GFS interpolado.
- El WRF no tiene por qué seguir el cambio **lento** del GFS con la misma pendiente que el cambio **rápido**. Si el GFS se seca más de lo que se seca el WRF, la predicción sale cada vez más seca. Es el signo que ven: −2.4 en el último corte y −1.7 en julio.
- Esa pendiente lenta se puede medir **sin ningún modelo**, con todo el train: de febrero a junio el GFS recorre de la estación húmeda a la seca. Son ~9 bloques de 15 días, contra los 3 cortes que tiene el CV.

**Cómo.**
1. Por variable y grupo de horas (sin las 00 UTC), promediar por bloques de 15 días el GFS interpolado (G) y el WRF verdadero (W), en todo el train.
2. Ajustar el desfase lento: W − G = a + b·(G − Ḡ).
3. Para un periodo nuevo, el nivel esperado del WRF es G + a + b·(G − Ḡ), con el G de ese periodo. El GFS del test es data oficial.
4. **Sesgo estimado del modelo** = media de sus predicciones en ese periodo − nivel esperado.
5. La corrección es ese sesgo, encogido según su error estándar.

Código en B.1. En una prueba sintética con este mecanismo recupera un sesgo real de −6.7 como −7.0 ± 0.5.

**Compuerta: cuatro casos donde ya conocen la respuesta.** Sin envíos nuevos:

| Caso | Sesgo real de RH | La relación lenta se ajusta con |
|---|---|---|
| Corte 0 | +1.3 | El pasado del corte 0 |
| Corte 1 | −0.5 | El pasado del corte 1 |
| Corte 2 | −2.4 | El pasado del corte 2 |
| Test completo | ≈ −1.7 (días públicos) | Todo el train |

Pasa si acierta el signo y queda a menos de 1 %RH en **al menos 3 de 4**. Si pasa, la corrección de RH sale de la data oficial y se puede escribir en el notebook.

| | |
|---|---|
| **Ganancia esperada** | Frente a W70T + RH: +0.0003 a +0.0010 en el privado, si el nivel que da difiere de +1.2 o cambia por grupo de horas. Si da ~+1.2, la ganancia es de reproducibilidad, no de score |
| **Probabilidad** | ~50 % de pasar la compuerta. Con 9 bloques, la pendiente lenta se estima con ±0.15 a ±0.25 |
| **Costo** | 2 a 3 horas. US$0. 1 envío si cambia la corrección |
| **Riesgo** | Julio es algo más seco que cualquier bloque del train: es una extrapolación corta. Por eso se encoge, y la propuesta 1 cubre el resto |
| **Pasos** | Nuevo `diag_relacion_lenta.py`. Insumos: GFS interpolado y WRF por hora del train; OOF por corte; predicción del test. Reutiliza la agregación de `eval_sesgo.py` |

**Extensión, solo como diagnóstico:** la misma cuenta para T por hora y para U y V. Se adopta solo si pasa la misma compuerta en los 3 cortes.

### Propuesta 3 · Darle forma al sesgo de RH

**Mecanismo.**
- A las 00 UTC el WRF parte del GFS: ahí no debería haber sesgo de temporada. Si el +1.2 se suma también a esa hora, agrega error en 1 de cada 8 filas.
- Si el sesgo medio de todas las filas es −1.7 y a las 00 UTC es ~0, en las otras 7 horas es **−1.9**.
- El nivel deriva, pero la **forma** (cómo se reparte entre horas y entre bandas de altura) puede ser estable. La forma se puede sacar del CV aunque el nivel no.

| Paso | Ganancia |
|---|---|
| No corregir las 00 UTC y llevar el nivel a las otras 7 horas | +0.0003 |
| Repartir por hora y por banda según el CV, si la forma es estable | 0 a +0.0002 más |

| | |
|---|---|
| **Ganancia esperada** | +0.0001 a +0.0004 en público y privado |
| **Probabilidad** | ~70 % para la parte de las 00 UTC (depende de que hoy se esté corrigiendo esa hora). ~35 % para la forma por hora |
| **Costo** | 1 hora. US$0. 0 a 1 envíos |
| **Compuerta** | (a) El sesgo OOF de RH a las 00 UTC es menor que 0.3 en valor absoluto en los 3 cortes. (b) El perfil por hora, dividido por su nivel, tiene correlación ≥ 0.6 entre el corte 0 y el corte 2, que son los de nivel más distinto de cero. Si (b) falla, se usa un valor único para las 7 horas |
| **Riesgo** | Bajo. Con (b), algo de sobreajuste: 7 números con 44 días |
| **Pasos** | `eval_sesgo.py`: tabla de sesgo de RH por corte × hora × banda |

### Propuesta 4 · CV de horizonte largo

**Mecanismo.**
- El CV mide 1 a 15 días después del fin del train. El test va de 2 a 33.
- El CV premia a la familia por celda y hora y el público no. Falta una validación **con etiquetas** al horizonte del test.
- Se obtiene sin datos nuevos: los modelos del corte 0 predicen los periodos de los cortes 1 y 2, y los del corte 1 predicen el del corte 2.

| Modelos de | Predicen | Días desde el fin de su train |
|---|---|---|
| Corte 0 | Periodo del corte 1 | 16 a 30 |
| Corte 1 | Periodo del corte 2 | 16 a 30 |
| Corte 0 | Periodo del corte 2 | 31 a 45 |

**Versión mínima:** etapa 1 de las tres familias (A''', A5, A4) y las piezas lineales de B1. Sin U-Net y sin mezcla: alcanza para comparar familias y medir sesgos.

**Compuerta: tiene que reproducir lo que el público ya dijo.**

| Veredicto conocido | Qué debe mostrar |
|---|---|
| A5 gana en CV y cae en julio | La ventaja de A5 sobre A''' se achica o se invierte a 16–45 días |
| A4 se traslada como la global | A4 y A''' mantienen su distancia |
| El sesgo de T a las 12 UTC es estable | Sigue en ~+0.26 K a 16–45 días |

Si reproduce los tres, pasa a ser la validación para julio y agosto.

**Para qué sirve después:**
- fijar el peso entre familias **con etiquetas** en vez de con el público;
- medir cómo crece el sesgo de RH con el horizonte, lo que le da a la propuesta 2 tres puntos más y más alejados;
- probar cualquier idea nueva donde hoy el CV engaña.

| | |
|---|---|
| **Ganancia esperada** | Indirecta. 0 a +0.001 si el peso óptimo entre familias no es 0.7 |
| **Probabilidad** | ~60 % de reproducir los tres veredictos |
| **Costo** | 4 a 6 horas. US$2–5 si hay que reentrenar la etapa 1 de los cortes 0 y 1 (con 4 semillas basta). 0 envíos |
| **Riesgo** | Cada par son 15 días: el error de una diferencia entre familias es ~0.001. Distingue la caída de A5 (−0.0046), no efectos de 0.0005 |
| **Pasos** | `etapa1_bandas_final.py` con opción de predecir fechas posteriores al corte. `eval_b1lin.py` y `eval_pesos_mitades.py` sobre esas predicciones. `eval_sesgo.py` por horizonte |

---

## 3. Respuestas a las seis preguntas

| # | Pregunta | Respuesta |
|---|---|---|
| 1 | Sesgo de temporada sin sondear el público | **Propuesta 2.** Ponderar los residuos OOF por parecido con el test no sirve: train y test no se superponen, y equivale a usar solo el último corte. Modelar el sesgo con variables del GFS sí, pero con la relación lenta de todo el train y no con los 3 cortes |
| 2 | Un nuevo estado intermedio | **No lo recomiendo.** Las bandas convirtieron +0.034 de oráculo en +0.0025 de CV y +0.0010 de público. Lo que queda hasta la cota de 196 modos es +0.057 de oráculo: a esa tasa, +0.002 de público como máximo, y terciles, laderas y más tareas auxiliares ya dieron cero. Ciclo del día, evolución desde las 00 UTC y contexto completo ya están probados |
| 3 | El viento de la tarde | **No lo veo alcanzable** con esta entrada. Depende del estado en altura y de la nubosidad que simula el WRF. Especialistas por franja horaria, sector de viento y geometría solar ya dieron cero o negativo |
| 4 | Familias que se trasladen | **No tengo una que cumpla.** Con la misma información de entrada, las redes quedan en correlación ~0.99. La única diversidad útil que encontraron depende de una climatología por celda, que es justo lo que no se traslada. A4 lo confirma (0.998) |
| 5 | Validar para julio y agosto | **Propuesta 4** |
| 6 | Las dos finales | **Propuesta 1.** Dos correcciones de RH a los lados de la estimación, en vez de «con» y «sin» |

---

## 4. Lo que no recomiendo

| Idea | Por qué |
|---|---|
| Más variantes de etapa 1, de B1 o de la base | ~20 pruebas desde W70 y unas 60 antes dieron entre −0.005 y +0.0006 |
| Rescatar la familia por celda y hora con otra normalización | La climatología móvil dio 0.52131 en el público y −0.02 a −0.07 en CV. El componente lento de esos canales lleva señal en mayo y junio, y en julio engaña. No se pueden separar sin etiquetas |
| Perseguir el «sesgo de todo el día» | Sección 1.3: es autocorrelación de pocas horas |
| Correcciones de sesgo con muchos parámetros (por píxel, por decil, condicionadas) | Todas dieron ≤ 0 en la validación secuencial. Lo que funcionó tiene 1 a 8 números |
| Extrapolar el sesgo de RH con una recta sobre los 3 cortes | Tres puntos con ±1.3 de error cada uno. Daría entre −3 y −4 para julio, y el público dice −1.7 |
| Más envíos para medir el sesgo de RH, o el de T, U y V, en el público | Cada número así depende del tablero y no se reproduce con la data oficial |
| Ajustar el peso entre familias por variable con el público | Ya lo midieron: +0.00003 con 8 envíos |
| Modelos preentrenados | Sin variables en altura, no corren en el producto, zona gris |

---

## 5. Plan y costos

| Día | Qué | Horas | US$ | Envíos |
|---|---|---|---|---|
| **Lun 30** | Propuesta 3 (tabla de sesgo de RH). σ de la propuesta 1. Propuesta 2 con su compuerta de 4 casos | 4–5 | 0 | 0–1 |
| **Mar 1** | Propuesta 4, versión mínima. Fijar el nivel de RH y el peso entre familias | 4–6 | 2–5 | 0 |
| **Mié 2** | Armar las dos finales (propuesta 1) y enviarlas. Notebook de reproducción | 2–3 | 0 | 2 |
| Después | Producto | | | |

**Si solo hacen una cosa:** la propuesta 1 con la parte de las 00 UTC de la propuesta 3. Es una hora de trabajo.

**Ganancia esperada del conjunto en el privado:** +0.001 a +0.002, con la incertidumbre de ±0.011 que pone el sorteo de días.

---

## Anexo A. Cuentas

```
Score por unidad de MSE de RH:
  RMSE_RH = 0.322 · 25.36 = 8.17 %RH
  Δscore = ΔMSE / (2 · RMSE_RH · c_RH · 4) = ΔMSE · 0.000604 por %RH²

Comprobación con su envío: sesgo −1.7, corrección +1.2
  ΔMSE = 1.7² − 0.5² = 2.64 → +0.0016     (observado en el público: +0.0017)

Dos finales frente a un sesgo ~ Normal(−1.7, σ):
  pareja óptima = 1.7 ± 0.798·σ ;  error extra esperado = 0.363·σ²
  σ = 0.8: (0, +1.2) → 0.82 ; óptima → 0.23 ; diferencia 0.59 → +0.0004
  σ = 1.3: (0, +1.2) → 1.59 ; óptima → 0.61 ; diferencia 0.98 → +0.0006
  σ = 1.6: (0, +1.2) → 2.25 ; óptima → 0.93 ; diferencia 1.32 → +0.0008
  si el sesgo fuera exactamente −1.7: +1.2 deja 0.25 ; óptima (σ = 1.3) deja 1.08 → −0.0005

Las 00 UTC:
  sumar 1.2 donde no hay sesgo: 1.44 / 8 = 0.18 %RH² → −0.0001
  sesgo en las otras 7 horas: −1.7 · 8/7 = −1.94
  corregir con forma (0 a las 00, 1.94 en el resto) en vez de 1.7 parejo:
    (7/8) · 1.94² − 1.7² = 0.41 %RH² → +0.00025

Ruido del privado:
  ±0.017 en 10 días → ±0.017 · √(10/23) = ±0.011 en 23 días
  P(privado ≥ 0.53): 39 % si el valor esperado es 0.527 ; 46 % si es 0.529

Media diaria sin sesgo de día (8 horas, correlación ρ entre vecinas):
  fracción = (1/64) · Σᵢⱼ ρ^|i−j|  →  ρ = 0: 12.5 % ; 0.4: 26 % ; 0.5: 31 % ; 0.6: 39 % ; 0.7: 48 %
```

## Anexo B. Código de referencia (probado con datos sintéticos)

Ajusten nombres y formas a sus scripts.

### B.1 Relación lenta GFS → WRF (propuesta 2)

```python
import numpy as np

def medias_por_bloque(x, dia, dias_por_bloque=15):
    """x: (n,) serie de una variable (media del dominio o de una banda, horas ya filtradas).
    dia: (n,) día entero contado desde el inicio del train.
    Devuelve (media, primer día) de cada bloque."""
    b = dia // dias_por_bloque
    ids = np.unique(b)
    return np.array([x[b == i].mean() for i in ids]), ids * dias_por_bloque

def relacion_lenta(G, W):
    """G, W: medias por bloque del GFS interpolado y del WRF verdadero (solo train).
    Ajusta el desfase lento  W − G = a + b·(G − Ḡ).
    Devuelve (a, b, Ḡ, desvío del residuo, número de bloques)."""
    g0 = G.mean()
    A = np.c_[np.ones_like(G), G - g0]
    coef, *_ = np.linalg.lstsq(A, W - G, rcond=None)
    res = (W - G) - A @ coef
    s = float(np.sqrt((res ** 2).sum() / max(len(G) - 2, 1)))
    return float(coef[0]), float(coef[1]), float(g0), s, len(G)

def sesgo_estimado(M_P, G_P, rel, G_train):
    """M_P: media de la predicción del modelo en el periodo P. G_P: media del GFS en P.
    Devuelve (sesgo estimado = predicción − nivel esperado, error estándar)."""
    a, b, g0, s, n = rel
    esperado = G_P + a + b * (G_P - g0)
    palanca = 1.0 / n + (G_P - g0) ** 2 / ((G_train - g0) ** 2).sum()
    return float(M_P - esperado), float(s * np.sqrt(1.0 + palanca))

def encoger(sesgo, ee):
    """Corrección a aplicar (se RESTA de la predicción): el sesgo, encogido por su fiabilidad."""
    return sesgo * sesgo ** 2 / (sesgo ** 2 + ee ** 2)

# Compuerta de 4 casos: para cada corte, ajustar relacion_lenta solo con bloques de su pasado,
# llamar a sesgo_estimado con la media OOF y la media del GFS del corte, y comparar con el
# sesgo real. Para el test, usar todo el train y comparar con el −1.7 que ya conocen.
```

### B.2 Dos finales frente a un sesgo incierto (propuesta 1)

```python
import numpy as np

def sigma_privado(sesgo_diario, n_pub=10, n_priv=23, reps=20000, seed=0):
    """Desvío de (sesgo medio de los días privados − el de los públicos), sorteando los días
    al azar dentro de una ventana de n_pub + n_priv días seguidos de la serie OOF."""
    rng = np.random.default_rng(seed)
    n = n_pub + n_priv
    out = np.empty(reps)
    for i in range(reps):
        ini = rng.integers(0, len(sesgo_diario) - n + 1)
        v = sesgo_diario[ini:ini + n][rng.permutation(n)]
        out[i] = v[n_pub:].mean() - v[:n_pub].mean()
    return float(out.std())

def pareja_optima(sesgo, sigma):
    """Las dos correcciones (se SUMAN a la predicción) que minimizan el error esperado
    de «la mejor de dos» cuando el sesgo real ~ Normal(sesgo, sigma)."""
    return -sesgo - 0.798 * sigma, -sesgo + 0.798 * sigma

def costo_pareja(c1, c2, sesgo, sigma, n=200001):
    """MSE extra esperado (unidades² de la variable) de quedarse con la mejor de dos."""
    b = sesgo + sigma * np.linspace(-6, 6, n)
    w = np.exp(-0.5 * ((b - sesgo) / sigma) ** 2)
    w /= w.sum()
    return float((w * np.minimum((b + c1) ** 2, (b + c2) ** 2)).sum())

# Ejemplo: pareja_optima(-1.7, 1.3) → (+0.66, +2.74)
#          costo_pareja(0, 1.2, -1.7, 1.3) → 1.59 ; costo_pareja(0.66, 2.74, -1.7, 1.3) → 0.61
```

### B.3 Cuánto «sesgo de todo el día» hay de verdad (sección 1.3)

```python
import numpy as np

def fraccion_diaria_esperada(rho, n=8):
    """Fracción del MSE que explica la media diaria si el error solo tuviera
    correlación rho entre horas evaluadas vecinas, sin ningún sesgo de día."""
    k = np.arange(n)
    return float((rho ** np.abs(k[:, None] - k[None, :])).sum() / n ** 2)

# Comparar su 28–45 % con fraccion_diaria_esperada(rho medido). Solo el exceso es efecto de día.
```
