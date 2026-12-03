# Propuesta de Fable · Ronda 8
**Equipo SciTeX · Hackathon IA PUCP 2026 · Downscaling GFS → WRF (3 km)**
**Fecha:** 1 de diciembre de 2026 (Lima)
**Responde a:** documento de la ronda 8, secciones 5.1, 5.2 y 5.3
**Punto de partida:** finales W70T + 1.2 %RH (0.52810) y W70T + 2.4 %RH (0.52792)

---

## Índice

0. Resumen
1. Estimación del techo
2. Cambios de método
3. Tablero, validación y finales
4. Lo que no recomiendo
5. Qué haría con los siete días
- Anexo A. Cuentas
- Anexo B. Código de referencia (probado con simulaciones)

---

## 0. Resumen

- **No tengo una propuesta honesta que llegue a 0.54.** Mi estimación del techo con la data oficial es **0.529 a 0.532**, medido en días como los públicos. Coincide con la lectura de ustedes.
- **Probabilidades que defiendo:**

| Meta | Por mérito del modelo | Por suerte en el sorteo de días privados |
|---|---|---|
| 0.54 | menos de 2 % | ~12–14 % |
| 0.55 | menos de 0.5 % | ~2 % |

- **Para 0.54 haría falta** subir el R² de la gran escala del viento de 0.25 a 0.35 en V y de 0.50 a 0.56 en U, en todas las horas. Es el doble de todo lo que subió desde A' hasta hoy, y ninguna de las últimas ~100 pruebas movió ese número.
- **La mezcla de 0.53031 no es evidencia de margen.** Elegir la mejor entre ~33 direcciones con un ruido de 0.0008 a 0.001 por dirección da +0.0021 a +0.0026 por puro azar. Es lo que ganó.
- **Lo único con valor esperado claro que queda es gratis:** ensanchar la pareja de finales de (+1.2, +2.4) a **(+0.6, +2.8)**. Si el público son días al azar, da lo mismo. Si es un bloque seguido, como sugiere su sección 3.3, vale entre +0.0005 y +0.0010 en el privado.
- **Un solo cambio de método**, y con 8–10 %: usar el tablero para un número más, común al dominio. No tengo un segundo que cumpla la condición de traer información nueva.
- **En la ronda 7 di ~50 % a la relación lenta y falló** (1 de 4 casos). Aquí ninguna probabilidad pasa de 15 %.

---

## 1. Estimación del techo

### 1.1 Mi número

**0.529 a 0.532** para un modelo construido solo con la data oficial, medido en los días públicos. Lo más probable, ~0.530. Las finales de hoy están en 0.5281.

| De dónde podría salir lo que falta | Cuánto |
|---|---|
| Modelos (etapa 1, B1, base, mezcla) con la misma entrada | ≤ +0.001 |
| Nivel de RH, ya corregido (óptimo público en +1.68) | ≤ +0.0001 |
| Un número más, común al dominio, medido con el tablero (sección 2.1) | 0 a +0.001 |
| **Total** | **+0.001 a +0.004** |

### 1.2 El argumento

1. **Familias distintas cometen el mismo error.** Correlación de 0.99 a 0.998 entre representaciones y arquitecturas. Lo que es propio de cada modelo es ~1 % de la varianza del error: ahí caben como mucho +0.001.
2. **El error aparece en tres horas y no crece.** Pasa de 0.097 a las 00 UTC a 0.46 a las 03 UTC, y después queda entre 0.47 y 0.55. No es error que se acumula; es el WRF acomodándose a un estado en altura que la data no trae.
3. **Unas 100 pruebas entre −0.005 y +0.0006.** Lo que subió el puntaje fueron cambios de representación y de estado (hasta el 28 de noviembre) y dos sesgos de nivel (después). Las dos vetas están agotadas: la conversión de oráculo a mezcla fue de 2–7 %, y los niveles de T, U y V son del tamaño de su propio ruido.
4. **Cinco equipos independientes entre 0.519 y 0.526.**
5. **El 0.53031 es selección, no señal.** Con ~33 coeficientes de ambos signos elegidos contra 10 días, la ganancia esperada por azar es σ·√(2·ln 33) = 0.0021 a 0.0026 para un ruido de 0.0008 a 0.001 por dirección. Su envío de la familia por escena da la escala de ese ruido: el CV decía +0.00003 y el público dio −0.0006.

### 1.3 Qué tendría que ser cierto para 0.54 o 0.55

| Meta | RMSE del viento | Error de gran escala del viento | R² de gran escala que haría falta |
|---|---|---|---|
| 0.54 (+0.012) | −3.9 % | −13 % | V: 0.25 → 0.35. U: 0.50 → 0.56 |
| 0.55 (+0.022) | −7.2 % | −23 % | V: 0.25 → 0.42. U: 0.50 → 0.61 |

Tendría que cumplirse una de estas tres cosas:
- **Una fuente de información nueva** del tamaño del viento en altura. En la data oficial no hay (1.4).
- **Que el modelo esté limitado por cantidad de datos y no por información**, y que hubiera cómo conseguir más datos con etiquetas. Lo primero se puede medir (1.5). Lo segundo no existe.
- **Que los días privados sean más fáciles que los públicos.** Es azar, y los rivales tienen los mismos días.

### 1.4 Qué información de la data oficial sigue sin usarse

| Información | Estado |
|---|---|
| GFS en otras horas (ventanas de 11 a 19 horas, día completo, cambio desde las 00 UTC) | Probado: 0 o negativo |
| GFS fuera del dominio del WRF (17 × 13 completo) | Lo ve el tronco; en el B1 lineal, negativo |
| Historia de varios días del GFS | El error persiste, pero el GFS no lo anticipa |
| WRF horario del train en horas no evaluadas | Ya se usa para entrenar |
| Relieve de 3 km | Bandas, contrastes, valle |
| Geometría solar | Probado |
| GFS del test sin etiquetas | Normalización transductiva y parecido de días: negativo |
| **Puntajes públicos** (≈10 días de julio vistos a través de un número) | **Es la única información nueva de julio.** Admite 1 o 2 números comunes al dominio (sección 3.1) |

No veo ninguna otra.

### 1.5 Una medición que puede desmentirme: la curva de aprendizaje

Si prefieren un dato a mi opinión:
- Entrenar la etapa 1 (configuración A''', 5 semillas, 3 cortes) con el 50 %, el 75 % y el 100 % de los días, quitando **bloques de 5 días al azar** y no los más antiguos, para no mezclarlo con la estación.
- Medir la gran escala de 15 km y ajustar la curva.

| Ganancia de gran escala al pasar de 75 % a 100 % de los días | Lectura |
|---|---|
| Menos de 0.003 | Ni con datos infinitos del mismo tipo se llega a 0.54. El techo queda medido |
| 0.003 a 0.006 | Limitado por datos, pero sin forma de conseguir más |
| Más de 0.006 | Me equivoqué en el techo. Le doy 5 % |

Costo: 2 cribados extra, ~US$0.3. Sirve para cerrar la discusión de la meta, no para subir el puntaje.

---

## 2. Cambios de método

**Su condición es que la propuesta diga de dónde sale la información nueva.** Con esa vara tengo una sola, y es de valor bajo. No voy a rellenar el segundo cupo con una variante.

### 2.1 Un número más con el tablero: encoger las anomalías del viento

| Punto | Respuesta |
|---|---|
| **De dónde sale la información nueva** | De los puntajes públicos: son la única medición de julio. Es la misma clase de información que dio el nivel de RH |
| **Mecanismo** | Cuando un predictor pierde algo de habilidad en un régimen nuevo, lo óptimo para el RMSE es acercar sus anomalías a la climatología: p_k = clim + k·(p − clim), con k < 1. En el CV el óptimo es k = 1 (su recalibración de amplitud dio ≤ 0). Julio es otro régimen: A5, la forma por píxel y la familia por escena pasaron el CV y cayeron ahí. Si en julio la pendiente real del viento fuera 0.85, valdría +0.001 a +0.002. Mi expectativa es que está cerca de 1, porque el error público de T, U y V suma 1.59 contra 1.57 en el CV |
| **Prueba de descarte** | **Un envío:** W70T + 1.2 %RH con U y V encogidos con k = 0.9 hacia la climatología por píxel y hora del train. El ECM es exactamente cuadrático en k y el término cuadrático se conoce (la distancia entre la predicción y la climatología), así que un solo punto da el k óptimo y su ganancia (función `k_optimo`, Anexo B). Menos de 1 hora, US$0 |
| **Compuerta, fijada antes** | Se adopta solo si (a) la ganancia pública en el óptimo es ≥ +0.0008 y (b) el k óptimo se aparta de 1 en más de 3 veces su desvío entre muestras de 10 días, medido con las predicciones OOF. **Si pasa:** se aplica la mitad del ajuste (k a medio camino entre 1 y el óptimo) en las dos finales. Si no pasa, no se vuelve a tocar |
| **Riesgo para julio–agosto** | Usa 1 número, común a todo el dominio, estimado con ~10 días públicos. Es la clase que su regla de la sección 3.1 dice que traslada. El riesgo es el de siempre: que los días privados pidan otro valor. Por eso la mitad |

**Probabilidad que defiendo:** 8–10 % de que pase la compuerta. Si pasa, +0.0005 a +0.001 en el privado. **Valor esperado: ~+0.0001.** Lo incluyo porque es lo único que cumple la condición y cuesta un envío.

### 2.2 Sobre las tres ideas que tienen sin probar

| Idea | De dónde saldría información nueva | Probabilidad de ≥ +0.001 en el público | Por qué |
|---|---|---|---|
| **Análogos** (vecinos por día) | De ningún lado: misma entrada | ~3 % | Una pieza nueva suma solo si su error propio no es mucho mayor que el del sistema. El ridge de Astra tenía errores 0.81–0.83 correlacionados y aun así su peso óptimo fue 0.02, porque su RMSE era 22 % mayor. Con ~120 días, los análogos quedarán más lejos que ese ridge |
| **Seudoetiquetas en el test** | Del GFS de julio, sin etiquetas | ~6 % | El alumno aprende del maestro, y el maestro es el modelo que ya se equivoca en julio. Lo que cambia en julio es la relación GFS → WRF, no solo la distribución de la entrada. Además, la emulación por corte no reproduce ese cambio, así que su compuerta no mediría lo que importa |
| **Estado definido por lo que el GFS predice** (correlación canónica o rango reducido) | De ningún lado: reordena lo mismo | ~5 % | La predictibilidad lineal no es la de la red: el ridge de gran escala quedó en 0.54 contra 0.64. La red ya aprende qué combinaciones predice con las cabezas auxiliares. Y la conversión de oráculo a mezcla fue de 2–7 % incluso con las bandas |

Ninguna pasa su propia condición de la sección 5.2.

---

## 3. Tablero, validación y finales

### 3.1 Tablero y CV juntos

**Lo que cada uno puede decir:**

| Fuente | Qué mide | Cuántos números admite |
|---|---|---|
| CV (44 días, mayo–junio, con etiquetas) | Efectos que existen en mayo y junio | Muchos, pero no dice nada de lo que es propio de julio |
| Público (≈10 días de julio, por puntajes) | Efectos de esos 10 días | **1 o 2**, y solo si son comunes al dominio y grandes frente a su ruido |

**¿Es correcto el diseño que proponen?** Sí como **veto**, no como **búsqueda**.
- Pedir que una dirección gane en el CV y en el público encuentra efectos presentes en las dos estaciones. Esos ya los encontró el CV solo. El cruce no agrega poder; solo evita adoptar algo que el otro lado contradice.
- Lo que es propio de julio no puede pasar el lado del CV, aunque sea real. El nivel de RH es el ejemplo: el CV no lo valida y es su corrección más grande.
- Al revés, puntuar en el público unos pesos ajustados solo en el CV es una prueba limpia. Ya la hicieron sin querer: A5, la forma por píxel y la familia por escena. Las tres fallaron.

**Cuántos grados de libertad.** La cuenta es la de la sección 1.2: elegir la mejor de K direcciones contra el público infla la ganancia en σ·√(2·ln K), con σ ≈ 0.0008 a 0.001.

| Direcciones probadas (K) | Ganancia que da el azar | Lo mínimo que habría que ver para creerlo |
|---|---|---|
| 1 | 0 | +0.0027 (3σ) |
| 5 | +0.0016 | +0.004 |
| 33 | +0.0024 | +0.005 |

Las cifras usan σ = 0.0009. Solo el nivel de RH (+0.0017 con 1 número y un motivo previo) se acerca, sin llegar. **Mi respuesta: dos números como máximo, y uno ya está gastado.**

**La compuerta que pondría:**
1. La dirección se escribe **antes** de mirar el tablero, con su motivo físico, y es 1 número común al dominio.
2. Su ganancia pública es ≥ 3 veces su desvío entre muestras de 10 días (remuestreando días en las predicciones OOF para esa misma dirección).
3. El CV no la contradice: la diferencia en el CV es mayor que −1 error estándar.
4. Se aplica a medias, y las dos finales cubren el resto si es el parámetro más incierto.
5. Se lleva la cuenta de K. Cada dirección nueva sube el umbral.

**El peso entre familias no hay que tocarlo.** Con sus 8 envíos, la curva pública es plana: de 0.4 a 1.0 de A''' cambia entre −0.0004 y −0.0006 respecto de 0.7. Está dentro del ruido.

### 3.2 CV de horizonte largo: no lo correría

Su prueba del 27 de noviembre ya responde. Si la ventaja de A5 no envejece a 52–82 días (+0.007 a +0.014 en la gran escala), mi compuerta fallaría en su primer veredicto. **No gastaría los US$2–5.**

**¿Hay otra validación que reproduzca julio?** No la veo, y creo que no existe con etiquetas:
- Los días de mayo y junio más parecidos a julio favorecían aún más a A5.
- La distancia en el tiempo no la rompe.
- Una prueba cruzando de la estación húmeda a la seca dentro del train ya está contenida en la del 27 de noviembre, que entrenaba hasta antes y predecía mayo y junio.
- El clasificador separa train y test casi perfecto. Julio está fuera de lo que tiene etiquetas.

**Lo que queda como criterio es la regla de su sección 3.1**, que es buena y sale de tres casos: lo común al dominio con pocos números traslada; lo estimado por celda con febrero–junio no. Yo la usaría como filtro previo en lugar de una validación que no existe.

**Una salvedad sobre los «veredictos de julio».** Si el público es un bloque seguido de ~10 días (sección 3.3 de ustedes), los tres veredictos hablan de un solo tramo de tiempo. Sigo creyendo que valen para el privado, con ~75 %, porque la caída de A5 fue de 0.007 frente al CV y en mayo–junio esa diferencia casi no cambiaba entre cortes (+0.0030 a +0.0054). Pero no es certeza, y refuerza no ajustar nada más contra esos días.

### 3.3 Las finales con el rival a 0.0023

**Mantener la cobertura de RH y ensancharla. No cambiar la segunda por algo de más varianza.**

**Por qué no más varianza.** Van adelante. Agregar varianza ayuda al que va detrás. Con una diferencia pública de 0.0023 y el ruido entre modelos de equipos distintos, la probabilidad de seguir adelante en el privado está entre 63 % y 74 % si el rival no mejora más. Y en puntos, quedar 0.002 detrás del mejor cuesta 0.13 de 100.

**Por qué ensanchar.** La pareja (+1.2, +2.4) es la correcta si los días públicos son al azar (σ = 1.10). Su medición de la sección 3.3 dice que eso está en el borde, y que un bloque seguido cuadra. Con un bloque, σ es mayor (2.92 si fueran los 10 primeros).

| Pareja | Error extra esperado si σ = 1.10 | si σ = 2.0 | si σ = 2.92 | Frente a (+1.2, +2.4), según la hipótesis |
|---|---|---|---|---|
| (+1.2, +2.4), la actual | 0.52 | 2.46 | 6.10 | referencia |
| **(+0.6, +2.8)** | 0.49 | 1.70 | 4.61 | **+0.0000 · +0.0005 · +0.0010** |
| (+0.3, +3.1) | 0.71 | 1.49 | 3.96 | −0.0001 · +0.0006 · +0.0014 |
| (0, +3.4) | 1.12 | 1.46 | 3.50 | −0.0004 · +0.0007 · +0.0017 |

El error extra está en %RH².

- **(+0.6, +2.8) no pierde nada** si los días son al azar y gana si son un bloque. Es el cambio que haría hoy.
- **(+0.3, +3.1)** conviene si le dan al bloque más de ~25 % (con σ ≈ 2.9) o más de ~50 % (con σ ≈ 2.0).
- Con la identidad de su sección 3.2 no hace falta enviarlas para saber su público: +0.6 daría ~0.5275 y +2.8 ~0.5274. Las dos quedan por debajo de 0.52810, y es lo esperado.

**Cómo salir de la duda entre σ = 1.1 y σ = 2.9: medir la partición.** Solo si deciden que entra en sus reglas, porque es sondear el tablero.
- Dos envíos iguales a la base, salvo que suman +3 y −3 %RH **solo en los días de un conjunto S**.
- La suma de los dos cambios de puntaje no depende del sesgo desconocido: vale −c²·f / (4·RMSE·c), con f la fracción del público que cae en S. Con c = 3 y todo el público dentro de S, son 0.0118: se lee sin ambigüedad.
- Con S = 10 al 19 de julio se confirma o descarta el bloque con 2 envíos. Con 4 más se ubican los bordes.
- Código y simulación en el Anexo B: recupera fracciones de 0, 0.5 y 1 con error menor que 0.04.

---

## 4. Lo que no recomiendo

| Idea | Por qué |
|---|---|
| Perseguir 0.54 o 0.55 con más variantes | Sección 1. Cada una cuesta horas que el producto necesita |
| Usar como final la mezcla ajustada al tablero (0.53031) | Su ganancia es del tamaño de lo que da el azar con 33 direcciones. Ustedes ya decidieron lo mismo |
| Análogos, seudoetiquetas, estado por correlación canónica | Sección 2.2: sin información nueva, 3–6 % cada una |
| CV de horizonte largo | Sección 3.2 |
| Más correcciones con forma (por píxel, decil, hora) | Dos veces pasaron el CV secuencial y cayeron en julio |
| Ajustar con el tablero los niveles de T, U o V | Ustedes midieron que su ruido es del tamaño del nivel |
| Cambiar el peso entre familias | La curva pública es plana entre 0.4 y 1.0 |
| Una segunda final de alta varianza | Van adelante |
| Mi «relación lenta» de la ronda 7 | Acertó 1 de 4 y estimó +4.1 donde el público dice −1.7. Descartada |

---

## 5. Qué haría con los siete días

| Qué | Costo | Valor esperado |
|---|---|---|
| Cambiar la pareja de finales a (+0.6, +2.8) | 2 envíos | 0 a +0.0010 en el privado |
| Medir si el público es un bloque (opcional) | 2 a 6 envíos | Decide entre (+0.6, +2.8) y (+0.3, +3.1) |
| La sonda del encogimiento del viento (2.1) | 1 envío | ~+0.0001 |
| La curva de aprendizaje (1.5), si quieren el techo medido | ~US$0.3 | Cierra la discusión de la meta |
| **Todo lo demás, al producto** | | 65 de los 100 puntos |

Con esto, el modelo queda cerrado hoy y sobran casi todos los US$15.

---

## Anexo A. Cuentas

```
Score por unidad de ECM de RH en el público: 1 / (2 · 7.51 · 25.36 · 4) = 0.00066 por %RH²
  comprobación: +1.2 → 0.52812 (real 0.52810) ; +2.4 → 0.52793 (real 0.52792)
  previstos:    +0.6 → 0.5275 ; +2.8 → 0.5274 ; +0.3 → 0.5270 ; +3.1 → 0.5270

Pareja de finales, sesgo ~ Normal(−1.68, σ). Error extra esperado (%RH²):
                 σ = 1.10   σ = 2.0   σ = 2.92
  (+1.2, +2.4)     0.52      2.46      6.10
  (+0.6, +2.8)     0.49      1.70      4.61
  (+0.3, +3.1)     0.71      1.49      3.96
  (0,    +3.4)     1.12      1.46      3.50
  óptima          (0.8, 2.6) (0.1, 3.3) (−0.7, 4.0)

Selección contra el tablero: mejor de K direcciones con ruido σ → σ · √(2 · ln K)
  K = 33: 0.0008 → +0.0021 ; 0.001 → +0.0026        (la mezcla ajustada ganó +0.0020)

Suerte en el privado (desvío ±0.011 en 23 días):
  media 0.527 a 0.528 → P(≥ 0.54) = 12–14 % ; P(≥ 0.55) = 2–2.5 %

Rival a +0.0023 en el público; desvío de la diferencia entre equipos en 10 días = s:
  s = 0.003 → 74 % ; 0.004 → 68 % ; 0.006 → 63 % de seguir adelante en el privado
  puntos: 35 · 0.002 / 0.528 = 0.13 por cada 0.002 detrás del mejor

Viento: (0.57 + 0.66) / 4 = 0.0031 de score por cada 1 % de RMSE
  +0.012 → RMSE −3.9 % → ECM −7.7 % → error de gran escala −13 % (es ~60 % del ECM)
  +0.022 → RMSE −7.2 % → ECM −13.8 % → error de gran escala −23 %

Curva de aprendizaje: error(n) = a + b·n^(−α)
  α = 1:   lo que falta hasta datos infinitos = 3.0 × la ganancia del último 25 %
  α = 0.5: 6.5 ×
  0.54 pide +0.018 de gran escala (traslado de 65 %) → ganancia del último 25 % ≥ 0.003 a 0.006
```

## Anexo B. Código de referencia (probado con simulaciones)

```python
import numpy as np

# ---------- B.1 Pareja de finales cuando no se sabe cómo se repartieron los días ----------
def costo_pareja(c1, c2, sesgo, sigma, n=400001):
    """ECM extra esperado (unidades² de la variable) de quedarse con la mejor de dos correcciones
    cuando el sesgo real ~ Normal(sesgo, sigma). Las correcciones se suman a la predicción."""
    b = sesgo + sigma * np.linspace(-7, 7, n)
    w = np.exp(-0.5 * ((b - sesgo) / sigma) ** 2)
    w /= w.sum()
    return float((w * np.minimum((b + c1) ** 2, (b + c2) ** 2)).sum())

def costo_mixto(c1, c2, sesgo, sigmas, probs):
    """Lo mismo, promediando sobre varias hipótesis de sigma (días al azar, bloque seguido)."""
    return float(sum(p * costo_pareja(c1, c2, sesgo, s) for s, p in zip(sigmas, probs)))

# costo_mixto(1.2, 2.4, -1.68, [1.10, 2.92], [0.5, 0.5]) → 3.31
# costo_mixto(0.6, 2.8, -1.68, [1.10, 2.92], [0.5, 0.5]) → 2.55

# ---------- B.2 Sonda de la partición ----------
def fraccion_publica(score_base, score_mas, score_menos, c, rmse_pub, c_var=25.360):
    """Dos envíos iguales a la base salvo que suman +c y −c a RH en los días del conjunto S.
    La suma de los dos cambios de score no depende del sesgo desconocido:
        (S_mas − S_base) + (S_menos − S_base) ≈ −c² · f / (4 · RMSE_pub · c_var)
    Devuelve f = fracción de las filas públicas que están en S."""
    return -((score_mas - score_base) + (score_menos - score_base)) * 4 * rmse_pub * c_var / c ** 2

# ---------- B.3 Encogimiento hacia la climatología con una sola sonda (sección 2.1) ----------
def k_optimo(delta_score, k_sonda, dist2, rmse_pub, c_var):
    """p_k = clim + k·(p − clim). Con UNA sonda en k_sonda se despeja el término lineal:
        ECM(k) = ECM(1) + 2(k−1)·A + (k−1)²·dist2 ,  dist2 = media de (p − clim)²
    delta_score: S(k_sonda) − S(1) en el público, atribuible a esa variable.
    Devuelve (k óptimo, ganancia de score en el óptimo)."""
    d_ecm = -delta_score * 4 * c_var * 2 * rmse_pub
    A = (d_ecm - (k_sonda - 1) ** 2 * dist2) / (2 * (k_sonda - 1))
    k = 1 - A / dist2
    return float(k), float((A ** 2 / dist2) / (4 * c_var * 2 * rmse_pub))
```

**Resultados de las simulaciones:**

| Función | Valor real | Recuperado |
|---|---|---|
| `fraccion_publica`, S dentro del público | 1.00 | 0.96 |
| `fraccion_publica`, S fuera del público | 0.00 | 0.00 |
| `fraccion_publica`, S mitad y mitad | 0.50 | 0.49 |
| `k_optimo`, pendiente real 0.85 | k = 0.85, ganancia 0.00208 | k = 0.847, ganancia 0.00208 |

Notas de uso:
- En B.3, si U y V se encogen en el mismo envío, el cambio de puntaje suma las dos variables. Para separarlas hacen falta dos envíos, o repartirlo con las distancias de cada una. `dist2` se calcula sobre todas las filas del test; como el público son días completos, tiene el mismo error de ~±10 % que midieron en la sección 3.3.
- En B.2 la aproximación lineal pierde ~4 % con c = 3. Para contar días alcanza de sobra.
