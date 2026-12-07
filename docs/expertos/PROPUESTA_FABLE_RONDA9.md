# Propuesta de Fable · Ronda 9
**Equipo SciTeX · Hackathon IA PUCP 2026 · Downscaling GFS → WRF (3 km)**
**Fecha:** 2 de diciembre de 2026 (Lima)
**Responde a:** `CONTEXTO_RONDA9_1DIC.md`, secciones 4.1 y 4.2
**Punto de partida:** finales W70T + 0.6 %RH (0.52749) y W70T + 2.8 %RH (0.52745)

---

## Índice

0. Resumen
1. Respuesta a la pregunta y probabilidades
2. La única propuesta: una comprobación, no un modelo nuevo
3. Las dos finales
4. Lo que no haría
5. Lista de cierre
- Anexo. Cuentas

---

## 0. Resumen

- **Respuesta: no.** No veo un modelo mejor alcanzable con la data oficial en uno o dos días.

| Un cambio de modelo sube el privado en | Probabilidad que defiendo |
|---|---|
| ≥ +0.002 | **4 %** |
| ≥ +0.005 | **menos de 1 %** |

- **Lo que falta son días con etiquetas, y no los hay.** Con su curva de aprendizaje, cada día vale ~+0.0001. Para +0.002 harían falta ~28 días más de WRF; para +0.005, ~113.
- **Una sola propuesta, y es una comprobación de 5 minutos:** contar si el pipeline está dejando fuera horas con etiquetas. El 27 de noviembre reportaron 2,935 horas; 134 días son 3,216.
- **El par de finales se queda como está:** (+0.6, +2.8), simétrico. Vale entre +0.0005 y +0.0010 frente a una sola final, y ponerlo asimétrico no rinde salvo evidencia de un corrimiento mayor que 1 %RH.
- **La decisión que sí queda abierta es qué modelo corre la app.** Depende de dos mediciones de una hora (sección 3.4). Si W70T no entra limpio, pasar las dos finales a la mitad global cuesta ~0.0006 en el público, que son 0.04 puntos de 100.
- **Un cuidado antes del cierre:** marcar a mano las dos finales en Kaggle. Si no, cuentan por defecto los envíos de mejor puntaje público, que en su caso son las mezclas ajustadas al tablero.

---

## 1. Respuesta a la pregunta y probabilidades

### 1.1 El argumento

1. **Lo que se trasladó fueron cambios estructurales de ≥ 0.003, y no queda ninguno.** Desde el 29 de noviembre van unos 40 intentos de modelo entre los suyos y los de las rondas 7 y 8. Ninguno pasó de +0.0006 y ninguna compuerta se cumplió, salvo la del par de finales.
2. **El modelo está limitado por días con etiquetas.** Lo que «equivale a más datos» ya se probó: el ruido suave entró, y mixup, bagging por días, objetivos suavizados, más semillas y Optuna no sumaron.
3. **La memoria del WRF existe y no se alcanza.** El control B vale +0.039 con el WRF verdadero de la hora anterior. Pero el emulador en evolución libre da 0.917 contra 0.496: desde el GFS de superficie esa información no está.
4. **Un cambio chico ya no se puede ni comprobar.** El público no distingue menos de 0.001, y en julio el CV falló tres veces seguidas: A5, la forma por píxel y la familia por escena.

### 1.2 Lo que cambia la curva de aprendizaje y lo que no

En la ronda 8 le di 5 % a que la ganancia del último 25 % de los días pasara de 0.006. Salió 0.0066. **Ahí me equivoqué:** el modelo está más limitado por la cantidad de días de lo que yo creía.

| | Con sus tres puntos |
|---|---|
| Forma de la curva | error = a + b·n^(−1.4) |
| Lo que falta con días infinitos | +0.013 en la gran escala, ~+0.009 al final (0.536–0.537). Coincide con la parte baja de su rango |
| Valor de un día más con etiquetas | ~+0.0001 al final |
| Días necesarios para +0.002 | ~28 más |
| Días necesarios para +0.005 | ~113 más |

Mi techo de 0.529–0.532 era para lo alcanzable con estos días, y eso no cambia. El techo con días infinitos es más alto, pero no hay de dónde sacarlos.

---

## 2. La única propuesta: una comprobación, no un modelo nuevo

**No propongo ningún cambio de modelo.** Lo único coherente con la curva de aprendizaje es asegurarse de que no se esté perdiendo ningún dato con etiquetas.

| Punto | Respuesta |
|---|---|
| **Qué información usa que hoy no se usa** | Horas con etiquetas que quizá se estén quedando fuera. El 27 de noviembre reportaron 2,935 horas de WRF en el train. Del 18 de febrero al 30 de junio hay 134 días, que son 3,216 horas. Faltan 281, casi 12 días. Si son huecos del archivo oficial, no hay nada que hacer. Si las descarta el pipeline (contexto de rezagos incompleto, bordes de huecos, algún filtro), son los únicos «días nuevos» que existen |
| **Por qué se trasladaría** | No agrega ningún parámetro ni ninguna estadística: es más del mismo dato. La curva de aprendizaje ya midió cuánto vale |
| **Prueba de descarte** | Contar las horas de WRF del archivo oficial y las que entran de verdad al entrenamiento de la etapa 1, del B1 y de la base. 5 minutos, CPU |
| **Compuerta** | Menos de 72 horas recuperables: no se hace nada. Más: reentrenar la etapa 1 y el B1 con las mismas recetas (~US$2–3) y adoptar solo si el CV sube ≥ +0.0003 en al menos 2 de 3 cortes |
| **App y notebook** | El mismo modelo con otros pesos. No cambia nada más |
| **Riesgo para el 2–9 de julio y el 21 de julio – 3 de agosto** | Ninguno propio |

**Probabilidades:** 10 % de que haya 72 horas o más recuperables. Si las hay, +0.0003 a +0.001. Por esta vía, llegar a +0.002 tiene menos de 1 %.

### 2.1 Sobre las tres ideas sin correr

| Idea | ≥ +0.002 en el privado | Por qué |
|---|---|---|
| **Seudoetiquetas sobre el GFS del test** | 2 % | **Copia al maestro; no equivale a más datos.** Un día con etiquetas ayuda porque trae información nueva del WRF. Un día con seudoetiquetas trae la respuesta del propio modelo, con su mismo error. Solo serviría si el problema de julio fuera la distribución de la entrada, y A5, la forma por píxel y la familia por escena muestran que lo que cambia es la relación GFS → WRF |
| **Versión completa de mi B.2** (base con canales físicos) | 2 % | La versión corta ya dio el resultado: misma habilidad (0.47008 contra 0.47024) con correlación 0.946. Sumar esas redes a la base es un efecto de ensamble: la base mejora ~+0.002, su gran escala algo parecido, y al final llegan ~+0.0003. Además obliga a rehacer todo lo que depende de la base, que es un día entero |
| **Nivel de RH guiado por el GFS del test** | 3 % | Fallaron tres métodos distintos: mi relación lenta (1 de 4), el parecido de días de Astra y el régimen de Hydrogen. El par de finales ya cubre esa incertidumbre |

---

## 3. Las dos finales

### 3.1 El par: mantener (+0.6, +2.8), simétrico

**Con sus valores de σ** (error extra esperado en %RH²; cada unidad vale 0.00064 de score):

| Pareja | σ = 1.10 (días al azar) | σ = 1.26 | σ = 1.56 (bloque central) |
|---|---|---|---|
| Una sola final en +1.68 | 1.21 | 1.59 | 2.43 |
| (+1.2, +2.4) | 0.53 | 0.75 | 1.31 |
| **(+0.6, +2.8)** | **0.49** | **0.59** | **0.91** |
| La óptima para cada σ | 0.44 con (0.8, 2.6) | 0.58 con (0.7, 2.7) | 0.88 con (0.4, 2.9) |

- La pareja actual queda a 0.00003 o menos de la óptima en los tres casos.
- Frente a una sola final vale **+0.0005 a +0.0010**. Es la mayor ganancia segura que tienen.

**¿Asimétrico? No, salvo evidencia fuerte.** Lo que se pierde por dejarla simétrica si el centro real del privado estuviera corrido:

| Corrimiento del centro | Pérdida por no recentrar |
|---|---|
| ±0.3 %RH | 0.00002 |
| ±0.6 %RH | 0.00009 |
| ±1.0 %RH | 0.00022 |

- Mi mejor estimación del corrimiento es ~+0.1 ± 0.5. El 2–9 de julio está más cerca del train y pediría algo menos; el 21 de julio – 3 de agosto está más adentro de la estación seca y pediría algo más. Se compensan.
- **Regla:** solo movería el par si el diagnóstico físico de Astra da un corrimiento mayor que 1 %RH con un argumento que no dependa del tablero. En ese caso se mueven las dos finales lo mismo y se conserva el ancho.

### 3.2 Si una propuesta pasa: en las dos finales, o en ninguna

- Las dos finales difieren en el privado con un desvío de 0.003 a 0.0044. Esa es la incertidumbre que hoy cubre el par.
- Un cambio de modelo merecería un cupo propio solo si su traslado fuera **más incierto que eso**. Y un cambio así de incierto no pasa la regla de su sección 3.2 (estructural y de ≥ 0.003).

| Cambio de modelo | Ganancia esperada | Incertidumbre del traslado | Valor de cubrirlo con una sola final |
|---|---|---|---|
| Estructural, bien validado | +0.003 | 0.002 | +0.00006 |
| Mediano | +0.002 | 0.002 | +0.0002 |
| Dudoso | +0.001 | 0.003 | +0.0008, pero se pierde la cobertura de RH (+0.0005 a +0.0010) |

**Conclusión:** si pasa su compuerta, va en las dos. Si no la pasa, no va.

### 3.3 El objetivo: maximizar el privado esperado

- El puntaje de Kaggle es casi lineal en el score: quedar 0.005 detrás del mejor cuesta 0.33 puntos de 100. No hay premio por el puesto en la fórmula.
- Con el par actual, la mejor de las dos finales debería quedar ~0.0024 a 0.0027 por encima del rival en valor esperado. Eso da **~65–70 % de quedar primeros** si el rival no mejora.
- Agregar varianza a la segunda final baja el valor esperado y solo sube la probabilidad de ganar cuando uno va detrás. No van detrás.
- Si el rival los pasa en el público antes del 8, tampoco cambiaría nada: el público no distingue menos de 0.001 y el privado son otros días.

### 3.4 El modelo de la app

**Qué nivel de RH:** la app corre el modelo de la **Final 1 (+0.6)**. El nivel se midió para julio. En diciembre puede pedir otro signo: en el primer corte, a fines de mayo, el residuo era de −1.3 %RH contra el +1.68 de julio. Por eso conviene el ajuste más chico. Lo dejaría como una constante declarada en la configuración, con su origen escrito.

**W70T completo o una versión más simple:** lo decidiría con dos mediciones de una hora.

| Medición | Cómo |
|---|---|
| Tiempo y memoria de W70T en la máquina de la app, para 108 horas | Correrlo una vez |
| Si los canales por celda y hora de A5 están en rango **hoy** | `diag_desplazamiento.py` sobre el GFS de Open‑Meteo de los últimos 15 días. El jurado verá la app en diciembre, fuera del train y del test |

| W70T corre bien | Canales de A5 en rango en diciembre | Decisión |
|---|---|---|
| Sí | Sí | La app corre W70T + 0.6. Las finales no se tocan |
| Sí | No | Las dos finales pasan a la mitad global: A'''T + 0.6 y + 2.8 |
| No | Cualquiera | Simplificar por pasos y medir (abajo) |

**Orden de simplificación, de menor a mayor costo:**

| Paso | Qué se quita | Costo estimado en el público |
|---|---|---|
| 1 | Las piezas B' (base 23 libre) de la mitad A5 | ~0.0001 a 0.0003 |
| 2 | La familia A5 entera: queda A'''T | ~0.0006 (su medición: 0.52486 contra 0.52543) |

- Con A'''T las finales quedarían en ~0.5269, unas 0.0006 sobre el rival en el público. En puntos son 0.04 de 100. La probabilidad de quedar primeros baja unos 3 a 5 puntos porcentuales.
- A cambio, la app y el notebook cargan la mitad de los pesos, no dependen de una climatología por celda y no usan la familia que falló en julio.
- **Si cambian el modelo, hay que recentrar el par.** El nivel +1.68 se midió sobre W70T. Basta restar la diferencia media de RH entre las predicciones nuevas y las viejas en el test. No hace falta ningún envío para eso.

**Dos ideas prácticas:**
- La app no necesita inferir cuando el usuario entra. El GFS cambia cuatro veces al día: se puede calcular al llegar cada corrida y guardar el resultado. Con eso, uno o dos minutos de cómputo no son un problema.
- Si el reglamento pide «el mismo modelo», la versión más simple también simplifica el notebook reproducible, que vale 10 puntos de la rúbrica.

**Mi inclinación, sin ver las mediciones:** si integrar W70T toma más de medio día, pasaría a A'''T. Son 0.04 puntos de Kaggle contra tiempo y riesgo en la parte que vale 65.

---

## 4. Lo que no haría

| Idea | Por qué |
|---|---|
| Otro cambio de modelo | Sección 1: 4 % de llegar a +0.002, y ya no hay cómo validarlo para julio |
| Seudoetiquetas, B.2 completo, otro método para el nivel de RH | Sección 2.1 |
| Poner el par asimétrico sin un argumento físico | Sección 3.1: se gana como mucho 0.0001 y se puede perder lo mismo |
| Una segunda final de más varianza | Sección 3.3 |
| Usar cualquier mezcla ajustada al tablero | Ustedes ya lo decidieron, y coincido: no es un modelo |
| Más envíos para medir cosas del público | Lo que quedaba por medir (nivel de RH, amplitud del viento) ya está medido |
| Tocar el sesgo de T por hora o el peso entre familias | Los dos están en su óptimo público y la curva es plana |

---

## 5. Lista de cierre

| # | Qué | Tiempo |
|---|---|---|
| 1 | Contar las horas de WRF usadas contra las disponibles (sección 2) | 5 min |
| 2 | Medir tiempo y memoria de W70T en la app, y correr el chequeo de diciembre (sección 3.4) | 1 hora |
| 3 | Decidir W70T o A'''T. Si cambia, recentrar el par y enviar las dos finales nuevas | 2 envíos |
| 4 | **Marcar a mano las dos finales en Kaggle** y comprobar que quedaron marcadas. Si un equipo no elige, Kaggle toma por defecto los envíos de mejor puntaje público, salvo que la competencia indique otra cosa. En su caso serían las mezclas de 0.53397 y 0.53031 | 2 min |
| 5 | Notebook que rehace las dos finales solo con la data oficial, con las constantes declaradas: las 8 de T por hora (salen del OOF) y las 2 de RH (con su origen) | |
| 6 | Tags `final-1` y `final-2` en el commit exacto | |

Fuente del punto 4: foro de Kaggle, https://www.kaggle.com/discussions/general/432319

Con esto el modelo queda cerrado. De los ~US$11 se gastan como mucho 3.

---

## Anexo. Cuentas

```
Curva pública de RH: S(c) = 0.52642 + K·(1.68² − (1.68 − c)²),  K = 1/(2 · 7.68 · 25.36 · 4) = 0.000642
  +0.6 → 0.52748 (real 0.52749)   +1.2 → 0.52808 (0.52810)
  +2.4 → 0.52790 (0.52792)        +2.8 → 0.52743 (0.52745)

Par de finales, residuo privado ~ Normal(1.68, σ). Error extra esperado (%RH²):
                 σ = 1.10   σ = 1.26   σ = 1.56
  una en +1.68     1.21       1.59       2.43
  (+1.2, +2.4)     0.53       0.75       1.31
  (+0.6, +2.8)     0.49       0.59       0.91
  óptima           0.44       0.58       0.88     en 1.68 ± 0.798·σ
  valor del par frente a una sola final: +0.0005 · +0.0006 · +0.0010
  desvío de la diferencia entre las dos finales: K · 2.2 · 2σ = 0.0031 a 0.0044

Asimetría (σ = 1.3): pérdida de mantener (+0.6, +2.8) si el centro real es 1.68 + d
  d = ±0.3 → 0.00002    d = ±0.6 → 0.00009    d = +1.0 → 0.00022

Curva de aprendizaje, gran escala: 0.61771 (50 %), 0.63290 (75 %), 0.63951 (100 %)
  (s75 − s50)/(s100 − s75) = 2.30  →  exponente 1.39,  b = 0.0134
  días infinitos: +0.0134 en gran escala → +0.0087 al final (traslado de 65 %)
  valor de un día más: 0.65 · 1.39 · 0.0134 / 134 = +0.00009
  +0.002 al final → 1.21 veces los días = 28 más;  +0.005 → 1.84 veces = 113 más

Horas: 18 feb a 30 jun = 134 días = 3,216 horas; reportadas el 27 nov: 2,935; diferencia 281 = 11.7 días

Quedar primeros: margen esperado de la mejor de dos sobre el rival ≈ 0.0024 a 0.0027;
  desvío de la diferencia entre equipos, 10 días: 0.004 a 0.006  →  P = 63 a 71 %

A'''T: 0.52486 + 0.00099 (T por hora) + 0.00107 (RH +0.6) ≈ 0.5269; margen sobre 0.52636: 0.0006
Puntos de Kaggle: 35 · 0.0006 / 0.528 = 0.04;  35 · 0.005 / 0.528 = 0.33
```
