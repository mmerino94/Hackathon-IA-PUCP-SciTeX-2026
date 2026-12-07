# Plan para mejorar la métrica · Equipo SciTeX · Hackathon IA PUCP 2026

Análisis de todo lo que puede subir el score de Kaggle o evitar que se pierda en el privado. Está hecho sobre `docs/CONTEXTO_PARA_EXPERTO.md` (25 nov, 9:30 p. m.) y `docs/BITACORA_MODELADO.md`. Fecha: **25 de noviembre de 2026, 10 p. m.** (Lima).

> **Cómo leer este documento.** Las ganancias esperadas son estimaciones, no mediciones. Ninguna idea entra a un envío sin pasar la regla del equipo (sección 10). Las secciones 4 a 6 están ordenadas por valor esperado. Las secciones 7 y 8 no suben el score, pero evitan perderlo en el privado.

---

## Índice

0. Resumen ejecutivo
1. Punto de partida
2. Cuánto vale cada mejora
3. Mapa de lo ya probado
4. Prioridad 1: el modelo de ruido de B1
5. Prioridad 2: ideas estructurales con diagnóstico barato
6. Prioridad 3: ideas de bajo valor esperado
7. Proteger el privado: el cambio de estación
8. Las dos finales y la reproducibilidad
9. Lo que no haría
10. Protocolo de decisión
11. Plan día a día
- Anexo A. Derivaciones
- Anexo B. Código de los diagnósticos
- Anexo C. Código de la corrección de B1
- Anexo D. Referencias

---

## 0. Resumen ejecutivo

- **Dónde están.** CV 0.5131 y público 0.51599, en el 1.er puesto con +0.0076 sobre wslm. Las últimas ~50 ideas sumaron menos de +0.001 en conjunto. Están cerca del techo que permiten 4 variables de superficie del GFS y ~120 días de datos.
- **Dónde queda margen.** Entre el 50 y el 70 % del error es de gran escala (la deriva propia del WRF), y casi todo es irreducible con estas entradas. El margen que queda no está en predecir mejor la gran escala, sino en **cómo usa B1 una gran escala imperfecta**.
- **La pieza mal especificada.** B1 se entrena con *error clásico* (c + ruido), pero la etapa 1 produce *error de Berkson* (c = ĉ + e). Con ruido clásico no existe un nivel que acierte a la vez la media y la incertidumbre de la gran escala, y el 2× es un compromiso. Además:
  - el ruido es iid, mientras que el error real está correlacionado en el espacio;
  - el ruido es igual a toda hora, mientras que el error real va de 0.107 a las 00 UTC a 0.568 a las 21 UTC;
  - en el test, ĉ es una función del mismo GFS que la red recibe, y la red lo cuenta dos veces.
- **Acción 1 (jue 26, CPU, una tarde).** Correr los diagnósticos D1 a D6, que dicen si vale la pena gastar GPU.
- **Acción 2 (vie 27 a sáb 28, ~US$5 en Modal).** Entrenar B1 con entradas de Berkson, el nivel de ruido como entrada (como FFDNet y la difusión en cascada), σ por hora y, en una variante, ĉ real de una etapa 1 barata.
- **Acción 3.** Proteger el privado: dos finales reproducibles desde el repo, y la app corriendo exactamente el ensamble de una de ellas.
- **No hacer.** Sondear el público, sumar capacidad o arquitecturas, meter pseudo‑etiquetas en las finales ni hacer cambios después del congelamiento sin selección anidada.
- **Expectativa honesta.** Entre +0.000 y +0.004 en total. Si D1 a D3 no muestran el desajuste, lo correcto es congelar ya y pasar todo el equipo al producto.

---

## 1. Punto de partida

| | Valor |
|---|---|
| Mejor CV | 0.5131 (`ens_final_liviano_b1`) |
| Mejor público | 0.51599 (`ens_23_libre_…_iter`); 0.51542 para la del producto |
| Segundo del público | wslm 0.50840 (+0.0076 de ventaja) |
| Baseline de la organización | 0.42782 |
| Puntaje de la preselección | Kaggle 35 pts (privado, ~70 % de los días) y producto 65 pts |

**Error que queda** (modelo de CV 0.5123):

| | RH | T | U | V |
|---|---|---|---|---|
| RMSE / c | 0.335 | 0.383 | 0.568 | 0.665 |
| Parte de la pérdida | 17 % | 20 % | 29 % | 34 % |
| Gran escala (bloques de 15 km), % del MSE | 71 % | 55 % | 49 % | 51 % |

- **Por hora UTC (RMSE/c medio):** 00 → 0.107 · 03 → 0.470 · 06 → 0.523 · 09 → 0.551 · 12 → 0.544 · 15 → 0.487 · 18 → 0.476 · 21 → 0.568.
- **Por corte:** 0.533 / 0.507 / 0.497.
- **Oráculos:** con la gran escala verdadera, un modelo lineal llega a 0.675; con la gran escala perfecta, el techo sería ~0.673.

---

## 2. Cuánto vale cada mejora

El score es `1 − ¼ Σ e_k`, con `e_k = RMSE_k / c_k`. Si el MSE de la variable k baja un x %, su RMSE baja ≈ x/2 %, y el score sube ≈ `¼ · e_k · x / 200`.

**Valor de bajar un 1 % el MSE de cada variable:**

| Variable | e_k | +score por −1 % de MSE |
|---|---|---|
| RH | 0.335 | +0.00042 |
| T | 0.383 | +0.00048 |
| U | 0.568 | +0.00071 |
| V | 0.665 | +0.00083 |
| Las cuatro juntas | | **+0.0024** |

**Por escala:** bajar un 5 % el MSE de la gran escala en las cuatro variables vale ≈ +0.0067. Bajar un 5 % el del detalle fino vale ≈ +0.0055.

**Peso aproximado de cada hora en la pérdida** (proporcional a e_h²; es una aproximación, porque mezcla variables):

| Hora UTC | 00 | 03 | 06 | 09 | 12 | 15 | 18 | 21 |
|---|---|---|---|---|---|---|---|---|
| Hora local | 7 p. m. | 10 p. m. | 1 a. m. | 4 a. m. | 7 a. m. | 10 a. m. | 1 p. m. | 4 p. m. |
| Parte de la pérdida | 0.6 % | 11.7 % | 14.5 % | 16.0 % | 15.6 % | 12.5 % | 12.0 % | 17.1 % |

Lecturas:
- **Las madrugadas (de 06 a 12 UTC, de 1 a 7 a. m. local) pesan el 46 %**, más que la tarde. Ahí mandan el aire frío de los valles y las inversiones.
- **V es la variable que más paga** por cada punto de MSE.
- **Umbral de detección.** Según su propia medición, el desvío de la diferencia entre dos ensambles parecidos en el público es de ~0.002 a 0.003. Nada que prometa menos de +0.001 justifica un envío.

---

## 3. Mapa de lo ya probado

Esto sirve para no repetir. Todo lo marcado como cerrado se midió con validación honesta.

| Familia | Qué se probó | Resultado | Estado |
|---|---|---|---|
| Arquitectura de las redes base | U‑Net v1 (ConvGRU), CNN, v2 (Optuna v2), atención en el cuello, U‑Net chica regularizada, base MOS + rango reducido | De 0.470 a 0.477 solas; las variantes nuevas dan ±0.0003 en la mezcla | Saturado |
| Pérdida | Métrica oficial; pérdida alineada al gradiente de la métrica global | −0.0001 | Cerrado |
| Features físicas | Sol en laderas, eje del valle, Wind‑Topo y MicroMet (Sx, desvío, forzamiento orográfico), estabilidad (N², Froude, gradiente vertical), relieve fijo en B1 | 0.0000 a −0.0001 | Cerrado |
| Forzamiento del WRF | GFS de las 00 UTC y saltos de ciclo en LightGBM; emulador alineado al reinicio; etapa 1 lineal dedicada | −0.0001 a −0.0016 | Cerrado |
| Repesado de muestras | Por antigüedad, por semejanza adversarial, por cercanía | 0 o negativo | Cerrado |
| Adaptación al test | Pseudo‑etiquetas; ajuste fino con los últimos 21 días | Mixto; ~0 | Cerrado para las finales |
| Varianza | Más semillas, bagging por semanas, SWA, modelos chicos | −0.0008 a +0.0003 | Cerrado |
| Combinación | Pesos por hora, régimen, altura o terreno; Caruana; top‑k; búsquedas de 62,832 y 6,370 subconjuntos | ≤ +0.0006, con una inflación de +0.005 a +0.009 al elegir | Cerrado |
| Corrección posterior | Sesgo por píxel y hora; encoger hacia la climatología; suavizado temporal y espacial | −0.0030 a 0.0000 | Cerrado |
| Otros modelos | Análogos, rango reducido no lineal (RFF), LightGBM de Optuna | +0.0000 a +0.0001 | Cerrado |
| Por píxel | Mapa aprendible (Rasp y Lerch) | ±0.0000 | Cerrado |
| Hiperparámetros de B1 | Ancho 64, 60 épocas, dropout 0.2, lr más bajo, ruido 1.75 y 2.5, refinador a 3 km, especialista de viento, GFS ±6 h | ≤ +0.0003 | Saturado |
| **Forma del ruido de B1** | Bootstrap de errores reales | +0.0001 a +0.0006 | **Abierto**: falta combinarlo con Berkson, σ por hora, nivel como entrada y ĉ real |

**Lo que sigue abierto:**
- el modelo de ruido de B1 (sección 4);
- el contexto temporal de la gran escala en la etapa 2 (5.1);
- la memoria de varios días a través del suelo (5.2);
- la calibración de la etapa 1 (5.3).

---

## 4. Prioridad 1: el modelo de ruido de B1

### 4.1 Qué hace hoy B1

- **Entrenamiento:** la etapa 2 recibe la gran escala **verdadera** c del WRF más ruido gaussiano iid `f · σ_e`, donde σ_e es el desvío del error de la etapa 1 por celda y variable (el mismo para todas las horas), estimado con el OOF de los otros cortes. También recibe el GFS interpolado en t−3, t y t+3, el DEM y la hora.
- **Inferencia:** la entrada es ĉ, la gran escala de la etapa 1 (el ensamble promediado en bloques).
- **Curva del ruido (red sola):**

| f | 0 | 0.5 | 1 | 1.5 | **2** | 3 | 4 | 6 |
|---|---|---|---|---|---|---|---|---|
| CV | 0.4934 | 0.4964 | 0.5022 | 0.5034 | **0.5038** | 0.5015 | 0.4986 | 0.4937 |

De 0 a 2, el ruido vale +0.010. Es la palanca más grande de B1 y la que todavía no está bien especificada.

### 4.2 Error clásico y error de Berkson

| | Error clásico (lo que simula B1 hoy) | Error de Berkson (lo que produce la etapa 1) |
|---|---|---|
| Relación | entrada = c + n, con n independiente de c | c = ĉ + e, con e independiente de ĉ |
| Varianza de la entrada | Var(c) + σ²_n, **mayor** que Var(c) | R² · Var(c), **menor** que Var(c) |
| Qué hace una regresión | Atenúa la entrada por λ = Var(c) / (Var(c) + σ²_n): la dilución de la regresión | No hay que atenuar nada: la media de c dado ĉ es ĉ |
| Ejemplo típico | Un instrumento con ruido | Una predicción por media condicional |

La etapa 1 es un ensamble ajustado para minimizar el error cuadrático, así que ĉ ≈ E[c | GFS] y su error es de Berkson. Por eso funciona la versión lineal de B1, que aplica el mapa A sobre ĉ sin ruido: en lo lineal, E[detalle | ĉ] = A·ĉ.

### 4.3 El conflicto del ruido clásico

Con ruido clásico, la red aprende `E[f(c) | x]`, y bajo ese entrenamiento:

```
c | x  ~  N( μ + λ(x − μ),  λ σ²_n ),     λ = Var(c) / (Var(c) + σ²_n)
```

En el test, `x = ĉ`, pero lo que realmente se cumple es `c | ĉ ~ N(ĉ, σ²_e)`. Para que la red acierte haría falta:

- **la media:** μ + λ(ĉ − μ) = ĉ, que exige λ = 1, es decir, **ruido 0**;
- **la dispersión:** λ σ²_n = σ²_e, que exige **σ_n = σ_e / R**, más de 1×.

Las dos condiciones son incompatibles. El 2× empírico es el punto donde se compensan.

| R² de la gran escala | Ruido que iguala la incertidumbre (σ_e/R) | Atenuación con 2× (λ) | Varianza de la entrada, train / test, con 2× |
|---|---|---|---|
| 0.3 | 1.83× | 0.26 | 12.7 |
| 0.6 | 1.29× | 0.38 | 4.3 |
| 0.8 | 1.12× | 0.56 | 2.3 |

Lectura: en las variables con R² bajo (el viento, según la EDA), el 2× queda cerca del nivel correcto. En las de R² alto (probablemente T), el 2× se pasa. Por eso el óptimo debería cambiar por variable, y el diagnóstico D1 lo puede confirmar.

### 4.4 Tres mecanismos más que empujan el óptimo hacia arriba

1. **El error real está correlacionado.** La deriva es coherente en el espacio y entre variables, pero el ruido simulado es iid por celda. La red promedia el ruido iid dentro de su campo receptivo y lo "ve a través", cosa que no puede hacer con el error real. Para sentir la misma incertidumbre necesita más ruido iid. (D3 mide cuántas celdas independientes tiene de verdad el error.)
2. **El σ no depende de la hora.** El error de la etapa 1 cambia cinco veces a lo largo del día, y un solo σ mezcla horas que piden niveles distintos. (D1 lo mide.)
3. **Doble conteo del GFS.** En el entrenamiento, x = c + n es independiente del GFS dado c, así que la red aprende a combinar x y el GFS como **dos evidencias independientes**. En el test, ĉ es una función del mismo GFS, y la red cuenta esa información dos veces y se vuelve demasiado confiada. Más ruido reduce el peso de x y atenúa el doble conteo. Ni el ruido clásico ni el de Berkson simulado corrigen esto: solo lo corrige entrenar con un ĉ real (variante V6).

### 4.5 Hipótesis y cómo distinguirlas

| Hipótesis | Lo que debería mostrar el diagnóstico | Variante que lo corrige |
|---|---|---|
| H1. Desajuste clásico contra Berkson | D2: pendiente de c sobre ĉ ≈ 1 y Var(ĉ)/Var(c) ≈ R², bien por debajo de 1 | V2, V3 |
| H2. Error correlacionado | D3: n_eff mucho menor que el número de celdas | V4 |
| H3. Dependencia de la hora | D1: el factor óptimo cambia con la hora | V1, V3 |
| H4. Dependencia de la variable | D1: óptimo más bajo en T y RH que en U y V | V3 (el nivel es por variable) |
| H5. Doble conteo del GFS | Solo se ve entrenando: V6 > V3 | V6 |

### 4.6 Diagnósticos (código en el Anexo B)

- **D1. Óptimo por hora y variable.** Con las 8 variantes de ruido que ya tienen (de 0 a 6), calculen RMSE/c por hora UTC, variable y factor, y la ganancia anidada de elegir el factor por hora y variable (se elige con los cortes 1‑2 y se mide en el 3). Si la ganancia anidada es positiva, además de justificar V1 y V3 ya hay una mejora **sin reentrenar** (5.4).
- **D2. ¿Berkson o clásico?** Comparen c con ĉ en el OOF, donde ĉ es la mezcla **antes** de B1 promediada en bloques: pendiente de c sobre ĉ, Var(ĉ)/Var(c) y R², por hora y variable.
- **D3. Estructura del error.** El número efectivo de celdas independientes, n_eff = (Σλ)² / Σλ², de la covarianza espacial del error de la etapa 1, más la correlación del error entre variables. Ojo con la referencia: con ~370 horas y 98 celdas, incluso un error iid da un n_eff de 70 a 77 por el tamaño de la muestra (`n_eff_iid` es la cota de 77). Un error coherente, como el que se espera de la deriva, da valores de un dígito o de pocas decenas.

**Regla de decisión:** si D1 no muestra dependencia de la hora ni de la variable, D2 da un cociente cercano a 1 y D3 da un n_eff cercano a `n_eff_iid` (por ejemplo, más de la mitad), el ruido actual ya está bien especificado. En ese caso no gasten GPU: congelen y pasen al producto.

### 4.7 La corrección (código en el Anexo C)

**a) Entradas de Berkson simuladas.** En vez de `c + ruido`, usen la entrada que cumple por construcción E[c | x] = x y Var(c | x) = s², igual que el ĉ real:

```
λ = 1 − s² / Var(c)                  (con s = σ_e, λ es el R² de la etapa 1)
x = μ + λ (c − μ) + sqrt(λ) · s · z
```

- z ~ N(0, 1) es la versión gaussiana.
- Si z sale por bootstrap de los campos de error OOF estandarizados (e/σ_e), la versión conserva la correlación espacial y entre variables.
- La demostración está en el Anexo A. Con esta entrada, la varianza de x en el entrenamiento es R²·Var(c), la misma que la de ĉ en el test.

**b) El nivel de ruido como entrada.** Es lo que hacen FFDNet y la *aumentación de condicionamiento* de los modelos de difusión en cascada (Ho et al., 2022; Imagen), que resuelven exactamente este problema: un superresolutor que recibe una baja resolución imperfecta.
- En el entrenamiento, se sortea k ~ U(0, 2.5) por muestra, s = k·σ_e, y el mapa s/√Var(c) entra como 4 canales extra (uno por variable).
- En la inferencia, la entrada es ĉ sin tocar y el nivel es k_h · σ_e(celda, variable, hora). La teoría dice k_h = 1; en la práctica se ajusta por hora con selección anidada (8 escalares, poco riesgo de sobreajuste) y sin reentrenar.
- Efecto secundario que conviene revisar: con σ_e casi 0 a las 00 UTC, la red aprende a confiar del todo en ĉ a esa hora. Eso podría evitar la dilución de las 00 UTC (0.893 → 0.872) que hoy obliga a mezclarlas aparte.

**c) σ_e por hora**, estimado del OOF en las 8 horas evaluadas. Las 01 y 02 UTC se interpolan entre 00 y 03, y las 22 y 23 UTC copian el valor de las 21, porque el error no vuelve a bajar hasta el reinicio.

**d) ĉ real de una etapa 1 barata (contra el doble conteo).** MOS + rango reducido son lineales y se pueden reentrenar en minutos. Generen su OOF para todos los días de entrenamiento de **cada** corte con folds por semana, **solo dentro de la ventana de entrenamiento de ese corte** para no filtrar el periodo de validación. Ese ĉ barato sí es una función del GFS, como el del test. Entrenen la etapa 2 con una mezcla mitad y mitad: c simulada (a) y ĉ barato con su propio nivel σ_barato. En el test se usa el ĉ del ensamble con su nivel σ_ensamble, que es menor. El canal de nivel es lo que hace coherente el cambio de una etapa 1 a la otra.

### 4.8 La tanda en Modal

Primero con bloques de 15 km, 3 semillas × 3 cortes, y la misma configuración de B1 en todo lo demás:

| Variante | Ruido | Forma de z | σ | Nivel como entrada | Qué aísla |
|---|---|---|---|---|---|
| V0 | Clásico, f = 2 | iid | Uno por celda y variable | No | Referencia, recorrida con las mismas semillas |
| V1 | Clásico, f = 2 | iid | Por hora | No | Efecto de la hora |
| V2 | Berkson, k = 1 | Gaussiana | Por hora | No | Efecto de Berkson |
| V3 | Berkson, k ~ U(0, 2.5) | Gaussiana | Por hora | Sí | Berkson + nivel |
| V4 | Berkson, k ~ U(0, 2.5) | Bootstrap | Por hora | Sí | + estructura espacial |
| V5 | Clásico, k ~ U(0, 2.5) | Bootstrap | Por hora | Sí | Estructura sin Berkson |
| V6 | Mitad V3, mitad ĉ barato real | Gaussiana | Por hora | Sí | Doble conteo |

- **Qué medir:** la CV de la red sola, por corte y por hora, y su aporte en la mezcla honesta (con las 00 UTC aparte) frente a V0.
- **Si hay una ganadora:** repítanla con bloques de 21 km y 6 semillas, y rehagan B1 iterado **reestimando σ_e con el OOF de la mezcla ya mejorada**. Revisen también si hoy la segunda pasada reutiliza el σ de la primera: si es así, ya está mal especificada.
- **Costo:** con ~7 minutos de GPU por cada 18 redes, la tanda completa cuesta unos US$3 a 6.

### 4.9 Riesgos

- **Calibración.** Berkson supone que la etapa 1 está calibrada (pendiente ≈ 1 en D2). Si no lo está, primero hay que hacer 5.3.
- **Gaussianidad.** El RH está acotado y el viento tiene colas. La versión bootstrap (V4) suaviza este problema.
- **Integración.** Cualquier variante nueva que entre en la final obliga a regenerar los pesos y actualizar el motor de la app. Por eso la decisión tiene que estar tomada el domingo 29.

---

## 5. Prioridad 2: ideas estructurales con diagnóstico barato

### 5.1 Oráculo temporal: la gran escala en t ± 3 como entrada de la etapa 2

- **Idea.** El detalle fino tiene memoria: el aire frío se acumula en los valles durante toda la noche, y las brisas de valle se arman a lo largo de la mañana. La etapa 2 ve la gran escala solo en t.
- **Diagnóstico D5 (minutos, en CPU).** Corran el oráculo lineal con la gran escala verdadera en t, contra la misma en t más t−3 y t+3. Las horas vecinas entran resumidas en 20 componentes principales, para que la versión temporal no pierda por tener tres veces más variables. Comparen el mejor λ de cada versión. Sin memoria real, "t±3" pierde ~0.004 por las variables extra (lo medimos con datos sintéticos), así que solo vale la pena si gana claramente pese a eso.
- **Implementación.** Agreguen ĉ(t−3) y ĉ(t+3) como entradas. El ruido de las tres horas **tiene que estar correlacionado en el tiempo**: usen el mismo z para las tres, o hagan bootstrap del triplete de errores OOF del mismo día. Con ruido independiente, la red promediaría las tres entradas para limpiarlas y confiaría de más, porque el error real de la etapa 1 persiste durante el día.

### 5.2 Memoria de varios días a través del suelo

- **Idea.** El WRF se reinicia cada día, pero la humedad inicial de su suelo sale del GFS, que acumula la lluvia de días y semanas anteriores. Esa humedad cambia el reparto entre calor sensible y latente, y con eso T, RH, la capa límite y las brisas. Sus modelos ven, como mucho, 24 h hacia atrás.
- **Diagnóstico D4.** Calculen la autocorrelación entre días consecutivos de las primeras EOF del residuo medio diario a gran escala, en el OOF del modelo final, **quitando antes la media de cada corte**. Con ~43 pares, |ρ| > 0.3 empieza a ser señal.
- **Si sale señal:** agreguen por FiLM los promedios de 3 y 7 días de la RH del GFS (media del dominio) y el rango diario de T del día anterior.
- **Cuidado:** estas variables se mueven con la estación, igual que el día del año. Solo valen si mejoran en los 3 cortes y sobre todo en el 3, y si la cobertura del test (D6) no muestra extrapolación.

### 5.3 Calibrar la etapa 1 antes de B1

- **Idea.** El stacking convexo no tiene término de escala. Si ĉ sale demasiado suave o demasiado marcado, todo lo que viene después hereda ese error.
- **Diagnóstico.** La pendiente de D2. Si se aleja de 1 en alguna variable u hora (por ejemplo, fuera de 0.95 a 1.05):
  - ajusten `ĉ' = a + b·ĉ` por variable y hora (2 parámetros cada una) en los cortes 1‑2;
  - midan en el 3 el score final, después de pasar por B1 (solo inferencia).

### 5.4 Elegir el ruido por hora sin reentrenar

Si D1 da una ganancia anidada positiva, hay una mejora inmediata y sin entrenamiento: en cada hora y variable, usar la variante de ruido ya entrenada que gane en los cortes 1‑2. Ojo: los pesos por hora del stacking sobreajustaron (−0.0016). Esto solo entra si la ganancia anidada pasa la regla.

---

## 6. Prioridad 3: ideas de bajo valor esperado

Solo si sobra cómputo después de la sección 4.

| Idea | Por qué podría ayudar | Por qué espero poco |
|---|---|---|
| ĉ real del ensamble completo para toda la ventana de entrenamiento | Elimina del todo el doble conteo y el desajuste de forma | Exige reentrenar las U‑Net base por folds semanales; V6 captura la mayor parte por una fracción del costo |
| Etapa 1 no lineal dedicada a escala de bloque | Diversidad justo donde está el 50 a 70 % del error | La lineal dedicada fue 45 % peor que el ensamble promediado; la deriva no está en el GFS |
| RH vía punto de rocío (T y T − Td, con RH por Magnus y la pérdida sobre RH) | RH acotada por construcción; representación más estable para un test más seco | La RH es solo el 17 % de la pérdida; sería un miembro más del ensamble |
| B1 por franja horaria (noche y día) | Física distinta: aire frío nocturno contra brisas diurnas | Divide los datos; el FiLM por hora ya condiciona |
| Factor k por variable además de por hora (k_h × k_v, 12 escalares) | El R² cambia por variable (4.3) | El nivel por variable de V3 ya lo cubre |
| Otros tamaños de bloque | Una pirámide más fina | Solo 5 y 7 dividen a 70 y a 35; los demás necesitan relleno; la red de 21 km ya sumó solo +0.0015 |

---

## 7. Proteger el privado: el cambio de estación

### 7.1 Lo que ya se sabe

- Los cortes bajan de 0.533 a 0.497, pero el público, que es de julio y agosto, da 0.516. La estación seca no parece más difícil para su modelo, probablemente porque es más estable: cielos despejados y un ciclo diurno regular.
- Si el público es una muestra aleatoria de días del test, es un estimador **insesgado** del privado, y el único riesgo es el ruido. Si la partición es por bloques de tiempo, el argumento se debilita. Vale la pena confirmarlo con la organización.
- El público fue consistente con la CV para los cambios grandes (00 UTC, B1). Eso tranquiliza.

### 7.2 Diagnóstico D6, sin etiquetas (código en el Anexo B)

- **Cobertura.** La fracción de valores del GFS del test que cae fuera del rango 0.5 a 99.5 % del train, por hora y variable. La candidata obvia es la RH de las tardes (37 % contra 62 %). Referencia: con ~120 días por hora, aun sin cambio de estación cae fuera entre un 1.5 y un 2 % por azar, porque los cuantiles extremos se estiman con pocos datos.
- **Desacuerdo.** La dispersión entre los miembros del ensamble en el test dividida por la de la CV, por hora y variable. Un cociente mayor que ~1.5 marca una zona de extrapolación.

### 7.3 Qué hacer con D6

- **Actuar solo si las dos alarmas coinciden en la misma hora y variable** (cobertura > 5 % y desacuerdo > 1.5) y las redes se apartan de los modelos lineales siempre en la misma dirección.
- **La acción:** encoger los pesos de esa hora y variable hacia el promedio, como ya hacen con λ = 0.5 en el ensamble liviano. Nada de esto se puede validar, así que debe ser una medida mínima y documentada.
- **No incluir pseudo‑etiquetas en las finales.** Mejoraron el corte 3 y empeoraron el 2, que es la señal típica de algo que no se puede validar.

---

## 8. Las dos finales y la reproducibilidad

### 8.1 Recomendación

**liviano_b1 + 23 libre iterado**, con la condición de 8.3.

- La del producto (liviano_b1) es obligatoria por regla.
- Kaggle se queda con la mejor de las dos en el privado. La segunda debe ser buena **y equivocarse de otra forma**. La segunda mejor CV (0.5123) comparte la base liviana con la del producto, así que aportaría muy poco. La 23 libre tiene otra base y es la mejor en los 10 días de la estación correcta.

### 8.2 Cuánto vale tener dos finales distintas

Si D = A − B es la diferencia en el privado, con media m y desvío s, quedarse con el máximo suma, frente a la mejor sola:

```
ganancia = s · φ(m/s) − |m| · Φ(−|m|/s)
```

- Ejemplo con m = 0.0006 y s = 0.0015: +0.0003.
- Con dos finales casi idénticas (s = 0.0003, m = 0.0008): ~0.
- s se estima con el desvío de la diferencia diaria en el OOF dividido por √23. La función `valor_de_dos_finales` está en el Anexo B.

### 8.3 Condición: reproducibilidad

La organización puede pedirles que reproduzcan la final desde el repo.
- Si la 23 libre depende de predicciones de modelos que no tienen guardados como pesos o scripts, elegirla les suma un **riesgo de descalificación** a cambio de 0.0006 de público, que es ruido.
- Si no queda reproducible antes del congelamiento, elijan como segunda la variante reproducible más distinta de la del producto.

**Checklist:**
- [ ] Pesos de todos los miembros de las dos finales guardados (y fuera del repo si pesan mucho, con un enlace en el README).
- [ ] Un notebook de inferencia que regenere cada CSV exacto desde los pesos.
- [ ] Una prueba en una máquina limpia, con `requirements.txt` y semillas fijas.
- [ ] Los pesos del ensamble guardados con precisión completa y normalizados al combinar (ya les pasó con los 3 decimales y el sesgo de ±0.28 K).
- [ ] Documentado en el README que solo se usó la data oficial.

### 8.4 La regla del producto

La app tiene que correr **exactamente** el ensamble que generó una de las finales. Hoy usa la base liviana sin B1, así que llevar B1 al motor es obligatorio, no una mejora. Cualquier cambio de la sección 4 que entre a la final obliga a actualizar el motor.

### 8.5 Sobre la ventaja

+0.0076 es una diferencia real, pero no segura. En 23 días hay menos ruido que en 10, y los demás equipos pueden encontrar algo parecido a B1 antes del 8 de diciembre.

---

## 9. Lo que no haría

| Opción | Por qué no |
|---|---|
| Sondear el público con envíos desplazados para estimar sesgos | Usa las etiquetas del test por la puerta de atrás, choca con el espíritu de la regla d y solo informa sobre el 30 % de los días |
| Más capacidad, más arquitecturas, más capas físicas de la literatura | Ya se midió: el límite es la información |
| Difusión o GANs | Con RMSE, el óptimo es la media condicional: una muestra generativa agrega varianza que la métrica castiga, y el promedio de muchas vuelve a la regresión |
| Modelos fundacionales o datos externos | Prohibidos por las reglas aclaradas el 25 nov |
| Entrenamiento adversarial de dominio (DANN) | Forzar representaciones invariantes a la estación borra señal física real: el ciclo diurno de julio sí es distinto |
| Pesos del stacking por hora, régimen, altura o píxel | Ya sobreajustaron con ~46 días |
| Pseudo‑etiquetas en las finales | Resultado mixto entre cortes |
| Cambios después del congelamiento sin selección anidada | Con la ventaja actual, lo que más protege el privado es no romper nada |

---

## 10. Protocolo de decisión

Se mantiene la regla del equipo:
1. CV ≥ mejor CV + 0.003;
2. IC 90 % de la diferencia > 0 (bootstrap por días; Diebold‑Mariano como refuerzo);
3. el corte 3 no empeora más de 0.005.

Agregados para esta semana:
- **Selección anidada** para todo lo que se elija entre variantes (k_h, factor por hora, variantes V0 a V6): se elige con los cortes 1‑2 y se mide en el 3.
- **Mirar la ganancia por hora y por corte.** Una mejora que viene de una sola hora o de un solo corte es sospechosa.
- **Para entrar a la mezcla sin envío propio:** aporte ≥ +0.0005 en la mezcla honesta y sin empeorar el corte 3.
- **Máximo 2 envíos públicos** hasta el congelamiento. El público no elige entre variantes parecidas.
- **Todo resultado queda en la bitácora**, también los negativos.

---

## 11. Plan día a día

| Día | Qué | Dónde | Salida |
|---|---|---|---|
| Jue 26 nov | D1 a D5 sobre el OOF; D6 sobre el test | Mac (CPU) | Tabla de diagnósticos en la bitácora y decisión sobre la tanda |
| Vie 27 nov | Tanda V0 a V6 (15 km, 3 semillas × 3 cortes); si D5 da señal, una variante con ĉ(t±3) | Modal | CV de la red sola y aporte en la mezcla |
| Sáb 28 nov | Si hay ganadora: 21 km, 6 semillas, B1 iterado con σ reestimado y k_h anidado | Modal y Mac | Candidata nueva con su CV anidada |
| Dom 29 nov | Decisión con la regla; como mucho 1 envío | Mac | Final 1 definida |
| Lun 30 nov a mié 2 dic | Pesos finales guardados; motor de la app con el ensamble exacto; notebook reproducible; prueba en máquina limpia | Todo el equipo | Repo listo |
| Jue 3 dic | Congelamiento; elegir las 2 finales en Kaggle | | |

**Atajo:** si D1 a D3 no muestran el desajuste, se saltan viernes y sábado y pasan directo al producto.

---

## Anexo A. Derivaciones

Por celda, variable y hora, supongamos `c ~ N(μ, σ²_c)`.

**A.1 Posterior bajo ruido clásico.** Con `x = c + n` y `n ~ N(0, σ²_n)`:

```
c | x ~ N( μ + λ(x − μ),  λ σ²_n ),    λ = σ²_c / (σ²_c + σ²_n)
```

Una red entrenada así aprende `g(x) = E[f(c) | x] = ∫ f(c) N(c; μ + λ(x − μ), λσ²_n) dc`.

**A.2 Lo que pide el test.** Si la etapa 1 está calibrada, `c | ĉ ~ N(ĉ, σ²_e)` y lo óptimo es `E[f(c) | ĉ] = ∫ f(c) N(c; ĉ, σ²_e) dc`. Para que g(ĉ) coincida hacen falta las dos condiciones de 4.3: λ = 1 para la media y λσ²_n = σ²_e para la dispersión. De la segunda sale `σ²_n = σ²_e σ²_c / (σ²_c − σ²_e) = σ²_e / R²`. Son incompatibles salvo con σ_e = 0.

**A.3 La simulación de Berkson.** Definimos `x = μ + λ_B (c − μ) + √(λ_B) · s · z`, con `z ~ N(0, 1)` independiente y `λ_B = 1 − s² / σ²_c`. Entonces:

```
Cov(c, x) = λ_B σ²_c
Var(x)    = λ_B² σ²_c + λ_B s² = λ_B (λ_B σ²_c + s²) = λ_B (σ²_c − s² + s²) = λ_B σ²_c
E[c | x]  = μ + (Cov/Var)(x − μ) = x
Var(c | x) = σ²_c − Cov² / Var = σ²_c (1 − λ_B) = s²
```

Con s = σ_e, λ_B = R² y Var(x) = R² σ²_c = Var(ĉ): coinciden la media, la dispersión de la posterior y la varianza de la entrada.

**A.4 El nivel como entrada.** Si se entrena con s variable y se le pasa s a la red, la red aprende la familia `E[f(c) | x, s]`. En el test se elige s = σ_e(hora), o k_h·σ_e si se ajusta. Un solo entrenamiento cubre todas las horas, incluidas las 00 UTC con s ≈ 0.

**A.5 El doble conteo.** En el entrenamiento, x y el GFS son condicionalmente independientes dado c, así que la red combina sus precisiones: `1/Var(c | x, g) = 1/Var(c | g) + 1/s²`. En el test, ĉ es función de g, y la información de x ya está en g. Si la red sacara del GFS lo mismo que el ensamble, x sobraría por completo y lo correcto sería s → ∞. Como la red extrae menos que el ensamble, x sí aporta, pero la red le da más crédito del que merece. Con ruido 2×, la varianza posterior que la red supone es `(1/σ²_e + 1/(4σ²_e))⁻¹ = 0.8 σ²_e`, un 20 % más confiada de lo que debería. Entrenar con un ĉ real (función del GFS) elimina el problema.

**A.6 El valor de dos finales.** Con D = A − B ~ N(m, s²), `E[max(A, B)] − max(E[A], E[B]) = s φ(m/s) − |m| Φ(−|m|/s)`.

---

## Anexo B. Código de los diagnósticos

Convenciones del repo: `y` y `p` son `(N, 70, 35, 4)` en unidades originales, con el orden RH, T, U, V y la fila 0 al sur. `times` son textos `'YYYYMMDDHH'` en UTC. `corte` vale 1, 2 o 3 para cada hora del OOF. Qué `p` usar en cada caso:

| Diagnóstico | `p` |
|---|---|
| D1 | OOF de la **red B1 sola**, una por factor de ruido |
| D2 y D3 | OOF de la **mezcla antes de B1** (la etapa 1 que alimenta a B1) |
| D4 | OOF del **modelo final**, después de B1 |
| D5 | No usa predicciones: usa `Y` y `times` de todo el train |
| D6 | GFS del train y del test; predicciones de los miembros en la CV y en el test |

```python
"""diagnosticos_b1.py: diagnósticos D1 a D6 del plan de mejora de la métrica."""
from math import erf, exp, pi, sqrt

import numpy as np

DEN = np.array([25.360, 2.0652, 2.6776, 2.0876])
VARS = ["RH", "T", "U", "V"]
HORAS_EVAL = [0, 3, 6, 9, 12, 15, 18, 21]
CORTES = {1: ("20240516", "20240531"), 2: ("20240601", "20240615"), 3: ("20240616", "20240630")}


# ---------- utilidades ----------
def hora_utc(times):
    return np.array([int(t[-2:]) for t in times])


def dia(times):
    return np.array([t[:8] for t in times])


def horas_absolutas(times):
    t = np.array([f"{s[:4]}-{s[4:6]}-{s[6:8]}T{s[8:10]}" for s in times], dtype="datetime64[h]")
    return (t - np.datetime64("1970-01-01T00", "h")).astype(np.int64)


def score(y, p):
    """Métrica oficial. Devuelve (score, RMSE/c por variable)."""
    e = np.sqrt(((p - y) ** 2).mean(axis=(0, 1, 2), dtype=np.float64)) / DEN
    return 1 - e.mean(), e


def bloques(a, b=5):
    """Promedio en bloques b x b: (N, 70, 35, 4) -> (N, 70/b, 35/b, 4). b = 5 (15 km) o 7 (21 km)."""
    n, H, W, k = a.shape
    return a.reshape(n, H // b, b, W // b, b, k).mean(axis=(2, 4), dtype=np.float64)


# ---------- D1: ¿el ruido óptimo cambia con la hora y la variable? ----------
def d1_tabla(y, preds, times):
    """preds: {factor: OOF (N, 70, 35, 4) de la red B1 sola entrenada con ese factor}.
    Devuelve (factores, tabla[hora, variable, factor] con RMSE/c, óptimo[hora, variable])."""
    h = hora_utc(times)
    fs = sorted(preds)
    tabla = np.zeros((len(HORAS_EVAL), 4, len(fs)))
    for j, f in enumerate(fs):
        for i, hh in enumerate(HORAS_EVAL):
            m = h == hh
            d = preds[f][m] - y[m]
            tabla[i, :, j] = np.sqrt((d ** 2).mean(axis=(0, 1, 2), dtype=np.float64)) / DEN
    return fs, tabla, np.array(fs)[tabla.argmin(axis=2)]


def d1_anidado(y, preds, times, corte, f_ref=2.0):
    """Elige el factor por hora y variable con los cortes 1-2 y lo mide en el corte 3.
    Devuelve (score del corte 3 con f_ref, score del corte 3 con la elección, elección)."""
    h = hora_utc(times)
    fs = sorted(preds)
    sel, ev = np.isin(corte, [1, 2]), corte == 3
    h3 = h[ev]
    p3 = preds[f_ref][ev].copy()
    eleccion = {}
    for hh in HORAS_EVAL:
        m = sel & (h == hh)
        for k in range(4):
            mse = [((preds[f][m][..., k] - y[m][..., k]) ** 2).mean() for f in fs]
            mejor = fs[int(np.argmin(mse))]
            eleccion[(hh, VARS[k])] = mejor
            p3[h3 == hh, ..., k] = preds[mejor][ev][h3 == hh][..., k]
    return score(y[ev], preds[f_ref][ev])[0], score(y[ev], p3)[0], eleccion


# ---------- D2: ¿error clásico o de Berkson? ----------
def d2_berkson(y, p, times, b=5):
    """Compara la gran escala verdadera c con la de la etapa 1 (ĉ = bloques de p).
    Por hora y variable:
      pendiente: regresión de c sobre ĉ (≈ 1 si la etapa 1 está calibrada)
      cociente : Var(ĉ)/Var(c) (≈ R² si el error es de Berkson; ≥ 1 si fuera clásico)
      r2       : 1 - MSE/Var(c) de la gran escala
    Las varianzas son de anomalías respecto a la media de cada celda a esa hora."""
    c, ch, h = bloques(y, b), bloques(p, b), hora_utc(times)
    filas = []
    for hh in HORAS_EVAL:
        m = h == hh
        ca = c[m] - c[m].mean(axis=0)
        cha = ch[m] - ch[m].mean(axis=0)
        for k in range(4):
            a, z = cha[..., k].ravel(), ca[..., k].ravel()
            vc = (z * z).sum()
            filas.append(dict(
                hora=hh, var=VARS[k],
                pendiente=(a * z).sum() / (a * a).sum(),
                cociente=(a * a).sum() / vc,
                r2=1 - ((c[m][..., k] - ch[m][..., k]) ** 2).sum() / vc,
            ))
    return filas


# ---------- D3: ¿qué tan correlacionado está el error de la etapa 1? ----------
def d3_estructura(y, p, times, b=5):
    """n_eff = (Σλ)²/Σλ² de la covarianza espacial del error a gran escala, por variable.
    Si n_eff es mucho menor que n_eff_iid, el ruido iid no imita al error real.
    n_eff_iid = celdas / (1 + celdas / n) es la cota de lo que daría un error iid con este tamaño
    de muestra (con ~370 horas y 98 celdas, ~77, no 98; con autocorrelación temporal, algo menos).
    También devuelve la correlación entre variables del error medio del dominio."""
    e, h = bloques(y, b) - bloques(p, b), hora_utc(times)
    e = np.concatenate([e[h == hh] - e[h == hh].mean(axis=0) for hh in HORAS_EVAL])
    n, hb, wb, _ = e.shape
    out = {}
    for k in range(4):
        E = e[..., k].reshape(n, hb * wb)
        E = E / (E.std(axis=0, keepdims=True) + 1e-12)
        lam = np.clip(np.linalg.eigvalsh(np.cov(E, rowvar=False)), 0, None)
        out[VARS[k]] = dict(celdas=hb * wb, n_eff=float(lam.sum() ** 2 / (lam ** 2).sum()),
                            n_eff_iid=hb * wb / (1 + hb * wb / n),
                            var_eof1=float(lam.max() / lam.sum()))
    out["corr_entre_variables"] = np.corrcoef(e.mean(axis=(1, 2)), rowvar=False)
    return out


# ---------- D4: ¿el residuo diario tiene memoria de un día a otro? ----------
def d4_memoria(y, p, times, corte, b=5, n_eof=3):
    """Autocorrelación entre días consecutivos de las primeras EOF del residuo medio diario
    a gran escala. Se quita la media de cada corte: si no, la diferencia de sesgo entre
    cortes fabrica autocorrelación. Con ~43 pares, |rho| > 0.3 empieza a ser señal."""
    r = bloques(y - p, b)
    d = dia(times)
    dias = np.unique(d)
    R = np.stack([r[d == x].mean(axis=0) for x in dias]).reshape(len(dias), -1)
    c_dia = np.array([corte[d == x][0] for x in dias])
    for k in np.unique(c_dia):
        R[c_dia == k] -= R[c_dia == k].mean(axis=0)
    R = R / (R.std(axis=0) + 1e-12)
    U, S, _ = np.linalg.svd(R, full_matrices=False)
    pcs = U[:, :n_eof] * S[:n_eof]
    f = np.array([f"{x[:4]}-{x[4:6]}-{x[6:]}" for x in dias], dtype="datetime64[D]")
    i = np.where((np.diff(f) == np.timedelta64(1, "D")) & (c_dia[1:] == c_dia[:-1]))[0]
    rho = [float(np.corrcoef(pcs[i, j], pcs[i + 1, j])[0, 1]) for j in range(n_eof)]
    return dict(rho=rho, pares=int(len(i)), var_explicada=(S[:n_eof] ** 2 / (S ** 2).sum()).tolist())


# ---------- D5: oráculo temporal de B1 ----------
def d5_oraculo_temporal(Y, times, b=5, lams=(10.0, 100.0, 1000.0), n_pc=20):
    """Oráculo lineal: Y(t) a partir de la gran escala VERDADERA en t, o además en t-3 y t+3.
    Las horas vecinas entran resumidas en n_pc componentes principales (ajustadas solo con el
    train de cada corte) para no comparar 1,200 variables contra 416 y castigar a 't±3' por
    sobreajuste. Y: (N, 70, 35, 4) de todo el train. Valida en los 3 cortes, solo en las horas
    evaluadas. Comparen el MEJOR λ de cada versión. Sin memoria real, 't±3' pierde ~0.004 por
    las variables extra (medido con datos sintéticos); si gana pese a eso, conviene dar ĉ(t±3)
    a la etapa 2 (sección 5.1)."""
    times = np.asarray(times)
    H = horas_absolutas(times)
    pos = {int(x): i for i, x in enumerate(H)}
    C = bloques(Y, b).reshape(len(Y), -1)
    idx = np.array([i for i, x in enumerate(H) if int(x) - 3 in pos and int(x) + 3 in pos])
    im = np.array([pos[int(H[i]) - 3] for i in idx])
    ip = np.array([pos[int(H[i]) + 3] for i in idx])
    hora = (H[idx] % 24).astype(int)
    dias = dia(times[idx])
    base = np.hstack([C[idx], np.eye(24)[hora]])
    Yf = Y[idx].reshape(len(idx), -1).astype(np.float64)
    forma = (-1,) + Y.shape[1:]
    res = {}
    for nombre in ("t", "t±3"):
        for lam in lams:
            ys, ps = [], []
            for ini, fin in CORTES.values():
                tr = dias < ini
                va = (dias >= ini) & (dias <= fin) & np.isin(hora, HORAS_EVAL)
                X = base
                if nombre == "t±3":
                    m0 = C[idx][tr].mean(0)
                    V = np.linalg.svd(C[idx][tr] - m0, full_matrices=False)[2][:n_pc].T
                    X = np.hstack([base, (C[im] - m0) @ V, (C[ip] - m0) @ V])
                mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
                A, B = (X[tr] - mu) / sd, (X[va] - mu) / sd
                ym = Yf[tr].mean(0)
                W = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ (Yf[tr] - ym))
                ps.append(B @ W + ym)
                ys.append(Yf[va])
            res[(nombre, lam)] = float(score(np.concatenate(ys).reshape(forma),
                                             np.concatenate(ps).reshape(forma))[0])
    return res


# ---------- D6: cambio de estación, sin etiquetas ----------
def d6_cobertura(X_train, X_test, t_train, t_test, q=(0.005, 0.995)):
    """Fracción de valores del GFS del test fuera del rango [q0, q1] del train,
    por celda y variable a la misma hora. X: (N, 17, 13, 4). Devuelve (8 horas, 4 variables)."""
    htr, hte = hora_utc(t_train), hora_utc(t_test)
    out = np.zeros((len(HORAS_EVAL), 4))
    for i, hh in enumerate(HORAS_EVAL):
        a, b = X_train[htr == hh], X_test[hte == hh]
        lo, hi = np.quantile(a, q[0], axis=0), np.quantile(a, q[1], axis=0)
        out[i] = ((b < lo) | (b > hi)).mean(axis=(0, 1, 2))
    return out


def d6_desacuerdo(miembros_cv, miembros_test, t_cv, t_test):
    """Dispersión entre miembros (RMS respecto a su promedio) en el test dividida por la de la CV,
    por hora y variable. miembros_*: listas de (N, 70, 35, 4) de los mismos modelos y en el mismo orden."""
    def dispersion(ms, t):
        M = np.stack(ms)                                   # (miembros, N, 70, 35, 4)
        Dv = M - M.mean(0, keepdims=True)
        h = hora_utc(t)
        return np.array([[np.sqrt((Dv[:, h == hh][..., k] ** 2).mean()) for k in range(4)]
                         for hh in HORAS_EVAL])
    return dispersion(miembros_test, t_test) / dispersion(miembros_cv, t_cv)


# ---------- Finales: cuánto vale tener dos distintas ----------
def valor_de_dos_finales(m, s):
    """m: diferencia esperada A - B en el privado; s: su desvío.
    Devuelve cuánto suma, en esperanza, quedarse con la mejor de las dos frente a la mejor sola."""
    if s <= 0:
        return 0.0
    z = abs(m) / s
    phi = exp(-z * z / 2) / sqrt(2 * pi)
    Phi_neg = 0.5 * (1 - erf(z / sqrt(2)))
    return s * phi - abs(m) * Phi_neg


def desvio_privado(y, pa, pb, times, dias_privado=23):
    """Estima (m, s) para valor_de_dos_finales con las diferencias diarias del OOF."""
    d = dia(times)
    dif = np.array([score(y[d == x], pa[d == x])[0] - score(y[d == x], pb[d == x])[0]
                    for x in np.unique(d)])
    return float(dif.mean()), float(dif.std(ddof=1) / np.sqrt(dias_privado))
```

---

## Anexo C. Código de la corrección de B1

```python
"""berkson_b1.py: entradas de Berkson con nivel de ruido como entrada, para la etapa 2 de B1.
Todo en la grilla de bloques: (·, hb, wb, 4), con hb x wb = 14 x 7 (15 km) o 10 x 5 (21 km)."""
import numpy as np

DEN = np.array([25.360, 2.0652, 2.6776, 2.0876])
HORAS_EVAL = [0, 3, 6, 9, 12, 15, 18, 21]


def sig_por_hora(sig_eval):
    """(8, hb, wb, 4) en 00, 03, ..., 21 UTC -> (24, hb, wb, 4).
    01 y 02 se interpolan entre 00 y 03; 22 y 23 copian a las 21, porque el error no
    vuelve a bajar hasta el reinicio de las 00 UTC."""
    out = np.empty((24,) + sig_eval.shape[1:])
    for i, h in enumerate(HORAS_EVAL):
        out[h] = sig_eval[i]
        if h < 21:
            for d in (1, 2):
                out[h + d] = sig_eval[i] + d / 3 * (sig_eval[i + 1] - sig_eval[i])
    out[22] = out[23] = sig_eval[-1]
    return out


def estadisticos(c_train, hora_train, e_oof, hora_oof):
    """mu y var_c por hora, de la gran escala verdadera del train del corte.
    sig_e por hora: RMS del error OOF (c - ĉ) de los OTROS cortes, en las horas evaluadas."""
    mu = np.stack([c_train[hora_train == h].mean(0) for h in range(24)])
    var_c = np.stack([c_train[hora_train == h].var(0) for h in range(24)])
    sig_eval = np.stack([np.sqrt((e_oof[hora_oof == h] ** 2).mean(0)) for h in HORAS_EVAL])
    return mu, var_c, sig_por_hora(sig_eval)


def pool_bootstrap(e_oof, hora_oof):
    """Campos de error OOF centrados y estandarizados por hora y celda, para usar como z.
    Conservan la correlación espacial y entre variables del error real."""
    Z = np.empty(e_oof.shape)
    for h in HORAS_EVAL:
        m = hora_oof == h
        Z[m] = (e_oof[m] - e_oof[m].mean(0)) / (e_oof[m].std(0) + 1e-12)
    return Z


class CorruptorBerkson:
    """Genera la entrada de la etapa 2 a partir de la gran escala verdadera c.
    mu, var_c, sig_e: (24, hb, wb, 4). Z: opcional, (M, hb, wb, 4) para el bootstrap."""

    def __init__(self, mu, var_c, sig_e, Z=None, k_max=2.5, tope=0.95, seed=0):
        self.mu, self.var_c, self.sig_e, self.Z = mu, var_c, sig_e, Z
        self.k_max, self.tope = k_max, tope
        self.rng = np.random.default_rng(seed)

    def __call__(self, c, hora, k=None):
        """c: (B, hb, wb, 4); hora: (B,) enteros de 0 a 23; k: None (aleatorio) o un número.
        Devuelve (x, nivel), ambos (B, hb, wb, 4). 'nivel' es el canal extra (de 0 a ~0.97)."""
        B = len(c)
        mu, var_c, sig = self.mu[hora], self.var_c[hora], self.sig_e[hora]
        if k is None:
            k = self.rng.uniform(0, self.k_max, size=(B, 1, 1, 1))
        s2 = np.minimum((k * sig) ** 2, self.tope * var_c)
        lam = 1 - s2 / var_c
        if self.Z is None:
            z = self.rng.standard_normal(c.shape)
        else:
            z = self.Z[self.rng.integers(0, len(self.Z), B)] * self.rng.choice([-1, 1], size=(B, 1, 1, 1))
        x = mu + lam * (c - mu) + np.sqrt(lam * s2) * z
        return x, np.sqrt(s2 / var_c)


def nivel_inferencia(hora, var_c, sig_e, k_h, tope=0.95):
    """Canal de nivel para el test. La entrada es ĉ sin tocar; k_h es un vector de 24 valores."""
    k = np.asarray(k_h, dtype=float)[hora].reshape(-1, 1, 1, 1)
    s2 = np.minimum((k * sig_e[hora]) ** 2, tope * var_c[hora])
    return np.sqrt(s2 / var_c[hora])


def elegir_k_por_hora(y, predecir, hora, corte, grilla=(0.5, 0.75, 1.0, 1.25, 1.5, 2.0)):
    """Selección anidada de k_h, solo con inferencia. predecir(k_h) devuelve el OOF (N, 70, 35, 4)
    de B1 con ese vector de 24 valores. Elige por hora con los cortes 1-2, ponderando cada variable
    por el gradiente de la métrica (1 / (c_k · RMSE_k)), y reporta el corte 3 contra k = 1."""
    sel, ev = np.isin(corte, [1, 2]), corte == 3
    preds = {g: predecir(np.full(24, g)) for g in grilla}
    ref = preds[1.0]
    w = 1 / (DEN * np.sqrt(((ref[sel] - y[sel]) ** 2).mean(axis=(0, 1, 2))))
    k_h = np.ones(24)
    for hh in HORAS_EVAL:
        m = sel & (hora == hh)
        costo = [((preds[g][m] - y[m]) ** 2).mean(axis=(0, 1, 2)) @ w for g in grilla]
        k_h[hh] = grilla[int(np.argmin(costo))]
    p3 = ref[ev].copy()
    h3 = hora[ev]
    for hh in HORAS_EVAL:
        p3[h3 == hh] = preds[k_h[hh]][ev][h3 == hh]

    def sc(p):
        e = np.sqrt(((p - y[ev]) ** 2).mean(axis=(0, 1, 2))) / DEN
        return 1 - e.mean()

    return k_h, sc(ref[ev]), sc(p3)
```

**Cómo enchufarlo en `scripts/run_b1.py`** (esquema):

```python
# Hoy:
x = c + factor * sig_celda_var * rng.standard_normal(c.shape)
entrada = concat(interp_3km(estandarizar(x)), dem, dem_rel, lat, lon, gfs_tm3, gfs_t, gfs_tp3)

# V1 (clásico por hora):
x = c + 2.0 * sig_e[hora] * rng.standard_normal(c.shape)

# V2 (Berkson, k = 1, sin canal de nivel):
x, _ = corruptor(c, hora, k=1.0)

# V3 a V5 (con canal de nivel: 4 canales más en la primera capa):
x, nivel = corruptor(c, hora)
entrada = concat(interp_3km(estandarizar(x)), interp_3km(nivel), dem, ...)

# V6: en cada batch, la mitad de las muestras usa (c simulada, nivel) como en V3 y la otra mitad
# (ĉ_barato OOF, nivel_inferencia(hora, var_c, sig_barato, k_h=np.ones(24))).

# Inferencia (test y OOF): la entrada es ĉ del ensamble y el nivel sale de nivel_inferencia(...)
```

Notas:
- `estandarizar` usa la misma media y desvío de c que hoy, para que x y ĉ queden en la misma escala.
- Si se agrega ĉ(t±3) (sección 5.1), las tres horas deben usar **el mismo z**, o un bootstrap del triplete de errores del mismo día.
- En V6, el σ del ĉ barato se estima con su propio OOF, igual que en `estadisticos`.

---

## Anexo D. Referencias

- Carroll, R. J., Ruppert, D., Stefanski, L. A. y Crainiceanu, C. M. (2006). *Measurement Error in Nonlinear Models: A Modern Perspective* (2.ª ed.). Chapman & Hall/CRC. Error clásico, error de Berkson, dilución de la regresión y calibración de la regresión.
- Klein, W. H., Lewis, B. M. y Enger, I. (1959). Objective prediction of five‑day mean temperatures during winter. *Journal of Meteorology*, 16. El origen del *perfect prognosis*.
- Maraun, D. y Widmann, M. (2018). *Statistical Downscaling and Bias Correction for Climate Research*. Cambridge University Press. *Perfect prognosis* contra MOS en el downscaling.
- Ho, J., Saharia, C., Chan, W., Fleet, D. J., Norouzi, M. y Salimans, T. (2022). Cascaded Diffusion Models for High Fidelity Image Generation. *JMLR*, 23. Aumentación de condicionamiento con el nivel de ruido como entrada del superresolutor.
- Saharia, C. et al. (2022). Photorealistic Text‑to‑Image Diffusion Models with Deep Language Understanding (Imagen). *NeurIPS*. Aumentación de ruido en la cascada, con el nivel ajustado en la inferencia.
- Zhang, K., Zuo, W. y Zhang, L. (2018). FFDNet: Toward a Fast and Flexible Solution for CNN‑Based Image Denoising. *IEEE Transactions on Image Processing*, 27(9). Mapa de nivel de ruido como entrada de la red.
- Bengio, S., Vinyals, O., Jaitly, N. y Shazeer, N. (2015). Scheduled Sampling for Sequence Prediction with Recurrent Neural Networks. *NeurIPS*. El *exposure bias*: entrenar con entradas verdaderas y predecir con entradas estimadas.
- Rasp, S. y Lerch, S. (2018). Neural Networks for Postprocessing Ensemble Weather Forecasts. *Monthly Weather Review*, 146(11). Embeddings por estación (ya probado).
