# Propuesta para una mejora significativa de la métrica
**Equipo SciTeX · Hackathon IA PUCP 2026 · Downscaling GFS → WRF (3 km) en la Cordillera Blanca**
**Fecha:** 26 de noviembre de 2026, noche (Lima)
**Punto de partida:** `RESPUESTA_EXPERTOS_26NOV.md` (A': CV 0.5179, público 0.51938)

---

## Índice

0. Resumen
1. Dónde queda margen, con nuestros propios números
2. La estrategia en una página
3. Fase 0: diagnósticos y verificaciones (CPU, US$0)
4. Línea 1: etapa 1 v2 (información nueva y objetivo alineado)
5. Línea 2: pipeline honesto con cross-fitting (B1 sobre la gran escala predicha real)
6. Línea 3: ajustes baratos de la mezcla
7. Plan B: trayectoria diaria
8. Lo que no haría
9. Protocolo de evaluación y de subida
10. Cronograma, compuertas, presupuesto y reparto
11. Integración al producto y reproducibilidad
12. Riesgos para el privado
13. Valor esperado
- Anexo A. Cuentas de sensibilidad
- Anexo B. Código de referencia
- Anexo C. Checklist por fase

---

## 0. Resumen

- **Meta:** +0.005 de CV sobre A' (≈ +0.004 en el público). **Mínimo para subir:** la regla actual (+0.003 con IC 90 % > 0 y el corte 3 sin empeorar más de 0.005).
- **Hallazgo que ordena todo:** con el Anexo A.3 se puede calcular que **el error fino de A' ya está en el piso del oráculo** (score "solo fino" 0.676 contra el oráculo de 0.675). Todo el margen que queda, unos 0.158 de score, está en la **gran escala**.
- **Regla de tamaño:** cada 1 % de reducción del MSE de gran escala en las cuatro variables vale **+0.0013** de score. Para +0.003 hace falta bajar ~2.3 %; para +0.005, ~3.8 %; para +0.01, ~7.6 %. A' bajó el equivalente a ~2.5 %.
- **La transferencia del 44 % tiene explicación:** la gran escala de la final mejoró +0.0044 en la grilla gruesa (0.6406 → 0.6450), contra +0.0116 de L̂. Más de la mitad de lo que aprendió la red de etapa 1 ya estaba en la mezcla por otras piezas. **Conclusión: lo que más rinde es información que la mezcla todavía no tiene**, no procesar mejor la misma ventana del GFS.
- **Tres líneas, en este orden:**
  1. **Etapa 1 v2:** canales de memoria de varios días (si el diagnóstico los respalda), objetivos horarios auxiliares (si el train trae WRF horario), pérdida alineada con la métrica final y ensamble de configuraciones.
  2. **Pipeline honesto:** cross-fitting de la etapa 1 sobre todos los días de entrenamiento y **B1 entrenado sobre la gran escala predicha honesta**, no sobre verdad + ruido. Resuelve de raíz el problema que intentaron con ruido, Berkson y FFDNet.
  3. **Ajustes baratos de la mezcla:** α por hora y stacking por escala revisitado con las piezas nuevas.
- **Probabilidad subjetiva** de que el paquete pase la regla: **35–50 %**. Rango esperado: +0.002 a +0.007. Ninguna línea sola tiene más de ~30 %.
- **Costo:** ≤ US$10 antes del 30 nov; el crédito de diciembre (US$30) queda para semillas e integración.
- **Compuerta final:** si nada pasa la regla el **lunes 30 nov**, se congela A' ese mismo día y el tiempo va al producto.

> **Corrección a mi respuesta anterior.** Sugerí reconciliar la gran escala de la final hacia L̂. Con el Anexo A.3, la gran escala de la final ya está en ≈ 0.645, mejor que L̂ (0.6394). La reconciliación pura probablemente empeora. Queda solo como chequeo por hora (sección 3.4).

---

## 1. Dónde queda margen, con nuestros propios números

### 1.1 El error fino ya está en el piso

Con el MSE de gran escala (L) y fino (F) del Anexo A.3 (bloques de 15 km) y los denominadores c_k, se puede calcular el score de cada componente por separado:

| | RH | T | U | V | Score |
|---|---|---|---|---|---|
| √L/c, final-2 | 0.2830 | 0.2834 | 0.3986 | 0.4726 | 0.6406 |
| √L/c, A' | 0.2748 | 0.2795 | 0.3963 | 0.4695 | **0.6450** |
| √F/c, final-2 | 0.1794 | 0.2551 | 0.4037 | 0.4664 | 0.6739 |
| √F/c, A' | 0.1786 | 0.2517 | 0.4019 | 0.4636 | **0.6760** |

El oráculo (B1 lineal con la gran escala verdadera) da **0.675**. Con la gran escala verdadera, el error que queda es casi solo fino. Nuestro error fino ya está en ese nivel (0.676). Por lo tanto:

- **Con la familia B1 actual, el detalle fino no tiene más margen.** Esto explica por qué 61 variantes de B1 y las capas físicas aportaron ≈ 0.
- Si la gran escala fuera perfecta, el score llegaría a ~0.676. Hoy estamos en 0.518. **Toda la brecha de ~0.158 está en la gran escala.**
- Matiz: A' también bajó el MSE fino entre 0.8 y 2.6 %, porque una gran escala mejor ayuda a B1 a ubicar el detalle. El fino mejora solo como efecto de la gran escala.

### 1.2 Cuánto vale reducir el MSE de gran escala

Con score S = 1 − ¼·Σ_k √(L_k + F_k)/c_k, una reducción relativa x_k del MSE de gran escala de la variable k da:

**ΔS ≈ Σ_k (r_k · f_k / 8) · x_k**

Aquí r_k es el RMSE/c final de A' y f_k = L_k/(L_k + F_k) es la fracción de gran escala.

| | RH | T | U | V | Las cuatro |
|---|---|---|---|---|---|
| r_k (A') | 0.3278 | 0.3762 | 0.5644 | 0.6598 | |
| f_k (A') | 0.703 | 0.552 | 0.493 | 0.506 | |
| **ΔS por 10 % menos de MSE de gran escala** | +0.0029 | +0.0026 | +0.0035 | +0.0042 | **+0.0131** |

**La fórmula se verifica con A'.** Con las reducciones medidas (gran escala −5.7 / −2.7 / −1.1 / −1.3 %; fino −0.8 / −2.6 / −0.9 / −1.2 %), predice **+0.0047**. Lo medido fue **+0.0048**.

**Metas en términos de MSE de gran escala** (reducción pareja en las cuatro variables):

| Meta de ΔS | Reducción necesaria | Comparación |
|---|---|---|
| +0.003 (regla) | 2.3 % | A' logró el equivalente a ~2.5 % |
| +0.005 (meta) | 3.8 % | 1.5 veces A' |
| +0.010 | 7.6 % | 3 veces A'; solo con información realmente nueva |

U y V pesan más por cada punto porcentual, pero son las más difíciles. RH es la más predecible (R² 0.7–0.8) y fue la que más bajó con A'.

### 1.3 Por qué la transferencia fue del 44 % y qué implica

- L̂ (la gran escala que recibe B1) mejoró **+0.0116** en la grilla gruesa: 0.6278 → 0.6394.
- La gran escala **de la final** (medias de bloque de la predicción final) mejoró solo **+0.0044**: 0.6406 → 0.6450.
- La final ya era mejor que su propia entrada: 0.6406 contra 0.6278. La mezcla aporta gran escala por otros caminos: la pieza base, las U-Nets de B1 que ven el GFS en t−3, t y t+3, y el modelo de las 00 UTC.
- Cuando L̂ mejoró, **una parte de lo aprendido coincidía con lo que la mezcla ya sabía**. Solo ~38 % era nuevo para la final.

**Implicaciones:**
1. **Los candidatos se miden por la gran escala de la final** (o por el proxy de la sección 3.5), no por L̂ sola.
2. **Lo que más rinde es información que la mezcla no tiene** (memoria de días anteriores, más objetivos por día). Procesar mejor la misma ventana del GFS ya choca con información repetida. Esto es coherente con la búsqueda: el ancho, la profundidad y las horas del GFS importaron poco.
3. Advertencia: los 0.6406 / 0.6450 incluyen las 00 UTC, donde la final usa el modelo de arranque. La comparación por hora con L̂ está en la sección 3.4.

### 1.4 Qué información queda disponible

Las reglas permiten solo la data oficial: las 4 variables de superficie del GFS (RH, T, U, V) en 17×13 y el WRF del train. No se puede usar viento en altura, ERA5 ni otras variables del GFS. Dentro de eso quedan tres fuentes sin explotar:

| Fuente | Qué aporta | Estado |
|---|---|---|
| **Historia de varios días del GFS** | Indicador de humedad del suelo y nubosidad persistente, que el WRF hereda al arrancar | No usada: la red ve de t−12 a t+6 y las 00 UTC del día |
| **WRF horario en el train** (si existe) | Triplica la supervisión de una red que está limitada por datos (lo que más importó en la búsqueda fue la regularización) | Desconocido: verificar |
| **Errores honestos de la etapa 1 en todos los días de train** | Enseña a B1 cuánto confiar en ĉ, según hora, variable y lugar, con la estructura de error real | No usada: hoy solo hay OOF honesto en mayo y junio (~350 filas) |

---

## 2. La estrategia en una página

```
Fase 0 (vie 27, CPU)        Diagnósticos + proxy + ajustes de mezcla
        │                   └─ compuerta M (memoria) y compuerta H (WRF horario)
        ▼
Cross-fitting de la etapa 1 actual (vie 27 noche, GPU ~US$2–3)
        │  └─ da residuos honestos en TODOS los días de train
        ▼
Línea 1: etapa 1 v2 (sáb 28)              Línea 2: B1 honesto (dom 29)
  memoria (si M) · horario (si H)            B1 lineal sobre ĉ_OOF (CPU)
  pérdida alineada · sin 00 UTC              U-Nets r2 / r2_b7 sobre ĉ_OOF
  multi-desplazamiento · ensamble            se agregan a la mezcla como piezas nuevas
        │                                           │
        └────────────────────┬──────────────────────┘
                             ▼
             Paquete completo (lun 30) → regla → ¿subir?
                             │
           pasa ─────────────┴───────────── no pasa
             ▼                                   ▼
  dic 1–2: semillas, rearmado,           congelar A' el 30 nov
  app, heladas, estaciones               y pasar al producto
             ▼
  congelar el jue 3 dic
```

**Principios:**
- Cada experimento se descarta o se promueve con números honestos, nunca con el público.
- Lo barato (CPU) va antes que lo caro (GPU). Lo que informa varias decisiones (el cross-fitting) va primero.
- Las piezas nuevas **se agregan** a la mezcla como candidatas; no reemplazan a las de A'. Si no aportan, la mezcla convexa honesta les da peso ~0 y volvemos a A'.

---

## 3. Fase 0: diagnósticos y verificaciones (CPU, US$0)

Todo esto corre sobre el OOF honesto de A' (351 horas, 44 días, 3 cortes) y sobre los insumos que ya existen. Debería caber en un día.

### 3.1 Inventario de datos (bloquea decisiones)

| Pregunta | Por qué importa | Cómo verificar |
|---|---|---|
| ¿El WRF del train trae **todas las horas** o solo las 8 puntuadas? | Si es horario, la línea 1b es viable | Revisar las marcas de tiempo del archivo de entrenamiento |
| ¿El GFS del test trae los **días anteriores** a cada día de test? ¿Los días de test son **contiguos**? | Los canales de memoria necesitan de 3 a 7 días de historia en el test | Revisar las fechas del GFS de test y cuántos días tienen historia completa |
| ¿El reparto público/privado es **aleatorio o por fechas**? | Cambia el riesgo del privado y la elección de la segunda final | Descripción de la competencia y reglas |
| ¿El WRF **reinicia el suelo** cada día desde el GFS o arrastra su propio estado? | Si lo arrastra, la memoria es mucho más fuerte y la historia del GFS es un indicador parcial | Documentación de los datos o consulta a los organizadores |
| ¿Cuántos días de train hay en total? | Define los folds del cross-fitting | Conteo directo |

### 3.2 Diagnóstico de memoria (compuerta M)

**Pregunta:** ¿el error de gran escala de la final tiene una parte que persiste de un día a otro y que se puede predecir con la historia del GFS?

**Datos:** residuo de gran escala de A' en el OOF honesto (medias de bloque de 15 km del error de la final), horas 03 a 21 UTC.

**Pruebas:**
1. **Persistencia:** autocorrelación del residuo medio diario entre días consecutivos (rezago 1 y 2), por variable, usando el promedio espacial y las 3 primeras EOF del residuo.
2. **Predictibilidad honesta:** ajustar el residuo horario con los rasgos de memoria (sección 4.1), en 2 cortes, y evaluar en el tercero. Reportar la **fracción del MSE de gran escala explicada**, e_k, por variable.
   - Sondas: ridge sobre las EOF del residuo y un modelo no lineal chico (LightGBM o MLP). La lección 5.3 dice que la sonda lineal subestima.
3. **Proyección:** ΔS proyectado = Σ_k coef_k · e_k, con coef = (0.0288, 0.0260, 0.0348, 0.0418) por unidad (sección 1.2).

**Compuerta M:**
- **Pasa** si el ΔS proyectado es ≥ +0.0015 y la persistencia de rezago 1 es positiva en los 3 cortes para al menos una variable.
- **Limitación:** con 44 días, el error estándar de una autocorrelación es ~0.15. Por eso hay una **versión fuerte** del diagnóstico, que se corre el sábado con los residuos del cross-fitting (sección 5) sobre todos los días de train.
- Si la versión de 44 días sale ambigua, decide la versión fuerte.

### 3.3 Correlación del residuo dentro del día (decide el plan B)

- Correlación del residuo de gran escala de A' entre horas del mismo día (09 con 12, 15, 18 y 21; y así), por variable.
- **Lectura:** si las horas de la tarde comparten un error común grande (correlación > 0.6) **y** la prueba 3.2 muestra que la historia lo explica en parte, existe un "estado del día" que una trayectoria podría aprovechar. Si no, la trayectoria (sección 7) queda descartada.

### 3.4 La gran escala de la final por hora contra L̂

- Score de la grilla gruesa **por hora y variable** de: (i) las medias de bloque de la final A'; (ii) L̂; (iii) cada pieza de la mezcla.
- **Lectura:** si L̂ le gana a la final en alguna combinación de hora y variable (fuera de las 00 UTC), ahí hay margen para el stacking por escala de la sección 6.2. Si la final gana en todo, la reconciliación queda descartada.

### 3.5 Proxy rápido de la final (herramienta de cribado)

Reentrenar las 12 U-Nets de B1 para cada idea cuesta ~1.5 horas. Para descartar rápido conviene un proxy:

- **Proxy:** mezcla honesta, convexa por variable y con las 00 UTC aparte, de solo 2 piezas: la **base** y el **B1 lineal** (ridge, gran escala → 3 km) alimentado con la gran escala candidata. Corre en minutos en CPU.
- **Calibración:** calcular el proxy con la gran escala vieja y con la de A'. Su diferencia, comparada con el +0.0048 real, da el factor de escala del proxy.
- **Regla de promoción:** una idea pasa a reentrenar las U-Nets si el ΔProxy reescalado proyecta ≥ +0.0015 en la final, con mejora en los 3 cortes.

### 3.6 Ajustes de mezcla (se hacen aquí porque son gratis)

Están en la sección 6. Se corren en esta fase y se reportan como "Línea 3".

**Salidas de la Fase 0:** tabla de inventario, compuerta M (v1), compuerta H, proxy calibrado, resultados de la Línea 3 y la decisión sobre el plan B.

---

## 4. Línea 1: etapa 1 v2 (información nueva y objetivo alineado)

Cada variante se mide primero en la grilla gruesa y en el proxy, con el mismo origen móvil de 3 cortes y 2 semillas. Las que pasan la regla de promoción se reentrenan con 5 semillas.

### 4.1 Canales de memoria (solo si pasa la compuerta M)

**Hipótesis física:** el WRF arranca cada día desde el GFS, incluyendo, probablemente, la humedad del suelo y el estado de la superficie. Esos campos lentos no están en las 4 variables, pero dejan huella en la historia de la superficie del GFS: un suelo seco da más amplitud térmica diaria y RH más baja durante varios días. La ventana actual (t−12 a t+6) ve como máximo 18 horas hacia atrás.

**Rasgos por día d** (desde el GFS horario):
- T: media diaria y amplitud diaria (máx − mín);
- RH: media diaria y mínima diaria;
- **presión de vapor** e = RH/100 · 6.112·exp(17.67·T_c/(T_c + 243.5)) en hPa, que mide la humedad absoluta y no necesita la presión de superficie;
- U y V: medias diarias.

**Memoria:** medias móviles exponenciales de los días d−1, d−2, … con vidas medias de 1, 3 y 7 días.

**Dos formas, por robustez a la temporada seca:**
- **Forma A (recomendada): anomalía reciente.** Memoria de los días anteriores menos el agregado del día actual. Quita el nivel estacional y reduce el riesgo de extrapolar a julio y agosto.
- **Forma B: nivel absoluto** estandarizado con estadísticas del train. Puede tener más señal, pero en la temporada seca caerá fuera de rango. Solo se usa si la Forma A no alcanza y la sección 12 confirma que el test no se sale de rango.

**Dos formas de entrada, de menor a mayor riesgo de sobreajuste:**
1. **Escalares de dominio:** promedios espaciales de cada rasgo (7 rasgos × 3 vidas medias = 21 números) que entran al vector de FiLM junto con la hora. Barato y difícil de sobreajustar. **Empezar aquí.**
2. **Mapas:** los mismos rasgos en 17×13 como canales extra del tronco. Solo si (1) da señal.

**Requisito:** los rasgos tienen que poder calcularse en el test (sección 3.1). Si los primeros días del test no tienen historia, se usan los días disponibles y la media móvil se inicializa con el primero. Hay que reportar qué fracción del test queda en esa situación.

**Esperado:** si la compuerta M pasa, entre +0.002 y +0.006. Si no pasa, no se corre.

### 4.2 Objetivos horarios auxiliares (solo si pasa la compuerta H)

- Si el WRF del train trae todas las horas, se agregan como objetivos de la etapa 1, con el mismo FiLM por hora (24 one-hot, seno y coseno).
- Pérdida: las 8 horas puntuadas con peso 1 y las otras 16 con peso 0.3 a 0.5 (se ajusta en el proxy).
- **Por qué podría rendir:** la red está limitada por datos (en la búsqueda, lo que más importó fue el dropout y el ruido de entrada). Las horas intermedias son supervisión real del mismo proceso, no aumentación sintética.
- **Esperado:** entre +0.001 y +0.003.

### 4.3 Pérdida alineada con la métrica final (gratis)

Dos desajustes entre la pérdida de la etapa 1 y lo que puntúa:

1. **Peso por variable.** La final pondera el MSE de gran escala de cada variable por 1/(c_k·RMSE_total,k); la pérdida gruesa lo pondera por 1/(c_k·RMSE_grueso,k). El cociente es √f_k. Normalizados: **RH 1.12 · T 0.99 · U 0.94 · V 0.95**. Hoy la etapa 1 subpondera RH en ~15 % relativo.
2. **Las 00 UTC.** La final usa el modelo de arranque a esa hora, así que el error de la etapa 1 a las 00 UTC no puntúa. Ponerle peso ~0 (o 0.1) libera capacidad para las otras horas.

**Esperado:** entre +0.0003 y +0.001. Se combina con todo lo demás.

### 4.4 Objetivos con desplazamiento de bloque (regularización)

- Además de las medias de bloque estándar (14×7 y 10×5), agregar como objetivos auxiliares las medias de bloques **desplazados** 2 y 3 píxeles en cada eje. La matriz fija de proyección M_b se calcula igual para cada desplazamiento.
- Son los mismos días, pero con más supervisión espacial sobre la parte suave del campo y menos dependencia de dónde caen los bordes de los bloques.
- Pérdida auxiliar con peso 0.3. Solo los bloques estándar alimentan a B1.
- **Esperado:** entre 0 y +0.001. Barato: se prueba junto con la 4.3.

### 4.5 Ensamble de configuraciones de la búsqueda

- Ya midieron +0.0017 en la grilla gruesa al combinar la red con otras configuraciones de la búsqueda.
- Con la superposición de información de la sección 1.3, eso equivale a ~+0.0005–0.0008 en la final.
- Útil como relleno del paquete, no como apuesta. Elegir 3 a 5 configuraciones del grupo de cabeza (dropout 0.3–0.4, ruido de entrada 0.1–0.3) con arquitecturas distintas, para que sus errores se parezcan menos.

### 4.6 Orden de experimentos de la Línea 1

| # | Variante | Requisito | Costo | Promueve si |
|---|---|---|---|---|
| 1.0 | v1 + pérdida alineada + sin 00 UTC | ninguno | ~10 min Modal | ΔProxy > 0 en los 3 cortes |
| 1.1 | 1.0 + desplazamientos | ninguno | ~10 min | ΔProxy adicional > 0 |
| 1.2 | 1.1 + memoria (escalares, Forma A) | compuerta M | ~10 min | ΔProxy proyectado ≥ +0.0015 |
| 1.3 | 1.2 + memoria en mapas | 1.2 con señal | ~15 min | mejora sobre 1.2 en los 3 cortes |
| 1.4 | la mejor + horas auxiliares | compuerta H | ~20 min | ΔProxy adicional > 0 |
| 1.5 | ensamble de la mejor con 3–5 configuraciones | al final | ~30 min | ΔProxy adicional > 0 |

---

## 5. Línea 2: pipeline honesto con cross-fitting

### 5.1 El problema de fondo y por qué esto lo resuelve

B1 se entrena con la gran escala **verdadera** más ruido (2σ), pero en inferencia recibe **ĉ**, la gran escala predicha. Todo lo que probaron para cerrar esa brecha (ruido realista, Berkson, nivel de ruido como entrada, σ por hora, calibración) intentaba **adivinar la estructura del error de ĉ con un modelo de ruido**. El error real de ĉ:
- depende de la hora y la variable (R² de 0.2 en V de tarde contra 0.9 a las 00 UTC);
- está correlacionado en el espacio (n efectivo de 7 a 20 de 98 celdas);
- **depende de la entrada** (el GFS de ese día), que ningún ruido sintético reproduce.

La solución estándar es el **stacking con cross-fitting**:
1. Partir los días de train en K folds y entrenar la etapa 1 en K−1 de ellos para predecir el que queda. Así cada día de train recibe un **ĉ honesto**.
2. Entrenar B1 con **ese ĉ honesto** como entrada.

B1 aprende directamente E[WRF 3 km | ĉ_honesto, GFS], es decir, cuánto confiar en ĉ según la hora, la variable y el lugar, con el error real. **Esto también responde a las preguntas 2b y 3 de la ronda con los expertos:** ya no hace falta el truco del ruido ni Berkson.

**Por qué ahora sí se puede:** el obstáculo era que no hay OOF honesto del **ensamble** fuera de mayo y junio, porque reentrenarlo K veces es caro. Pero la etapa 1 profunda es **barata** (~10 minutos por configuración para 3 cortes en Modal). Se cross-fitea la **red**, no el ensamble.

### 5.2 Diseño de los folds

- Para **cada corte** del CV (su train es solo su pasado) y para el **modelo final** (train completo), por separado:
  - K = 5 bloques **contiguos** de días;
  - **purga de 1 día** a cada lado del bloque que se predice, para que la autocorrelación entre días vecinos no infle la honestidad;
  - 2 semillas por fold (5 para el modelo completo, como ahora).
- Total: (3 cortes + final) × 5 folds × 2 semillas = **40 entrenamientos**. A ~3 minutos cada uno en A10, ~2 horas: **US$2–3**.
- **Subproducto:** residuos honestos de la etapa 1 en **todos** los días de train, que alimentan la versión fuerte de la compuerta M (sección 3.2).

### 5.3 B1 honesto

- **Entrada:** ĉ_OOF de la red de etapa 1 en 15 km y 21 km, más el GFS en t−3, t y t+3, como ahora. **Sin ruido**; a lo sumo 0.1σ como regularización.
- **Piezas:**
  1. **B1 lineal honesto** (ridge, CPU, minutos). Va primero: es barato y el B1 lineal rinde igual que las U-Nets.
  2. **U-Nets r2 y r2_b7 honestas**, 6 semillas cada una. Solo si el lineal honesto mejora el proxy.
- **Inferencia:** ĉ de la red entrenada con todo el train (5 semillas).
- **Desajuste conocido:** los modelos de fold ven 80 % de los datos, así que su error es un poco mayor que el del modelo completo. B1 honesto confiará un poco menos de lo óptimo en ĉ. Es el sesgo habitual del stacking, pequeño y conservador. Se puede medir comparando el error de ĉ_OOF con el error honesto del modelo completo en los cortes.
- **¿Qué ĉ usar si la etapa 1 v2 (Línea 1) pasa?** La v2. El cross-fitting se repite con la v2 (otros US$2–3) o, si el tiempo no alcanza, se corre una sola vez con la v2 desde el principio.

### 5.4 Mezcla

- Candidatas: las 4 piezas de A' (base, B1 lineal, r2, r2_b7) **más** las piezas honestas.
- Mezcla convexa por variable, honesta (pesos ajustados con los otros cortes), con las 00 UTC aparte, exactamente como hoy.
- Si las piezas honestas no aportan, su peso cae a ~0 y el resultado es A'. **El riesgo de empeorar es bajo por construcción.**

### 5.5 Costos y riesgos

| Ítem | Costo | Riesgo | Mitigación |
|---|---|---|---|
| Cross-fitting | US$2–3 | Fuga por autocorrelación | Purga de 1 día; comparar el error de ĉ_OOF con el error honesto del CV |
| B1 lineal honesto | US$0 | Ninguno relevante | |
| U-Nets honestas | US$2–4 | Tiempo | Solo si el lineal mejora el proxy |
| Integración a la app | Horas | Un modelo más en el motor | Mismo formato de pesos; prueba de rearmado byte a byte |

**Esperado:** entre +0.001 y +0.004. Es la línea con mejor relación entre probabilidad y costo, porque no depende de ningún diagnóstico.

---

## 6. Línea 3: ajustes baratos de la mezcla (CPU, Fase 0)

### 6.1 α por hora en L̂

- Hoy: L̂ = ensamble + α_v·(red − ensamble), con α por variable y bloque.
- Propuesta: α_{v,b,g} por grupo de horas g ∈ {03–09, 12–21}, o por hora si el ajuste honesto lo sostiene. Ajuste con 2 cortes, evaluación en el tercero.
- Opcional: una compuerta según el desacuerdo diario D = |red − ensamble|, con α_{v}(D) = α0 + α1·D. Son 2 parámetros por variable.
- **Esperado:** entre 0 y +0.001.

### 6.2 Stacking por escala revisitado

- B2 se probó en la madrugada del 26, **antes** de la etapa 1 profunda, y dio −0.0001.
- Ahora hay candidatas nuevas para la gran escala: L̂, la red sola, las medias de bloque de cada pieza de B1 y de la base.
- **Diseño:** pesos convexos por variable y grupo de horas **solo para la componente de gran escala**; la componente fina queda con los pesos actuales. La corrección se aplica en 3 km con interpolación bilineal de la diferencia en los bloques, no con bloques constantes.
- Solo vale si la sección 3.4 muestra combinaciones de hora y variable donde L̂ u otra pieza le gana a la final.
- **Esperado:** entre 0 y +0.001.

---

## 7. Plan B: trayectoria diaria (C02 del Experto C)

- **Solo si** la sección 3.3 muestra un error común fuerte en la tarde **y** la memoria (3.2) lo explica en parte, o si las Líneas 1 y 2 cierran temprano sin resultado y sobra un día.
- **Diseño mínimo:** el mismo tronco de la etapa 1, con entrada del GFS de las 24 horas del día más las 00 UTC y la memoria; salida de las 7 horas puntuadas (03 a 21 UTC) de gran escala **juntas**, con una cabeza por hora o una TCN corta.
- **Advertencia:** la búsqueda mostró que más horas del GFS no ayudan. Lo único que aporta la trayectoria es la salida conjunta (consistencia del día, regularización multitarea).
- **Esperado:** entre 0 y +0.002. Probabilidad de pasar la regla: 10–15 %.

---

## 8. Lo que no haría

| Línea | Por qué se cierra |
|---|---|
| Especialista en viento | Aun subiendo el R² de V tardío de 0.21 a 0.30 (más que toda la etapa 1 nueva), da ~+0.0015 con la transferencia observada. No alcanza la regla |
| Nivel de ruido (FFDNet), σ por hora, ruido por hora | Medidos: +0.0003 a +0.0006 o 0 |
| Berkson, global o por hora | La línea 2 lo reemplaza con el error real. Ya no hace falta un modelo de ruido |
| Calibración a + b·ĉ | Medida: de −0.0002 a −0.0064 |
| Ridge o LightGBM como etapa 1 | Medidos: restan en la combinación |
| Más arquitecturas de B1 y capas físicas | El fino ya está en el piso (sección 1.1) |
| Reconciliación pura de la final hacia L̂ | La gran escala de la final ya es mejor que L̂ (0.645 contra 0.6394) |
| Día del año como entrada | Extrapola a julio y agosto, fuera del train |
| Pesos por antigüedad | No ayudaban en el CV (24 nov) y no se pueden validar para la temporada seca |
| Cualquier decisión tomada mirando el público | Regla del equipo |

---

## 9. Protocolo de evaluación y de subida

**Igual que hoy, con dos agregados:**

1. **Cribado:** gran escala gruesa + proxy (sección 3.5). Nada pasa a la evaluación completa sin el criterio de promoción.
2. **Evaluación completa:**
   - origen móvil de 3 cortes, mezcla honesta y las 00 UTC aparte;
   - ΔCV contra A' con IC 90 % por bootstrap de días y Diebold-Mariano (44 días);
   - mejora en los 3 cortes, y el corte 3 sin empeorar más de 0.005;
   - **agregado 1:** desglose por variable, hora y escala (como el Anexo A de la respuesta a los expertos), para confirmar que la ganancia está donde la hipótesis dice;
   - **agregado 2:** chequeos de robustez para el privado (sección 12).
3. **Regla de subida:** +0.003 de CV con IC 90 % > 0. Un solo envío público por candidato que pase. **Nunca** se elige entre candidatos por el público.
4. **Registro:** cada experimento, incluidos los negativos, va a `docs/` con su configuración, semilla, CV por corte y costo.

---

## 10. Cronograma, compuertas, presupuesto y reparto

### 10.1 Cronograma (Lima)

| Día | Trabajo | Compuerta |
|---|---|---|
| **Vie 27 nov** | Fase 0 completa (CPU). En la noche: cross-fitting de la etapa 1 actual (GPU) | M v1, H, decisión del plan B |
| **Sáb 28 nov** | Compuerta M v2 con los residuos del cross-fitting. Línea 1 (variantes 1.0 a 1.4) | Promoción de variantes |
| **Dom 29 nov** | Línea 2: B1 lineal honesto (CPU), luego U-Nets honestas si corresponde. Cross-fitting de la etapa 1 v2 si cambió | Promoción de piezas honestas |
| **Lun 30 nov** | Paquete completo, evaluación con la regla | **G2: ¿pasa la regla?** Si no, se congela A' ese día |
| **Mar 1 dic** | (Si pasa) crédito nuevo de Modal: semillas finales, rearmado desde pesos byte a byte, un envío público | |
| **Mié 2 dic** | Integración a la app, recalibración de heladas y de la corrección con estaciones, CI verde | |
| **Jue 3 dic** | **Congelamiento del modelo.** Tags `final-1` y `final-2` | |
| 4 a 8 dic | Solo producto, video y repositorio público | |

### 10.2 Presupuesto

| Ítem | Costo estimado | Cuándo |
|---|---|---|
| Fase 0 | US$0 | 27 nov |
| Cross-fitting de la etapa 1 actual | US$2–3 | 27 nov noche |
| Variantes de la Línea 1 (cribado) | US$1–2 | 28 nov |
| Cross-fitting de la v2 (si cambia) | US$2–3 | 28–29 nov |
| U-Nets honestas | US$2–4 | 29 nov |
| **Subtotal antes del 30 nov** | **≤ US$10** de los ~US$14 | |
| Semillas finales e integración | US$5–10 del crédito de diciembre | 1–2 dic |

Si el presupuesto se aprieta: el cross-fitting de la v2 se reemplaza por usar el de la v1 (la mayor parte del valor de la Línea 2 está en el error real, no en la versión exacta de la red), y las U-Nets honestas se reducen a 3 semillas.

### 10.3 Reparto sugerido

| Persona | Rol | Por qué |
|---|---|---|
| Manuel | Fase 0, etapa 1 v2, cross-fitting | Corrió la etapa 1 profunda y las variantes de B1 en Kaggle y Modal |
| Jorge | B1 honesto, mezcla, integración al motor y CI | Entrenó las redes del ensamble y conoce `motor/` y la app |
| Jamir | Revisión de los PR y, si su GPU queda lista, semillas en local | Ya revisa los PR; su RTX 4060 puede descargar a Modal |
| Alondra | Producto e interfaz, sin cambios | El producto vale 65 puntos |

**Ramas (GitHub Flow):** `exp/diagnosticos`, `exp/etapa1-v2`, `exp/crossfit-b1`, `exp/mezcla-hora`. Una rama por línea, un PR con revisión hacia `main`.

---

## 11. Integración al producto y reproducibilidad

- **Restricción:** el producto debe usar los pesos de una de las 2 finales. Si el paquete pasa, la final nueva (A'') es la del producto.
- **Lo que cambia en el motor:**
  - etapa 1 v2: misma clase de red, con más entradas si hay memoria; los rasgos de memoria se calculan en `src/hackathon/etapa1_red.py`;
  - piezas honestas de B1: mismo formato que r2 y r2_b7;
  - mezcla: pesos nuevos.
- **Pruebas:**
  - rearmado de la submission solo desde pesos guardados, idéntica byte a byte (como hoy con `scripts/b1_final_dp.py`);
  - prueba nueva: los rasgos de memoria del test se calculan igual en el pipeline de la submission y en la app;
  - las 15 pruebas actuales más las nuevas en el CI;
  - tiempo y memoria de la app: hoy 108 horas en 14 s y 1.15 GiB. Las piezas nuevas no deberían subirlo más de ~30 %.
- **Recalibraciones obligatorias:** heladas y corrección con estaciones SENAMHI (la huella de pesos del PR #1 lo detecta).
- **Tags:** `final-1` y `final-2` en los commits exactos de cada envío final.

---

## 12. Riesgos para el privado y cómo vigilarlos

| Riesgo | Chequeo | Acción |
|---|---|---|
| Rasgos de memoria fuera del rango del train en la temporada seca | Percentiles de cada rasgo en el test contra el train | Forma A (anomalías); recortar a los percentiles 0.5 y 99.5 del train |
| Días del test sin historia completa | Fracción de días con menos de 7 días previos | Inicializar la media móvil; si la fracción es alta, usar solo vidas medias de 1 y 3 días |
| La red extrapola su corrección | Distribución de \|red − GFS interpolado\| por hora y variable, test contra validación | Recortar el residuo de la red al percentil 99.5 de validación |
| Rezagos en días no contiguos | Desacuerdo A'' − A' en días de borde contra días interiores | Rellenar igual que en el train y documentarlo |
| RH muy baja | Conteo de predicciones recortadas en 0 | Revisar si el recorte es frecuente; si lo es, revisar la etapa 1 para RH |
| Reparto público/privado por fechas | Sección 3.1 | Si es por fechas, elegir la segunda final con el criterio de la sección 13.2 |

**Buena noticia de partida:** el público ya son días de julio y agosto, y A' subió +0.0040 ahí. La etapa 1 profunda transfiere a la temporada seca. Lo nuevo que hay que vigilar son los rasgos de memoria, porque miran el nivel de humedad, que es justo lo que cambia con la estación.

---

## 13. Valor esperado

### 13.1 Por línea (estimaciones subjetivas)

| Línea | Costo | ΔS esperado en la final | P(≥ +0.003 sola) |
|---|---|---|---|
| Línea 3 (sección 6): α por hora, stacking por escala | US$0 | 0 a +0.0015 | < 5 % |
| 4.3 + 4.4: pérdida alineada, sin 00 UTC, desplazamientos | ~US$1 | +0.0003 a +0.0015 | < 5 % |
| 4.5: ensamble de configuraciones | ~US$1 | +0.0005 a +0.0010 | < 5 % |
| 4.1: memoria (condicionada a la compuerta M) | US$1–3 | 0, o +0.002 a +0.006 si M pasa | 15–25 % |
| 4.2: horas auxiliares (condicionada a la compuerta H) | US$1–2 | +0.001 a +0.003 | 10–20 % |
| Línea 2 (sección 5): pipeline honesto | US$4–7 | +0.001 a +0.004 | 20–30 % |
| Plan B (sección 7): trayectoria | US$2–4 | 0 a +0.002 | 10–15 % |
| **Paquete (1 + 2 + 3)** | **≤ US$10** | **+0.002 a +0.007** | **35–50 %** |

**Advertencias:**
- Las ganancias chicas no se suman linealmente: comparten información (sección 1.3).
- Su propia lección 5.5: los cambios de ≤ +0.001 nunca se transfirieron al público. El paquete se evalúa **completo** contra la regla, no pieza por pieza.
- Una mejora de +0.01 exigiría bajar ~7.6 % el MSE de gran escala en las cuatro variables. Solo es plausible si la memoria resulta fuerte (por ejemplo, si el WRF arrastra su propio suelo entre días).

### 13.2 La segunda final según el resultado

| Escenario | Finales |
|---|---|
| El paquete pasa | **A''** (producto) + **A'** (la anterior y ya probada en el público) |
| El paquete no pasa | **A'** (producto) + **B'** |
| El reparto es por fechas y hay memoria en A'' | A'' + A' es además una cobertura natural: A' no depende de la historia de días anteriores |

---

## Anexo A. Cuentas de sensibilidad

```
S = 1 − ¼ · Σ_k √(L_k + F_k) / c_k

Si L_k → L_k·(1 − x_k):
  ΔRMSE_k ≈ −RMSE_k · f_k · x_k / 2,   f_k = L_k / (L_k + F_k)
  ΔS ≈ (1/8) · Σ_k r_k · f_k · x_k,    r_k = RMSE_k / c_k

Con A':
  r = (0.3278, 0.3762, 0.5644, 0.6598)
  f = (0.703,  0.552,  0.493,  0.506)
  coef = r·f/8 = (0.0288, 0.0260, 0.0348, 0.0418)   Σ = 0.1313

Verificación con A' (reducciones del Anexo A.3):
  gran escala: 0.0288·0.057 + 0.0260·0.027 + 0.0348·0.011 + 0.0418·0.013 = 0.0033
  fino (coef_fino = r·(1−f)/8 = 0.0122, 0.0211, 0.0358, 0.0407):
               0.0122·0.008 + 0.0211·0.026 + 0.0358·0.009 + 0.0407·0.012 = 0.0015
  total predicho: +0.0047   medido: +0.0048

Techo con gran escala perfecta: 1 − mean(√F_k/c_k) = 0.676   (oráculo: 0.675)
```

## Anexo B. Código de referencia

Bocetos para orientar la implementación. Los nombres de arreglos y funciones son ilustrativos y hay que adaptarlos al repo.

### B.1 Rasgos de memoria

```python
import numpy as np
import pandas as pd

VARS = ["RH", "T", "U", "V"]  # orden del arreglo gfs

def presion_vapor(t_k, rh):
    t_c = t_k - 273.15
    es = 6.112 * np.exp(17.67 * t_c / (t_c + 243.5))  # hPa
    return rh / 100.0 * es

def agregados_diarios(gfs, tiempos):
    """gfs: (n_horas, 4, 17, 13) horario; tiempos: DatetimeIndex en UTC.
    Devuelve dict dia -> (7, 17, 13)."""
    dias = tiempos.floor("D")
    rh, t, u, v = (gfs[:, i] for i in range(4))
    e = presion_vapor(t, rh)
    out = {}
    for d in dias.unique():
        m = np.asarray(dias == d)
        out[d] = np.stack([
            t[m].mean(0), t[m].max(0) - t[m].min(0),
            rh[m].mean(0), rh[m].min(0),
            e[m].mean(0), u[m].mean(0), v[m].mean(0),
        ])
    return out

def memoria(agg, vidas_medias=(1, 3, 7), forma="anomalia"):
    """Media móvil exponencial de los días ANTERIORES a d.
    forma='anomalia': memoria − agregado del día d (quita el nivel estacional)."""
    dias = sorted(agg)
    feats = {}
    ewm = {h: None for h in vidas_medias}
    for d in dias:
        actual = agg[d]
        capas = []
        for h in vidas_medias:
            base = ewm[h] if ewm[h] is not None else actual  # sin historia: neutro
            capas.append(base - actual if forma == "anomalia" else base)
        feats[d] = np.concatenate(capas)  # (7·3, 17, 13)
        # se actualiza DESPUÉS de usarla: la memoria del día d solo ve días previos
        for h in vidas_medias:
            a = 1 - 0.5 ** (1 / h)
            ewm[h] = actual if ewm[h] is None else (1 - a) * ewm[h] + a * actual
    return feats

def escalares_dominio(feats):
    # versión de bajo riesgo: promedio espacial -> vector para FiLM
    return {d: f.mean(axis=(1, 2)) for d, f in feats.items()}  # (21,)
```

### B.2 Folds contiguos con purga

```python
import numpy as np
import pandas as pd

def folds_purgados(dias, k=5, purga=1):
    dias = np.array(sorted(pd.to_datetime(dias)))
    bloques = np.array_split(dias, k)
    margen = pd.Timedelta(days=purga)
    for bloque in bloques:
        lo, hi = bloque.min(), bloque.max()
        train = dias[(dias < lo - margen) | (dias > hi + margen)]
        yield train, bloque

# Para cada corte del CV (train = su pasado) y para el modelo final:
# for tr, te in folds_purgados(dias_train_del_corte):
#     red = entrenar_etapa1(tr, semillas=[0, 1])
#     c_oof[te] = red.predecir(te)
```

### B.3 Pérdida alineada

```python
import torch

C = torch.tensor([25.360, 2.0652, 2.6776, 2.0876])
W_VAR = torch.tensor([1.12, 0.992, 0.938, 0.950])     # √f_k normalizado
PESO_HORA = {0: 0.0}                                  # 00 UTC no puntúa en la etapa 1

def perdida_gruesa(pred, obj, horas):
    """pred, obj: (B, 4, H, W) en una grilla gruesa; horas: (B,) hora UTC."""
    w_h = torch.tensor([PESO_HORA.get(int(h), 1.0) for h in horas], device=pred.device)
    err2 = ((pred - obj) ** 2).mean(dim=(2, 3))                    # (B, 4)
    mse_k = (w_h[:, None] * err2).sum(0) / w_h.sum().clamp_min(1)  # (4,)
    return (W_VAR.to(pred) * mse_k.sqrt() / C.to(pred)).mean()

# total = mean sobre grillas {14×7, 10×5} (+ 0.3 · desplazadas, si 4.4)
```

### B.4 Sonda de la compuerta M

```python
from sklearn.linear_model import RidgeCV
import numpy as np

COEF = np.array([0.0288, 0.0260, 0.0348, 0.0418])

def fraccion_explicada(resid, X, cortes):
    """resid: (n_filas, n_celdas) residuo de gran escala de UNA variable (horas 03–21);
    X: (n_filas, p) memoria escalar + one-hot de hora; cortes: (n_filas,) en {1,2,3}.
    Devuelve la fracción del MSE explicada fuera de muestra."""
    num = den = 0.0
    for c in (1, 2, 3):
        tr, te = cortes != c, cortes == c
        m = RidgeCV(alphas=np.logspace(-2, 4, 20)).fit(X[tr], resid[tr])
        num += ((resid[te] - m.predict(X[te])) ** 2).sum()
        den += (resid[te] ** 2).sum()
    return 1 - num / den

# e = [fraccion_explicada(res[k], X, cortes) for k in range(4)]
# delta_proyectado = (COEF * np.clip(e, 0, None)).sum()   # compuerta: ≥ 0.0015
```

## Anexo C. Checklist por fase

**Fase 0 (vie 27)**
- [ ] Inventario: WRF horario, historia del GFS en el test, contigüidad del test, tipo de reparto público/privado, reinicio del suelo, número de días de train
- [ ] Score de la grilla gruesa por hora y variable: final A', L̂ y cada pieza
- [ ] Proxy (base + B1 lineal) calibrado con final-2 → A'
- [ ] Compuerta M v1 (44 días): persistencia y fracción explicada
- [ ] Correlación dentro del día (decisión del plan B)
- [ ] Línea 3: α por grupo de horas y stacking por escala revisitado
- [ ] Lanzar el cross-fitting de la etapa 1 actual

**Sáb 28**
- [ ] Compuerta M v2 con los residuos del cross-fitting
- [ ] Variantes 1.0 a 1.4 por cribado (grilla gruesa + proxy)
- [ ] Elegir la etapa 1 v2

**Dom 29**
- [ ] B1 lineal honesto → proxy
- [ ] U-Nets honestas (si corresponde)
- [ ] Cross-fitting de la v2 (si cambió y hay presupuesto)

**Lun 30**
- [ ] Paquete completo, evaluación con la regla y desglose por variable, hora y escala
- [ ] Chequeos de la sección 12
- [ ] **Decisión G2:** subir o congelar A'

**Mar 1 a jue 3 dic (si pasa)**
- [ ] Semillas finales, rearmado byte a byte, un envío público
- [ ] Integración a la app, heladas, estaciones, CI
- [ ] Tags `final-1` y `final-2`; congelamiento
