# Ronda 8: Análisis del Techo Real, Cambio de Paradigma y Plan de Cierre

**De:** Hydrogen  
**Para:** Equipo SciTeX · Hackathon IA PUCP 2026  
**Fecha:** 1 de diciembre de 2026  
**Responde a:** `CONTEXTO_RONDA8_1DIC.md`  
**Base actual:** Final 1 `W70T + 1.2 %RH` (**0.52810** público) · Final 2 `W70T + 2.4 %RH` (**0.52792** público)

---

## 1. Estimación Honesta del Techo Alcanzable (Sección 5.1)

### 1.1 Cuál es el máximo alcanzable con la data oficial
Con total franqueza técnica: **su diagnóstico es correcto**. El techo práctico con la data oficial (4 variables de superficie del GFS a $0.25^\circ$, sin niveles de presión ni variables radiativas o de suelo) se sitúa en el intervalo **$0.531\text{--}0.534$** en el tablero privado (equivalente a una ganancia real adicional de **$+0.003$ a $+0.006$** sobre sus finales actuales de `0.5281`).

La demostración matemática proviene de sus propios diagnósticos de varianza y descomposición del error:
1. **El límite de predictibilidad intrínseca del WRF:** Como midieron en la Ronda 7, **entre el 28 % y el 45 % del error cuadrado total** es un sesgo diario persistente por píxel (*day-to-day run drift* del WRF) que no aparece en el GFS de superficie. Ese componente representa caos convectivo de mesoescala y memoria lenta del suelo del WRF (humedad edáfica acumulada, cobertura nubosa previa), irreducible desde 4 variables atmosféricas superficiales.
2. **La barrera del viento vespertino ($64\text{--}65\%$ de la pérdida):** El viento $V$ a las 15–21 UTC tiene $R^2 \in [0.16, 0.26]$ en la gran escala de 15 km (`RMSE/c = 0.839` a las 21 UTC). Con ~130 días de entrenamiento (donde además mayo–junio es húmedo/transicional y julio–agosto es seco), la varianza de estimación de cualquier modelo que intente aprender mapas complejos desde $17 \times 13 \times 4$ choca con el ruido de muestreo.
3. **Evidencia empírica de saturación:** Que más de 80 variantes arquitectónicas, físicas, de pérdida y de estandarización colapsen con correlaciones de error de $0.990\text{--}0.998$, y que el segundo equipo (`La FLDSMDFR`, `0.52581`) esté por debajo de sus finales sin corrección de sesgo (`W70T = 0.52642`), confirma que ya extrajeron más del **95 % de la señal física determinista** contenida en el GFS de superficie.

### 1.2 Qué tendría que ser cierto para llegar a $0.54$ o $0.55$
Llegar a **$0.540$ ($+0.012$)** o **$0.550$ ($+0.022$)** exige reducir el RMSE del viento en un **4 % o un 7 %** respectivamente (es decir, elevar el $R^2$ de la gran escala de $V$ vespertino de `0.25` a `~0.42–0.52`). Para que eso ocurra sin violar la Regla 7d, tendría que existir **una fuente de información en la data oficial que hoy esté 100 % apagada en el pipeline** y que no dependa de estadísticas climatológicas por celda de febrero–junio.

### 1.3 Qué información de la data oficial sigue sin usarse (o está subutilizada)
Revisando toda la cadena `Base liviana -> Etapa 1 -> B1 -> Mezcla`, quedan exactamente **tres piezas de información oficial sin explotar**:
1. **La geometría del error de los 4 modelos U-Net de la Base Liviana (`GRU` y `CNN` a 3 km):** Hoy esos modelos entran como piezas individuales con peso casi nulo fuera de las 00 UTC (`~0.10` en $U$), y su gran escala se promedia linealmente en Etapa 1. Sin embargo, los modelos `GRU` procesan la **trayectoria temporal continua de 24 horas del GFS** sin colapsar el dominio a bloques de 15 km. La **discrepancia espacial instantánea** entre `A'''` y las U-Nets `GRU` (`Y_A''' - Y_GRU`) es una señal de incertidumbre local en tiempo real.
2. **Los propios residuales diarios pasados del GFS frente a su tendencia de pronóstico:** En `train.npz` y `test.npz` tenemos las horas consecutivas del GFS. No se ha explotado la **regresión canónica (CCA) / Rango Reducido (RRR)** para definir el *espacio latente intermedio* en lugar de fijar arbitrariamente bloques $14 \times 7$ y bandas de mediana del DEM.
3. **Los 33 días de `X_test` (julio–agosto) como ancla de distribución conjunta (Optimal Transport / Adaptación de Dominio no supervisada):** Hoy `X_test` solo se usa para inferencia, dejando que `A5` (30 % del peso) entre en julio–agosto con las medias por celda de febrero–junio.

---

## 2. Dos Cambios de Método (No Variantes) Ordenados por Valor Esperado

Dado el historial de la Ronda 7 (donde las probabilidades optimistas del 50–65 % fallaron al trasladarse a julio), asignamos **probabilidades calibradas y conservadoras** de lograr una ganancia real $\ge +0.0020$ en el tablero privado:

---

### Propuesta 1: `CCA-Latent Intermediate State` — Sustituir las Bandas Fijas por Subespacios Canónicos Predecibles (`RRR / CCA` sobre $Y_{3\text{km}}$)

* **Probabilidad realista de éxito ($\Delta\text{Privado} \ge +0.0020$):** **30 %** *(la única idea estructural de alto techo aún no probada que ataca directamente la definición del estado intermedio).*
* **De dónde sale la información nueva:**
  Hoy el estado intermedio está definido *a priori* por la geometría (medias de bloques $14 \times 7$, $10 \times 5$ y bandas de altura por mediana del DEM). Como vieron en la tabla de techos de la Ronda 7, `98` modos PCA verdaderos del campo $Y_{3\text{km}}$ alcanzan `0.750` y `196` modos alcanzan `0.804`, pero el PCA captura modos de máxima varianza del WRF (muchos de los cuales son caos convectivo impredecible desde el GFS).
  La información nueva surge de **invertir el diseño**: encontrar mediante **Análisis de Correlación Canónica Regularizada (RCCA) / Regresión de Rango Reducido (RRR)** los $K=32$ modos espaciales de $Y_{3\text{km}}$ ($70 \times 35 \times 4 = 9{,}800$ dimensiones) que tienen **máxima correlación lineal con las características físicas del GFS en $17 \times 13$**. Así, la red de Etapa 1 no desperdicia capacidad prediciendo bandas topográficas ruidosas, sino exclusivamente las **estructuras de 3 km que son físicamente predecibles desde el GFS**.
* **Mecanismo (con sus números):**
  1. Sea $\Phi(X_{\text{GFS}}) \in \mathbb{R}^{N \times D}$ el vector de entradas del GFS (canales crudos + cinemáticos estandarizados globalmente como `A'''`) y $Y_{\text{scaled}} \in \mathbb{R}^{N \times 9800}$ el campo objetivo WRF normalizado por $1/c_k$ y centrado por hora.
  2. El problema de Rango Reducido $\min_{\text{rank}(B) \le K} \|Y_{\text{scaled}} - \Phi(X) B\|_F^2 + \lambda \|B\|_F^2$ tiene solución analítica exacta por SVD: descompone $Y_{\text{scaled}} \approx Z_{\text{can}} V_K^\top$, donde $V_K \in \mathbb{R}^{9800 \times K}$ ($K \in \{24, 32, 48\}$) son los **patrones espaciales de 3 km más predecibles** y $Z_{\text{can}} = Y_{\text{scaled}} V_K \in \mathbb{R}^{N \times K}$ son sus coordenadas canónicas escalares.
  3. Una nueva red de Etapa 1 (`Etapa1-CCA`, misma arquitectura `FiLMRes` sobre $17 \times 13$, estandarización global tipo `A'''` sin estadísticas por celda) predice directamente los $K$ escalares $\hat{Z}_{\text{can}}(t)$, que se reconstruyen al instante a 3 km mediante $\hat{Y}_{\text{CCA}}(t) = \hat{Z}_{\text{can}}(t) V_K^\top$ (cuesta $< 2\text{ ms}$ en CPU!).
* **Prueba de descarte (< 2 horas, < US\$ 1.00):**
  * **Paso A (CPU, 10 min, US\$ 0):** Calcular $V_K$ ($K=32$) en los 3 cortes de origen móvil y verificar: (1) el techo oráculo $Y_{\text{scaled}} V_K V_K^\top$ (debe superar `0.73`), y (2) la correlación entre los errores de $\Phi(X) B_{\text{RRR}}$ y los errores de la mitad `A'''`.
  * **Paso B (GPU Modal A10, 1.2 h, ~US\$ 1.30):** Entrenar `Etapa1-CCA` (5 semillas pareadas, estandarización global) para predecir $Z_{\text{can}}$ y añadir $\hat{Y}_{\text{CCA}}$ como pieza nueva dentro de la mitad global `A'''`.
* **Compuerta fijada antes de correr:**
  1. En Paso A, la correlación de errores entre `RRR` y `A'''` debe ser **$< 0.985$** (rompiendo la barrera de `0.997` de `AE`).
  2. En Paso B, añadir $\hat{Y}_{\text{CCA}}$ a la mezcla de `A'''` debe mejorar el CV en los **3 cortes** con $\text{IC}_{90\%} > 0$ ($\ge +0.0012$ en CV) antes de gastar 1 envío público.
* **Riesgo para julio–agosto:** **Muy bajo.** Usa exclusivamente estandarización global de `A'''` y centrados por hora global ($8$ números), sin ninguna estadística climatológica por celda de febrero–junio.

---

### Propuesta 2: `Iterative Consensus Self-Training + Day-Analog Blending` — Adaptación No Supervisada de `A5` a Julio–Agosto con los 33 Días Oficiales de `test.npz`

* **Probabilidad realista de éxito ($\Delta\text{Privado} \ge +0.0020$):** **25 %** *(el camino más directo para recuperar en el privado los `+0.0045` de CV que `A5` ya tiene pero pierde al cruzar a julio–agosto).*
* **De dónde sale la información nueva:**
  Hoy tienen una paradoja cuantificada: `A5` (canales cinemáticos estandarizados por celda y hora) tiene **`CV 0.5279`** frente a **`0.5226`** de `A'''` (`+0.0053` de ventaja real en mayo–junio), pero en julio–agosto cae ~`0.0046` porque las medias/desvíos por celda $\mu_{c,\text{celda},h}$ de febrero–junio están desplazados respecto a julio–agosto.
  Sin embargo, **los 33 días de `X_test` (julio–agosto) son data oficial disponible (Regla 7d)**. Además, `W70T + 1.2 %RH` (`0.52810`) y los modelos `A'''` + `A4` (invariantes a la celda) proveen predicciones estables en julio–agosto (especialmente a las `00 UTC`, donde el error es `0.07–0.15`, y en la estructura espacial relativa).
* **Mecanismo (con sus números):**
  1. **Recalibración transductiva de las estadísticas de entrada de `A5` + Pseudo-etiquetado de consenso:** En lugar de evaluar `A5` en `test.npz` usando $\mu_{\text{train}}(\text{celda}, h)$ de febrero–junio, calcular las estadísticas objetivo $\mu_{\text{test}}(\text{celda}, h)$ sobre los 33 días de `test.npz` (con contracción regularizada hacia $\mu_{\text{train}}$ para evitar ruido de muestra en 33 días: $\mu^* = 0.6\,\mu_{\text{test}} + 0.4\,\mu_{\text{train}}$) y ajustar los pesos de `Etapa1-A5` durante **10 épocas de fine-tuning (`lr = 2e-4`)** mezclando:
     * Lotes reales de `train` (peso $1.0$), y
     * Lotes de `test.npz` con pseudo-etiquetas generadas por la **familia invariante `A''' + A4 + sesgo corregido`** (peso $0.30$ en `03–21 UTC`, peso $0.80$ en `00 UTC`).
  2. **De-sesgo local de nivel de `A5` hacia `A'''` en el test:** Como `A5` gana en *patrones espaciales* pero deriva en *nivel medio por celda*, proyectar la salida de `A5` en el test para que su **media temporal de 33 días por celda y hora** coincida con la media temporal de `A''' + sesgo` ($\hat{Y}_{\text{A5, aligned}}(t) = \hat{Y}_{\text{A5}}(t) - \overline{\hat{Y}_{\text{A5}}}_{\text{test}, h} + \overline{\hat{Y}_{\text{A'''}}}_{\text{test}, h}$). Esto conserva intacta la ganancia de covarianza diaria de `A5` (`+0.0053` CV) pero elimina al 100 % su deriva climatológica de julio–agosto.
* **Prueba de descarte (< 1.5 horas, < US\$ 1.00):**
  * **Paso A (CPU, 15 min, US\$ 0 — Cero reentrenamiento):** Aplicar el **alineamiento de media temporal por celda y hora de `A5` hacia `A'''`** (`Y_A5 - mean_window(Y_A5) + mean_window(Y_A''')`) primero sobre el **Corte 2 (`16–30 jun`, el más seco)** usando solo `X` sin etiquetas del Corte 2, y luego sobre `test.npz`. Verificar si elimina la caída de `A5` en Corte 2 sin degradar los Cortes 0–1.
  * **Paso B (GPU Modal A10, 1 h, ~US\$ 1.10):** Si Paso A mejora el Corte 2, correr las 10 épocas de fine-tuning transductivo de `A5` (8 semillas) y re-evaluar `W70T + 1.2 %RH`.
* **Compuerta fijada antes de correr:**
  * En Paso A, el alineamiento de media de `A5` hacia `A'''` debe mejorar el score de `A5` sola en el **Corte 2 (`16–30 jun`) en $\ge +0.0010$** sin usar etiquetas del Corte 2. Si pasa, se envía 1 submission pública de validación.
* **Riesgo para julio–agosto:** **Bajo-Moderado.** El alineamiento de media temporal sobre los 33 días de `test.npz` obliga explícitamente a que `A5` tenga exactamente la misma climatología mensual por celda y hora en julio–agosto que `A'''` (que ya demostró trasladarse con `+0.0023` al público).

---

## 3. Qué NO Recomendamos (y Por Qué)

1. **No gastar más créditos ni envíos en nuevas normalizaciones espaciales/horarias de Etapa 1 (`AE`, variantes de `A4`):** Ya quedó demostrado que `A4` (`0.9984` correlación) y `AE` (`0.9973` correlación) son colineales con `A'''` porque los canales crudos siguen inyectando el nivel sinóptico.
2. **No hacer más correcciones de sesgo por píxel o por régimen estimado en febrero–junio:** Tanto la forma espacial de RH (`-0.0003` público) como el GBDT local (`-0.00029`) y el viento de ladera (`-0.00087`) confirmaron que cualquier patrón espacial fino aprendido en estación húmeda/transicional no se traslada al invierno seco de julio–agosto.
3. **No usar análogos (k-NN por día) como predictor directo:** Con solo ~130 días de entrenamiento (mayo–junio) para predecir julio–agosto, los vecinos más cercanos de un día seco de agosto serán siempre los mismos 4–5 días secos de finales de junio, introduciendo alta varianza y correlation > 0.98 con los modelos lineales ya presentes.
4. **No usar las mezclas de 32–33 envíos ajustadas al tablero (`0.53031`) como finales:** Con 33 coeficientes de ambos signos ($\sum |c| = 4.6$) ajustados sobre ~10 días del tablero público, el sobreajuste muestral a esos 10 días degradará el score en los 23 días del privado (que tienen $\sigma_{\text{priv}-\text{pub}} \approx 0.0029$ si son bloques contiguos).
5. **No descuidar los 65 puntos del producto Qasa por perseguir un 0.55 inalcanzable:** La diferencia entre `0.5281` y `0.5320` en Kaggle equivale a **$\approx 0.25$ puntos sobre 100** en la nota final de la hackathon, mientras que la evaluación del producto **Qasa** vale **65 puntos sobre 100**. Reserven al menos los últimos 4 días completos para blindar la app, la validación con estaciones SENAMHI y el video.

---

## 4. Plan de Ejecución Sugerido (Presupuesto Total: ~US\$ 2.50 de los US\$ 15 disponibles)

| Paso | Acción | Costo / Tiempo | Criterio de Decisión |
| :--- | :--- | :--- | :--- |
| **1 (Hoy)** | Ejecutar **Propuesta 2 · Paso A** (alineamiento de media temporal por celda/hora de `A5` hacia `A'''` en Corte 2 y `test.npz`) + **Propuesta 1 · Paso A** (`RCCA/RRR` oráculo y correlación de errores en CPU). | **US\$ 0** (25 min CPU) | Si Paso 2A sube Corte 2 $\ge +0.0010$, enviar 1 submission de verificación (`W70T_aligned + 1.2 %RH`). |
| **2 (Mañana)** | Si Propuesta 1 Paso A da correlación $< 0.985$ y oráculo $> 0.73$, entrenar **`Etapa1-CCA`** (5 semillas) en Modal A10 y evaluar dentro de la mitad global `A'''`. | **~US\$ 1.30** (1.2 h GPU) | Adoptar solo si suma $\ge +0.0012$ en CV (3/3 cortes, $\text{IC}_{90\%} > 0$). |
| **3 (3 Dic)** | **Congelar modelo definitivo y exportar a Qasa:** Mantener la pareja de finales de Fable (`+1.2 %RH` y `+2.4 %RH`) actualizada con la mejora validada, verificar inferencia $< 15\text{ s}$ en CPU y cerrar el tablero. | **US\$ 0** (CPU) | Dedicar 4–8 dic íntegramente a los **65 puntos del producto**. |