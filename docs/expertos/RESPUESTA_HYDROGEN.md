# Plan Maestro y Arquitectura Avanzada para Maximizar la Métrica de Emulación WRF ($3\text{ km}$)

**Documento Técnico de Investigación · Equipo SciTeX · Hackathon IA PUCP 2026**
**Base de partida:** $0.5179\text{ CV}$ / $0.51938\text{ Público}$ (`A'` · `ens_etapa1dp_simple`)
**Horizonte operativo:** Congelamiento $3\text{--}4$ de diciembre · Presupuesto disponible: $\approx \text{US\$}10\text{--}14$ en Modal

---

## 0. Diagnóstico Estructural del Estado Actual

El salto logrado con `etapa1_red` ($+0.0116$ en la gran escala de $15\text{ km}$ y $+0.0049$ en la mezcla final, con $\text{IC}_{90\%} = [0.0032, 0.0066]$) demuestra que el cuello de botella real del problema reside en la **señal no lineal de gran escala** y no en la parametrización del ruido de la Etapa 2 (B1).

Al cruzar las tablas de resultados del $26$ de noviembre emergen **tres ineficiencias estructurales concretas** que hoy limitan la métrica y que pueden atacarse directamente dentro del presupuesto y tiempo disponibles:

1. **Sub-transferencia de la mejora hacia U-Net B1 (solo $\approx 44\%$):**
   * Al recibir la gran escala combinada nueva, el predictor lineal **B1 lineal saltó $+0.0116$** ($0.4977 \to 0.5093$, transferencia del $100\%$), mientras que **U-Net B1 `r2` solo subió $+0.0033$** ($0.5057 \to 0.5090$) y `r2_b7` solo $+0.0026$ ($0.5062 \to 0.5088$).
   * **Causa raíz:** Las redes de B1 fueron entrenadas inyectando ruido gaussiano calibrado al error de la gran escala antigua ($2.0 \times \sigma_{\text{vieja}}$). Al recibir una gran escala sustancialmente más precisa ($\sigma_{\text{nueva}} < \sigma_{\text{vieja}}$), B1 sigue desconfiando en exceso de la entrada gruesa y apoyándose demasiado en el GFS crudo.
2. **Dilución en el reinicio diario ($00\text{ UTC}$) por ponderación $\alpha_v$ estática:**
   * Combinar `etapa1_red` con el ensamble base mediante un único escalar $\alpha_v$ por variable degrada el $R^2$ de la gran escala a las $00\text{ UTC}$ en $T$ ($0.96 \to 0.94$) y en $V$ ($0.93 \to 0.90$), ya que `etapa1_red` es inferior al ensamble con `init00` en la hora de arranque pero aporta toda su ventaja entre las $09$ y $21\text{ UTC}$.
3. **Ceguera topográfica, diferencial y secuencial en el tronco de `etapa1_red`:**
   * El viento ($U$ y $V$) concentra el **$63.5\%$ de la pérdida total** ($29.3\%$ en $U$ y $34.2\%$ en $V$), y el componente meridional $V$ entre las $09$ y $21\text{ UTC}$ permanece estancado en $R^2 = 0.20\text{--}0.23$ con severa subdispersión ($\text{Var}(\hat{c})/\text{Var}(c) \approx 0.29\text{--}0.41$).
   * **Causa raíz:** El tronco actual de `etapa1_red` ($17 \times 13$) no recibe la topografía gruesa, no calcula gradientes espaciales horizontales ($\partial_x, \partial_y$) y procesa cada hora $t$ de forma puntual en lugar de integrar la trayectoria física del día desde el reinicio de las $00\text{ UTC}$.

---

## 1. Pilar I: Extracción Inmediata de Valor sobre la Etapa 1 Actual

Las siguientes tres intervenciones aprovechan la red `etapa1_red` ya entrenada sin modificar su tronco ni requerir reentrenamientos costosos.

### 1.1 Fusión Convexo-Horaria Regularizada ($\alpha_{v,h}$)

En lugar de combinar la gran escala del ensamble $\hat{Z}_{\text{ens}}$ y la de la red $\hat{Z}_{\text{red}}$ mediante un único peso global $\alpha_v$ por variable, se debe optimizar una matriz de pesos $\alpha_{v,h} \in [0, 1]$ indexada por variable $v \in \{\text{RH}, T, U, V\}$ y hora sinóptica $h \in \{00, 03, \dots, 21\}\text{ UTC}$:

$$
\hat{Z}_{\text{comb}}(v, h) = (1 - \alpha_{v,h}) \hat{Z}_{\text{ens}}(v, h) + \alpha_{v,h} \hat{Z}_{\text{red}}(v, h)
$$

* **Regularización contra sobreajuste horario:** Resolver mediante mínimos cuadrados no negativos (NNLS) sobre el OOF de los cortes pasados añadiendo una penalización cuadrática hacia la media global de cada variable:

$$
\min_{\alpha_{v,h} \in [0,1]} \sum_{t \in \mathcal{T}_h} \left\Vert{} Z_{\text{WRF}}(t, v) - \hat{Z}_{\text{comb}}(t, v) \right\Vert{}_2^2 + \lambda_{\alpha} (\alpha_{v,h} - \bar{\alpha}_v)^2
$$

con $\lambda_{\alpha} \approx 0.10 \cdot \vert{}\mathcal{T}_h\vert{}$. Esto permite que $\alpha_{v, 00} \to 0$ (preservando la exactitud del reinicio diario) mientras $\alpha_{v, 15\text{--}21}$ sube hacia $0.75\text{--}0.85$ en las horas vespertinas.

### 1.2 Recalibración de B1 al Error Real de la Nueva Gran Escala (*DAgger / OOF Fine-Tuning*)

Para recuperar la transferencia perdida entre la gran escala nueva y las U-Nets de B1 (`r2` y `r2_b7`):

1. **Reestimación de la envolvente de ruido ($\sigma_{\text{nueva}}$):** Calcular la desviación estándar espacial y horaria $\sigma_{\text{nueva}}(y, x, h, v)$ a partir de los residuos OOF de la **gran escala combinada nueva** (estrictamente fuera de muestra por corte).
2. **Barrido de calibración:** Reentrenar B1 evaluando factores de ruido $\{0.75, 1.0, 1.5\} \times \sigma_{\text{nueva}}$.
3. **Ajuste fino híbrido con OOF real (últimas $8$ épocas):**
   * El diagnóstico D3 demostró que el error de gran escala tiene un tamaño de muestra efectivo de apenas $n_{\text{eff}} = 7\text{--}20$ celdas de $98$, lo que indica una fuerte autocorrelación espacial (sesgos de bloque completo) que el ruido gaussiano i.i.d. no reproduce.
   * **Protocolo:** Entrenar B1 durante las primeras $22$ épocas con gran escala verdadera + ruido gaussiano calibrado, y ejecutar las últimas $8$ épocas (con *learning rate* reducido $10\times$) mezclando en cada *batch* un **$50\%$ de muestras sintéticas** ($Z_{\text{WRF}} + \epsilon$) y un **$50\%$ de predicciones OOF reales de la gran escala combinada**. Para evitar cualquier fuga de información, cada corte utiliza exclusivamente predicciones OOF generadas mediante validación cruzada interna dentro de su propio conjunto de entrenamiento.

### 1.3 Tercera Escala Gruesa de Anclaje ($7 \times 4$ / Media Regional)

Añadir una tercera cabeza ligera en `etapa1_red` proyectada mediante una matriz fija $M_{10}$ sobre bloques de $10 \times 9$ píxeles ($\approx 30\text{ km}$, grilla $7 \times 4$) o sobre el promedio espacial del dominio ($1 \times 1$). Anclar la media regional reduce directamente la componente de longitud de onda más larga del error en humedad relativa ($n_{\text{eff}} = 7.1$).

---

## 2. Pilar II: Rediseño Físico y Temporal de la Etapa 1 (`TrajectoryCoarseNet`)

El diagnóstico D2 demostró que en el viento vespertino de gran escala la pendiente de regresión es cercana a $1$ ($0.78\text{--}0.86$), pero el coeficiente de determinación es bajo ($R^2 \approx 0.20\text{--}0.23$). Esto confirma que **falta señal física y dinámica en la entrada y en la estructura temporal del modelo**.

### 2.1 Mecanismo Físico del Viento Meridional ($V$) en la Cordillera Blanca

La Cordillera Blanca y el Callejón de Huaylas poseen una orientación geográfica **NNO–SSE** (casi alineada con el eje meridional $V$), mientras que el flujo sinóptico predominante proveniente del océano Pacífico es **Oeste–Este** (alineado con el eje zonal $U$). En la simulación de $3\text{ km}$, el viento $V$ de la tarde surge de dos mecanismos forzados directamente por campos de gran escala presentes en el GFS de $0.25^\circ$, pero invisibles para una convolución local sin topografía:

1. **Deflexión y canalización orográfica ($U_{\text{GFS}} \to V_{\text{WRF}}$):** Cuando el flujo zonal sinóptico incide sobre una barrera topográfica de $6{,}000\text{ m}$ orientada NNO–SSE, el bloqueo dinámico desvía el momento horizontal paralelamente al eje de la cordillera. Este acoplamiento depende del producto escalar y vectorial entre el viento del GFS y el gradiente del relieve ($\mathbf{V}_{\text{GFS}} \cdot \nabla z$ y $\mathbf{V}_{\text{GFS}} \times \nabla z$).
2. **Circulación térmica anabática costa–sierra:** El calentamiento diferencial entre las celdas occidentales (desierto costero cálido) y las celdas orientales (cumbres glaciares) establece un gradiente horizontal de temperatura ($\partial_x T_{\text{GFS}}$) que dispara brisas de valle ascendentes cada tarde.

### 2.2 Ingeniería de Canales Físicos Deterministas en el Tronco ($17 \times 13$)

Enriquecer el tensor de entrada de la grilla GFS ($17 \times 13$) con operadores diferenciales físicos calculados mediante diferencias finitas centradas de segundo orden (sin parámetros entrenables adicionales):

* **Topografía gruesa estática ($4$ canales):**
  1. Elevación media del DEM agregada a la grilla $17 \times 13$ ($z_{\text{GFS}}$).
  2. Desviación estándar sub-grilla de la elevación dentro de cada celda GFS ($\sigma_{z, \text{sub}}$, rugosidad orográfica).
  3. Pendiente zonal $\partial_x z_{\text{GFS}}$ y pendiente meridional $\partial_y z_{\text{GFS}}$.
* **Operadores cinemáticos y térmicos sinópticos por paso temporal ($6$ canales):**
  1. Gradiente térmico horizontal: $\partial_x T_{\text{GFS}}$ y $\partial_y T_{\text{GFS}}$.
  2. Divergencia horizontal sinóptica: $\nabla \cdot \mathbf{V}_{\text{GFS}} = \partial_x U_{\text{GFS}} + \partial_y V_{\text{GFS}}$ (discrimina subsidencia anticiclónica seca frente a convergencia convectiva).
  3. Vorticidad relativa sinóptica: $\zeta_{\text{GFS}} = \partial_x V_{\text{GFS}} - \partial_y U_{\text{GFS}}$.
  4. Ascenso forzado orográfico: $w_{\text{oro}} = U_{\text{GFS}} \partial_x z_{\text{GFS}} + V_{\text{GFS}} \partial_y z_{\text{GFS}}$.
  5. Canalización paralela al relieve: $v_{\text{par}} = U_{\text{GFS}} \partial_y z_{\text{GFS}} - V_{\text{GFS}} \partial_x z_{\text{GFS}}$.
* **Magnitudes termodinámicas conservativas ($2$ canales por paso temporal):**
  1. Humedad específica $q(T_{\text{GFS}}, \text{RH}_{\text{GFS}}, P(z_{\text{GFS}}))$ en $\text{g/kg}$.
  2. Rapidez del vector viento $\Vert{}\mathbf{V}_{\text{GFS}}\Vert{}_2 = \sqrt{U_{\text{GFS}}^2 + V_{\text{GFS}}^2}$.

### 2.3 Arquitectura `TrajectoryCoarseNet` ($24\text{ h} \to 8\text{ h}$ Anclada al Reinicio de $00\text{ UTC}$)

En lugar de predecir cada hora $t$ de forma independiente con una ventana estática de lags, reformular la Etapa 1 como un **modelo de trayectoria diaria** que evoluciona desde el reinicio del WRF a las $00\text{ UTC}$:

```
Entrada diaria (ciclo completo 00 UTC -> 23 UTC + contexto t+3, t+6 del día siguiente):
  X_seq: tensor (B, T=30, C_fis=16, H=17, W=13)

1. Codificador Espacial Compartido (por paso temporal t):
   h_t = Conv1x1(C_fis -> 96) + 2 x ResBlock2D(96, kernel=3, dropout=0.30)

2. Integrador Temporal de Trayectoria (sobre el eje T=30):
   - Estado inicial anclado en el reinicio: h_init = h_{t=00 UTC}
   - Bloque Bidireccional ConvGRU(96 -> 96) + TCN Dilatada (dilataciones d = 1, 2, 4)
   - Extraer los 8 pasos evaluados: t_eval in {00, 03, 06, 09, 12, 15, 18, 21} UTC

3. Proyección Fija y Predicción de Incrementos Diarios:
   Para cada bloque b in {5 (14x7), 7 (10x5)}:
     z_{t,b} = h_t @ M_b^T
     gi_{t,b} = GFS_interp_bloque(t, b)
     delta_{t,b} = Head_b([z_{t,b}, gi_{t,b}, mapa_celda(8)])   # inicializada en cero
     salida_{t,b} = gi_{t,b} + delta_{t,b}
```

* **Ventajas estructurales:**
  1. **Memoria física del ciclo diurno:** La `ConvGRU` bidireccional integra la acumulación de calor radiativo desde la mañana hasta las $21\text{ UTC}$ y utiliza el contexto futuro permitido por las reglas ($t+3, t+6$) para resolver transiciones sinópticas.
  2. **Regularización conjunta de las $8$ horas:** Entrenar simultáneamente sobre las $8$ horas del ciclo diario impide que la red sobreajuste picos aislados y reduce la varianza de estimación con $\approx 130$ días de entrenamiento.

### 2.4 Pérdida Anti-Atenuación de Energía Cinética para Viento ($U, V$)

Dado que $\text{Var}(\hat{c})/\text{Var}(c)$ en $V$ es apenas $0.29\text{--}0.41$, el MSE puro induce un colapso de amplitud hacia la media climatológica. Se debe añadir a la función de pérdida de Etapa 1 una penalización suave de dispersión espacial ($\lambda_{\text{disp}} \approx 0.03$) sobre las componentes horizontales del viento:

$$
\mathcal{L}_{\text{Etapa1}} = \frac{1}{\vert{}\mathcal{B}\vert{}} \sum_{b \in \mathcal{B}} \left[ \frac{1}{4} \sum_{k=1}^{4} \frac{\text{RMSE}_{k,b}}{c_k} + \lambda_{\text{disp}} \sum_{v \in \{U, V\}} \left\vert{} \text{std}_{\text{espacial}}(\hat{C}_{v,b}) - \text{std}_{\text{espacial}}(C_{v,b}) \right\vert{} \right]
$$

Este término preserva la amplitud física de los chorros de valle sin penalizar desplazamientos de fase menores.

---

## 3. Pilar III: Blindaje Termodinámico y Estadístico para el Tablero Privado

El conjunto de prueba privado ($\approx 23$ días de julio y agosto de 2024) transcurre en plena estación seca ($\text{RH}$ vespertina media $\approx 37\%$ frente a $\approx 62\%$ en el entrenamiento, $\text{AUC adversarial} = 0.996$).

### 3.1 Reparametrización Termodinámica Diferenciable a Humedad Específica ($q$)

La predicción aditiva directa de $\text{RH}$ seguida de un recorte duro $\text{clip}(0, 100)$ introduce dos riesgos severos en julio–agosto:
1. **No linealidad de Clausius-Clapeyron:** La sensibilidad $\partial \text{RH} / \partial T$ cambia drásticamente entre aire húmedo y aire seco.
2. **Sesgo positivo por truncamiento:** En tardes muy secas ($\text{RH}_{\text{real}} \approx 15\text{--}25\%$), recortar las fluctuaciones negativas en $0\%$ desplaza la media predicha hacia arriba.

**Solución diferenciable en PyTorch:**
* Entrenar una rama paralela de `etapa1_red` (o un subconjunto de semillas de B1) prediciendo **humedad específica $q$ ($\text{g/kg}$)** y temperatura $T$ ($\text{K}$).
* Calcular la presión atmosférica estática a partir del DEM de cada celda/bloque:

$$
P(z) = 1013.25 \exp\left(-\frac{z}{8434.5}\right)\text{ hPa}
$$

* Reconvertir de manera diferenciable $\hat{q}$ y $\hat{T}$ a $\widehat{\text{RH}}$ dentro del grafo de cómputo antes de evaluar la función de pérdida oficial:

$$
e_s(\hat{T}) = 6.112 \exp\left(\frac{17.67 (\hat{T} - 273.15)}{\hat{T} - 29.65}\right), \quad \hat{e} = \frac{\hat{q} \cdot P}{622 + 0.378 \cdot \hat{q}}, \quad \widehat{\text{RH}} = 100 \cdot \frac{\hat{e}}{e_s(\hat{T})}
$$

Bajo subsidencia seca invernal, $q$ varía de forma casi lineal con la altitud y nunca sufre truncamiento artificial en cero.

### 3.2 *Stacking* NNLS Ponderado por Régimen Sinóptico Seco

Al optimizar los pesos convexos finales ($\alpha_{v,h}$ y pesos de B1) sobre los $351$ instantes OOF de mayo–junio, ponderar cada instante $t$ según su proximidad sinóptica al régimen seco de `test.npz`:

$$
\omega_t = 1 + \beta \cdot \mathbb{I}\left(\overline{\text{RH}}_{\text{GFS}}(t) < Q_{0.33}(\overline{\text{RH}}_{\text{GFS, train}})\right), \quad \beta \approx 1.0
$$

Duplicar el peso muestral del tercil más seco de mayo–junio orienta la combinación lineal hacia los modelos que mejor generalizan bajo condiciones de subsidencia invernal.

### 3.3 Lista de Verificación Pre-Congelamiento ($3\text{--}4$ de Diciembre)

Antes de sellar los pesos definitivos para Kaggle y el producto Qasa, ejecutar estas tres auditorías diagnósticas (sin costo de GPU):

1. **Auditoría de sesgo por truncamiento en tardes secas:** Evaluar $\mathbb{E}[\widehat{\text{RH}} - \text{RH}]$ en las horas $18$ y $21\text{ UTC}$ del Corte 3 ($16\text{--}30$ de junio) filtrando por $\text{RH}_{\text{GFS}} < 40\%$. Si se detecta sesgo positivo por el recorte en $0\%$, incorporar la rama en humedad específica $q$ en la mezcla.
2. **Diagnóstico D6 específico sobre `etapa1_red` en `test.npz`:** Medir el porcentaje de valores fuera de rango y el desacuerdo entre las $5$ semillas de `etapa1_red` sobre las $792\text{ horas}$ de julio–agosto. Si el desacuerdo en julio–agosto supera $1.3 \times$ el desacuerdo de junio en alguna variable, aplicar un factor de contracción suave ($\times 0.85$) sobre $\alpha_{v,h}$ para esa variable.
3. **Verificación de amplitud térmica diurna ($T_{21\text{UTC}} - T_{12\text{UTC}}$):** Comprobar que los mapas espaciales aprendibles estáticos de `etapa1_red` no estén amortiguando el incremento natural del rango térmico diario en julio–agosto (cielos despejados) frente a febrero–mayo.

---

## 4. Estrategia Óptima para las 2 *Submissions* Finales y el Producto Qasa

El análisis de correlación de errores mostró que `A'` ($0.5179\text{ CV}$ / $0.51938\text{ público}$) y `B'` ($0.5165\text{ CV}$ / $0.51937\text{ público}$) tienen una correlación $\rho = 0.996$, lo que hace que usar ambas desperdicie la cobertura de varianza de la segunda entrega (valor esperado adicional $\approx +0.00004$), además de que `B'` arrastra la base `23_libre` con inflación de *stacking*.

* **Submission 1 (Ancla de Producto y Máxima CV Honesta):**
  * **Modelo:** `A'` actualizado con las mejoras del Pilar I y Pilar II que superen la regla de aceptación ($\Delta \text{CV} \ge +0.003$ con $\text{IC}_{90\%} > 0$ y Corte 3 sin degradación).
  * **Rol:** Garantiza el cumplimiento estricto de los $65\text{ puntos}$ del producto Qasa (`src/hackathon/motor.py`) con un tiempo de inferencia en CPU inferior a $16\text{ segundos}$ para $108\text{ horas}$.
* **Submission 2 (Cobertura de Diversidad Estructural / Régimen Seco):**
  * **Modelo:** Si `TrajectoryCoarseNet` (Pilar II) o la rama termodinámica en humedad específica $q$ (Pilar III) logran una mejora de $+0.0010\text{ a }+0.0028$ en CV honesta con buen desempeño en el Corte 3 (sin alcanzar el umbral de $+0.003$ para reemplazar `A'`), congelar esa arquitectura sobre la base `liviano` como **Final 2**. Al combinar una arquitectura secuencial/termodinámica distinta con regularización estricta, ofrece cobertura real frente al cambio de estación en los $23$ días del tablero privado.

---

## 5. Hoja de Ruta Operativa y Presupuesto ($\approx \text{US\$}10$ en Modal)

| Fase | Tarea Técnica | Costo / Tiempo Estimado | Criterio de Aceptación |
| :--- | :--- | :--- | :--- |
| **Fase 1** | Fusión horaria regularizada $\alpha_{v,h}$ + ponderación por tercil seco + auditoría pre-congelamiento en `test.npz` (D6 y sesgo en tardes secas). | CPU local ($\approx 30\text{ min}$, $\text{US\$}0$) | Mejora en OOF honesto de gran escala y ausencia de sesgo positivo en $\text{RH}$ seca. |
| **Fase 2** | Recalibración de U-Net B1 (`r2` y `r2_b7`) con $\sigma_{\text{nueva}}$ + *fine-tuning* híbrido de $8$ épocas con $50\%$ OOF real de Etapa 1. | Modal GPU ($\approx 25\text{ min}$, $\approx \text{US\$}2$) | Elevación de la tasa de transferencia gran escala $\to 3\text{ km}$ por encima del $44\%$ actual. |
| **Fase 3** | Entrenamiento de `TrajectoryCoarseNet` ($24\text{ h} \to 8\text{ h}$ anclada a $00\text{ UTC}$) con canales físicos ($\partial_x, \partial_y$, DEM grueso, forzado orográfico) y pérdida de dispersión en $(U, V)$. | Modal GPU ($\approx 45\text{ min}$, $\approx \text{US\$}4\text{--}5$) | Si $\Delta\text{CV} \ge +0.003$ ($\text{IC}_{90\%} > 0$), promover a **Final 1 (`A'`)**; si $+0.001\text{--}0.0028$, asignar a **Final 2**. |
| **Fase 4** | Rama paralela en humedad específica $q$ diferenciable (si la auditoría de Fase 1 detecta sesgo de truncamiento en $\text{RH}$). | Modal GPU ($\approx 25\text{ min}$, $\approx \text{US\$}2$) | Mejora específica en $\text{RMSE}_{\text{RH}}$ del Corte 3 ($16\text{--}30$ de junio). |
| **Fase 5** | Exportación de pesos finales a `motor/`, integración completa en `app/qasa_app.py`, validación con estaciones SENAMHI y cierre de documentación. | CPU local ($3\text{--}8$ de diciembre) | Reproducibilidad *byte-a-byte* de ambas *submissions* y entrega completa del producto ($65\text{ pts}$). |