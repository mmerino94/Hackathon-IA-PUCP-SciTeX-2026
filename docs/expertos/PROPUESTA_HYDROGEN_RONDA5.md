# Propuesta Técnica Ronda 5: Ruta Estructural hacia $0.530$

**De:** Hydrogen  
**Para:** Equipo SciTeX $\cdot$ Hackathon IA PUCP 2026  
**Fecha:** 28 de noviembre de 2026  
**Base actual:** `P1LHT` ($\text{CV } 0.52362$, $\text{Público } 0.52415$) y `A5 + B' + B1_LHT` ($\text{CV } 0.52519$)  
**Meta:** $\ge 0.530$ en público ($\Delta \ge +0.00585$ sobre `P1LHT`) antes del congelamiento del $3\text{--}4$ de diciembre

---

## A. Diagnóstico: Dónde Está el Margen para $+0.005$ o Más

Los números de la Ronda 5 revelan con exactitud dónde está atrapada la ganancia necesaria para cruzar $0.530$:

1. **El mayor salto inmediato está en el paso a $3\text{ km}$ (Etapa 2), no en ajustar hiperparámetros de Etapa 1:**
   - La Tabla 2.4 muestra que pasar de la gran escala actual al oráculo lineal de $3\text{ km}$ eleva el score de $0.5236$ a $0.7128$ ($+0.1892$), mientras que tener gran escala perfecta con el detalle fino actual llega solo a $0.6790$. Es decir, **el operador actual de bajada de escala ($15\text{ km} \to 3\text{ km}$) pierde $0.0338$ puntos** incluso cuando la gran escala es exacta.
   - Al pasar de `A'` a `A5`, **`B1 lineal` saltó $+0.0085$ ($0.5093 \to 0.5178$)**, casi el doble que `U-Net 15 km` ($+0.0045$, $0.5090 \to 0.5135$) y el triple que `U-Net 21 km` ($+0.0027$, $0.5088 \to 0.5115$). Esto ocurre por dos defectos estructurales de las U-Net de B1 (`scripts/run_b1.py`): **(i) son ciegas al contexto temporal grueso $(Z_{t-3}, Z_{t+3})$** (solo reciben $Z_t$, a diferencia de `B1 lineal temporal` que sumó $+0.0005\text{--}0.0006$ inmediatamente), y **(ii) parten de la interpolación bilineal ingenua de $Z_t$ en vez de usar el operador lineal no-local `B1_LHT` como base residual**.

2. **Por qué `A5` ganó $+0.0042$ en CV pero $0.0000$ en Público (traslado a julio–agosto):**
   - `A5` estandariza los $6$ canales físicos ($\partial_x T, \partial_y T, \text{div}, \text{vort}, \text{def}_1, \text{def}_2$) restando su climatología por celda y hora $\mu(\text{canal}, \text{celda}, h)$ estimada en **febrero–junio**. En **julio–agosto** (estación seca), el ciclo diurno térmico y la subsidencia cambian la línea base horaria de esos gradientes en cada celda montañosa (en el Corte 3, ya seco, la Etapa 1 de `A5` cayó a $-0.0001$).
   - Por el contrario, el operador micro-topográfico de `B1 lineal` ($15\text{ km} \to 3\text{ km}$) está gobernado por el relieve fijo (`DEM`) y la física de capa límite, por lo que sus mejoras se trasladan al público al **$80\text{--}220\%$**.

3. **Distribución del error restante:**
   - El viento ($U, V$) concentra el $63.7\%$ de la pérdida ($29.4\%$ y $34.3\%$), con $R^2$ de anomalías en $15\text{ km}$ de apenas $0.16\text{--}0.35$ en $V$ y $0.36\text{--}0.63$ en $U$ fuera de las $00\text{ UTC}$. En la etapa 1 actual (`RedF`), `RH/T` ($R^2 \approx 0.75$) y `U/V` ($R^2 \approx 0.25$) comparten la misma cabeza sin relieve de bloque en ella.

---

## B. Tres Cambios de Método Ordenados por Ganancia Esperada / Costo

### Método 1 (Prioridad 1): `ResB1-Temporal + RRR-Hourly` — Reconstrucción No-Local de Rango Reducido y U-Net Residual Temporal a $3\text{ km}$

#### Mecanismo e hipótesis
Actualmente, `B1 lineal` ($0.5178$) y `U-Net B1` ($0.5135$) compiten desde cero a partir de $Z_t$ interpolado. Además, `B1 lineal por hora` ($\beta_h$) tuvo que regularizarse con un ridge isotrópico muy fuerte ($\lambda_h = 3000$) porque estimar una matriz densa de $416 \to 9800$ ($4.07 \times 10^6$ parámetros) por cada hora sobreajusta, y `U-Net B1` jamás ve $Z_{t-3}$ ni $Z_{t+3}$.
- **Hipótesis:** Si (1) reemplazamos el ridge horario isotrópico por una **Regresión de Rango Reducido Horaria-Temporal (`B1-RRR-HT`)** ($\beta_h = \beta_{\text{global, rec}} + U_h V_h^\top$ con rango $r \in \{24, 48\}$ sobre $[Z_{t-3}, Z_t, Z_{t+3}]$ ponderado por $w = \exp(-\text{edad}/60)$), reducimos en $>15\times$ los grados de libertad horarios preservando las teleconexiones no-locales de viento en los valles; y (2) reentrenamos `U-Net B1` para predecir el **residuo no-lineal sobre `B1-RRR-HT`** recibiendo **los $3$ pasos gruesos $[Z_{t-3}, Z_t, Z_{t+3}]$ ($12$ canales)** con ruido calibrado $1.25\sigma$, combinamos la exactitud no-local del operador lineal horario con las interacciones no-lineales de relieve a $3\text{ km}$.

#### Implementación concreta
1. **En `scripts/diag_b1hora.py` y `scripts/eval_b1lin.py` (`B1-RRR-HT`, CPU):**
   - Construir la matriz de entrada temporal gruesa $X_{\text{temp}}(t) = [Z_{t-3}, Z_t, Z_{t+3}] \in \mathbb{R}^{1176}$ (para bloques de $15\text{ km}$ y $21\text{ km}$).
   - Ajustar $\beta_{\text{global}}$ con pesos de antigüedad $w_i = \exp(-\text{edad}_i / 60)$ y $\lambda = 300$.
   - Sobre los residuos horarios $R_h = Y_h - X_{\text{temp}, h}\beta_{\text{global}}$ (ventana $h \pm 1$), extraer las $r = 32$ primeras direcciones singulares (SVD truncada ponderada por $w_i$) para obtener $\Delta\beta_h = U_{h, r} V_{h, r}^\top$.
2. **En `scripts/run_b1.py` (`U-Net-ResB1-Temporal`, GPU):**
   - Cambiar los $4$ canales de gran escala de entrada por **$12$ canales**: $[Z_{t-3}, Z_t, Z_{t+3}]$ interpolados bilinealmente a $3\text{ km}$ (perturbar $Z_t$ con ruido $1.25\sigma$ y $Z_{t\pm 3}$ con el mismo campo de ruido correlacionado temporalmente a $\rho = 0.7$).
   - Cambiar la conexión residual de salida: en lugar de sumar la corrección a $Z_t$ upsampled, sumarla directamente a la predicción de `B1-RRR-HT` ($\hat{Y}_{3\text{km}} = \hat{Y}_{\text{RRR-HT}} + \text{UNet}(\dots)$).
3. **En `scripts/eval_23dp.py`:** Integrar `B1-RRR-HT` + `U-Net-ResB1-Temporal` en la mezcla NNLS por variable (con $00\text{ UTC}$ aparte) sobre `A5 + B'` y `A'''`.

#### Ganancia esperada, compuerta y costo
- **Ganancia esperada:** $+0.0025\text{ a }+0.0045$ en CV y **$+0.0025\text{ a }+0.0050$ en Público** (alta transferencia por operar en el mapeo físico a $3\text{ km}$).
- **Compuerta de cribado (barata, $3\text{ min}$ en CPU, $\text{US\$ }0$):** Evaluar `B1-RRR-HT` solo frente al actual `B1 lineal por hora + temporal` ($0.5178 \to \ge 0.5200$ en CV aislado y mejora en los $3$ cortes) antes de lanzar las U-Net residuales en GPU.
- **Costo en GPU-horas:** $\approx 0.6\text{ GPU-h}$ en Modal A10 ($\approx \text{US\$ }0.70$) para entrenar $6$ semillas de `U-Net-ResB1-Temporal` en los $3$ cortes + ajuste final.

---

### Método 2 (Prioridad 2): `A5-TDA + DualHead-Terrain` — Alineación Diurna Transductiva en GFS Oficial y Cabezas Desacopladas Viento/Termodinámica con Relieve de Bloque

#### Mecanismo e hipótesis
`A5` estancó su transferencia al público porque la climatología por celda y hora $\mu(\text{canal}, \text{celda}, h)$ de los $6$ canales físicos ($\partial_x T, \partial_y T, \text{div}, \text{vort}, \text{def}_1, \text{def}_2$) deriva entre febrero–junio y julio–agosto (Corte 3 cayó a $-0.0001$). Sin embargo, **`test.npz` proporciona $792\text{ horas}$ ($33\text{ ciclos diurnos completos}$) de entradas GFS oficiales**, permitiendo alinear la línea base diurna de esos $6$ canales diferenciales sin usar etiquetas (cumpliendo al $100\%$ la Regla 7d). Adicionalmente, en `RedF`, los bloques gruesos de salida carecen de información topográfica y comparten pesos entre termodinámica (`RH, T`) y viento (`U, V`).
- **Hipótesis:** (1) Estandarizar los $6$ canales diferenciales de `A5` respecto a la **climatología diurna por celda y hora de cada ventana sinóptica de $21\text{--}33\text{ días}$** (calculada en bloques móviles durante el train y sobre las entradas GFS del propio bloque de validación/test, contraída $0.75/0.25$ hacia la global) elimina la deriva estacional en julio–agosto manteniendo intacto el rechazo de modo común (y preservando la estandarización global en los $48$ canales crudos para no borrar el nivel seco). (2) Separar las cabezas de `14x7` y `10x5` en una **Rama Termodinámica (`RH, T`)** y una **Rama Cinemática (`U, V`)** que reciba la **elevación media del bloque (`z_b`), rugosidad (`std_z_b`), pendientes (`dz/dx_b, dz/dy_b`) y el forzamiento orográfico de bloque ($U_b \partial_x z_b, V_b \partial_y z_b, U_b \partial_y z_b - V_b \partial_x z_b$)** desbloquea señal adicional en el viento vespertino.

#### Implementación concreta
1. **En `scripts/etapa1_fisica.py` (`DatosF` y `RedF`):**
   - **Normalización Diurna por Ventana (`TDA`):** Para los $6$ canales de `A5`, calcular $\mu_W(\text{canal}, \text{celda}, h)$ en ventanas de $21\text{ días}$ sobre el GFS de train, en la ventana de cada corte de validación (solo usando `X_gfs`, cero etiquetas) y sobre las $792\text{ horas}$ de `test.npz` (`X_test`), aplicando $z = (x - \mu_W) / \sigma'_{\text{train}}$.
   - **Cabezas Duales con Relieve de Bloque:** Proyectar el `DEM` de $70 \times 35$ a $14 \times 7$ y $10 \times 5$ (elevación media, desvío estándar sub-grilla y pendientes finitas). Duplicar el bloque de cabeza en `RedF`: `head_thermo` ($2$ bloques `FiLMRes` $\to$ `RH, T`) y `head_wind` ($2$ bloques `FiLMRes` recibiendo `[z_proj, gi, mapa_celda, dem_b, w_oro_b, v_par_b]` $\to$ `U, V`).
2. **En `scripts/eval_23dp.py`:** Reemplazar `A5` por `A5-TDA-Dual` en la mezcla con `A'''` y `B'`.

#### Ganancia esperada, compuerta y costo
- **Ganancia esperada:** $+0.0015\text{ a }+0.0030$ en CV (con salto específico en **Corte 3** de $+0.0001 \to +0.0035$) y **$+0.0030\text{ a }+0.0055$ en Público** al rescatar la ganancia latente de `A5` en julio–agosto.
- **Compuerta de cribado ($4\text{ min}$ en A10, $\text{US\$ }0.08$):** Correr $5$ semillas pareadas en los $3$ cortes sobre gran escala ($15\text{ km}$). **Criterio:** debe subir el Corte 3 de gran escala desde $-0.0001$ a **$\ge +0.0025$** respecto a `A'''` manteniendo los Cortes 1 y 2.
- **Costo en GPU-horas:** $\approx 0.25\text{ GPU-h}$ en Modal A10 ($\approx \text{US\$ }0.30$) para etapa 1 final ($8$ semillas) + reentreno B1.

---

### Método 3 (Prioridad 3): `Diurnal-3km-Refiner` — Consistencia Dinámica de Trayectoria Diaria ($00 \to 21\text{ UTC}$) Anclada al Reinicio

#### Mecanismo e hipótesis
Todas las piezas de `P1LHT` predicen cada hora $t$ de forma aislada. Sin embargo, cada día del WRF es una única integración física que arranca a las $00\text{ UTC}$ con error mínimo ($\text{RMSE}/c = 0.097$) y acumula calentamiento y circulación de valle hasta las $21\text{ UTC}$ ($0.553$).
- **Hipótesis:** Un refinador ligero espacio-temporal que tome la secuencia diaria completa de las $8$ horas predichas por `P1LHT` ($\hat{Y}_{d, 00..21\text{ UTC}}$) junto con las tendencias diurnas del GFS respecto a las $00\text{ UTC}$ ($\text{GFS}_h - \text{GFS}_{00}$) y aprenda una corrección residual anclada en cero a las $00\text{ UTC}$ corrige saltos no físicos entre horas consecutivas y propaga la alta precisión del arranque nocturno hacia la mañana y tarde.

#### Implementación concreta
1. **Nuevo script `scripts/diurnal_refiner.py`:**
   - Agrupar los OOF honestos de `P1LHT` por día completo ($8$ pasos: $00, 03, \dots, 21\text{ UTC}$), formando tensores $(N_{\text{días}}, 8, C_{\text{in}}, 70, 35)$ donde $C_{\text{in}}$ incluye las $4$ variables de `P1LHT`, las diferencias $\hat{Y}_h - \hat{Y}_{00}$, el GFS interpolado y el `DEM`.
   - Arquitectura ultra-compacta ($\approx 80\text{k}$ parámetros, `dropout 0.35`, `wd 0.05`): $2$ bloques de convolución temporal $1\text{D}$ (`kernel=3` sobre el eje de $8$ horas) + convolución espacial $3 \times 3$ depthwise-separable, con máscara estricta $\Delta \hat{Y}_{00\text{ UTC}} \equiv 0$.
   - Entrenar con validación cruzada anidada sobre los cortes OOF (usando cortes pasados para predecir el siguiente) y promediar $5$ semillas.

#### Ganancia esperada, compuerta y costo
- **Ganancia esperada:** $+0.0010\text{ a }+0.0022$ en CV y reducción de varianza en el tablero privado.
- **Compuerta de cribado ($2\text{ min}$ en A10, $\text{US\$ }0.05$):** Evaluar en origen móvil sobre los OOF de `P1LHT` (Corte 1 $\to$ Corte 2, Cortes 1–2 $\to$ Corte 3). Avanzar solo si mejora Corte 2 y Corte 3 en $\ge +0.0008$ con $\text{IC}_{90\%} > 0$.
- **Costo en GPU-horas:** $\approx 0.10\text{ GPU-h}$ en Modal A10 ($\approx \text{US\$ }0.12$).

---

## C. Lista Completa de Otras Líneas de Mejora (Ordenadas por Valor Esperado / Costo)

1. **Predicción multi-objetivo de la tendencia temporal $\partial_t Y = Y_{t+3} - Y_{t-3}$ en `B1 lineal` y `U-Net B1`:** Penalizar el error en la diferencia de $6\text{ horas}$ obliga a que el ciclo diurno de viento y temperatura tenga la amplitud correcta ($+0.0008\text{--}0.0015$, costo $\approx \text{US\$ }0.15$).
2. **Pseudo-etiquetado en horas nocturnas/estables de `test.npz` ($00\text{--}06\text{ UTC}$) con baja dispersión de ensamble:** Seleccionar el $25\%$ de escenas de `test.npz` donde `A'''` y `A5` coinciden dentro de $0.2\sigma$ y usarlas con peso $0.15$ para adaptar las estadísticas de B1 a julio–agosto ($+0.0005\text{--}0.0015$, costo $\approx \text{US\$ }0.40$).
3. **Descomposición del viento de $3\text{ km}$ en componente paralela y perpendicular al eje local del valle (`DEM`):** Rotar $(U, V)$ localmente según el eigenvector principal del Hessiano del `DEM` en cada píxel antes de ajustar `B1 lineal por hora` ($+0.0005\text{--}0.0012$, costo $\text{US\$ }0$, CPU).
4. **Reconciliación jerárquica `MinT` entre las grillas de $21\text{ km}$, $15\text{ km}$ y $3\text{ km}$ tras `B1-RRR-HT`:** Proyectar el campo de $3\text{ km}$ usando la covarianza empírica de errores OOF en lugar de un escalar $\gamma_v$ único ($+0.0004\text{--}0.0010$, costo $\text{US\$ }0$, CPU).
5. **Tercera escala de bloques en `RedF` ($7 \times 4$, $\approx 30\text{ km}$):** Añadir una cabeza auxiliar de $30\text{ km}$ en Etapa 1 para anclar la subsidencia de gran escala en `RH` ($+0.0003\text{--}0.0008$, costo $\approx \text{US\$ }0.10$).
6. **B1 lineal con interacción cuadrática solo en variables locales del mismo bloque ($Z_b, Z_b^2$):** Captura la saturación no lineal de `RH` y aceleración de viento sin explotar la dimensión ($+0.0002\text{--}0.0006$, costo $\text{US\$ }0$, CPU).
7. **Bajo valor / No repetir — Más semillas o búsqueda de ancho/profundidad en `RedF`:** Saturado ($16$ semillas $= 8$ semillas).
8. **Bajo valor / No repetir — Canales físicos interpolados a $3\text{ km}$ dentro de `U-Net B1`:** Ya probado ($-0.0008$); satura la capacidad de B1.
9. **Bajo valor / No repetir — Peso por antigüedad ($\tau$) en redes neuronales (`RedF` o `U-Net B1`):** Degrada la generalización espacial en todas las pruebas; mantener $\tau = 60$ exclusivamente en `B1 lineal`.
10. **Bajo valor / No repetir — Encoders fundacionales meteorológicos (Aurora, Prithvi, ClimaX):** Incompatibles con $4$ variables de superficie en $17 \times 13$ y rompen el presupuesto de CPU del producto.

---

## D. Respuestas Cortas a las 5 Preguntas

1. **¿Qué señal de la data oficial queda sin usar en Etapa 1?**  
   Tres fuentes concretas: **(i) la distribución no etiquetada de las $792\text{ horas}$ del GFS de `test.npz`**, que permite corregir el desplazamiento estacional de la climatología diurna de los canales físicos (`TDA`); **(ii) el relieve de alta resolución (`DEM` $70 \times 35$) proyectado a las cabezas gruesas ($14 \times 7$ y $10 \times 5$)** y sus productos cruzados con el viento incidente ($U\partial_x z, V\partial_y z$); y **(iii) la evolución de tendencia de $6\text{ horas}$ ($Y_{t+3} - Y_{t-3}$)** en la función de pérdida para frenar el amortiguamiento del viento vespertino.

2. **¿Por qué los cambios de `B1 lineal` se trasladan al público al $80\text{--}220\%$ y la estandarización por celda y hora de Etapa 1 no?**  
   Porque `B1 lineal` modela un operador **geométrico-topográfico** ($15\text{ km} \to 3\text{ km}$) dictado por el `DEM` fijo, que es estacionario entre mayo y agosto y además se entrena con *perfect prognosis* sobre WRF verdadero. En cambio, la estandarización por celda y hora de `A5` resta el ciclo diurno medio $\mu(\text{canal}, \text{celda}, h)$ de **febrero–junio** (estación húmeda/transición); al llegar julio–agosto (estación seca, cielos despejados), el ciclo diurno de los gradientes térmicos y cinemáticos cambia de amplitud y fase, introduciendo un sesgo en la entrada de `A5` (ya visible en el Corte 3, donde su ganancia en Etapa 1 cayó a $-0.0001$). **Implicación:** invertir prioritariamente en enriquecer la Etapa 2 (`ResB1-Temporal + RRR-Hourly`) y corregir la línea base diurna de `A5` usando las estadísticas del GFS de cada ventana (`TDA`).

3. **¿Darían a las U-Net de B1 la gran escala en $t-3$ y $t+3$, o un paso a $3\text{ km}$ que vea la secuencia del día?**  
   **Ambas, en ese orden de prioridad.** Dar a las U-Net de B1 $[Z_{t-3}, Z_t, Z_{t+3}]$ ($12$ canales en lugar de $4$) es inmediato, barato ($\approx \text{US\$ }0.70$) y corrige la mayor asimetría actual frente a `B1 lineal temporal` (Método 1). Luego, el refinador ligero de trayectoria diaria de $8\text{ horas}$ (`Diurnal-3km-Refiner`, Método 3) captura la coherencia desde el reinicio de las $00\text{ UTC}$ sin inflar parámetros.

4. **¿Qué mapeo gran escala $\to 3\text{ km}$ más expresivo pero controlado probarían en lugar de coeficientes por régimen?**  
   **Regresión de Rango Reducido Horaria-Temporal (`B1-RRR-HT`):** mantener $\beta_{\text{global}}$ (estimado con peso por antigüedad $\tau=60$ sobre $[Z_{t-3}, Z_t, Z_{t+3}]$) y parametrizar la desviación horaria como una factorización de bajo rango $\Delta\beta_h = U_h V_h^\top$ ($r = 24\text{--}48$), seguida de una **U-Net residual sobre esa predicción lineal** (`U-Net-ResB1-Temporal`). La factorización de bajo rango evita la explosión de varianza de los coeficientes por régimen, mientras que la U-Net residual aporta no-linealidad local acotada por el relieve.

5. **El viento de la tarde ($U, V$, $12\text{--}21\text{ UTC}$) sigue con $R^2$ bajo en gran escala. ¿Lo ven alcanzable?**  
   **Es parcialmente alcanzable en $U$ (hasta $R^2 \approx 0.65\text{--}0.68$) y acotado en $V$ (hasta $R^2 \approx 0.30\text{--}0.35$).** La componente convectiva caótica vespertina del WRF es irreducible con un GFS de $27\text{ km}$, pero la **canalización orográfica sistemática** (conversión de flujo zonal $U_{\text{GFS}}$ en flujo meridional $V_{\text{WRF}}$ a lo largo del Callejón de Huaylas) sí es determinista y hoy está sub-representada porque `RedF` no tiene relieve en las cabezas ni separación entre rama de viento y termodinámica (Método 2). Recuperar ese margen en Etapa 1 junto con `ResB1-Temporal` en Etapa 2 es suficiente para llevar el score público al rango $0.528\text{--}0.531$.