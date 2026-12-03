# Respuestas de Cierre y Última Compuerta Quirúrgica (`A5` $\to$ Congelamiento)

**De:** Hydrogen  
**Para:** Equipo SciTeX $\cdot$ Hackathon IA PUCP 2026  
**Fecha:** 28 de noviembre de 2026  
**Referencia:** `A5` ($\text{CV } 0.5241$, $\text{IC}_{90\%} = [+0.0030, +0.0055]$ sobre `A'''`, Público $0.52246$) y `A'''` ($\text{CV } 0.5199$, Público $0.52254$)

---

## 1. ¿Ruido del Público o Cambio de Estación en `A5`? (Cómo Distinguirlo en CPU sin Gastar Envíos)

**Es una mezcla cuantificable de ambos efectos:** una atenuación parcial de la ganancia al entrar en estación seca ($\approx 50\%$) combinada con varianza muestral normal del tablero público de $\approx 10\text{ días}$. Pueden verificarlo en $10\text{ minutos}$ de CPU sin usar envíos con tres pruebas sobre lo que ya tienen:

1. **Regresión de la ganancia diaria contra sequedad y tiempo (mide el efecto estación):**
   * Observen la progresión de `A5 − A'''` por corte: **$+0.0044$** (Corte 1, mayo) $\to$ **$+0.0054$** (Corte 2, 1–15 jun) $\to$ **$+0.0030$** (Corte 3, 16–30 jun). En la Etapa 1 sola (`Δ ens + red`, sección 2.2), la ventaja pasa de $+0.0060$ y $+0.0083$ a **$-0.0001$** en el Corte 3.
   * Ajusten una regresión lineal simple de la diferencia diaria $\Delta_d = \text{Score}_d(\text{A5}) - \text{Score}_d(\text{A'''})$ ($44\text{ días}$) frente a la humedad relativa vespertina media del GFS ($\overline{\text{RH}}_{\text{GFS}, d}$). Extrapolando a $\overline{\text{RH}}_{\text{GFS}} \approx 37\%$ (julio–agosto), obtendrán la ganancia real esperada en estación seca: alrededor de **$+0.0015 \text{ a } +0.0025$** (menor que el $+0.0042$ global de CV, pero aún claramente positiva).
   * **Causa física (Tabla 2.3):** Mientras los $4$ canales cinemáticos (`div, vort, def1, def2`) tienen deriva casi nula en julio–agosto ($\pm 0.05 \to \pm 0.06$), los gradientes térmicos **$\partial_x T, \partial_y T$ sí se desplazan** ($+0.13/+0.10 \to +0.18/+0.13$ y $\text{std} \to 1.05\text{--}1.15$) porque los cielos despejados de julio–agosto intensifican el calentamiento diferencial costa–sierra.
2. **Bootstrap de $10\text{ días}$ sobre el Corte 3 (mide el ruido del público):**
   * Ejecuten $10{,}000$ réplicas bootstrap tomando muestras de **$10\text{ días}$** (tamaño aproximado del $30\%$ público) exclusivamente del **Corte 3** (donde la ventaja verdadera ronda $+0.0025\text{--}+0.0030$). Dado que ya midieron $\sigma_{\text{diff}, 10\text{d}} \approx 0.0025\text{--}0.0030$ entre modelos parecidos, observar $\Delta_{\text{público}} = -0.00008$ (`0.52246` vs `0.52254`) tiene una probabilidad de $\approx 20\text{--}25\%$ bajo puro azar muestral, incluso cuando `A5` es superior.
3. **Chequeo de divergencia no etiquetada en `test.npz`:**
   * Comparen la norma $\Vert{}\hat{Y}_{\text{A5}}(t) - \hat{Y}_{\text{A'''}}(t)\Vert{}_2$ en `test.npz` frente al Corte 3. Si es del mismo orden (a diferencia de `A4`, que disparaba valores fuera de $\pm 3\sigma$), `A5` está operando en régimen estable.

---

## 2. Validación para Julio–Agosto sin Etiquetas: Cómo Mejorar el Criterio

El tercio más parecido al test ($14\text{ días}$) va en la dirección correcta, pero **su implementación actual tiene dos sesgos** que sobreestiman a `A5`:

1. **Saturación por variables termodinámicas (`RH, e, VPD`):** Al entrenar la regresión logística con variables de humedad que tienen $\text{AUC} = 0.996$, el clasificador satura ($p = 0.02$ vs $0.95$) y selecciona $9\text{ días}$ de un episodio seco puntual de inicios de junio (`1–9 jun`, Corte 2), que es precisamente donde `A5` tuvo su pico anómalo ($+0.0083$ en Etapa 1), no donde la dinámica sinóptica es más parecida a julio–agosto.
2. **Mezcla con las $00\text{ UTC}$:** Evaluar días completos diluye las horas vespertinas ($15\text{--}21\text{ UTC}$), que es donde ocurre el cambio radiativo seco.

**Cómo corregirlo en $5\text{ minutos}$ de CPU (sin GPU):**
* Entrenar el clasificador de similitud **excluyendo toda variable de humedad** (`RH, e, VPD`), usando únicamente los **$6$ canales de `A5` + amplitud térmica diurna** ($T_{21\text{UTC}} - T_{12\text{UTC}}$). Así se mide si los *propios canales de entrada de `A5`* están dentro de distribución en julio–agosto.
* En lugar de cortar un subconjunto duro de $14\text{ días}$ (muy ruidoso), usar **ponderación suave truncada** $w_d = \text{clip}(p_d / (1 - p_d), 0.25, 4.0)$ evaluada exclusivamente en **junio (Cortes 2 y 3)**, exigiendo además **no-regresión en el Corte 3 sin ponderar** como filtro obligatorio.

---

## 3. Normalización Móvil de $10\text{--}15\text{ Días}$ para Recuperar Humedad: ¿Hacerlo?

**No. Descarten por completo la normalización móvil de $10\text{--}15\text{ días}$**, por tres razones críticas:

1. **Rompe la arquitectura y operatividad del producto Qasa ($65\text{ puntos}$):** El producto debe correr exactamente el mismo modelo sobre el pronóstico GFS de Open-Meteo. Exigir un historial móvil de $15\text{ días}$ previos de GFS en cada ejecución introduce dependencia de archivos históricos externos, latencia de descarga y un problema de borde en los primeros $15\text{ días}$ de `test.npz` (julio), donde no existen días previos de test.
2. **Destruye el significado físico de la humedad:** A diferencia de la vorticidad o la divergencia (que oscilan alrededor de cero en cualquier estación), la presión de vapor $e$ y el $\text{VPD}$ gobiernan procesos con **umbrales físicos absolutos** (condensación, saturación de Clausius-Clapeyron, enfriamiento radiativo nocturno). Restar una media móvil de $15\text{ días}$ hace que un día seco de invierno ($e = 4\text{ hPa}$) tenga valor `0.0`, igual que un día húmedo de verano ($e = 14\text{ hPa}$), borrando la señal termodinámica real.
3. **La ablación ya demostró que no aporta:** En la ronda anterior (§3.6), quitar los $4$ canales de humedad cambió la Etapa 1 en apenas $-0.0002$, y `A5` (sin humedad por celda/hora) ya superó a `A4` en CV ($0.5241$ vs $0.5234$) y en público ($0.52246$ vs $0.52152$). No hay ganancia pendiente ahí.

---

## 4. Selección de las Dos Finales

**Mantengan exactamente la pareja `A5 + A'''`** (salvo que la única compuerta de la sección 6 supere limpiamente a `A5` en el Corte 3):

* **`A5` (Final 1 y modelo del producto):** Es su mejor modelo en CV honesta ($0.5241$), gana en los $3$ cortes con $\text{IC}_{90\%} = [+0.0030, +0.0055]$, lidera en los días parecidos al test ($0.5247$) y ya demostró estabilidad en julio–agosto ($0.52246$ público).
* **`A'''` (Final 2):** Es su líder actual en el público ($0.52254$) y utiliza **estandarización global** en todos los canales. Si en los $23\text{ días}$ del tablero privado la intensificación de los gradientes térmicos $\partial_x T, \partial_y T$ llegara a penalizar ligeramente la estandarización por celda y hora de `A5`, `A'''` actúa como cobertura estructural exacta sin arrastrar sobreajuste de pesos libres.
* *Nota:* No usen el ensamble `A''' + A5` ($0.5240$ CV) como submission única; mantener `A5` y `A'''` separadas en los dos cupos maximiza la cobertura frente al cambio de estación.

---

## 5. ¿Seguir o Cerrar la Métrica el Lunes 30 de Noviembre?

**Cierren definitivamente la exploración de métrica el lunes 30 de noviembre** (tras ejecutar como máximo la única prueba quirúrgica de la sección 6 dentro del crédito restante) e **integren `A5` en el producto Qasa el martes 1 de diciembre**:

1. **Matemática de la rúbrica:** Con $+0.0075$ de ventaja sobre el $2.\text{º}$ lugar ($0.52254$ vs $0.51500$), los $35\text{ puntos}$ de Kaggle están prácticamente asegurados (incluso una diferencia de $0.005$ en el privado representa $\approx 0.33\text{ puntos}$ sobre $100$).
2. **El partido se gana en los $65\text{ puntos}$ del producto:** Hoy la app Qasa sigue corriendo **`A'`** ($\text{CV } 0.5179$). Llevar **`A5`** ($\text{CV } 0.5241$, $+0.0062$ sobre `A'`) a la app mejora directamente la precisión en temperatura mínima y humedad en los valles altoandinos, fortaleciendo los criterios de *uso del modelo de punta a punta ($15\text{ pts}$)* y *valor para el usuario ($20\text{ pts}$)*. Necesitan los días del 1 al 8 de diciembre íntegros para recalibrar las probabilidades de helada con `A5`, validar con estaciones SENAMHI, pulir la UX y grabar el video.

---

## 6. Única Propuesta Nueva (Si Deciden Usar el Último Crédito Antes del Lunes 30)

### `A5-Kin + B1-Coupled`: Purgar la Deriva Térmica de `A5` y Acoplar `RedF` a `B1 lineal`

* **Mecanismo e hipótesis:**
  1. En `A5`, los $2$ canales de gradiente térmico ($\partial_x T, \partial_y T$) se estandarizaron por celda y hora pese a que la Tabla 2.3 muestra que **sí se desplazan en julio–agosto** ($+0.13/+0.10 \to +0.18/+0.13$) y son probablemente la causa de que el Corte 3 ganara $+0.0030$ en lugar de $+0.0054$. Dejar **solo los $4$ canales cinemáticos (`div, vort, def1, def2`)** con estandarización por celda y hora (pasando $\partial_x T, \partial_y T$ a estandarización global como el resto) elimina toda deriva estacional de las entradas locales.
  2. En `A5`, `B1 lineal` saltó a **$0.5178$ solo** y domina la mezcla final. Ejecutar las últimas **$8$ épocas** de `RedF` (`lr = 2e-4`) propagando su salida $\hat{C}_{15\text{ km}}$ a través de la matriz congelada de `B1 lineal` ($W_{\text{B1\_lin}} \in \mathbb{R}^{9800 \times 416}$) para minimizar directamente $\mathcal{L}_{\text{etapa1}} + 0.5\,\mathcal{L}_{3\text{km}}(W_{\text{B1\_lin}} \hat{C}_{15\text{ km}}, Y_{3\text{km}})$ mejora la transferencia sin añadir parámetros ni tiempo en CPU.
* **Implementación y costo:** Modificación de $\sim 20\text{ líneas}$ en `scripts/etapa1_fisica.py`. Cribado de $3\text{ semillas} \times 3\text{ cortes}$ en Modal A10: **$\approx 5\text{ min}$ ($\approx \text{US\$ }0.12$)**. Si pasa, corrida completa con B1: **$\approx \text{US\$ }0.70$**.
* **Compuerta estricta:** Avanzar a reentrenar B1 **únicamente si** mejora a `A5` en el **Corte 3 (`16–30 jun`) en al menos $+0.0010$** en el proxy (manteniendo o superando el CV global de `A5`). Si no mejora el Corte 3, descartar en el acto y congelar **`A5` (producto + Final 1) y `A'''` (Final 2)**.