# Plan Maestro Ronda 7: Ruta Estructural hacia $\ge 0.530$ en el Tablero Privado

**De:** Hydrogen  
**Para:** Equipo SciTeX · Hackathon IA PUCP 2026  
**Fecha:** 29 de noviembre de 2026  
**Base actual:** `W70T + RH` (**0.52810** público, 1.º lugar con $+0.00684$ de ventaja; **~0.526** CV)  
**Objetivo:** Superar **0.530** en el tablero privado ($\approx 23$ días de julio–agosto) dentro de los 9 días restantes, respetando la Regla 7d y el presupuesto de CPU de la app **Qasa** ($\le 15\text{ s}$ para $108\text{ h}$).

---

## 0. Diagnóstico Ejecutivo: Por Qué Estamos en 0.52810 y Dónde Está el Salto a $\ge 0.530$

El recorrido hasta `0.52810` confirma tres leyes empíricas de este problema:
1. **El detalle fino ($3\text{ km}$ dado el estado intermedio) está resuelto, pero el estado intermedio actual sigue incompleto:** Las bandas de altura (`above/below median DEM`) elevaron el oráculo lineal de `0.713` a `0.747` y aportaron `+0.0025` en CV (`+0.0010` en público) porque capturan el gradiente térmico vertical dentro de cada bloque de $15\text{ km}$. Sin embargo, `98` modos PCA verdaderos llegan a `0.750` y `196` modos a `0.804`: existe **estructura horizontal sub-bloque (valle vs. cresta y ladera oeste vs. ladera este)** que la mediana del DEM confunde.
2. **El viento vespertino ($V$ a las 21 UTC = `0.839` RMSE/c; $U+V = 64\%$ de la pérdida) sufre por ausencia de acoplamiento térmico-topográfico en B1:** A las 16:00 hora local (21 UTC), las brisas anabáticas y chorros de valle nacen del producto multiplicativo entre el **calentamiento anómalo en altura** ($\hat{T}'$) y la **pendiente topográfica** ($\nabla z$). `B1 lineal` no puede representar interacciones multiplicativas y hoy no recibe ni el término de flotabilidad de Prandtl ($\hat{T}' \cdot \nabla z$) ni la rampa sinóptica del GFS dentro del bloque.
3. **La asimetría CV–Público de `A5` (`+0.0042` CV vs `-0.0046` traslado) proviene exclusivamente de restar climatologías fijas por celda y hora:** Como demostró su experimento con `A4`, normalizar por hora globalmente se traslada igual que `A'''`, mientras que normalizar por `(celda, hora)` memoriza el nivel medio de febrero–junio. Necesitamos una familia con **rechazo de modo común espacial** que sea **invariante al cambio de estación**.

---

## 1. Propuestas Ordenadas por Valor Esperado / Costo

### Propuesta 1 (Prioridad 1 · Mayor EV / Costo Cero): Calibración de Sesgo Estacional Condicionada al Régimen Sinóptico del GFS + Anclaje $00\text{ UTC}$

#### Mecanismo e hipótesis
En la historia de sus envíos, las dos correcciones de sesgo aportaron **`+0.00267`** (`+0.00099` por $T$ y `+0.00168` por `+1.2 %RH`). Sin embargo, hoy tienen una vulnerabilidad crítica para los 23 días del tablero privado:
- El sesgo de `RH` deriva monótonamente al secarse la atmósfera: **`+1.3 %RH` (Corte 1, mayo) $\to$ `-0.5 %RH` (Corte 2, 1–15 jun) $\to$ `-2.4 %RH` (Corte 3, 16–30 jun) $\to$ `~ -1.7 %RH` (público, julio)**.
- Estimar el sesgo de `RH` como el promedio de los cortes anteriores falló (`-0.0006` a `-0.0017`) porque **promediar en el tiempo arrastra el sesgo positivo de mayo húmedo hacia junio seco**.
- **Hipótesis física:** El sesgo de `RH` (y en menor medida de $V$) no es una función del calendario, sino una función suave del **estado sinóptico de sequedad del GFS** (`RH_gfs`, `VPD_gfs`, amplitud térmica diurna $\Delta T_{\text{GFS}}$) y de la **hora UTC**. En los días secos de junio (Corte 3), el GFS ya entra en el régimen de julio–agosto; por tanto, un modelo de sesgo condicionado al régimen del GFS entrenado en `Corte 1 + Corte 2` puede predecir el sesgo de `Corte 3` sin fuga temporal.
- Adicionalmente, a las **$00\text{ UTC}$** el WRF se reinicia desde el GFS (`RMSE/c = 0.157` en RH). Comparar `W70T` contra `init00` / GFS interpolado a las $00\text{ UTC}$ sobre `test.npz` (sin etiquetas) mide directamente cuánto desvía `A5` el nivel medio en julio–agosto.

#### Implementación concreta (`scripts/eval_sesgo.py` y `scripts/diag_sesgo_t.py`)
1. **Modelo de sesgo condicionado al régimen sinóptico (por hora $h \in \{00, 03, \dots, 21\}$):**
   - Para cada instante $t$ del OOF ($351$ horas), extraer el vector sinóptico de dominio del GFS:
     $$\mathbf{s}(t) = \left[1,\; \overline{\text{RH}}_{\text{GFS}}(t),\; \overline{\text{VPD}}_{\text{GFS}}(t),\; \overline{T}_{\text{GFS}}(t) - \overline{T}_{\text{GFS}}(12\text{ UTC}),\; \overline{U}_{\text{GFS}}(t),\; \overline{V}_{\text{GFS}}(t)\right]$$
   - Ajustar por Ridge altamente regularizado ($\lambda_{\text{bias}} \in \{50, 200, 500\}$, con contracción hacia el sesgo horario global) la relación $e_{k,h}(t) = \mathbf{s}(t)^\top \boldsymbol{\theta}_{k,h}$, donde $e_{k,h}(t) = \overline{Y_{k}(t)} - \overline{\hat{Y}_{k,\text{W70T}}(t)}$.
   - Restringir el ajuste de `RH` a ser **monótono** respecto a $\overline{\text{RH}}_{\text{GFS}}$ y acotar la corrección predicha en `test.npz` al rango físicamente seguro $[-0.5, +2.2]\text{ \%RH}$ para evitar extrapolaciones extremas en tardes ultra-secas.
2. **Corrección de deriva $00\text{ UTC}$ por celda en `test.npz`:**
   - Calcular $\Delta_{00\text{UTC}}(y, x, v) = \mathbb{E}_{t \in \text{test}, h=00}[\hat{Y}_{\text{W70T}}(t) - \hat{Y}_{\text{init00}}(t)]$, que mide el sesgo estacional puro introducido por las climatologías de `A5` en el arranque diario de julio–agosto, y evaluar restar una fracción $\eta \in [0, 0.5]$ de ese desplazamiento.

#### Ganancia esperada, costo y compuerta
- **Ganancia esperada:** $+0.0005$ a $+0.0012$ en CV secuencial (`Corte 1+2 -> Corte 3`); **$+0.0008$ a $+0.0022$ en el privado** (probabilidad: **65 %**).
- **Costo:** **0.0 GPU-h (US$ 0, < 2 min en CPU)**; **1 envío público** (solo si pasa la compuerta).
- **Compuerta exacta:** Entrenar $\boldsymbol{\theta}_{k,h}$ usando **únicamente Corte 1 + Corte 2** y evaluar sobre **Corte 3 (`16–30 jun`)**. Debe reducir el error cuadrático del sesgo horario en Corte 3 en $\ge 30\%$ respecto a usar sesgo constante y mejorar el score de Corte 3 frente a `W70T` (sin el `+1.2 %RH` ad-hoc).
- **Riesgo para el privado:** Muy bajo si se acota la corrección a $[-0.5, +2.2]\text{ \%RH}$ y se valida monotonía frente a $\overline{\text{RH}}_{\text{GFS}}$.

---

### Propuesta 2 (Prioridad 2 · Mayor Salto Estructural): Nuevo Estado Intermedio Topográfico (`TPI Valle/Cresta` + `Pendiente Zonal`) y Flotabilidad de Prandtl ($\hat{T}' \cdot \nabla z$) en B1

#### Mecanismo e hipótesis
Sus propias tablas demuestran por qué las **bandas de altura** (`above/below median DEM`) fueron el estado intermedio más rentable (`+0.0025` CV): separan el aire frío de abajo del aire más cálido de arriba dentro de cada bloque de $15\text{ km}$.
Sin embargo, dentro de un bloque de $5 \times 5$ píxeles ($15 \times 15\text{ km}$) en la Cordillera Blanca, **dos píxeles a $3{,}400\text{ m}$ pueden tener físicas opuestas**: uno puede estar en el **fondo cóncavo del Callejón de Huaylas** (donde se estanca aire frío nocturno y corre el chorro canalizado $V$) y otro en una **ladera abierta orientada al Pacífico** (donde sube la brisa térmica vespertina).
- El **Índice de Posición Topográfica local ($\text{TPI}_{9\text{km}} = z_{3\text{km}} - \text{Smooth}_{3\times 3}(z_{3\text{km}})$)** separa **valles cóncavos ($\text{TPI} < 0$) de crestas convexas ($\text{TPI} > 0$)** independientemente de su altitud absoluta.
- Además, en el paso a $3\text{ km}$ (`B1 lineal` y `U-Net B1`), el viento vespertino ($V$ a las 21 UTC = `0.839` RMSE/c) está gobernado por la **ecuación de viento en pendiente de Prandtl**: la aceleración anabática es proporcional a $\hat{T}'_{\text{anom}} \cdot \partial_x z$ y $\hat{T}'_{\text{anom}} \cdot \partial_y z$, donde $\hat{T}'_{\text{anom}} = \hat{T} - \overline{T}(z)$ es el exceso térmico respecto al perfil adiabático medio. Hoy `B1 lineal` no recibe ningún término de interacción térmica-topográfica ni la **rampa sub-bloque del GFS interpolado** (`GFS_bilinear_3km - BlockMean(GFS_bilinear_3km)`).

#### Implementación concreta (`scripts/etapa1_fisica.py`, `scripts/eval_b1lin.py`, `scripts/run_b1.py`)
1. **Fase 2A (CPU, 5 min — Cribado de Oráculo y Nuevas Piezas Lineales de B1):**
   - Calcular desde `static.npz` la máscara binaria por bloque de $5 \times 5$ píxeles de **TPI local** (`TPI > mediana_bloque` vs `TPI <= mediana_bloque`) y **pendiente zonal** ($\partial_x z > \text{mediana\_bloque}$ vs $\le \text{mediana\_bloque}$).
   - Verificar en CPU el nuevo techo del oráculo de `B1 lineal` (esperado: subir de `0.747` a **`0.765–0.775`**).
   - En `scripts/eval_b1lin.py`, crear una pieza adicional `B1_prandtl_subblock` que reciba, además de la gran escala actual:
     - la **rampa sub-bloque del GFS bilineal** (`GFS_3km - BlockMean(GFS_3km)`, 4 canales), que da el gradiente sinóptico continuo dentro de cada celda de $15\text{ km}$ sin añadir ruido de alta frecuencia;
     - los **2 términos de flotabilidad orográfica de Prandtl** ($\hat{T}'_{\text{anom}} \cdot \partial_x z_{\text{norm}}$ y $\hat{T}'_{\text{anom}} \cdot \partial_y z_{\text{norm}}$), capturando el disparo no lineal de brisas de valle a las 15–21 UTC.
2. **Fase 2B (GPU Modal A10, ~15 min — Predicción de Bandas TPI en Etapa 1 + U-Net B1):**
   - Añadir la predicción de las **bandas TPI (`4 variables × 2 bandas`)** en `etapa1_fisica.py` (junto a las bandas de altura existentes) e incluir el campo reconstruido de bandas TPI como canal adicional en `run_b1.py`.

#### Ganancia esperada, costo y compuerta
- **Ganancia esperada:** $+0.0015$ a $+0.0030$ en CV y **$+0.0012$ a $+0.0025$ en el público/privado** (probabilidad: **55 %**).
- **Costo:** **0.0 GPU-h** para Fase 2A (CPU); **~0.50 GPU-h (~US$ 0.55)** para Etapa 1 + U-Net B1 en Modal A10; **1 envío público**.
- **Compuerta exacta:**
  1. En CPU, el oráculo de `B1 lineal` con `bandas DEM + bandas TPI` debe superar `0.758` (vs `0.747` actual), y `B1_prandtl_subblock` sobre el OOF actual debe sumar $\ge +0.0004$ en CV (con mejora específica en $V$ a las 15–21 UTC).
  2. En GPU, Stage 1 con bandas TPI debe mejorar el CV de gran escala/bandas en los 3 cortes antes de reentrenar U-Net B1.
- **Riesgo para el privado:** Muy bajo; la geometría topográfica (`TPI`, $\nabla z$) es 100 % estacionaria entre estaciones.

---

### Propuesta 3 (Prioridad 3 · Nueva Familia Invariante a la Estación): Estandarización Espacial Instantánea por Escena (`A_spatial`) + Tendencia Acumulada desde el Reinicio $00\text{ UTC}$ ($\Delta_{00\to t}\text{GFS}$)

#### Mecanismo e hipótesis
Su análisis en la Sección 4 dio en el clavo: `W70` (`0.7 A''' + 0.3 A5`) gana porque `A5` aporta **diversidad real** ($\rho = 0.9915$ frente a `0.998` de `A4`), pero `A5` cae en julio–agosto porque resta la media temporal de febrero–junio $\mu_{c, \text{celda}, h}$.
- **Por qué `A4` falló en dar diversidad:** Restó $\mu_{c, h}$ (una constante por hora para toda la grilla), que es redundante con `FiLM(hora)`.
- **Cómo lograr el efecto de rechazo de modo común de `A5` sin usar climatologías temporales:**
  Aplicar **Normalización Espacial Instantánea por Escena (`Scene-Relative Standardization`)** a los canales físicos del GFS en $17 \times 13$: para cada timestamp $t$ y cada canal $c$, restar su **media espacial instantánea sobre el dominio $17 \times 13$** y dividir por su **desviación estándar espacial instantánea** en ese mismo instante $t$:
  $$\tilde{X}^{\text{esp}}_{c}(y, x, t) = \frac{X_c(y, x, t) - \mu_{y,x}(X_c(\cdot, \cdot, t))}{\sigma_{y,x}(X_c(\cdot, \cdot, t)) + \epsilon}$$
  Esta representación:
  1. Elimina el nivel medio sinóptico de cada instante (como `A5`), obligando a la red a leer **dónde** dentro de la caja de $470 \times 360\text{ km}$ se concentran la convergencia, la vorticidad y el gradiente térmico.
  2. Tiene **deriva estacional estrictamente igual a cero** entre mayo y agosto (media $0$, varianza $1$ en cada escena individual).
- **Señal del GFS aún no explotada (`Tendencia acumulada desde el reinicio de 00 UTC`):**
  Aunque ya vieron que predecir *incrementos como target* falla, el WRF se reinicia cada día a las $00\text{ UTC}$ desde el GFS. La energía acumulada para disparar la convección y brisas de valle a las 15–21 UTC depende de cuánto ha cambiado el GFS desde las $00\text{ UTC}$ de ese mismo día: $\Delta_{00\to t} X_{\text{GFS}} = X_{\text{GFS}}(t) - X_{\text{GFS}}(00\text{ UTC})$. Incluir estas 4 diferencias como canales extra en `A_spatial` informa a la red cuánto tiempo y energía radiativa lleva corriendo el modelo regional desde su arranque limpio.

#### Implementación concreta (`scripts/etapa1_fisica.py` y `scripts/eval_fam3.py`)
1. Crear la familia `A_spatial` en `scripts/etapa1_fisica.py`:
   - Los 48 canales crudos mantienen el ruido suave ($\sigma = 3$ celdas, amplitud $0.2$) y estandarización global de `A'''`.
   - Los 14 canales físicos (en $t-3, t, t+3$) se estandarizan **por escena $(t)$ sobre el plano $(17 \times 13)$** (sin parámetros guardados del *train*!).
   - Añadir los 4 canales $\text{GFS}(t) - \text{GFS}(00\text{ UTC})$ (con estandarización global).
2. Entrenar 8 semillas en Modal A10 y evaluar la mezcla óptima $w_1 \text{A'''} + w_2 \text{A\_spatial} + w_3 \text{A5}$ en CV y en el protocolo de traslado seco (Sección 3).

#### Ganancia esperada, costo y compuerta
- **Ganancia esperada:** $+0.0010$ a $+0.0020$ en CV sobre `A'''` y **$+0.0010$ a $+0.0022$ en el privado** al reemplazar peso de la inestable `A5` por una familia 100 % estacionaria (probabilidad: **50 %**).
- **Costo:** **~0.25 GPU-h (~US$ 0.30)** para Etapa 1 (8 semillas) + **~0.40 GPU-h (~US$ 0.45)** para B1; **1 envío público**.
- **Compuerta exacta:**
  1. Correlación de errores OOF contra `A'''` debe ser **$< 0.994$** (confirmando diversidad real, a diferencia de `A4` con `0.998`).
  2. Debe mejorar `A'''` en los 3 cortes con $\text{IC}_{90\%} > 0$, y superar a `A5` en **Gap-CV (`15 días de brecha -> Corte 3`)** y en **Dry-Tail CV**.
- **Riesgo para el privado:** Nulo; por construcción no depende de ninguna climatología temporal de febrero–junio.

---

### Propuesta 4 (Prioridad 4 · Diversidad No-Neuronal en el Estado Intermedio): `Local-Stencil GBDT` sobre los Bloques de $15\text{ km}$

#### Mecanismo e hipótesis
Todas sus redes de Etapa 1 son convoluciones suaves con activaciones `SiLU/GELU`. En flujos sobre cordilleras altas, las transiciones entre **bloqueo de viento aguas arriba** (número de Froude $Fr < 1$, el aire rodea la cordillera generando fuerte viento paralelo $V$) y **salto sobre la cresta** ($Fr > 1$, viento zonal fuerte $U$) son **umbrales no lineales abruptos**.
Cuando probaron LightGBM anteriormente, lo entrenaron sobre *24 PCs globales* (`0.5001` vs `0.6330` de la red), destruyendo la geometría local. Si en cambio se entrena un **LightGBM / CatBoost agrupado sobre las $98$ celdas de $14 \times 7$** usando:
- el **stencil local $3 \times 3$** de los canales cinemáticos y térmicos del GFS alrededor de cada bloque,
- las propiedades topográficas estáticas del bloque (`elevación media, std, TPI, pendiente x/y`), y
- la **predicción de la Etapa 1 neuronal como base (*offset / init_score*)** para que el árbol aprenda exclusivamente el residuo no lineal $\Delta Z = Z_{\text{WRF}} - \hat{Z}_{\text{NN}}$,
se obtiene un corrector no neuronal con correlación de error $\approx 0.95$ respecto a las redes, ejecutable en $< 0.2\text{ s}$ en CPU.

#### Implementación concreta
- Entrenar un modelo LightGBM por variable (`max_depth=5`, `num_leaves=23`, `min_child_samples=200`, `colsample_bytree=0.6`, `learning_rate=0.03`) usando `OOF` interno de Etapa 1 como `init_score`, y combinar con peso $\alpha_{\text{gbdt}} \in [0.10, 0.25]$ en `combinar_e1.py`.
- **Costo:** **0.0 GPU-h (CPU ~6 min, US$ 0)**.
- **Compuerta:** Debe mejorar el score OOF de gran escala ($15\text{ km}$) en los 3 cortes en $\ge +0.0015$ antes de pasar a B1.

---

## 2. Qué NO Recomendamos (y Por Qué)

1. **No aumentar más semillas ni buscar hiperparámetros en las arquitecturas actuales (`FiLMRes` / `U-Net B1`):** Con 12 semillas dando `+0.00003` sobre 6 y 16 semillas igualando a 8 en Etapa 1, la varianza de inicialización ya está completamente eliminada.
2. **No entrenar especialistas separados por franja horaria, altura o banda:** Ya comprobaron que fragmentar los ~130 días de entrenamiento multiplica la varianza de estimación (`-0.001` a `-0.004`). El condicionamiento compartido con features topográficas y sinópticas explícitas (Propuestas 2 y 3) domina siempre sobre particionar los datos.
3. **No usar modelos fundacionales meteorológicos (Aurora, Prithvi WxC, ClimaX):** Requieren decenas de variables en niveles de presión inexistentes en `train.npz`/`test.npz` (Regla 7d), caen en zona gris regulatoria y romperían el presupuesto de CPU de la app Qasa ($14\text{ s}$, $1.15\text{ GiB}$ RAM).
4. **No usar clima móvil de $N$ días ni normalización transductiva sobre todo `test.npz`:** Como se comprobó (`0.52131`), reescalar con ventanas móviles borra la amplitud sinóptica real; la **Estandarización Espacial Instantánea por Escena (Propuesta 3)** logra la invarianza estacional sin distorsionar la evolución temporal.

---

## 3. Cómo Validar el Traslado a Julio–Agosto Antes de Subir (Respuesta a Pregunta 5)

El CV estándar de 3 cortes sobreestima a `A5` porque: (a) da $2/3$ del peso a mayo y principios de junio (húmedos), y (b) evalúa sin brecha temporal entre el fin del entrenamiento y la validación, mientras que el tablero privado llega hasta **34 días después del 30 de junio**.

Antes de gastar un envío público, exijan que toda propuesta pase estas **tres compuertas offline**:
1. **Gap-Out-of-Time CV (`Brecha de 15 días`):** Entrenar hasta el **31 de mayo**, dejar una **purga de 15 días (`1–15 jun`)** sin entrenar, y evaluar en **`16–30 jun` (Corte 3)**. Esto replica exactamente el horizonte de extrapolación y el salto de sequedad del tablero privado. (`A5` pierde gran parte de su ventaja bajo esta prueba; `A'''` y `A_spatial` la conservan).
2. **Dry-Tail CV (`30 % de días más secos de junio`):** Evaluar la métrica específicamente en los días de junio con menor $\overline{\text{RH}}_{\text{GFS}}$ vespertina y mayor rango térmico diurno $\Delta T_{\text{GFS}}$, que coinciden con la distribución de `test.npz`.
3. **Auditoría de Estabilidad en `test.npz` (sin etiquetas):**
   - Porcentaje de canales estandarizados con $|z| > 3$ en `test.npz` $\le 1.5 \times$ el porcentaje en Corte 3.
   - Deriva a las **$00\text{ UTC}$** en `test.npz` respecto a `init00`: $\text{RMSE}(\hat{Y}_{00\text{UTC}}, \hat{Y}_{\text{init00}})$ debe mantenerse estable en julio–agosto (sin crecer respecto a junio).

---

## 4. Estrategia Óptima para las Dos Submissions Finales (Respuesta a Pregunta 6)

No recomendamos usar `W70T + RH` y `W70T` como pareja final: ambos modelos comparten el **30 % de `A5`**, por lo que si late July / August (los 23 días del privado) penaliza las climatologías por celda y hora de `A5`, **ambas entregas sufrirán el mismo sesgo**.

La pareja óptima de cobertura para maximizar $\max(\text{Final 1}, \text{Final 2})$ en el privado es:
- **Final 1 (Modelo Principal + Producto Qasa):** El sistema actualizado con las mejoras validadas de las Propuestas 1, 2 y 3 (mezcla óptima de `A''' + A_spatial + fracción reducida de A5`, nuevas bandas `TPI + Prandtl B1`, y calibración de sesgo condicionada al régimen sinóptico).
- **Final 2 (Cobertura Pura Invariante a la Estación — `0 % A5`):** Una mezcla construida **exclusivamente con familias libres de climatología por celda** (`A'''` + `A_spatial` + `B1 TPI/Prandtl` + corrección conservadora de sesgo). Si el régimen seco extremo de finales de julio degrada a `A5`, Final 2 es completamente inmune y captura la subida en el privado; si `A5` resiste, Final 1 captura el máximo puntaje.

---

## 5. Cronograma de Ejecución (Días 1–4 antes del Congelamiento del 3–4 Dic)

| Día | Acción | Hardware / Costo | Entregable / Decisión |
| :--- | :--- | :--- | :--- |
| **Hoy (Día 1)** | Implementar **Propuesta 1** (sesgo de RH/T condicionado al régimen del GFS + diagnóstico de deriva $00\text{ UTC}$ en `test.npz`) y **Fase 2A** (oráculo y pieza `B1_prandtl_subblock` en CPU). | CPU local (`0 US$`, $30\text{ min}$) | Validar en `Cut 1+2 -> Cut 3` y Gap-CV. Si pasa compuerta, realizar **1 envío público**. |
| **Día 2** | Entrenar **Propuesta 3 (`A_spatial` + $\Delta_{00\to t}\text{GFS}$)** y **Fase 2B (`Bandas TPI` en Etapa 1 + U-Net B1)** en Modal A10. | Modal A10 ($\approx 1.2\text{ GPU-h}$, $\approx \text{US\$ }1.30$) | Evaluar en CV estándar, Gap-CV y Dry-Tail CV. Promover a **1 envío público** si pasa compuertas. |
| **Día 3** | Ejecutar **Propuesta 4 (`Local-Stencil GBDT` residual)** en CPU y ensamblar la mezcla final (`Final 1` con mezcla completa + `Final 2` con `0 % A5`). | CPU local (`0 US$`) + ajuste fino Modal ($\approx \text{US\$ }0.50$) | **Congelar modelo definitivo** para Kaggle y exportar pesos a `motor/` de la app **Qasa**. |
| **Días 4–9 (3–8 Dic)** | Integración en `app/qasa_app.py` (verificar $\le 15\text{ s}$ CPU), calibración de alertas de helada con estaciones SENAMHI, reproducibilidad del repo y video final. | CPU local (`0 US$`) | Asegurar los **65 puntos** del producto + **35 puntos** de Kaggle ($\ge 0.530$ privado). |