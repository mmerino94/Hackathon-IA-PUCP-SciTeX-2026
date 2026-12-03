# Propuesta Técnica y Plan de Cierre para Maximizar la Métrica (28 de Noviembre)

**De:** Hydrogen (Experto A)  
**Para:** Equipo SciTeX · Hackathon IA PUCP 2026  
**Fecha:** 28 de noviembre de 2026  
**Objetivo:** Superar el techo actual (`CV 0.5179` / `Público 0.51938`) con $\Delta\text{CV} \ge +0.003$ antes del congelamiento del $3\text{--}4$ de diciembre, manteniendo compatibilidad total con la app Qasa ($\text{CPU}$, $< 15\text{ s}$).

---

## 1. Diagnóstico: Dónde Está el Margen Real y Por Qué Fallaron las Pruebas del 27 Nov

### 1.1 La aritmética del techo actual
Sus mediciones de la Sección 4 cierran tres debates de forma definitiva:
1. **El detalle fino ($3\text{ km}$ dado $15\text{ km}$) está agotado:** El score «solo fino» de `A'` es **`0.6760`** frente al oráculo lineal de **`0.675`**. Invertir más cómputo en arquitecturas de B1 buscando detalle sub-bloque tiene retorno esperado nulo.
2. **El $100\%$ del margen está en la gran escala del viento ($03\text{--}21\text{ UTC}$):** En `A'`, $U$ y $V$ explican el **$63.5\%$ de la pérdida total** ($29.3\%$ y $34.2\%$), con $R^2$ de anomalías en la grilla de $15\text{ km}$ de apenas **`0.37–0.58` en $U$** y **`0.20–0.37` en $V$** entre las $03$ y las $21\text{ UTC}$, además de una severa subdispersión ($\text{Var}(\hat{c})/\text{Var}(c) \approx 0.29\text{--}0.41$ en $V$).
3. **La brecha entre la entrada de B1 (`0.6394`) y la gran escala de la salida final (`0.6450`):** La mezcla final mejora la gran escala respecto a su propia entrada (`+0.0056`), pero sigue habiendo un desacople: `etapa1_red` se entrena optimizando $\text{RMSE}_k/c_k$ sobre bloques fijos $14\times 7$ y $10\times 5$, sin saber cómo `B1 lineal` (que pesa entre **$38\%$ y $60\%$** de `A'`) proyectará esos bloques a $70\times 35$.

### 1.2 Por qué falló cada familia probada el 27 de noviembre
* **FNO (`-0.014` a `-0.018`):** La transformada de Fourier 2D asume condiciones de frontera periódicas. En un recorte pequeño y no periódico de $17\times 13$ donde los $4$ bloques residuales $3\times 3$ ya cubren un campo receptivo de $17\times 17$ (todo el dominio), truncar modos espectrales destruye los gradientes abruptos entre la costa del Pacífico (oeste) y la Cordillera Blanca (este).
* **Contexto de día completo (`±0.0001`) y memoria multi-día (fracción explicada negativa):** Su diagnóstico 4.1c revela la causa física: la correlación del error del viento entre las $12\text{ UTC}$ y las $21\text{ UTC}$ es apenas **`0.05–0.15`**, y la persistencia entre días (`+0.34` a `+0.50`) proviene de variables de estado lentas del WRF (humedad del suelo, cobertura nubosa previa) que no existen en el GFS. El viento vespertino es un problema de **dinámica espacial instantánea/local ($\pm 3\text{ h}$)**, no de memoria temporal larga.
* **TabPFN / Ridge / LightGBM (`0.500–0.556` vs `0.633` de la red):** Proyectar el campo $17\times 13$ sobre $30$ componentes principales globales destruye la geometría local de dónde choca el flujo sinóptico contra la cordillera. Las convoluciones espaciales ganan por $+0.077$ precisamente porque preservan la topología 2D.
* **Cross-fitting de B1 (`-0.0022`):** Al entrenar B1 lineal sobre $\hat{c}$ ruidoso, la regresión regularizada atenúa los coeficientes hacia cero para filtrar el error de Etapa 1, borrando los patrones microclimáticos deterministas del relieve que la *perfect prognosis* sí captura.

---

## 2. Propuestas para Obtener $\Delta\text{CV} \ge +0.003$

### 2.1 Propuesta Principal: `Phys-Stage1` — Etapa 1 con Operadores Físicos Orográficos, Bloques Desplazados y Dispersión en $(U, V)$

#### Mecanismo e hipótesis
Actualmente, el tronco de `etapa1_red` ($17\times 13$) recibe únicamente los valores puntuales estandarizados de $(RH, T, U, V)$ y un mapa de posición aprendible. Para predecir el viento meridional $V$ en bloques de $15\text{ km}$ cuando el flujo sinóptico del GFS entra mayormente zonal ($U$), una convolución $3\times 3$ con `dropout 0.25` y ruido `0.2` tiene que redescubrir desde cero tres operadores diferenciales físicos:
1. **El bloqueo y canalización orográfica** ($\mathbf{V}_{\text{GFS}} \cdot \nabla z_{17\times 13}$ y $\mathbf{V}_{\text{GFS}} \times \nabla z_{17\times 13}$), que convierte viento zonal $U$ en viento paralelo a la Cordillera Blanca ($V$).
2. **El gradiente térmico costa–sierra** ($\partial_x T_{\text{GFS}}, \partial_y T_{\text{GFS}}$), motor directo de las brisas anabáticas entre las $15$ y $21\text{ UTC}$.
3. **La continuidad espacial entre bordes de bloque:** Al entrenar solo sobre la grilla fija $14\times 7$, un error en el borde de un bloque genera saltos artificiales que `B1 lineal` amplifica al proyectar a $70\times 35$.

#### Implementación concreta (entra en **Etapa 1**, manteniendo intactos el motor y la arquitectura de B1)
1. **Canales físicos deterministas en el tronco $17\times 13$ (estandarizados con estadísticas del *train*):**
   * **Topografía gruesa estática ($4$ canales):** DEM promediado a la grilla GFS $17\times 13$ ($z_g$), desviación estándar sub-grilla del DEM dentro de cada celda GFS ($\sigma_{z,g}$, rugosidad orográfica) y pendientes finitas centradas $(\partial_x z_g, \partial_y z_g)$.
   * **Operadores sinópticos y orográficos en las horas clave $t \in \{-3, 0, +3\}$ ($18$ canales):**
     * Gradiente térmico horizontal: $\partial_x T_t, \partial_y T_t$.
     * Divergencia y vorticidad relativa: $\nabla \cdot \mathbf{V}_t = \partial_x U_t + \partial_y V_t$ y $\zeta_t = \partial_x V_t - \partial_y U_t$.
     * Forzamiento orográfico y canalización: $w_{\text{oro},t} = U_t \partial_x z_g + V_t \partial_y z_g$ y $v_{\text{par},t} = U_t \partial_y z_g - V_t \partial_x z_g$.
   * **Humedad específica $q_t$ en $t \in \{-3, 0, +3\}$ ($3$ canales):** Calculada mediante la presión barométrica estática del DEM grueso $P(z_g) = 1013.25 \exp(-z_g / 8434.5)$ y la ecuación de Tetens, aportando una variable conservativa frente al cambio de estación.
   * *Total:* $56 + 25 = 81$ canales de entrada en el `Conv1x1(81 -> 96)` inicial (incremento de parámetros $< 1.5\%$, tiempo de inferencia en CPU idéntico).

2. **Cabeza auxiliar de bloques desplazados (*Shifted Grid Loss*):**
   * Además de las cabezas $14\times 7$ ($5\times 5\text{ px}$) y $10\times 5$ ($7\times 7\text{ px}$), añadir una cabeza auxiliar en entrenamiento sobre bloques de $5\times 5\text{ px}$ desplazados $(\Delta y = 2, \Delta x = 2)$ y una cabeza de **escala sinóptica $7\times 4$ ($10\times 9\text{ px}$)**. En inferencia se descartan las cabezas auxiliares (cero costo en la app), pero en entrenamiento obligan al tronco a representar un campo continuo sin artefactos de rejilla.

3. **Pérdida compuesta con penalización de dispersión en $(U, V)$:**
   $$\mathcal{L} = \mathcal{L}_{\text{oficial}}(14\times 7, 10\times 5) + 0.3\,\mathcal{L}_{\text{aux}}(14\times 7_{\text{shift}}, 7\times 4) + \lambda_{\text{disp}} \sum_{v \in \{U,V\}} \left|\text{std}_{\text{espacial}}(\hat{C}_v) - \text{std}_{\text{espacial}}(C_v)\right|$$
   con $\lambda_{\text{disp}} = 0.04$, atacando directamente la subdispersión de $V$ ($\text{Var}(\hat{c})/\text{Var}(c) \approx 0.35$).

4. **Hiperparámetros iniciales:** Mantener exactamente los mejores de su búsqueda A.3 (`dropout 0.30`, `ruido_entrada 0.15`, `AdamW lr=2e-3, wd=0.01`, `40 épocas`, `EMA 0.995`, `5 semillas`).

```python
# Pseudocódigo de extracción de canales físicos en el tronco 17x13
def build_phys_channels(gfs_seq, dem_17x13):
    # gfs_seq: (B, T_lags, 4, 17, 13) -> [RH, T, U, V]
    # dem_17x13: (1, 4, 17, 13) -> [z_mean, z_std, dz_dx, dz_dy]
    dz_dx, dz_dy = dem_17x13[:, 2:3], dem_17x13[:, 3:4]
    P_stat = 1013.25 * torch.exp(-dem_17x13[:, 0:1] / 8434.5)
    
    extra = []
    for idx in [LAG_M3, LAG_0, LAG_P3]:
        rh, T, U, V = gfs_seq[:, idx, 0:1], gfs_seq[:, idx, 1:2], gfs_seq[:, idx, 2:3], gfs_seq[:, idx, 3:4]
        dT_dx, dT_dy = grad_xy(T)
        dU_dx, dU_dy = grad_xy(U)
        dV_dx, dV_dy = grad_xy(V)
        
        div = dU_dx + dV_dy
        vort = dV_dx - dU_dy
        w_oro = U * dz_dx + V * dz_dy
        v_par = U * dz_dy - V * dz_dx
        q_spec = compute_specific_humidity(T, rh, P_stat)
        
        extra.extend([dT_dx, dT_dy, div, vort, w_oro, v_par, q_spec])
    return torch.cat(extra, dim=1) # (B, 21, 17, 13) + 4 estáticos = 25 canales
```

#### Ganancia esperada, probabilidad y costos
* **Ganancia esperada:** $+0.006$ a $+0.011$ en gran escala $\implies$ **$+0.0028$ a $+0.0050$ en la mezcla final** (usando su tasa empírica de transferencia del $44\%$).
* **Probabilidad de pasar la regla ($\Delta\text{CV} \ge +0.003$ en los $3$ cortes):** **$40\text{--}45\%$** (es la ruta con mayor respaldo físico que aún no han tocado en Etapa 1).
* **Costo y tiempo:** **$\approx 15\text{ min}$ en Modal ($1\times$ GPU A10)** para $3$ cortes $\times$ $5$ semillas $\approx$ **$\text{US\$ }0.40$**. Pipeline completo con B1 $\approx$ **$\text{US\$ }2.50$**.
* **Compuerta barata ($5\text{ min}$, $\text{US\$ }0.15$):** Entrenar $3$ semillas en los $3$ cortes y medir el score combinado `ensamble + Phys-Stage1` en la grilla de $15\text{ km}$. **Criterio de avance:** debe superar `0.6445` (vs `0.6394` actual, es decir, $\ge +0.005$ en gran escala) y subir el $R^2$ vespertino de $V$ por encima de `0.26`. Si da $< +0.003$ en gran escala, abortar antes de reentrenar B1.
* **Riesgos en el privado:** Bajo; los operadores diferenciales y el relieve son invariantes al cambio de estación. Verificar únicamente que el término $\lambda_{\text{disp}}$ no infle falsas alarmas de viento en tardes secas de julio–agosto mediante D6.

---

### 2.2 Alternativa 1: Rama Termodinámica en Humedad Específica ($q$) + Adaptación Transductiva al Test

#### Mecanismo e hipótesis
El mayor riesgo oculto de `A'` no está en mayo–junio, sino en julio–agosto (tablero privado, $\approx 23\text{ días}$), donde la $\text{RH}$ vespertina cae de $62\%$ a $37\%$ ($\text{AUC adversarial} = 0.996$). En `etapa1_red`, la capa final `salida_b = gi + Conv1x1(z -> 4)` suma un residuo aditivo en espacio estandarizado antes de recortar `RH` a `[0, 100]`. En tardes secas de julio–agosto, ese esquema sufre dos distorsiones: (1) extrapola linealmente cambios de $\text{RH}$ que son exponenciales por Clausius-Clapeyron; (2) el recorte en $0\%$ introduce un sesgo positivo sistemático. Además, el GFS de `test.npz` es **$100\%$ data oficial permitida** (regla 7d).

#### Implementación concreta (entra en **Etapa 1 / Mezcla**)
1. **Rama paralela de Etapa 1 parametrizada en humedad específica $q$:**
   * Entrenar una segunda red de Etapa 1 idéntica a `A'` pero donde el canal `RH` tanto en entrada como en salida se transforma a **humedad específica $q$ ($\text{g/kg}$)** usando la elevación de cada bloque. Dentro de la función de pérdida, convertir $\hat{q}, \hat{T} \to \widehat{\text{RH}}$ de forma diferenciable para optimizar directamente $\text{RMSE}_{\text{RH}} / 25.360$.
   * Combinar en la mezcla gruesa: `ensamble + α_1 (red_RH - ensamble) + α_2 (red_q - ensamble)` mediante NNLS honesto.
2. **Calibración transductiva de estadísticas de entrada del GFS (`test.npz`):**
   * Verificar que ningún estadístico de normalización arrastre la media húmeda de febrero–marzo y evaluar si recalibrar las estadísticas de media/varianza de los canales del GFS por régimen sinóptico (usando únicamente `X_test` oficial) mejora el **Corte 3** (segunda mitad de junio, ya seca).

#### Ganancia esperada, probabilidad y costos
* **Ganancia esperada:** $+0.0015$ a $+0.0035$ en CV (concentrado en el **Corte 3**, junio seco) y **protección directa en el *private leaderboard***.
* **Probabilidad de pasar la regla:** **$25\text{--}30\%$** en CV global, **$> 60\%$** de mejorar el score privado frente a `A'` puro.
* **Costo y tiempo:** **$\approx 12\text{ min}$ en Modal A10** $\approx$ **$\text{US\$ }0.35$**.
* **Compuerta barata:** Evaluar primero la rama $q$ sobre la gran escala de $15\text{ km}$ mirando específicamente el **Corte 3 ($16\text{--}30$ junio)**. Avanzar solo si mejora el Corte 3 en $\ge +0.003$ en gran escala sin degradar Cortes 1–2.

---

### 2.3 Alternativa 2: Barrido de Ruido Calibrado en B1 + Reconciliación Lineal Multi-Escala

#### Mecanismo e hipótesis
Como señalaron en la Sección 7.2, el factor de ruido `2.0` de las U-Net de B1 (`r2`, `r2_b7`) se optimizó sobre la Etapa 1 vieja, y las $12$ redes de B1 aún no han sido barridas en ruido sobre la gran escala nueva (`0.6394`). Además, al mezclar `base + B1 lineal + r2 + r2_b7` a $3\text{ km}$, la gran escala resultante (`0.6450`) sigue concentrando el $50\text{--}70\%$ del MSE total.

#### Implementación concreta (entra en **B1 y Post-proceso de Mezcla**)
1. **Barrido fino del factor de ruido en `r2` y `r2_b7`:** Probar factores $\{0.8, 1.2, 1.6\}$ sobre la gran escala combinada nueva (en lugar de `2.0`), más una variante de U-Net B1 entrenada con **pérdida de gradiente espacial Sobel en $(U, V)$** ($\lambda_{\nabla} = 0.05$) para evitar el suavizado de los chorros de valle.
2. **Reconciliación post-mezcla hacia una gran escala objetivo (`MinT` simplificado):**
   * Si la gran escala de la mezcla final $P_{\text{bloque}}(\hat{Y}_{\text{final}})$ difiere de la mejor combinación de gran escala $\hat{C}_{\text{opt}}$, aplicar una corrección aditiva suave:
     $$\hat{Y}_{\text{reconciliado}} = \hat{Y}_{\text{final}} + \gamma_v \, \text{Upsample}_{\text{bilineal}}\!\left(\hat{C}_{\text{opt}} - P_{\text{bloque}}(\hat{Y}_{\text{final}})\right)$$
     ajustando $\gamma_v \in [-0.5, 1.0]$ por variable en OOF honesto.

#### Ganancia esperada, probabilidad y costos
* **Ganancia esperada:** $+0.0010$ a $+0.0025$ en CV.
* **Probabilidad de pasar la regla ($\ge +0.003$):** **$15\text{--}20\%$** (es un ajuste fino de transferencia más que una fuente de señal nueva).
* **Costo y tiempo:** **$\approx 25\text{ min}$ en Modal A10** $\approx$ **$\text{US\$ }1.20$**.
* **Compuerta barata:** Probar primero la reconciliación $\gamma_v$ en **CPU en $30$ segundos** sobre los OOF actuales de `A'`. Si $|\gamma_v| < 0.05$ o $\Delta\text{CV} < +0.0005$, descartar inmediatamente.

---

## 3. Modelos Preentrenados: Veredicto Técnico Tras la Aclaración de Reglas

Aunque la regla 7a permite modelos públicos preentrenados, **no recomendamos usar modelos fundacionales meteorológicos (Aurora, Prithvi WxC, ClimaX)** por tres razones técnicas concretas:
1. **Incompatibilidad estructural de entrada:** Aurora y Prithvi WxC requieren campos globales o regionales extensos con múltiples niveles de presión ($Z_{500}, T_{850}, U_{850}, V_{850}, q_{700}$, geopotencial, radiación). Rellenar decenas de niveles faltantes con ceros o constantes sobre una caja diminuta de $17\times 13$ ($4.25^\circ \times 3.25^\circ$) corrompe las representaciones internas de sus bloques *Swin/ViT* y obliga a reentrenar desde cero las capas de proyección.
2. **Desajuste de escala física:** Esos modelos fueron preentrenados a resoluciones de $0.25^\circ\text{--}1.4^\circ$ (la misma resolución gruesa de su entrada GFS), por lo que no contienen física orográfica de $3\text{ km}$ de los Andes peruanos.
3. **Restricción crítica del producto ($65\text{ puntos}$):** Su app Qasa corre actualmente el pipeline completo de $108\text{ horas}$ en **$14\text{ segundos}$ en CPU con $1.15\text{ GiB}$ de RAM**. Incorporar un *backbone* fundacional rompería la viabilidad operativa del producto.

**Única excepción de bajo costo si desean explorarla:** Usar **TabPFN v2** no sobre $30$ PCs globales (donde perdió información espacial), sino **por bloque individual** tomando exclusivamente las variables físicas locales del bloque + sus $8$ celdas vecinas del GFS + el DEM local, únicamente para predecir la componente $V$ vespertina. Aun así, su probabilidad de superar a `Phys-Stage1` es baja ($< 20\%$).

---

## 4. Lo Que No Haríamos (Con la Evidencia Nueva)

1. **No tocar más la arquitectura de las U-Net de B1 ni buscar detalle fino:** Con `0.6760` frente al oráculo de `0.675`, el detalle fino ya está en su límite teórico.
2. **No insistir en contextos temporales largos ($> \pm 3\text{ h}$) ni memoria multi-día:** La correlación $12\to 21\text{ UTC}$ de $0.05\text{--}0.15$ en viento y la falla de la sonda M demuestran que el GFS no contiene la memoria lenta del WRF.
3. **No volver a intentar cross-fitting para entrenar B1:** La *perfect prognosis* con inyección de ruido calibrado es estructuralmente superior para aprender el mapeo determinista relieve $\leftrightarrow$ gran escala.
4. **No usar representaciones tabulares globales ($\text{PCA} \to \text{GBDT/TabPFN/Ridge}$):** Destruyen la geometría espacial costa–cordillera.
5. **No perseguir mejoras de $\le +0.0015$ en CV:** Ya comprobaron con `D` (`+0.0008` CV $\to$ `-0.0003` público) y en la tanda previa que por debajo de `+0.0025` domina el ruido de muestreo del tablero público.

---

## 5. Estrategia para las Dos Submissions Finales

* **Mantener `A'` (`CV 0.5179` / `Público 0.51938`) como base segura y modelo del producto** salvo que `Phys-Stage1` (Propuesta Principal) supere limpiamente la regla ($\Delta\text{CV} \ge +0.003$, $\text{IC}_{90\%} > 0$, mejora en los $3$ cortes).
* **Respecto a `B'` (`0.51937` público, correlación `0.996` con `A'`):** Coincido con su diagnóstico de que `A' + B'` aporta casi cero cobertura de varianza (`+0.00024` esperado).
  * Si **`Phys-Stage1` + Rama Termodinámica en $q$** mejora entre `$+0.0015$` y `$+0.0028$` en CV (sin llegar al umbral de `+0.003` para reemplazar `A'`), pero muestra ganancia clara en el **Corte 3 (junio seco)**, **úsenla como Final 2 en lugar de `B'`**: les dará diversidad real de representación física (humedad específica + gradientes orográficos) y protección específica frente al régimen seco de julio–agosto sin arrastrar la inflación de `23_libre`.
  * Si ninguna variante nueva mejora el Corte 3 ni supera `+0.0015`, entonces sí mantengan **`A' + B'`**.

---

## 6. Evaluación Honesta de Probabilidades y Protocolo de Congelamiento

Con total franqueza: haber llevado el score de `0.390` (MOS) a **`0.51938`** (`+0.0047` sobre el $2.\text{º}$ lugar) usando únicamente $4$ variables de superficie de un modelo global de $27\text{ km}$ sobre los Andes centrales es un resultado extraordinario. Después de más de $100$ experimentos controlados, están muy cerca del límite físico de información del GFS.

* **Probabilidad global de lograr otro salto de $\ge +0.003$ en CV:** alrededor del **$40\text{--}45\%$** (concentrada casi por completo en `Phys-Stage1`: inyectar topografía gruesa + gradientes horizontales + forzamiento orográfico en el tronco de Etapa 1).
* **Protocolo de corte recomendado (presupuesto total $< \text{US\$ }4$, plazo máximo $48\text{ horas}$):**
  1. **Paso 1 (hoy, $\approx \text{US\$ }0.50$):** Correr únicamente la **compuerta de `Phys-Stage1`** (canales físicos en el tronco $17\times 13$ + bloques desplazados + penalización de dispersión en $U, V$) y la **compuerta de Rama en $q$** sobre la gran escala de $15\text{ km}$.
  2. **Decisión binaria el $30$ de noviembre:**
     * Si la gran escala combinada sube de `0.6394` a **$\ge 0.6455$** (ganancia $\ge +0.006$ en gran escala, especialmente en $V$ vespertino y Corte 3), ejecutar el reentrenamiento completo de B1 ($\approx \text{US\$ }2.50$), validar la regla de `+0.003` e integrar los nuevos pesos en Qasa antes del **$3$ de diciembre**.
     * **Si ninguna de las dos compuertas supera `0.6440` en gran escala, congelen `A' + B'` el $30$ de noviembre.** En ese escenario, dedicar el $100\%$ de los días restantes ($1$ al $8$ de diciembre) a blindar los **$65\text{ puntos}$ del producto Qasa** (validación con estaciones SENAMHI, calibración probabilística de heladas por piso altitudinal, UX en baja conectividad, reproducibilidad del repo y video de $3\text{ minutos}$) maximizará su probabilidad de ganar la hackathon mucho más que buscar una milésima adicional en Kaggle.