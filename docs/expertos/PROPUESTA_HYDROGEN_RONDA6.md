# Propuesta Técnica Ronda 5: Ruta Estructural hacia $0.530$

**De:** Hydrogen  
**Para:** Equipo SciTeX $\cdot$ Hackathon IA PUCP 2026  
**Fecha:** 28 de noviembre de 2026  
**Objetivo:** Ruta estructural hacia $0.530$ en el tablero público (partiendo de `P1LHT`: $\text{CV } 0.52362$ / $\text{Público } 0.52415$) dentro del presupuesto restante de Modal y antes del congelamiento del $3\text{--}4$ de diciembre.

---

## A. Diagnóstico: Dónde Está el Margen Real hacia $0.530$

Los números de la Sección 2 de `RESPUESTA_EXPERTOS_28NOV_RONDA5.md` muestran que el salto de $+0.0058$ en el tablero público no saldrá de ajustar hiperparámetros de `etapa1_red`, sino de resolver **tres desacoples estructurales**:

1. **La brecha oculta en el paso a $3\text{ km}$ ($0.6790$ vs $0.7128$):** Aunque la gran escala y el detalle fino dividen el MSE casi en partes iguales ($70/55/49/50\%$ en gran escala), sus techos revelan algo crítico: con la gran escala perfecta y el detalle fino *actual*, el score es $0.6790$, mientras que el mismo `B1 lineal` sobre la gran escala verdadera llega a $0.7128$. Esas $+0.0338$ unidades de diferencia ocurren porque B1 (tanto el lineal como las U-Nets entrenadas con ruido $2\sigma$) amortigua la respuesta fina para protegerse del error grueso y, además, **ningún modelo de B1 ve el exterior de la caja WRF ($70 \times 35$)**.
2. **Ceguera al gradiente sinóptico costa–cordillera–selva en B1:** El dominio WRF (longitud $-78.03^\circ$ a $-77.10^\circ$, $\approx 100\text{ km}$ de ancho) cubre solo la cordillera. El viento vespertino ($U, V$ a las $12\text{--}21\text{ UTC}$, que explica la mayor parte del $63.7\%$ de pérdida por viento) es forzado por el contraste térmico y bárico entre el océano Pacífico (borde oeste de $17 \times 13$) y la cuenca amazónica (borde este de $17 \times 13$). Hoy B1 recibe únicamente bloques internos $14 \times 7$ o GFS recortado a $70 \times 35$.
3. **La asimetría CV–Público de `A5` ($+0.0042\text{ CV}$ vs $-0.0001\text{ público}$):** `A5` restó $\mu(\text{celda}, \text{hora})$ calibrado en febrero–junio. Eso funciona en los Cortes 1 y 2 ($+0.0044$, $+0.0054$), se debilita en el Corte 3 ($+0.0030$) y choca con el desplazamiento estacional de julio–agosto. En cambio, el `B1 lineal` ($Z \to Y$) es *perfect prognosis* condicionada al estado atmosférico y por eso transfirió al $80\text{--}220\%$ al público.

**Conclusión de diagnóstico:** Para alcanzar $0.530$ necesitamos combinar $\approx +0.0025\text{--}0.0035$ de mejoras estructurales en la cadena $\text{B1}$ / acoplamiento $\text{Stage 1} \to \text{B1}$ (alta transferencia al público) con $\approx +0.0020\text{--}0.0030$ de adaptación transductiva sobre `X_test` oficial para liberar en julio–agosto la ganancia que `A5` ya demostró en CV.

---

## B. Tres Cambios de Método Ordenados por Ganancia Esperada / Costo

### 1. B1 Híbrido de Campo Amplio ($\text{GFS } 17 \times 13 + Z_{t \pm 3}$) con Rango Reducido Acoplado y U-Net Residual sobre `B1_lineal`

* **Mecanismo e hipótesis:**
  1. Hoy `B1 lineal` mapea $Z$ ($14 \times 7 \times 4 = 392$ entradas) a $Y$ ($70 \times 35 \times 4 = 9{,}800$ salidas) por variable independiente. Al expandir la entrada con las anomalías estandarizadas por celda y hora de los **campos cinemáticos y térmicos de toda la caja $17 \times 13$ del GFS** (o sus primeras $K=45$ PCs espaciales + gradientes oeste–este de $17 \times 13$) en $(t-3, t, t+3)$, el mapeo a $3\text{ km}$ accede directamente al forzamiento costa–sierra que dispara los chorros de valle de las $15\text{--}21\text{ UTC}$.
  2. Resolver la proyección mediante **Regresión de Rango Reducido (RRR)** acoplada conjuntamente en las $4$ variables escaladas por $1/c_k$ explota la covarianza física entre $(\text{RH}, T, U, V)$ a $3\text{ km}$ (por ejemplo, piscinas de aire frío nocturno donde $T$ cae, $\text{RH}$ sube y $V$ es catabático).
  3. Entrenar las U-Nets de B1 para predecir el **residuo sobre el `B1 lineal`** ($Y - \hat{Y}_{\text{B1\_lin}}$, en lugar de predecir $Y$ desde cero) evita que la red desperdicie capacidad reaprendiendo la respuesta topográfica lineal dominante y la obliga a aprender solo las no-linealidades de valle.
* **Implementación concreta:**
  * **En `scripts/diag_b1hora.py` y `scripts/eval_b1lin.py`:** Construir la matriz de diseño extendida:
    $$X_{\text{ext}}(t) = \left[Z(t-3),\, Z(t),\, Z(t+3),\, \text{PC}_{45}\!\left(\text{GFS}_{17 \times 13}(t-3, t, t+3)\right)\right]$$
    con decaimiento por antigüedad $w = \exp(-\text{edad}/60)$ y contracción horaria $\beta_h$ hacia $\beta_{\text{global}}$ ($\lambda_h \in \{1000, 3000\}$). Ajustar mediante SVD truncado (rango $r \in \{60, 100, 140\}$) sobre $Y_{\text{scaled}} = Y / c_k$.
  * **En `scripts/run_b1.py`:** Añadir el modo `--residual_b1lin` donde el objetivo de la U-Net es $Y - \hat{Y}_{\text{B1\_lin, oof}}$ (usando el `B1_lineal` ajustado solo con el pasado de cada corte).
* **Ganancia esperada:** $+0.0018\text{ a }+0.0032$ en CV, con transferencia esperada al público de $80\text{--}120\%$ (misma familia *perfect prognosis* que `P1LHT`).
* **Compuerta de cribado:** Correr primero la parte lineal extendida en **CPU ($< 3\text{ min}$, $\text{US\$ }0$)**. Avanzar a la U-Net residual solo si el `B1 lineal` extendido mejora $\ge +0.0008$ en CV sobre `P1LHT` en los $3$ cortes.
* **Costo:** $0.0\text{ GPU-h}$ ($\text{US\$ }0$) para la extensión lineal + RRR; $\approx 0.45\text{ GPU-h}$ ($\approx \text{US\$ }0.50$) para reentrenar las U-Nets residuales en Modal A10.

---

### 2. Entrenamiento *End-to-End* de Etapa 1 a través de `B1_lineal` Diferenciable (`E2E-B1 Stage 1`) + Topografía Gruesa en $17 \times 13$

* **Mecanismo e hipótesis:** Actualmente `etapa1_red` optimiza el error uniforme sobre bloques $14 \times 7$ y $10 \times 5$, asumiendo que todas las celdas gruesas pesan igual en la métrica final. En la práctica, el `B1 lineal` ($\hat{Y}_{3\text{km}} = Z W_h + b_h$) amplifica diferencias entre bloques vecinos que controlan el flujo canalizado en los valles profundos ($< 3{,}000\text{ m}$, donde $V$ tiene $\text{RMSE}/c = 0.839$ a las $21\text{ UTC}$). Al acoplar las matrices exactas $(W_h, b_h)$ del `B1 lineal` (congeladas por corte) como una capa diferenciable al final de `etapa1_red`, cada paso de gradiente entrena el tronco $17 \times 13$ minimizando **directamente la pérdida oficial a $3\text{ km}$ ($70 \times 35$)**. Además, inyectar en el tronco $17 \times 13$ los canales estáticos de **topografía gruesa** (máscara binaria del dominio WRF, elevación media y rugosidad sub-grilla $\sigma_z$ promediadas a $17 \times 13$) permite que las convoluciones alineen los gradientes del viento con la barrera orográfica antes de proyectar.
* **Implementación concreta:**
  * **En `scripts/etapa1_fisica.py`:**
    1. Añadir $3$ canales estáticos al tronco $17 \times 13$: `mask_wrf`, `dem_mean_17x13` y `dem_std_17x13` (calculados por proyección inversa de `static.npz` sobre la grilla GFS, sin datos externos).
    2. Cargar los tensores congelados $W_h \in \mathbb{R}^{8 \times 9800 \times 392}$ y $b_h \in \mathbb{R}^{8 \times 9800}$ del `B1 lineal` de cada corte.
    3. En `forward()`, aplicar la proyección lineal exacta por hora sobre la salida de $15\text{ km}$ para obtener $\hat{Y}_{3\text{km}}$ y entrenar con la pérdida acoplada:
       $$\mathcal{L} = 0.70\,\mathcal{L}_{\text{oficial, 3km}}(\hat{Y}_{3\text{km}}, Y_{3\text{km}}) + 0.30\,\mathcal{L}_{\text{gruesa}}(\hat{Z}, Z)$$
       manteniendo la receta de `A5` ($6$ canales físicos estandarizados por celda/hora + ruido suave $\sigma = 3$ celdas).
* **Ganancia esperada:** $+0.0012\text{ a }+0.0025$ en CV (mejora directa en el viento vespertino ponderado por su impacto real a $3\text{ km}$).
* **Compuerta de cribado:** Cribado de $3$ semillas pareadas en Modal ($\approx \text{US\$ }0.10$). Avanzar a $8$ semillas solo si mejora el score $3\text{ km}$ sobre `A5` en $\ge +0.0010$ con ganancia en los $3$ cortes.
* **Costo:** $\approx 0.10\text{ GPU-h}$ ($\approx \text{US\$ }0.11$) cribado; $\approx 0.55\text{ GPU-h}$ ($\approx \text{US\$ }0.60$) $8$ semillas + mezcla.

---

### 3. Auto-Entrenamiento Transductivo (*Pseudo-Labeling* Ponderado por Consenso) sobre las $792$ Horas Oficiales de `test.npz`

* **Mecanismo e hipótesis:** La razón por la que `A5` sacó $+0.0042$ en CV pero no subió en el público es el cambio de régimen entre febrero–junio y julio–agosto. Las $792$ horas de `X_gfs` en `test.npz` son **$100\%$ data oficial** (Regla 7d) y hoy se desaprovechan durante el entrenamiento. Ya tenemos en `P1LHT` un modelo de consenso entre dos representaciones distintas (`A'''` global y `A5+B'` por celda/hora) con $0.52415$ en público y error casi nulo a las **$00\text{ UTC}$ ($\text{RMSE}/c = 0.097$)**. Reentrenar una segunda generación de `A5` + `B1 lineal` incorporando los pares $(X_{\text{test}}, \hat{Y}_{\text{pseudo, P1LHT}})$ con peso controlado adapta las estadísticas de normalización y los pesos de la red al régimen seco de julio–agosto, desbloqueando en el test la ganancia latente de `A5`.
* **Implementación concreta:**
  * **Validación honesta previa (sin fuga):** En cada corte de CV (Corte 1, 2, 3), tratar las $X$ del corte de validación como no etiquetadas, generar pseudo-etiquetas con `P1LHT` ajustado solo con el pasado y medir si el reentreno transductivo mejora el score real de ese corte.
  * **En `scripts/etapa1_fisica.py` y `scripts/eval_b1lin.py`:** Mezclar los lotes de *train* (peso $1.0$) con los lotes de `test.npz` pseudo-etiquetados por `P1LHT` (peso $w = 0.35$ en $03\text{--}21\text{ UTC}$ y $w = 0.75$ en $00\text{ UTC}$, donde el consenso es casi exacto).
* **Ganancia esperada:** $+0.0005\text{ a }+0.0012$ en CV, pero $+0.0020\text{ a }+0.0038$ en el tablero público/privado (cierra la brecha CV–Público de `A5`).
* **Compuerta de cribado:** Debe mejorar el **Corte 3 ($16\text{--}30$ junio, transición seca)** en $\ge +0.0010$ en validación honesta sin degradar Cortes 1–2.
* **Costo:** $\approx 0.65\text{ GPU-h}$ ($\approx \text{US\$ }0.72$) en Modal A10.

---

## C. Lista Completa de Todo lo Demás que se Podría Seguir Mejorando (Ordenada por Valor Esperado / Costo)

1. **Tendencias temporales de la gran escala ($\Delta Z_{-3\text{h}} = Z_t - Z_{t-3}$ y $\Delta Z_{+3\text{h}} = Z_{t+3} - Z_t$) como canales extra en las U-Nets de B1:** Solo $8$ canales adicionales en `scripts/run_b1.py` que capturan la inercia/advección de las piscinas de aire frío nocturno sin duplicar parámetros ($\approx \text{US\$ }0.30$, valor medio-alto).
2. **Descomposición del viento de entrada de B1 en componente paralelo y perpendicular al eje local del valle (`V_along`, `V_cross`):** Rotar $(U, V)$ del bloque según el eigenvector principal del DEM $70 \times 35$ dentro de cada bloque antes de entrar a B1 lineal/U-Net ($\text{US\$ }0$ en CPU, valor medio).
3. **Pérdida con penalización de gradiente espacial (Sobel) en $(U, V)$ dentro de U-Net B1:** Añadir $0.05 \Vert{}\nabla \hat{Y}_{U,V} - \nabla Y_{U,V}\Vert{}_1$ en `scripts/run_b1.py` para evitar el suavizado excesivo de los chorros de valle a las $21\text{ UTC}$ ($\approx \text{US\$ }0.35$, valor medio).
4. **Berkson por hora ($\mu_h, \text{Var}_h$) en el entrenamiento de U-Net B1:** Aplicar el encogimiento de Berkson centrado en la media *horaria* $\mu_h$ (corrigiendo el aplastamiento del ciclo diurno de la prueba anterior) para acercar la U-Net de B1 al rendimiento del B1 lineal ($\approx \text{US\$ }0.35$, valor bajo-medio).
5. **Tercera cabeza sinóptica ($7 \times 4$ o media de dominio $1 \times 1$) en `etapa1_red`:** Anclar la media regional de viento y humedad en `scripts/etapa1_fisica.py` para reducir el error de longitud de onda más larga ($\approx \text{US\$ }0.15$, valor bajo-medio).
6. **Kernel Ridge (RBF + Lineal) sobre las primeras $50$ PCs de $Z(t-3, t, t+3)$ como pieza no lineal ligera en `eval_b1lin.py`:** Captura interacciones cuadráticas en el paso a $3\text{ km}$ con regularización exacta en CPU ($\text{US\$ }0$, valor bajo-medio).
7. **Recorte diferenciable / transformación logit en `RH` dentro de `etapa1_red`:** Evitar el sesgo de truncamiento $\text{clip}(0, 100)$ en tardes secas ($\approx \text{US\$ }0.15$, valor bajo — `RH` ya es solo el $17\%$ de la pérdida).
8. **Ajuste de hiperparámetros de contracción $\lambda_h$ y $\tau$ por variable en `B1 lineal`:** Hoy $\lambda_h = 3000$ y $\tau = 60$ son iguales para las $4$ variables; el viento ($U, V$) cambia más rápido con la estación que $T$ ($\text{US\$ }0$, valor bajo).
9. **Reentrenar las $4$ U-Nets de la base liviana ($3\text{ km}$) con los canales físicos y ruido suave:** Solo aporta a las $00\text{ UTC}$ y $\approx 0.10$ en $U$, con alto costo ($\approx \text{US\$ }3\text{--}4$, **no recomendado** por bajo retorno/costo).
10. **Modelos fundacionales meteorológicos (Aurora / Prithvi WxC):** Requieren decenas de variables en niveles de presión ausentes en los datos oficiales y rompen el presupuesto de CPU de la app ($> \text{US\$ }5$, **no recomendado**).

---

## D. Respuestas Cortas a las 5 Preguntas de la Sección 5

1. **¿Qué señal de la data oficial queda sin usar si Etapa 1 está saturada con $4$ variables de superficie?**
   Quedan **tres fuentes intactas**: (a) los **campos de la caja completa $17 \times 13$ del GFS exterior al dominio WRF** (costa del Pacífico y vertiente amazónica) como entrada directa para `B1 lineal` y las U-Nets de B1; (b) la **geometría sub-grilla del DEM de $3\text{ km}$** (máscara WRF, rugosidad $\sigma_z$ y orientación principal del valle) proyectada sobre $17 \times 13$ y usada para rotar el viento; y (c) los **$792$ pasos horarios sin etiquetar de `X_test`** para adaptación transductiva al régimen seco.

2. **¿Por qué los cambios del B1 lineal se trasladan al público ($80\text{--}220\%$) y la estandarización por celda/hora de Etapa 1 no?**
   Porque `B1 lineal` aprende la relación física condicional $\mathbb{E}[Y_{3\text{km}} \mid Z_{\text{grueso}}]$ (*perfect prognosis*), que depende de la topografía fija de los Andes y es **invariante a la estación**. En cambio, la estandarización por celda y hora de `A5` resta $\mu(\text{celda}, \text{hora})$ estimado en febrero–junio; cuando el clima cambia en julio–agosto, ese centro local queda desplazado, lo que **implica que hay que invertir en el mapeo a $3\text{ km}$ (Método 1), en entrenar Etapa 1 a través de B1 (Método 2) y en adaptar las estadísticas con `X_test` (Método 3)**.

3. **¿Darían a las U-Net de B1 la gran escala en $t-3$ y $t+3$, además de $t$? ¿O un paso a $3\text{ km}$ que vea la secuencia del día?**
   **Sí** a darle las diferencias $\Delta Z_{-3\text{h}} = Z_t - Z_{t-3}$ y $\Delta Z_{+3\text{h}} = Z_{t+3} - Z_t$ como canales de entrada a las U-Nets de B1 (añade solo $8$ canales y captura la tendencia térmica/advectiva local que hizo funcionar la pieza temporal lineal). **No** a un modelo de secuencia diaria completa a $3\text{ km}$: tendría demasiados parámetros para $\approx 130$ días y ya demostraron en Fase 0 que el error del viento se descorrelaciona en $\approx 6\text{ h}$.

4. **¿Qué mapeo gran escala $\to 3\text{ km}$ más expresivo pero controlado probarían?**
   En orden de control de varianza: (1) **Regresión de Rango Reducido (RRR)** acoplada conjuntamente en las $4$ variables escaladas por $1/c_k$, incluyendo el campo $17 \times 13$ del GFS y contracción horaria $\beta_h$; (2) **U-Net de B1 entrenada como corrector residual sobre `B1_lineal`** ($Y - \hat{Y}_{\text{B1\_lin}}$), donde la red neuronal solo modela las desviaciones no lineales; y (3) **Kernel Ridge** (kernel lineal + RBF) sobre las primeras $50$ PCs de $Z(t-3, t, t+3)$ en CPU.

5. **El viento de la tarde ($U$ y $V$, $12\text{--}21\text{ UTC}$) sigue con $R^2$ bajo en la gran escala ($0.16\text{--}0.26$ en $V$). ¿Lo ven alcanzable?**
   **Parcialmente alcanzable (hasta $R^2 \approx 0.30\text{--}0.35$ en $V$):** la componente turbulenta y convectiva de sub-mesoescala es caos irreducible sin sondeos verticales, pero la componente forzada por el **gradiente térmico costa–cordillera en toda la caja $17 \times 13$** y la ponderación de bloques por su impacto real a $3\text{ km}$ (`E2E-B1 Stage 1`) aún no ha sido explotada y es exactamente lo que atacan los Métodos 1 y 2.