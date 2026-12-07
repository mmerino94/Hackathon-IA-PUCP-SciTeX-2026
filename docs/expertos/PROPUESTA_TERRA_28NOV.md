# Propuesta Terra · Última campaña de investigación para SciTeX

**Hackathon IA PUCP 2026 | Downscaling GFS → WRF (3 km) | Preparada el 27 de noviembre de 2026 para ejecución 29 nov–2 dic**

**Base:** `RESPUESTA_EXPERTOS_27NOV.md` (secciones 0–9 y anexos), las bitácoras de 24–26 nov y la propuesta Terra anterior. Este documento sustituye las prioridades previas, no el código ni los resultados de SciTeX. Las hipótesis, presupuestos y probabilidades que siguen son propuestas, no experimentos ejecutados. No he inspeccionado los arrays, las predicciones OOF ni el repositorio.

## 0. Decisión ejecutiva

**Mantener A' intacto y probar únicamente tres rutas.** La principal es un especialista vectorial de viento en gran escala, con canales físicos y supervisión multiescala limpia. La primera alternativa ataca directamente la gran escala de la *salida final*, con una corrección proyectada entrenada sobre residuos fuera de muestra. La segunda es transferencia de un encoder meteorológico ClimaX, bajo confirmación de las bases. No ejecutaría otro barrido de U-Nets, FNO, semillas, B1 o combinaciones masivas.

| Ruta | Hipótesis diferencial | Prioridad | Probabilidad subjetiva de pasar toda la regla* | Presupuesto de investigación |
|---|---|---|---|---|
| W: WindCoarse-Physics | Interacciones físicas y vectoriales que la representación genérica puede aprender con dificultad | 1 | 15–30 % | US$3–8 |
| R: FinalCoarseResidual | Aprender error grueso que **A' realmente conserva**, evitando que B1 absorba la mejora | 2 | 8–20 % | US$5–18 |
| F: ClimaX-Adapter | Prior meteorológico aprendido fuera del pequeño conjunto, sin usar datasets externos durante ajuste/inferencia | 3, condicionada | 5–15 % | US$4–15; máximo US$20 antes de parar |

\* Juicios de planificación, no probabilidades calibradas ni resultados estadísticos. Son bandas deliberadamente amplias, condicionadas a implementación correcta y a la elegibilidad de F. No sumar las probabilidades: las rutas son dependientes. La evidencia disponible no justifica afirmar que ninguna ruta tenga una probabilidad alta de superar +0.003, mucho menos +0.010. Si se exige una probabilidad superior al 50 % para invertir, mi recomendación es congelar ahora.

La meta es **CV ≥ 0.5209**, preferiblemente ≥ 0.5229, con mejora en cada corte e IC del 90 % positivo. La decisión final debe proteger el producto, que vale 65 puntos. No perseguir el nuevo segundo puesto mediante variantes marginales.

## 1. Diagnóstico revisado

### 1.1. Evidencia que condiciona la propuesta

- A': CV 0.5179; cortes 0.5369 / 0.5123 / 0.5046; público 0.51938; segundo 0.51464 (diferencia 0.00474 al 27 nov). B': CV 0.5165, público 0.51937.
- La etapa 1 profunda elevó la gran escala de entrada a B1 de 0.6278 a 0.6394. La gran escala de la **predicción final** pasó de 0.6406 a 0.6450. El aumento de la primera no es íntegramente información nueva para la segunda.
- El score fino contrafactual pasó a 0.6760, similar al oráculo lineal 0.675. No es un límite de Bayes ni una prueba de que la escala fina sea irreducible. Sí es evidencia suficiente para despriorizar esa ruta.
- V gruesa tiene R² de anomalías de 0.20–0.23 entre 09 y 21 UTC (documento anterior); el R² de A' a 3 km en esas horas es 0.36–0.46. No mezclar ambos diagnósticos. 09–21 UTC incluye madrugada y mañana en Perú, además de tarde; 15–21 UTC corresponde a 10–16 h locales.
- U y V representan aproximadamente 63.5 % de la pérdida normalizada. El MSE grueso conserva 49.3 % y 50.6 % de su MSE total respectivamente.
- FNO, más contexto diario, TabPFN sobre PCs, mezcla por hora y B1 lineal cross-fit no aportaron. No repetir. El cross-fitting lineal no descarta cualquier forma de entrenamiento residual fuera de muestra: cambia la tarea de aprender detalle condicionado a verdad por la de aprender una corrección sobre una predicción.
- La persistencia residual no es predictibilidad. ACF de un día positiva y una sonda lineal de memoria negativa no demuestran que toda la memoria sea inaccesible, pero reducen el atractivo de un modelo de contexto largo. La salida conjunta TCN no se ha probado; queda fuera de estas tres apuestas por costo de oportunidad, no por refutación.
- Baja varianza de la predicción no es evidencia de que deba amplificarse. La media condicional tiene naturalmente menos varianza que la observación. Una recalibración puede mejorar R² = 1 − SSE/SST, pero la evidencia de SciTeX muestra que la calibración ensayada empeoró.
- El cambio estacional y la selección repetida de variantes son los riesgos principales. No llamar al corte 3 una confirmación virgen.

### 1.2. Métrica y cálculo de la oportunidad

Sea `r_k = RMSE_k/c_k`, `f_k = MSE_grueso,k/MSE_total,k`. Con los datos de A':

| k | c_k | r_k | f_k | ganancia aproximada por reducir 1 % de su MSE grueso |
|---|---:|---:|---:|---:|
| RH | 25.360 | 0.3278 | 0.703 | 0.000288 |
| T | 2.0652 | 0.3762 | 0.552 | 0.000260 |
| U | 2.6776 | 0.5644 | 0.493 | 0.000348 |
| V | 2.0876 | 0.6598 | 0.506 | 0.000417 |

`S = 1 - sum(r_k)/4`. Para una reducción relativa `d_k` de MSE grueso y detalle fino constante:

```python
import numpy as np
r = np.array([.3278, .3762, .5644, .6598])
f = np.array([.703, .552, .493, .506])
def delta(d):
    return np.sum(r * (1-np.sqrt(1-f*np.array(d))))/4
```

La derivada en cero es `r_k*f_k/8`. Los coeficientes 0.00115, 0.00104, 0.00139 y 0.00167 de la bitácora equivalen a cuatro veces el aporte marginal por 1 % de cada variable: el factor 1/4 es indispensable. Sumados con ese factor, todos los campos mejorando 1 % dan ~0.00131 de score final.

| Escenario hipotético, escala fina fija | Δ score final aprox. |
|---|---:|
| U y V: cada uno 4 % menos de MSE grueso | +0.00308 |
| U y V: cada uno 6.5 % menos | +0.00502 |
| U y V: cada uno 13 % menos | +0.01013 |
| V sola: 7.1 % menos | +0.00299 |
| V sola: 12 % menos | +0.00509 |
| RH/T/U/V: cada una 4 % menos | +0.00528 |

Estas son metas del **MSE grueso de la salida final**, no de la etapa 1. Si en la etapa 1 se mejora +0.010 de score, y la transferencia fuese la histórica ~0.44 al score total (no una constante ni una ley), se obtendría +0.0044. La ganancia de score grueso de la salida final (~38 % de la ganancia gruesa de entrada) es otra cantidad distinta. No mezclarlas.

### 1.3. Principio de investigación

No hay nuevos datos meteorológicos de superficie. La mejora debe proceder de un mejor sesgo inductivo, mejor objetivo de aprendizaje, o un prior preentrenado autorizado. La información externa por ejemplo sobre presión o capa límite no puede recuperarse de manera exacta a partir de cuatro campos de superficie; no simularla como si estuviera medida. La hipótesis de irreducibilidad de la deriva interna sigue sin cuantificarse.

## 2. Ruta W (principal): WindCoarse-Physics — especialista vectorial con objetivos limpios

### 2.1. Hipótesis y diferencia con lo ya probado

La etapa 1 actual dedica capacidad a cuatro variables y aprende un campo residual a partir de GFS crudo con FiLM. La interacción entre gradientes térmicos, convergencia, topografía y circulación puede ser difícil de estimar a partir de ~130 días. Ya se probaron canales físicos en B1, donde el detalle está casi saturado; **no en la etapa 1**. El especialista rotado al valle anterior tampoco era un especialista de gran escala. Aquí se mantienen intactos RH/T e Init00 y se aprende solo U/V a escalas de 15 y 21 km (auxiliar opcional de 30 km).

No usar el DEM para inventar la orografía del GFS: su cobertura es menor. Calcular descriptores del DEM sobre la grilla WRF y agregarlos directamente a las grillas de salida; solo proyectarlos a GFS donde exista cobertura válida, con máscara. Las derivadas meteorológicas se calculan en GFS y se proyectan mediante M5/M7.

### 2.2. Entradas y representación física

Conservar exactamente los 11 lags, ancla 00 UTC, máscaras de timestamps y posición de A'. Añadir una rama de características normalizadas con estadísticas de cada corte de entrenamiento:

| Grupo | Canales iniciales | Justificación |
|---|---|---|
| Cinemática | magnitud, div = ∂xU+∂yV, ζ = ∂xV−∂yU, deformación ∂xU−∂yV y ∂xV+∂yU | circulación y convergencia |
| Termodinámica | e=RH/100·es(T), VPD=es(T)−e, T y e anómalas por celda/hora | régimen seco, gradientes térmicos y humedad |
| Forzamiento horizontal | ∂xT, ∂yT, ∂xe, ∂ye, U∂xT+V∂yT, U∂xe+V∂ye | proxy de advección; no ecuación cerrada |
| Tendencias | Δ3h(U,V,T,e), Δ6h(U,V) | fase y evolución local |
| Terreno de salida | media/desvío DEM, pendientes, tensor de orientación, TPI, componente de viento a lo largo y a través del valle | respuesta orográfica a 15–21 km |

Usar distancias métricas (cos lat para longitud) y signos de latitud reales. Derivadas centrales en interior, unilaterales en borde. Aplicar primero un suavizado ligero (σ=0.5–1 celda GFS, como variante única), sin cruzar faltantes. `w_oro = U*z_x+V*z_y` es una proxy, no velocidad vertical observada. Para e, usar Magnus en °C (`6.112*exp(17.67*T_C/(T_C+243.5))` hPa), clip seguro para log o punto de rocío si RH es cero; registrar la convención. No presentar q o θ como conocidas sin presión: `q=0.622e/(p−0.378e)` y `θ=T(p0/p)^κ` requieren p. La presión estándar estimada desde DEM solo podría probarse como proxy separada, no en este primer experimento.

### 2.3. Arquitectura y objetivos

Partir del código `src/hackathon/etapa1_red.py`, mantener FiLM, proyecciones y escalas de A'. Rama física de 16–32 canales con conv 1×1; concatenar con el tronco actual o fusionar por residual zero-init. Inyectar topografía de bloque en cabezas. La salida vectorial cartesiana siempre se evalúa en m/s.

- W0 control: misma red, pérdida U/V exclusivamente, misma cantidad de semillas. No confundir resultado con ganancia del modelo completo.
- W1: W0 + física descrita, con salida residual cartesiana (dos canales).
- W2: W1 + parametrización de viento local. Matriz `A=I+0.25*tanh(M)` y sesgo `b`; `v_hat=A·v_GFS+b`. Si la cabeza residual basta, descartar W2; regularizar `M` y no imponer divergencia cero. Alternativa equivalente para prueba única: proyecciones paralela/perpendicular a la dirección GFS con retorno cartesiano y transición suave en calma.

Pérdida recomendada (unidades físicas al final):

```
L = mean_b sum_{k=U,V} w_k * MSE_b(k)/c_k²
    + 0.10 * L_tendencias + 0.05 * L_bloques_aux + 0.01 * L_matriz
```

`w_k` inicialmente 1; otra prueba única usa pesos fijos del gradiente del score final a partir de errores *de entrenamiento* (`w_k ∝ 1/r_k` si MSE ya está normalizado por c²). Normalizar a media uno. No ajustar por R² bajo de manera arbitraria. L_tendencias mide diferencias de 3 h del **WRF grueso real** en pares válidos del mismo día; usar minibatches con pares o calcular predicciones de ambos tiempos; no cruzar 00 UTC. L_bloques_aux compara medias de la salida gruesa con regiones mayores alineadas o una cabeza auxiliar de bloques desplazados (cada cabeza debe tener targets calculados directamente desde Y, no interpolados arbitrariamente). Empezar sin auxiliares; agregar conjuntamente solo si W1 mejora. Pérdida a 00 UTC con peso 0 para especialista, 1 resto; se mantiene Init00 original. Para horas no evaluadas usar peso 1 inicialmente. No crear falsos objetivos para timestamps ausentes.

Configuración inicial: 96 canales, 4 bloques, cabezas 2 bloques, AdamW lr 2e-3, wd .01, OneCycle 40 épocas, batch 64, dropout .30, ruido .2 en GFS estandarizado, EMA .995, grad clip 1.0; 3 semillas comunes al control, 5–6 solo en confirmación. Canales derivados deben recalcularse desde GFS perturbado si el ruido se aplica; evitar canales físicamente inconsistentes. Mantener un control sin ruido adicional sobre canales derivados para interpretar resultados.

### 2.4. Integración y compuertas

1. Medir W0/W1/W2 en ambas grillas con 3 cortes; no usar únicamente V a las 21 UTC para elegir. Reportar score U/V, MSE por hora y R², y mezcla con la etapa 1 actual con pesos globales regularizados para U/V. RH/T siguen en A'.
2. Formar candidato grueso con `C_new = (1−α) C_A' + α C_W` para U/V, α por variable y escala; calibrar α con predicciones anteriores al bloque evaluado siempre que existan. No optimizar por hora. Reportar asimismo resultado cross-fit histórico para comparabilidad. Primera compuerta: mejora de score grueso de cuatro variables (RH/T intactas) ≥ 0.005, al menos dos cortes positivos y corte 3 no negativo, o reducción conjunta del MSE grueso U/V ≥ 4 %. Es un cribado, no prueba suficiente de mejora final.
3. Proxy rápido con B1 lineal actual y U-Nets congeladas, reemplazando sus entradas gruesas. Probar también la corrección aditiva proyectada `A' + A_b(C_new − C_old)` solo en U/V (ruta de diagnóstico, no asumir que el error de entrada y salida coincide). Validar frente a verdad final. Si ΔCV final proxy < 0.002 y no hay mejora gruesa de salida medible, detener. Si proxy ≥ 0.002 y los cortes son coherentes, reentrenar B1 con σ del nuevo ensemble y factor 2 como control, ajustar mezcla según protocolo y confirmar. No dedicar otra búsqueda al factor de ruido.
4. Aceptación: ΔCV global ≥ .003, mejora en cada corte, IC90 positivo por bloques de días y auditoría forward-only. Si solo mejora V pero perjudica U o la estabilidad del corte 3, no aceptar.

**Ganancia de diseño (condicional al éxito):** +0.007–0.014 en la etapa 1 de cuatro variables tras mezclar, +0.003–0.006 en final si transfiere ~40–45 %. No es una esperanza estadística. Un resultado nulo es plausible. Para +0.010 final se requeriría un cambio mucho mayor que el observado en la etapa 1 anterior. Probabilidad subjetiva de pasar: 15–30 %.

**Costo:** W0–W2 + control y una ablación, 12–15 ajustes por semilla/corte según implementación; tomando el costo reportado (<US$0.3 por 3×3), estimar US$1–3 de cribado, US$2–4 de pipeline final, total US$3–8. Aproximadamente 0.3–1.5 GPU-h A10 agregadas para cribado y 1–4 GPU-h para confirmación, estimaciones de planificación; la duración de pared depende de concurrencia. Si la factura real duplica las referencias, parar antes de escalar.

**Privado:** separar errores en condiciones secas, viento débil/fuerte, régimen por signo de U/V y hora. Los canales físicos pueden mejorar extrapolación o amplificar ruido; si W1 gana solo en mayo y pierde en junio seco, descartar. No forzar magnitud de V ni amplificar anomalías.

## 3. Ruta R (alternativa 1): FinalCoarseResidual — optimizar lo que queda después de B1

### 3.1. Motivación

La final ya mejora su propia entrada gruesa. Por ello, aunque un modelo de etapa 1 sea superior, puede predecir información que B1 ya recupera. Propongo un objetivo directamente alineado con el residuo de la salida final A', no otra B1 entrenada desde ĉ. No equivale al stacking ortogonal B2: B2 ajustaba pesos de piezas existentes; aquí se aprende una corrección nueva. Tampoco equivale al ridge residual anterior: usar toda la grilla y una red compacta, con restricción de proyección.

Para bloques disjuntos 5×5 (dividen 70×35), P promedia, A expande por réplica, AP es proyección ortogonal y Q=I−AP. Si `F=A'(X)` y `C=PY`, entrenar `g(X,PF)≈C−PF`. La salida `F_new=F + A*g` preserva el detalle fino exacto respecto a ese operador. Para U/V no existe clipping que rompa esta propiedad. El objetivo no exige que la etapa 1 supere a B1: corrige directamente el componente que se evalúa.

Las fronteras de bloque podrían crear discontinuidades. Probar como único control alternativo una proyección DCT ortonormal de bajas frecuencias (máscara fija de modos, elegida sin mirar el leaderboard), con una corrección `P_low g` y detalle respecto a esa base preservado. Reportar MSE grueso de 15 km igualmente: la proyección DCT no garantiza mantener el detalle de los bloques de 15 km.

### 3.2. Datos OOF correctos: condición no negociable

Para entrenar `g` se requieren predicciones **del pipeline final** en datos de entrenamiento no utilizados para ajustar sus componentes supervisados. Las 351 horas OOF externas no bastan para entrenar el corrector y evaluarlo en esas mismas horas. Las predicciones in-sample de A' tampoco sirven como sustituto; su error es artificialmente pequeño. El cross-fit de la etapa 1 sola no cumple esta necesidad.

Para cada corte externo:

- Construir 3 bloques interiores rolling-origin dentro del histórico anterior, por ejemplo marzo/abril/mayo según datos disponibles, con mínimo 35–45 días de ajuste inicial, bloques de 7–14 días y purga de 24 h (o mayor si la ventana efectiva lo exige). Si ya existen artefactos históricos verificables que satisfacen la condición, reutilizar.
- Congelar configuraciones y usar una versión reducida del pipeline A' con 1–2 semillas por familia si el costo completo es excesivo. Todos los escaladores, climatologías, errores de ruido, pesos y modelos del pipeline interior se ajustan solo con pasado interior. La versión reducida introduce un cambio de distribución: cuantificarlo en los cortes externos, no ocultarlo.
- Generar F_inner, guardar timestamps y folds. Entrenar g con X, P(F_inner), GFS proyectado, U/V y canales físicos W. Objetivo = P(Y−F_inner). No usar Y en las entradas. Si no hay suficiente cobertura de días, cancelar R. Si solo se dispone de OOF de etapa 1, volver a la ruta W.
- Probar `g` sin PF como control (X → residuo grueso), porque PF es determinista dado X. Con PF puede aprender una representación útil, no información adicional.

### 3.3. Modelo, pérdida y fusión

CNN pequeña en 14×7 (32–48 canales, 2–3 bloques 3×3, FiLM por hora, GroupNorm, dropout .25–.35), salida 2 canales U/V inicializada a cero. Inyectar GFS t±3, 00 UTC y física agregada. MSE normalizado sobre el residuo grueso, wd .01, lr 5e-4–1e-3, 15–25 épocas, batch 32, EMA .99. Entrenar con penalización suave de amplitud `λ E||g/c||²` con λ=.05 como referencia. No penalizar V más que por su error objetivo. Aceptar solo si corrección generaliza; ninguna fuerza de calibración por hora.

```python
# conceptual, no asume API del repo
for outer in folds:
    F_inner = rolling_oof_full_pipeline(outer.train, purge_hours=24)
    P = block_average_operator(5, 5)
    Z = make_features(X_inner, P(F_inner), static, fit_on=outer.train)
    target = P(Y_inner - F_inner)[..., [U, V]]
    model = fit_small_residual_net(Z, target)
    F = frozen_Aprime_outer_predict(outer.val)
    delta = model(make_features(X_val, P(F), static))
    Fnew = F.copy()
    Fnew[..., [U, V]] += expand_blocks(beta * delta)
    Fnew[hour == 0] = F[hour == 0]
    evaluate_exact_score(Fnew, Y_val)
```

`beta` fijo inicial .5, segunda opción 1.0, selección solo con predicciones interiores de g que no se usaron para ajustarlo, o usar beta=.5 prefijado si no se puede construir segundo nivel de OOF. No optimizar beta y arquitectura en el corte externo. En inferencia g se ejecuta sobre A' completo. Guardar pesos y verificar igualdad de 00 UTC y del campo T/RH. El postproceso puede ejecutarse en CPU muy rápidamente; medir con el benchmark 108 h.

### 3.4. Compuertas, ganancia y costo

- Auditoría CPU: evaluar cuánto error de V queda en modos suaves y si hay error grueso de bloque recuperable bajo correcciones restringidas. Los oráculos de diagnóstico solo se usan con etiquetas retrospectivas. No exigir predictibilidad *lineal* para pasar.
- Compromiso de cómputo: si no existen al menos 25–35 días interiores de F fuera de muestra por corte o si la versión reducida no aproxima el patrón de error de A' razonablemente, parar. No inventar evidencia mediante un pseudo-OOF.
- Primera prueba: 1–2 semillas, reducción de MSE grueso de U/V ≥ 3 % en ambos o equivalente de ΔCV ~.002, sin degradación en último corte. Solo entonces completar 3 semillas y repetir con pipeline interior más parecido a A'.
- Meta de éxito: +0.003–0.006 score final; exige ~4–8 % de reducción conjunta del MSE grueso U/V si el fino queda fijo. No necesita mejorar la entrada de B1. En score grueso de la **salida final**, una reducción de ese orden puede representar aproximadamente +0.003–0.008; calcularlo exactamente con RMSE por variable de PF, no usar una transferencia universal. Probabilidad subjetiva 8–20 %.
- Costo: US$5–18 (aprox. 2–12 GPU-h A10 agregadas) si se reutilizan modelos y se usa versión reducida interior; si es necesario reentrenar nueve pipelines completos a US$2–4 cada uno, solo esa parte puede costar US$18–36, antes de validación. En ese caso pedir decisión explícita de presupuesto; priorizar W/F. Inferencia marginal esperada baja, aún no medida.

**Riesgo privado:** la distribución de residuos puede cambiar entre meses y según el pipeline base. Comparar los residuos interiores frente a externos, incluyendo bias y espectro. Un corrector que explota un sesgo estacional inestable debe descartarse. No ajustar sobre etiquetas del test ni seleccionar por público.

## 4. Ruta F (alternativa 2): ClimaX-Adapter — transferencia meteorológica verificable

### 4.1. ¿Qué cambia realmente con la aclaración de las reglas?

La corrección del equipo cambia el espacio de candidatos: las bases 7a permiten modelos públicos y 7d restringe datasets. Pero el propio documento deja pendiente si pesos que aprendieron de datos meteorológicos externos se consideran permitidos. No puedo declarar resuelta esa interpretación. Antes de enviar un resultado basado en un checkpoint, solicitar confirmación escrita a los organizadores indicando el modelo, procedencia y protocolo de uso. Confirmar además licencias de checkpoint, uso en el producto, distribución y descarga para reproducibilidad. No usar datos externos para completar canales, calcular normalizaciones específicas del reto ni alimentar el modelo en inferencia. Si no hay confirmación inequívoca, excluir F de las submissions.

Consulta sugerida: «¿Podemos usar el checkpoint público ClimaX preentrenado en CMIP6, congelar o ajustar sus pesos exclusivamente con los archivos oficiales de Kaggle y usar únicamente las cuatro variables GFS y DEM oficiales para generar la submission? No descargaríamos datos CMIP6/ERA5 ni usaríamos otras variables. ¿Podemos distribuir o referenciar esos pesos en el notebook y producto?»

### 4.2. Selección técnica del checkpoint

He consultado documentación pública y código fuente del proyecto, no descargado ni probado sus pesos. ClimaX me parece el primer candidato *meteorológico*, porque separa la tokenización de cada variable y luego las agrega mediante atención. Su código incluye variables de superficie T2m, U10 y V10. RH de superficie no debe confundirse con humedad relativa en un nivel de presión. El paper evalúa transferencia a tareas meteorológicas y downscaling, pero no a este caso exacto. Sus checkpoints públicos fueron preentrenados en cinco datasets CMIP6, con resoluciones 5.625° y 1.40625°: ninguna coincide con 0.25°. Elegir el de 1.40625° para la prueba, sin asumir que los filtros conservan el mismo significado físico.

| Modelo | Decisión | Motivo |
|---|---|---|
| ClimaX 1.40625° (checkpoint de pretraining) | Probar con adaptación y control aleatorio | Tokenización por variable y pesos de backbone reutilizables; menor incompatibilidad de entrada relativa |
| Aurora | No en esta campaña | Su configuración estándar usa T2m, U10, V10, MSL, variables estáticas y niveles atmosféricos; no están disponibles. Reutilizar parcialmente el encoder exigiría adaptación sustancial |
| Prithvi-WxC 2.3B | No | Configuración pública de 160 canales y unidades de máscara 30×32; incompatibilidad fuerte con dominio de 17×13 y producto CPU |
| TabPFN | No repetir | Ya falló sobre PCs/EOF; cambiar solo el modelo tabular no recupera información espacial descartada |
| Encoders de imágenes naturales (DINOv2/ResNet) | No priorizar | Representación RGB/patches y escala muy distintas de los campos meteorológicos; ClimaX es un prior más directamente pertinente |

No introducir presión, geopotencial, orografía global, niveles altos o variables de otras fuentes como datos reales. Tampoco usar modelos generativos externos como sustituto de información meteorológica no disponible.

### 4.3. Implementación concreta

**Diseño:** rama auxiliar del CoarseNet de SciTeX; no sustituir el pipeline. Usar exclusivamente T/U/V para los tokenizadores compatibles del encoder y RH/DEM en una rama local que ya sabe trabajar a 0.25°. No mapear RH a 850 hPa. Conservar 11 lags y 00 UTC en rama CNN base. Para la rama preentrenada comenzar solo con t−3, t y t+3, compartiendo pesos.

1. Descargar checkpoint público original y fijar SHA256, versión de código, arquitectura, lista de variables y licencia. Inspeccionar `state_dict`, orden de variables, patch size, forma de positional embeddings y configuración **reales** antes de construir adaptador. No cargar con `strict=False` sin registrar claves faltantes y descartadas. El código consultado tiene patch size 2 por defecto; verificar el checkpoint.
2. Padding de 17×13 a 18×14 si patch=2, con máscara de celdas artificiales. Si usa otro patch, rellenar al múltiplo adecuado. No recortar filas reales. Reutilizar tokenizadores únicamente de T2m/U10/V10 semánticamente coincidentes. Las normalizaciones se estiman en train de cada corte; no descargar estadísticas ERA5. Si se conservan parámetros de normalización incluidos en el checkpoint, documentarlos como parte de los pesos y consultar elegibilidad.
3. Reemplazar o adaptar el embedding posicional al pequeño dominio. Comparar coordenadas seno/coseno locales inicializadas de nuevo frente a interpolación/crop del embedding (solo una opción prefijada inicialmente). No representar el dominio peruano como globo completo ni declarar que sus distancias físicas son las originales. Tratar los tokens con padding según permita el código; si no existe máscara, usar padding por réplica y excluir posiciones artificiales del decoder y pérdida. Mantener la cabeza meteorológica original fuera del modelo.
4. Extraer features del encoder para cada timestamp seleccionado. `Z[B,L,D] → grid[B,D,Hpatch,Wpatch] → bottleneck 32–64 canales → interpolación a grilla GFS → concatenación con rama local → cabezas M5/M7`. La rama local conserva RH, dinámica, contexto e Init00. Salida inicializada en cero para que el adaptador no dañe una referencia entrenada. Entrenar a gran escala U/V; mantener RH/T de A' sin cambios. Opcionalmente salida de cuatro variables como única comparación si el especialista falla por multitarea.
5. Comenzar con encoder congelado y features precalculadas en los tres cortes. Entrenar solo proyección y cabeza (lr 1e-3, AdamW wd .01, dropout .3, 20–30 épocas, batch 16–32). Para encoder congelado usar eval mode; no actualizar estadísticas con test. Si supera al control, probar LoRA r=4–8 en proyecciones Q/V o descongelar últimos 1–2 bloques con lr 1e-5, sin fine-tuning completo. En pesos compartidos usar la misma transformación y escala en train/test/producto.
6. Control indispensable: arquitectura y adaptador idénticos con pesos aleatorios congelados, más rama local sin encoder. Comparar a igual semilla, datos y protocolo. Si el preentrenado no supera al aleatorio, no atribuir ganancia a transferencia. Si mejora solo frente al aleatorio, pero no frente a A', no integrar.

```python
# Pseudocódigo: adaptar al checkpoint real; no es llamada directa a la API de ClimaX
z_list = []
for tau in [-3, 0, 3]:
    x = official_gfs_at(t + tau)[..., [T, U, V]]
    x = normalize_fit_on_train(x)
    tokens = clima_encoder_forward(pad(x), variables=surface_names, lead_time=0)
    z_list.append(project_to_gfs_grid(tokens))
z = fuse(local_coarsenet_features, *z_list)
wind5, wind7 = coarse_wind_heads(z, official_dem_features)
# Loss en las unidades originales de U y V, con escalado por c_k.
```

La idea de precalcular features es una optimización de investigación, no un requisito de inferencia: el producto debe poder computarlas desde GFS de entrada. Para despliegue, probar exportación de encoder/adapter, FP32 o cuantización CPU solo si preserva el score y corresponde a los mismos pesos efectivos usados en la submission. No prometer que el pipeline mantenga 14 s. Si la inferencia se vuelve demasiado lenta o pesada, evaluar distillation a una CNN pequeña **como modelo distinto** que debe generar su propia submission y revalidarse; no usar student en Qasa mientras Kaggle usa teacher. No dedicar una semana a destilar un candidato que no superó las compuertas.

### 4.4. Compuertas, ganancia, costo

- F0: autorización, licencias, compatibilidad exacta de tokens, forward sin NaN, orientación y resolución verificadas, memoria GPU e inferencia CPU en 108 h. Si falta correspondencia de variables, el uso de pesos no es reproducible o la app no puede cargar el modelo, cancelar.
- F1: encoder congelado y controles, una semilla y cortes completos. Proseguir solo si aporta ≥ .003 al score grueso de cuatro variables tras mezclar con A' y mejora el último corte. Confirmar con 3 semillas y exigir ≥ .005 grueso antes de B1. No decidir por el score individual de ClimaX.
- F2: aplicar las mismas compuertas del proxy de W y después el pipeline final. LoRA únicamente si F1 demuestra aporte real; no un barrido de checkpoints.
- Meta condicional al éxito: +.007–.015 en score de entrada gruesa, +.003–.006 final bajo transferencia histórica. No hay base para una ganancia esperada positiva de manera incondicional; el mismatch de escala/variables es severo. Probabilidad subjetiva 5–15 % de pasar toda la regla si autorizado.
- Costo de planificación: 1–5 GPU-h A10/A100 para inspección, extracción y cribado (US$2–8 estimados); confirmación/LoRA y pipeline US$2–7 adicionales, total US$4–15, límite US$20. Tarifas y rendimiento no verificados; medir la factura de los primeros 10–15 min y extrapolar antes de correr más. Descargar una vez y cachear pesos; no descargar datasets del paper.

**Riesgo privado:** los pesos meteorológicos podrían ayudar como regularizador, pero un prior de resoluciones más gruesas podría empeorar la circulación regional. Exigir corte 3 positivo y estrés seco. No inferir ausencia de contaminación solo por fechas de publicación; revisar procedencia de pesos, y si contiene años/escenarios que puedan solaparse, discutir con organizadores. No usar checkpoints cuyo origen no pueda documentarse.

## 5. Validación común y auditorías antes del lanzamiento

### 5.1. Reglas y selección

- Congelar hash, semillas, configuración, predicciones OOF, submission y tiempos del A' actual. Comparar cada candidato contra ese A' **en los mismos timestamps**.
- Mantener las 351 horas evaluadas comunes, la fórmula oficial y las 00 UTC intactas cuando se pruebe un especialista. No mezclar score promedio de cortes con RMSE agrupado.
- Para cada fold, todos los parámetros supervisados, escalas, climatologías, pesos, PCA y distribución del ruido se aprenden dentro del historial autorizado. Generar OOF internos forward-only para cualquier stacking aprendido cuando sea viable. Reportar por separado el esquema histórico leave-one-fold-out (que a veces usa etiquetas posteriores) y el forward-only. Si una técnica solo mejora el histórico y no el forward-only, no promoverla.
- El corte 3 ha participado en muchas decisiones. No prometer generalización independiente; fijar ahora las tres rutas y su límite de variantes. No mirar el público para elegir hiperparámetros.
- La regla del documento exige mejora en los tres cortes, además de que el corte 3 no empeore > .005. La primera condición es más estricta; seguirla literalmente. Para evitar contradicción, considerar candidatos con un corte negativo únicamente en fase de diagnóstico, nunca como finales elegibles.
- Calcular IC90 pareado sobre la diferencia de score global con bloques contiguos de 1, 3 y 5 días, preservando cortes y faltantes, 4000 réplicas. Reportar sensibilidad y una banda 95 % adicional. Recalcular RMSE desde SSE y conteo de cada variable en cada réplica. No usar el promedio de RMSE diarios como métrica global.
- Reportar Diebold–Mariano solo como refuerzo, con pérdida diaria coherente y corrección por autocorrelación. No interpretar p como probabilidad de victoria.

```python
# cálculo de la métrica agrupada a partir de sumas por día
# sse shape [days, 4], n shape [days,4] o compatible
c = np.array([25.360,2.0652,2.6776,2.0876])
def pooled_score(sse, n, ix):
    return 1 - np.mean(np.sqrt(sse[ix].sum(0)/n[ix].sum(0))/c)
# ix son los mismos bloques temporales para A' y candidato
```

### 5.2. Auditorías técnicas de costo prácticamente nulo

1. **QP/NNLS:** el procedimiento con RᵀR=G, fila extra ρ y normalización es una aproximación razonable, no una igualdad exacta. Comparar con OSQP o un solver QP independiente. Escalar G para condición numérica. KKT para solución simplex: todos los gradientes `2Gw` de componentes activas coinciden (tolerancia relativa), los de inactivas no son menores; `sum(w)=1`, `w≥0`. Si coincide objetivo/score hasta 1e-5, cerrar el tema. No buscar otra ganancia por solver sin evidencia.
2. **Residual de etapa 1:** verificar que `gi` sumado al residual se encuentre en la misma referencia que la desnormalización de WRF. Con cabeza cero, comparar resultado físico contra GFS proyectado. No afirmar bug: no hay código inspeccionado. En caso de referencias distintas, controlar el cambio como corrección de implementación, no confundir con innovación.
3. **Alineación:** verificar signos norte-sur, U/V y derivadas, `grid_sample`, M5/M7 y timestamps; faltantes con máscaras. Con entradas sintéticas comprobar P A = I y conservación de componentes.
4. **Reproducibilidad:** checksum del CSV, normalización de pesos en float64, mismo orden `id`, recorte RH, ausencia de NaN. Ejecutar el notebook con solo data oficial y pesos autorizados.
5. **Estrés seco:** antes de entrenar candidatos, fijar umbrales de RH media, amplitud térmica, VPD, magnitud del viento y hora usando train; evaluar resultados por estratos y especialmente corte 3. Comparar test X contra train sin usar etiquetas; D6 previo sin alarma no demuestra ausencia de conditional shift. No cambiar pesos solo porque un clasificador adversarial separa train/test.

## 6. Qué no haría a partir de los resultados nuevos

| Ruta | Decisión |
|---|---|
| Más FNO o Transformers espaciales | FNO −.014 a −.018 sola; el tronco ya tiene alcance sobre el dominio. Sin evidencia de una nueva señal, no repetir |
| Contexto del día completo / memoria larga | E1a sin aporte; sondas de memoria negativas. TCN de salida conjunta no se refutó, pero queda fuera del plazo |
| Más B1 con ruido, FFDNet, Berkson o cross-fit lineal | Ganancias nulas/marginales o pérdidas. El error fino contrafactual ya está cerca del oráculo ensayado |
| Calibración lineal, α por hora y búsquedas masivas de mezcla | Resultados empíricos nulos/negativos y alta selección múltiple |
| TabPFN sobre otras cantidades de PC | No resuelve la pérdida de estructura espacial; no repetir sin nueva representación justificada |
| GAN, difusión, generación de muestras WRF | La métrica favorece la media condicional, no realismo visual; alta inversión sin evidencia |
| AdaBN o pseudoetiquetado del test | No priorizar; necesitan permiso explícito si adaptan entrenamiento al test y pueden reforzar sesgos de la estación seca |
| q/θ exactas | No hay presión; usar e/VPD y gradientes como canales derivados físicamente interpretables en W, no valores inventados |
| Forzar varianza o divergencia cero | La baja varianza puede ser óptima bajo MSE; flujo superficial no incomprensible 2D |

## 7. Las dos finales y el valor del producto

Mantendría **A' + B'** a menos que un candidato supere la regla completa. El bootstrap reportado muestra que B' tiene muy poco valor incremental pero es la pareja menos desfavorable. No diversificar por diversificar, ni usar final-1 claramente inferior como cobertura sin evidencia. Si aparece un candidato C con mejora robusta, la opción provisional será C + A' (si A' sigue siendo el modelo de Qasa), verificando que la app use exactamente uno de esos dos modelos y que el mecanismo de selección privado siga como reporta el equipo.

Con la regla de puntos proporcional al mejor score privado, la diferencia entre 0.51938 y 0.51464, si se reprodujera en privado y fueran los dos mejores, equivale a ~0.32 puntos de 35 para quien quede segundo. Es un ejemplo, no el ranking final. La ventaja actual en Kaggle no compensa perder una parte relevante de los 65 puntos de producto.

**Congelamiento:** proteger la versión productiva desde hoy. Si ningún candidato pasa la regla antes del 3–4 dic, detener modelamiento Kaggle. Si un candidato pasa, reservar el tiempo para recalibración de heladas, estaciones (solo producto, nunca entrenamiento Kaggle), benchmark CPU, notebook reproducible y video. La app no debe presentar WRF como observación real ni probabilidades de helada perfectamente calibradas sin validación observacional.

## 8. Calendario y ejecución para Claude Code/Codex

| Fecha | Acción | Criterio de cierre |
|---|---|---|
| 27–28 nov | Congelar A', auditorías y pedir permiso de ClimaX; preparar operadores de proyección y física | A' reproducible, controles verdes |
| 29 nov | W0/W1/W2 con 3 cortes, mismo control; F0 si permitido | Proseguir solo candidatos que pasan cribado grueso |
| 30 nov | Proxy W, F1 si F0 pasa; evaluar cobertura OOF interior para R | Cancelar R si no hay OOF adecuado |
| 1 dic | Confirmar el candidato más prometedor; ejecutar R si tiene datos suficientes y presupuesto | Evitar más de una integración completa a la vez |
| 2 dic | Confirmación final, bootstrap, prueba seca, solver, benchmark Qasa | CV ≥ .5209 y todos los criterios, o conservar A' |
| 3–4 dic | Congelar modelo, pesos, notebook, calibración y motor | Reproducibilidad y compatibilidad |
| Antes de 8 dic 23:59 Lima | Entregar y publicar repo según reglas | Verificar submissions seleccionadas y producto |

Los costos son presupuestos de planificación basados en las referencias de SciTeX, no precios de Modal verificados. Primera tanda sugerida: US$3–8; si W falla y F/R están habilitadas, ampliar a US$15–30 solo con compuertas superadas. No gastar todo automáticamente. Los intervalos de GPU-h son agregados y pueden no coincidir con el tiempo de pared.

### Contrato de ejecución

- No modificar ni borrar artefactos A' o B'; usar experimentos nuevos identificados por W0/W1/W2, R0/R1, F0/F1/F2.
- Cada ejecución registra commit, fold, semillas, timestamps, variables y unidades, config, costo GPU, score grueso por escala, score final por variable/hora/corte, IC90, decisión y motivo.
- Las predicciones OOF y pesos finales deben guardar manifest de dependencias. Los pesos preentrenados, si se admiten, guardan licencia, procedencia y checksum.
- El agente no debe inventar datos, métricas ni ejecutar envíos a Kaggle automáticamente. Solicitar aprobación humana antes de elegir nueva final. No convertir hipótesis en hechos.

Formato mínimo de resultado:

```yaml
experiment: W1
baseline: Aprime_frozen
folds: [1, 2, 3]
seeds: [0, 1, 2]
coarse_score_15: null
coarse_score_21: null
coarse_delta_by_fold: null
final_score: null
final_delta_by_fold: null
final_mse_coarse_by_variable: null
final_mse_fine_by_variable: null
bootstrap90_blocks_1_3_5: null
stress_dry: null
cost_usd: null
gpu_hours: null
cpu_108h_seconds: null
passes_gate: null
reason: null
```

## 9. Fuentes técnicas consultadas y alcance

Fuentes principales para el diagnóstico: `RESPUESTA_EXPERTOS_27NOV.md`, secciones 1 (reglas), 3–5 (experimentos y descomposición), 6 (pendientes), 8–9 (plazos, recursos y solicitud), anexo A; `RESPUESTA_EXPERTOS_26NOV.md`, anexo A.3 y A.4 (MSE y R² por escala). Las cifras del equipo son autorreportadas; no se ha verificado el leaderboard directamente.

Documentación externa consultada el 27 nov para examinar compatibilidad de modelos (solo referencias, no datasets):

- Nguyen et al. (2023), *ClimaX: A foundation model for weather and climate*, ICML: https://proceedings.mlr.press/v202/nguyen23a.html
- Microsoft, ClimaX, repositorio: https://github.com/microsoft/ClimaX
- ClimaX, código de tokenización y encoder: https://github.com/microsoft/ClimaX/blob/main/src/climax/arch.py
- ClimaX, variables soportadas: https://github.com/microsoft/ClimaX/blob/main/src/climax/utils/data_utils.py
- ClimaX, checkpoints 5.625° y 1.40625° preentrenados en CMIP6: https://microsoft.github.io/ClimaX/usage/
- Microsoft Aurora, API y modelos: https://microsoft.github.io/aurora/api.html y https://microsoft.github.io/aurora/models.html
- NASA/IBM Prithvi-WxC, configuración 160 canales: https://huggingface.co/ibm-nasa-geospatial/Prithvi-WxC-1.0-2300M/blob/main/config.yaml
- Prithvi-WxC, repositorio: https://github.com/NASA-IMPACT/Prithvi-WxC

Ninguna de estas fuentes demuestra una mejora en el dataset SciTeX. Los mecanismos W/R y el adaptador F son diseños propuestos; no son implementaciones validadas ni afirmaciones de resultados de la literatura sobre esta competencia.

## 10. Respuesta definitiva de Terra

La autorización potencial de preentrenados cambia mi prioridad, pero no convierte a Aurora o Prithvi en apuestas automáticas. Mi primera opción continúa siendo una formulación especializada de la gran escala U/V, esta vez con física dentro de la etapa 1 y objetivos vectoriales explícitos. Mi segunda opción es corregir el error grueso de la salida final, evitando que una mejora redundante se pierda en B1. ClimaX merece una prueba de transferencia condicionada y acotada, no un proyecto completo de adaptación global.

**No veo una ruta con evidencia suficiente para prometer +0.003.** Veo tres hipótesis comprobables con probabilidad modesta y costo controlado. El resultado más racional puede ser confirmar que A' sigue siendo la mejor opción y congelar. Si eso ocurre, no es un fracaso: la evidencia acumulada ya documenta dos avances estructurales sólidos y un sistema reproducible. No sacrificaría Qasa para ganar un decimal incierto.
