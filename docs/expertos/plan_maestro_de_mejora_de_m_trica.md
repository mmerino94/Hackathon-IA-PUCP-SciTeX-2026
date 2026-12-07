# Arquitectura Avanzada y Ecosistema Metodológico para Superar el Techo de Emulación WRF ($3\text{ km}$)
**Documento Técnico de Investigación · Equipo SciTeX · Hackathon IA PUCP 2026**

---

## 0. Diagnóstico Matemático del Techo Actual ($0.5131\text{ CV}$ / $0.51599\text{ Público}$)

El análisis empírico acumulado demuestra que el sistema actual ha superado la fase de exploración de hiperparámetros y se encuentra limitado por tres restricciones físicas y estadísticas fundamentales:

1. **Dominio del error en viento y el ciclo térmico vespertino:** Las componentes horizontales del viento ($U$ y $V$) concentran el $63\%$ de la pérdida total ($29\%$ en $U$ y $34\%$ en $V$), alcanzando un máximo de error a las $21\text{ UTC}$ ($16:00\text{ hora local}$, con $\text{RMSE}/c = 0.568$). En la Cordillera Blanca, este horario corresponde al pico de calentamiento radiativo diferencial en laderas, generación de vientos anabáticos de valle y turbulencia convectiva sub-grilla que el modelo global GFS ($0.25^\circ \approx 27\text{ km}$) no resuelve.
2. **Naturaleza de la deriva interna de gran escala ($50\text{--}70\%$ del MSE restante):** El modelo regional WRF se reinicializa diariamente a las $00\text{ UTC}$ a partir del análisis GFS ($\text{RMSE}/c = 0.107$ a esa hora) y evoluciona libremente durante $24\text{ horas}$ gobernado por sus propias parametrizaciones físicas y condiciones de borde lateral. A partir de las $03\text{ UTC}$, el error de gran escala (promedios de bloques de $15\text{--}21\text{ km}$) se estabiliza en una meseta donde el GFS de gran escala pierde correlación con las circulaciones mesoescalares internas del WRF.
3. **Teoría detrás del éxito de B1 y el factor de ruido $2\sigma$:** La arquitectura B1 descompone el problema en un esquema de *Perfect Prognosis* regularizado. Al entrenar la red de $3\text{ km}$ sobre la gran escala verdadera $Z$ perturbada con ruido $\epsilon \sim \mathcal{N}(0, (2\sigma)^2)$, la función objetivo optimiza implícitamente una penalización de Tikhonov sobre la norma de Frobenius del jacobiano respecto a la gran escala:
   $$\mathbb{E}_{\epsilon}\left[\|f_\theta(Z + \epsilon, X_{\text{GFS}}) - Y\|_2^2\right] \approx \|f_\theta(Z, X_{\text{GFS}}) - Y\|_2^2 + 4\sigma^2 \|\nabla_Z f_\theta(Z, X_{\text{GFS}})\|_F^2$$
   Este término amortigua la propagación de los errores espacialmente correlacionados de la Etapa 1 y obliga a la red a extraer señal dinámica directamente de los campos del GFS en $t-3$, $t$ y $t+3$.
4. **Cambio de covariables entre estaciones ($\text{AUC adversarial} = 0.996$):** La transición de la estación húmeda (febrero–mayo) a la estación seca (julio–agosto en el conjunto de prueba) desplaza drásticamente la distribución de la humedad relativa vespertina ($\text{RH}$ media de $\approx 62\%$ a $\approx 37\%$), forzando a los modelos entrenados directamente sobre $\text{RH}$ a extrapolar fuera de su soporte estadístico.

---

## 1. Ecosistema 1: Modelado de Trayectoria y Frontera Lateral (Atacando la Deriva de Gran Escala)

Los experimentos previos demostraron que predecir el estado absoluto hora por hora desde el reinicio de las $00\text{ UTC}$ mediante regresiones lineales independientes degrada el desempeño ($-0.0016$), ya que un operador estático no puede integrar la advección ni el calentamiento acumulado a lo largo del día. Para capturar la deriva sistemática del WRF se requiere un enfoque dinámico.

### 1.1 Predicción de Incrementos Diarios Anclados a las $00\text{ UTC}$ ($\Delta Y_t$)
Dado que el predictor especializado `init00` reconstruye el estado inicial del WRF a las $00\text{ UTC}$ con alta precisión, el problema de pronóstico para $t \in \{03, 06, \dots, 21\}\text{ UTC}$ debe reformularse como la integración de la trayectoria de anomalías respecto al reinicio diario:
$$\hat{Y}_t = \hat{Y}_{00\text{ UTC}} + \mathcal{F}_\theta\left(\hat{Y}_{00\text{ UTC}}, \{X_{\text{GFS}}(\tau)\}_{\tau=00}^{t+3}, \text{DEM}\right)$$
* **Ventaja estadística:** Elimina el sesgo sinóptico inicial de cada día y centra la distribución objetivo alrededor de cero ($\Delta Y_t = Y_t - \hat{Y}_{00\text{ UTC}}$), reduciendo la varianza no estacionaria entre meses húmedos y secos.

### 1.2 Ingeniería de Forzamientos de Frontera Lateral y Gradientes Sinópticos
En un dominio limitado ($70 \times 35$ píxeles a $3\text{ km}$), la evolución interna del WRF está forzada por los flujos que atraviesan las fronteras laterales del recorte GFS ($17 \times 13$) y por el balance térmico-bárico de gran escala. Se deben construir canales físicos explícitos a partir de la grilla GFS:
* **Gradientes espaciales sinópticos:** Diferencias finitas centradas de primer orden $(\partial_x T_{\text{GFS}}, \partial_y T_{\text{GFS}}, \partial_x \text{RH}_{\text{GFS}}, \partial_y \text{RH}_{\text{GFS}})$. El gradiente térmico horizontal de gran escala determina la intensidad del viento térmico y modula directamente las circulaciones anabáticas de valle a las $21\text{ UTC}$.
* **Cinemática de gran escala:** Divergencia horizontal ($\nabla \cdot \mathbf{V}_{\text{GFS}} = \partial_x U_{\text{GFS}} + \partial_y V_{\text{GFS}}$) y vorticidad relativa ($\zeta_{\text{GFS}} = \partial_x V_{\text{GFS}} - \partial_y U_{\text{GFS}}$), que identifican regímenes de subsidencia seca (anticiclónica) frente a convergencia convectiva.
* **Integrales temporales de advección y calentamiento:** Acumulados desde el reinicio de las $00\text{ UTC}$ hasta la hora $t$:
  $$I_T(t) = \sum_{\tau=00}^{t} \left(T_{\text{GFS}}(\tau) - T_{\text{GFS}}(00)\right), \quad I_{\mathbf{V}}(t) = \sum_{\tau=00}^{t} \mathbf{V}_{\text{GFS}}(\tau)$$
  Estas integrales proveen memoria del calentamiento acumulado de la columna atmosférica sin depender del día del año.
* **Forzamiento del anillo perimetral:** Valores medios y gradientes normales en los $4$ bordes de la grilla GFS ($17 \times 13$) proyectados hacia el interior, representando las condiciones de contorno laterales que alimentan al WRF.

### 1.3 Arquitecturas Secuenciales sobre el Ciclo Diario ($00 \to 21\text{ UTC}$)
Para procesar la evolución diaria con $\approx 130$ días de entrenamiento sin sobreajuste:
* **ConvGRU Bidireccional sobre Bloques de Gran Escala ($14 \times 7$ y $10 \times 5$):** Entrenar una red recurrente convolucional ligera que tome como estado oculto inicial $h_0 = \text{Encoder}(\hat{Y}_{00\text{ UTC}})$ y avance paso a paso por las horas $\{00, 03, \dots, 21\}\text{ UTC}$ recibiendo los forzamientos del GFS en $\tau-3, \tau, \tau+3$. El carácter bidireccional aprovecha que las reglas permiten utilizar horas futuras del GFS ($t+3$ y posteriores del mismo ciclo).
* **Bloques State-Space (Mamba 1D / S4D) por Píxel-Bloque:** Aplicar un modelo de espacio de estados lineal estructurado a lo largo del eje temporal de $24\text{ horas}$ para modelar la inercia térmica del suelo y de la capa límite planetaria con una fracción de los parámetros de un Transformer.

---

## 2. Ecosistema 2: Evolución de la Arquitectura B1 (*Perfect Prognosis* de Segunda Generación)

Dado que B1 aportó la mayor ganancia estructural ($+0.017\text{ CV}$), refinar su formulación matemática y arquitectónica ofrece el retorno más seguro y directo sobre la métrica.

### 2.1 Condicionamiento Espacial por Mapa de Incertidumbre (Estilo FFDNet)
Actualmente, B1 se entrena con un nivel de ruido fijo ($2\sigma$) e infiere sin saber qué tan confiable es la gran escala en cada píxel y hora.
* **Formulación:** Durante el entrenamiento de la Etapa 2, muestrear dinámicamente un multiplicador de ruido $\alpha \sim \mathcal{U}(0.1, 3.5)$ por cada muestra del *batch*, generar la gran escala perturbada $\tilde{Z} = Z_{\text{WRF}} + \alpha \cdot \sigma_{\text{etapa1}} \odot \epsilon$, y concatenar el mapa de desviación estándar $\alpha \cdot \sigma_{\text{etapa1}}(y, x, t, v)$ como **$4$ canales adicionales de entrada** a la U-Net.
* **Inferencia calibrada:** En validación y prueba, alimentar como mapa de incertidumbre la **dispersión real entre los miembros del ensamble base** ($\text{std}_{\text{ens}}(y, x, t, v)$), escalada por un factor calibrado por hora UTC. De este modo, cuando el ensamble base tiene alta certeza (a las $00\text{ UTC}$ o en días sinópticamente estables), B1 preserva la gran escala; cuando la incertidumbre es alta ($21\text{ UTC}$ o valles encajonados), B1 filtra la gran escala y reconstruye el campo a partir del relieve y el GFS.

### 2.2 Operadores Espectrales de Fourier (U-FNO) en el Cuello de Botella
En dominios montañosos estrechos como la Cordillera Blanca y la Cordillera Negra, el flujo atmosférico genera ondas de gravedad orográficas y bloqueos que acoplan ambos lados del Callejón de Huaylas a distancias de $20\text{--}50\text{ km}$.
* **Arquitectura:** En el cuello de botella de la U-Net de B1 ($18 \times 9$), sustituir o complementar los bloques residuales convolucionales con capas **Fourier Neural Operator (`SpectralConv2d`)**, reteniendo los modos de baja y media frecuencia ($k_x \le 9, k_y \le 5$).
* **Ventaja:** Los operadores espectrales calculan interacciones globales sobre todo el dominio en $\mathcal{O}(N \log N)$ operaciones con muy pocos parámetros, capturando el acoplamiento no local entre cordilleras sin sufrir el sobreajuste de los mecanismos de atención (*self-attention*) espacial.

### 2.3 Entrenamiento Híbrido *DAgger / Scheduled Sampling* con Errores Reales OOF
El ruido gaussiano i.i.d. empleado en B1 no reproduce la estructura espacialmente coherente de los errores de la Etapa 1 (sesgos de bloque completo o desplazamientos espaciales de frentes).
* **Protocolo:** Entrenar B1 durante las primeras $22$ épocas con gran escala verdadera + ruido gaussiano ($2\sigma$) para aprender el mapeo limpio hacia $3\text{ km}$. En las últimas $8$ épocas de ajuste fino (*fine-tuning* con *learning rate* reducido $10\times$), mezclar en cada *batch* un $50\%$ de entradas sintéticas (verdadera + ruido) y un $50\%$ de **predicciones reales fuera de muestra (OOF) de la Etapa 1**.
* **Control estricto de fugas:** Para cada corte de validación, los ejemplos OOF reales deben provenir exclusivamente de validaciones cruzadas internas dentro del propio conjunto de entrenamiento de ese corte.

### 2.4 Aprendizaje Multitarea con Restricciones Físicas de Valle (*Cold-Air Pools*)
Los peores errores de temperatura ocurren en los fondos de valle ($< 3{,}000\text{ m}$, $\text{RMSE}/c = 0.437$) durante la madrugada, debido al estancamiento de aire frío nocturno (*cold-air pooling*), un fenómeno acoplado al debilitamiento local del viento.
* **Cabezas auxiliares:** Añadir a la salida del decodificador de B1 dos cabezas ligeras ($1 \times 1\text{ Conv}$) entrenadas de forma conjunta:
  1. **Anomalía térmica respecto al bloque:** $\Delta T_{\text{valle}} = T_{\text{píxel}} - \bar{T}_{\text{bloque}}$, forzando a la red a representar explícitamente las inversiones térmicas de fondo de valle frente a laderas.
  2. **Magnitud del vector viento:** $\|\mathbf{V}\|_2 = \sqrt{U^2 + V^2}$, penalizando la subestimación sistemática de la variabilidad del viento causada por el promedio de RMSE sobre componentes ortogonales.

### 2.5 Funciones de Pérdida Estructurales y Espectrales
La métrica oficial evalúa el RMSE global por variable, lo cual incentiva a las redes neuronales a producir campos espacialmente suavizados en variables de alta variabilidad como $U$ y $V$.
* **Pérdida compuesta:** Complementar la pérdida oficial exacta $\mathcal{L}_{\text{oficial}}$ con términos auxiliares de baja ponderación ($\lambda_1 \approx 0.05$, $\lambda_2 \approx 0.02$) aplicados específicamente a $U$ y $V$:
  $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{oficial}}(\hat{Y}, Y) + \lambda_1 \|\nabla_{\text{Sobel}} \hat{Y}_{U,V} - \nabla_{\text{Sobel}} Y_{U,V}\|_1 + \lambda_2 \|\log(|\mathcal{F}(\hat{Y}_{U,V})| + 1) - \log(|\mathcal{F}(Y_{U,V})| + 1)\|_1$$
  donde $\mathcal{F}$ representa la Transformada Rápida de Fourier 2D. Esto preserva la nitidez de las cizalladuras orográficas sin introducir sesgos en la media por píxel.

---

## 3. Ecosistema 3: Representación Física Invariante al Cambio de Estación

Para mitigar el cambio de distribución entre la estación húmeda (entrenamiento) y la estación seca (prueba), las variables de entrada y salida deben expresarse en magnitudes termodinámicas conservativas.

### 3.1 Reparametrización a Humedad Específica ($q$) y Depresión del Punto de Rocío
La humedad relativa ($\text{RH}$) es una variable altamente no lineal acoplada a la temperatura mediante la ecuación de Clausius-Clapeyron. Cuando la temperatura cambia o la masa de aire se seca en julio–agosto, $\text{RH}$ sufre deformaciones no lineales que degradan la generalización.
* **Transformación física:** Utilizando el campo de elevación $\text{DEM}(y, x)$ en metros, calcular la presión atmosférica estándar estática por píxel:
  $$P(y, x) = 1013.25 \exp\left(-\frac{\text{DEM}(y, x)}{8434.5}\right)\text{ hPa}$$
  A partir de $T$ (en Kelvin) y $\text{RH}$ (en $\%$), calcular la presión de vapor de saturación $e_s(T)$ mediante la fórmula de Bolton/Magnus, la presión de vapor real $e = (\text{RH}/100) \cdot e_s(T)$, y la **humedad específica $q$** ($\text{g/kg}$):
  $$q = \frac{0.622 \cdot e}{P - 0.378 \cdot e} \times 1000$$
* **Implementación en el pipeline:** Entrenar una rama paralela de B1 y de las U-Net base prediciendo $(q, T, U, V)$ en lugar de $(\text{RH}, T, U, V)$. En la capa final de salida de la red (dentro del grafo diferenciable de PyTorch), reconvertir $\hat{q}$ y $\hat{T}$ a $\widehat{\text{RH}}$ acotada en $[0, 100]$ antes de evaluar la función de pérdida oficial. Bajo subsidencia seca invernal, $q$ varía suavemente con la altitud, eliminando extrapolaciones erráticas.

### 3.2 Temperatura Potencial ($\theta$) Corregida por Altitud
En terrenos con desniveles de $1{,}000\text{ m}$ a $6{,}700\text{ m}$, la temperatura absoluta $T$ está dominada por el gradiente adiabático vertical ($-4.1^\circ\text{C/km}$).
* **Transformación:** Convertir la temperatura de entrada del GFS y del WRF a **temperatura potencial** $\theta = T (1000 / P)^{0.286}$. La temperatura potencial es conservativa bajo movimientos adiabáticos secos y reduce drásticamente el rango dinámico entre los valles y las cumbres glaciares, facilitando el aprendizaje de las capas convolucionales.

### 3.3 Descomposición de Helmholtz del Campo de Viento
En zonas de topografía extrema, el viento horizontal $\mathbf{V} = (U, V)$ responde tanto a la canalización de valle (flujo rotacional/no divergente) como al ascenso/descenso orográfico térmico (flujo divergente/irrotacional):
$$\mathbf{V} = \nabla \chi + \mathbf{k} \times \nabla \psi$$
* **Aplicación:** Entrenar una variante de B1 cuya penúltima capa prediga dos campos escalares potenciales —el potencial de velocidad $\chi(y, x)$ y la función de corriente $\psi(y, x)$— y obtenga $(U, V)$ mediante operadores de diferencias finitas diferenciables ($U = \partial_x \chi - \partial_y \psi$, $V = \partial_y \chi + \partial_x \psi$). Esto garantiza consistencia física espacial entre ambas componentes del viento y reduce el ruido de alta frecuencia.

---

## 4. Ecosistema 4: Aprendizaje Transductivo y Uso Óptimo del Conjunto de Prueba

Las reglas de la competencia prohíben datos externos, pero permiten el acceso completo a `test.npz` ($792\text{ horas}$ de julio–agosto de 2024) durante la fase de inferencia. Esto habilita técnicas de adaptación transductiva sin riesgo de fuga de etiquetas.

### 4.1 Normalización Libre de Sesgo Estacional (*Season-Invariant Normalization*)
Si las entradas del GFS en `test.npz` se estandarizan utilizando la media y desviación estándar global de `train.npz` (febrero–junio), los canales de humedad y temperatura llegarán a la red con un desplazamiento sistemático de varios sigmas.
* **Corrección:**
  1. Verificar que ninguna característica de entrada utilice promedios móviles de largo plazo que arrastren la climatología húmeda de febrero–abril.
  2. Emplear **Instance Normalization** o **Layer Normalization** en los bloques iniciales del codificador de GFS para absorber los desplazamientos de nivel medio entre estaciones, conservando los gradientes espaciales relativos dentro de cada escena.
  3. Para las redes que emplean `BatchNorm`, aplicar **Adaptive Batch Normalization (AdaBN)** ejecutando una pasada *forward* sin gradientes sobre las $792\text{ horas}$ de `test.npz` para actualizar exclusivamente las estadísticas móviles ($\mu_{\text{batch}}, \sigma^2_{\text{batch}}$) de las capas de normalización al régimen de julio–agosto.

### 4.2 Anclaje Transductivo en las Horas $00\text{ UTC}$ del Conjunto de Prueba
En `test.npz`, las horas correspondientes a las $00\text{ UTC}$ representan el instante exacto de reinicio del WRF desde el GFS, donde el predictor `init00` alcanza su máxima precisión ($\text{RMSE}/c \approx 0.107$).
* **Mecanismo de calibración:** Utilizar las predicciones de `init00` a las $00\text{ UTC}$ sobre `test.npz` como pseudo-observaciones de referencia para estimar el sesgo residual sistemático de gran escala del resto de los modelos base a las $00\text{ UTC}$ durante julio–agosto, permitiendo ajustar las constantes de nivel base del ensamble sin requerir etiquetas reales del periodo de prueba.

### 4.3 *Self-Training* Selectivo Filtrado por Consenso del Ensamble
Los experimentos previos con pseudo-etiquetas sobre todo el conjunto de prueba arrojaron resultados mixtos porque incluyeron horas vespertinas ($21\text{ UTC}$) con alto error.
* **Protocolo seguro:** Seleccionar únicamente el $20\%$ de las escenas de `test.npz` con **menor dispersión entre los modelos del ensamble** (principalmente horas nocturnas y de madrugada en días sinópticamente estables) y utilizarlas como ejemplos adicionales de regularización con peso bajo ($w_{\text{pseudo}} = 0.15$) durante el ajuste fino de B1.

---

## 5. Ecosistema 5: Ensamblado, Reconciliación Jerárquica y Control de Sobreajuste

Con un tablero público de apenas $\approx 10\text{ días}$ ($\sigma_{\text{diff}} \approx 0.002\text{--}0.003$) y un tablero privado de $\approx 23\text{ días}$, la disciplina estadística en la combinación de modelos es crítica para evitar la maldición del ganador.

### 5.1 *Stacking* Ponderado por Régimen Sinóptico Seco (*Covariate-Shift Aware NNLS*)
Ajustar los pesos convexos del ensamble ($\mathbf{w} \ge 0, \sum w_i = 1$) dando igual importancia a todos los días de mayo y junio optimiza el desempeño para un régimen de transición húmedo-seco, no para el régimen plenamente seco de julio–agosto.
* **Mejora:** Al resolver el problema cuadrático exacto sobre la matriz de Gram de los errores ($\min_{\mathbf{w}} \mathbf{w}^\top G \mathbf{w}$), ponderar cada instante temporal $t$ de la validación cruzada según su similitud sinóptica con el conjunto de prueba:
  $$\omega_t = \exp\left(-\gamma \cdot \frac{\overline{\text{RH}}_{\text{GFS}}(t) - \mu_{\text{RH, test}}}{\sigma_{\text{RH, test}}}\right)$$
  Esto asigna mayor peso en la optimización de los pesos del ensamble a los días más secos de mayo y junio, alineando la combinación lineal con las condiciones esperadas en el tablero privado.

### 5.2 Reconciliación Jerárquica Óptima (*MinT Reconciliation*)
Actualmente se cuenta con pronósticos coherentes a tres resoluciones espaciales: bloques de $21\text{ km}$ ($10 \times 5$), bloques de $15\text{ km}$ ($14 \times 7$) y la grilla nativa de $3\text{ km}$ ($70 \times 35$).
* **Post-procesamiento:** Aplicar reconciliación jerárquica de traza mínima (*Minimum Trace Reconciliation*), proyectando los pronósticos de $3\text{ km}$ de modo que el promedio espacial de cada bloque coincida exactamente con la combinación óptima de gran escala:
  $$\tilde{Y}_{3\text{ km}} = \hat{Y}_{3\text{ km}} + S (S^\top W^{-1} S)^{-1} S^\top W^{-1} \left(\hat{Z}_{\text{óptimo}} - S^\top \hat{Y}_{3\text{ km}}\right)$$
  donde $S$ es la matriz de agregación espacial de $3\text{ km}$ a bloques y $W$ es la matriz de covarianza de errores estimada en OOF. Esto garantiza coherencia física multiescala sin entrenar redes adicionales.

### 5.3 Contracción Óptima de Varianza (*Linear Shrinkage*) para RMSE
Bajo incertidumbre epistémica, la predicción que minimiza el error cuadrático medio esperado no es la media no regularizada del ensamble, sino una contracción lineal hacia la climatología condicional por hora UTC y elevación $\mu_{c}(h, z)$:
$$\hat{Y}_{\text{cal}}(y, x, t, v) = (1 - \lambda_{v, h}) \hat{Y}_{\text{ens}}(y, x, t, v) + \lambda_{v, h} \mu_{c}(h, z)$$
donde $\lambda_{v, h} \in [0, 0.08]$ se estima analíticamente en función de la correlación esperada entre el pronóstico y la verdad en régimen seco ($\lambda_{v, h} \approx 1 - r^2_{\text{OOF}}$). Esta corrección debe aplicarse **únicamente** a las horas de mayor incertidumbre ($18$ y $21\text{ UTC}$) y nunca a las $00\text{ UTC}$.

### 5.4 Estrategia Óptima para las 2 *Submissions* Finales
1. **Submission 1 (Ancla de Producto y Máxima Generalización):** El modelo `ens_final_liviano_b1` actualizado con las mejoras que superen el umbral de validación honesta ($\Delta \text{CV} \ge +0.002$ con IC $90\% > 0$ y mejora consistente en el corte 3 de junio). Esta entrega garantiza el cumplimiento estricto de los $65\text{ puntos}$ del producto y elimina el riesgo de inflación de pesos ($+0.009$) observado en ensambles libres de muchos modelos.
2. **Submission 2 (Diversidad Estructural / Cobertura de Varianza):** Si una variante con reparametrización termodinámica ($q, \theta$) o B1 con condicionamiento FFDNet logra una CV honesta competitiva ($\ge 0.5135$), utilizarla como segunda entrega. En caso contrario, mantener `ens_23_libre_..._iter` ($0.51599$ público) como cobertura de varianza en el tablero de Kaggle.

---

## 6. Matriz de Priorización y Plan de Ejecución Acelerado

Considerando el límite de tiempo hasta el cierre ($8\text{ de diciembre}$) y la distribución de puntaje ($65\%$ producto, $35\%$ Kaggle), los experimentos deben ejecutarse en paralelo en Modal siguiendo este orden estricto de impacto esperado frente a riesgo de sobreajuste:

| Prioridad | Intervención Metodológica | Ganancia Esperada en CV | Riesgo de Sobreajuste | Costo Computacional |
| :---: | :--- | :---: | :---: | :---: |
| **1** | **Reparametrización termodinámica a humedad específica ($q$) y $\theta$** en B1 + reconversión diferenciable a $\text{RH}$ | $+0.0020\text{ a }+0.0045$ | Muy Bajo (invariancia física) | Bajo ($\approx 15\text{ min}$ GPU) |
| **2** | **B1 con mapa de incertidumbre del ensamble (estilo FFDNet)** + *fine-tuning* híbrido con $50\%$ OOF real de Etapa 1 | $+0.0025\text{ a }+0.0040$ | Bajo | Medio ($\approx 25\text{ min}$ GPU) |
| **3** | **Predictor de incrementos $\Delta Y_t$ anclado a $00\text{ UTC}$** con ConvGRU bidireccional y gradientes sinópticos del GFS | $+0.0020\text{ a }+0.0050$ | Medio | Medio ($\approx 30\text{ min}$ GPU) |
| **4** | **Cuello de botella U-FNO (`SpectralConv2d`) + pérdida auxiliar de gradiente Sobel** en $(U, V)$ | $+0.0010\text{ a }+0.0025$ | Bajo | Bajo ($\approx 15\text{ min}$ GPU) |
| **5** | **AdaBN sobre `test.npz` + *Stacking* NNLS ponderado por régimen seco** | $+0.0010\text{ a }+0.0020$ | Muy Bajo | Nulo (CPU, $< 1\text{ min}$) |
| **6** | **Cabezas auxiliares multitarea** ($\Delta T_{\text{valle}}$ para *cold-air pools* y $\|\mathbf{V}\|_2$) | $+0.0010\text{ a }+0.0020$ | Bajo | Bajo ($\approx 15\text{ min}$ GPU) |

### Protocolo de Aceptación Innegociable
Ninguna modificación deberá integrarse al modelo final del producto ni enviarse a Kaggle si no cumple simultáneamente:
1. Mejora en el **CV total honesto** ($\ge +0.0020$ sobre $0.5131$).
2. Mejora estrictamente positiva en el **Corte 3 ($16\text{--}30\text{ de junio}$)**, que representa el régimen sinóptico más cercano a la estación seca del conjunto de prueba.
3. Intervalo de confianza al $90\%$ por *bootstrap* de bloques diarios estrictamente mayor a cero ($\text{IC}_{90\%} > 0$).