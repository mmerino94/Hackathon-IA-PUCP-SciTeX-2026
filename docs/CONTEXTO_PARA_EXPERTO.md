# Contexto completo para un experto · Equipo SciTeX · Hackathon IA PUCP 2026

Estado al **25 de noviembre de 2026, 9:30 p. m. (Lima)**. Documento autocontenido: problema, datos, metodología, todos los resultados (lo que funcionó y lo que no), reflexiones, conclusiones y preguntas abiertas. Las cifras de "CV" son de **nuestra validación honesta**; las de "público" son del leaderboard de Kaggle.

---

## 0. Resumen en 10 líneas

1. Tarea: emular un **WRF de 3 km** (70×35, Cordillera Blanca, Perú) desde el **GFS de 0.25°** (17×13). Son 4 variables (RH, T, U, V), horarias; se evalúa cada 3 h.
2. Métrica: 1 − ¼ Σ RMSE_k / c_k, con c = RMSE de la climatología en el test (0 = climatología, 1 = perfecto).
3. Train: feb–jun 2024 (estación húmeda → seca). Test: jul–ago 2024 (seca). Hay un cambio de distribución fuerte (AUC adversarial 0.996).
4. **Hoy: 1.º del leaderboard público con 0.51599** (wslm 0.50840, NoTeX 0.50556). Nuestra mejor CV es **0.5131**.
5. Recorrido: MOS 0.390 → LightGBM 0.444 → U‑Net (Optuna) 0.477 → ensamble 0.481 → **modelo aparte para las 00 UTC** 0.487 → rango reducido y más redes 0.496 → **B1 (dos etapas)** 0.513.
6. Lo que más subió fue **estructural**: (a) el WRF se reinicia a las 00 UTC desde el GFS; (b) **B1** = predecir la gran escala y "dibujar" el detalle de 3 km con una red entrenada sobre la gran escala *verdadera* del WRF con **ruido inyectado ≈ 2× el error de la etapa 1**, más el GFS como entrada.
7. Hay ~80 ideas medidas que **no** sumaron (arquitecturas, capas físicas, combinaciones, adaptación, etc.), todas con validación honesta.
8. El **50–70 % del error** que queda es de **gran escala**: deriva interna del WRF, que no está en el GFS. El viento es el 63 % de la pérdida.
9. Entre ensambles parecidos (diferencias de ~0.003), **ni la CV ni el público ordenan bien**. Lo comprobamos dos veces, con predicciones que fallaron.
10. Ya existe un modelo final del producto armado **solo con pesos guardados** (público 0.51542), y una app de alertas de heladas (Qasa) en construcción. El producto vale 65 de 100 pts de la preselección.

---

## 1. El problema

### 1.1 Datos

| Archivo | Contenido |
|---|---|
| `train.npz` | `X` (2935, 17, 13, 4) GFS · `Y` (2935, 70, 35, 4) WRF · `times`. Del 18 feb al 30 jun 2024, horario, con 281 h faltantes |
| `test.npz` | `X` (792, 17, 13, 4) · `times`. Del 2 jul al 4 ago 2024, con 24 h faltantes. Kaggle evalúa solo 00, 03, …, 21 UTC: 264 h × 2,450 píxeles |
| `static.npz` | DEM (70, 35) en m, coordenadas de ambas grillas |

- Orden de variables: RH (%), T (K), U, V (m/s, a 10 m).
- GFS: fila 0 = norte. WRF y DEM: fila 0 = sur.
- Dominio: latitud −10.26 a −8.40, longitud −78.03 a −77.10; alturas del DEM de 3 km de 115 a 5,782 m (mediana 3,756 m; los picos reales de ~6,700 m quedan suavizados a esta resolución).

### 1.2 Métrica

`score = 1 − ¼ (RMSE_RH/25.360 + RMSE_T/2.0652 + RMSE_U/2.6776 + RMSE_V/2.0876)`

Un RMSE por variable, sobre todos los píxeles y horas evaluadas. Sensibilidad: −0.1 K en T ≈ +0.012; −0.1 m/s en V ≈ +0.012; −0.1 m/s en U ≈ +0.009; −1 punto de RH ≈ +0.010.

### 1.3 Reglas relevantes

**Bases (v1.3, 24 nov):**

- **7a:** se permite usar cualquier modelo de IA disponible públicamente, sin restricción de proveedor.
- **7d:** en Kaggle solo se puede usar la data oficial, tanto para entrenar como para predecir. Está prohibido usar cualquier otro dataset (por ejemplo ERA5, otros reanálisis o estaciones), y la submission debe poder reproducirse solo con esa data.
- **Modelos preentrenados:** las bases no los prohíben.
  - Alimentarlos con otros datos (ERA5, variables en niveles de presión) sí violaría la regla 7d.
  - Ajustar con la data oficial un modelo preentrenado con reanálisis (Aurora, Prithvi) no está resuelto por escrito; habría que consultarlo a los organizadores.

**Respuestas de los organizadores a las consultas del 25 nov:**

- Se permite usar horas **futuras** del GFS.
- La climatología y el DEM pueden ir junto a los pesos.
- **El producto debe usar los pesos de una de las 2 submissions finales.** Un ensamble vale si ese mismo ensamble generó la submission.
- Las estaciones del SENAMHI solo se pueden usar en el producto (nunca para entrenar ni para Kaggle).
- El repo puede ser privado durante el desarrollo, pero debe hacerse público antes del cierre (8 dic, 23:59).

**Puntaje de la preselección:** Kaggle 35 pts (proporcional al score privado frente al mejor; el privado es ~70 % del test) y producto 65 pts.

> **Corrección (27 nov):** una versión anterior de esta sección atribuía a los organizadores la prohibición de usar «modelos fundacionales preentrenados en ERA5». Nadie la dijo: fue una inferencia nuestra, y las bases (7a) permiten cualquier modelo público.

### 1.4 Lo que aprendimos de los datos (EDA)

1. **Cambio de estación.** En las tardes del test la RH del GFS baja a ~37 %, contra ~62 % en el train. Un clasificador separa train y test con AUC 0.996.
2. **El relieve manda en T:** −4.1 °C por km (r = −0.93). Los peores errores de T están en los fondos de valle (aire frío nocturno).
3. **El viento es lo más difícil.** El GFS tiene la mitad de la variabilidad del WRF y casi no se correlaciona con él en el relieve complejo.
4. **El WRF se reinicia cada día a las 00 UTC desde el GFS.**
   - Entre las 23 y las 00 UTC, los mapas saltan 2–3 veces más que en cualquier otra hora.
   - A las 00 UTC el GFS interpolado acierta el viento casi perfecto (0.13 en unidades de la métrica, contra ~0.9 el resto del día).
   - Después el WRF "corre solo": el error llega a su meseta en 3 h y es máximo a las 21 UTC (4 p. m. local).
5. **Trampas evitadas:**
   - sin flips ni rotaciones (la geografía es fija y U/V cambian de signo);
   - sin día del año (el test queda fuera de su rango);
   - medias acumuladas en float64.

---

## 2. Metodología de validación

### 2.1 Validación temporal de origen móvil (honesta)

| Corte | Valida | Entrena con |
|---|---|---|
| 1 | 16–31 may | 18 feb – 15 may |
| 2 | 1–15 jun | 18 feb – 31 may |
| 3 (confirmación) | 16–30 jun | 18 feb – 15 jun |

- Se evalúa solo a las 00, 03, …, 21 UTC, con los **denominadores oficiales**.
- **CV total** = score sobre los 3 cortes juntos (44–46 días).
- Optuna nunca ve el corte 3.
- No hay early stopping sobre la validación.
- El modelo de Kaggle se reentrena con todo el train usando la misma configuración.

### 2.2 Ensambles honestos

- **Stacking convexo por variable** (pesos ≥ 0 que suman 1): los pesos se ajustan con dos cortes y se aplican al tercero.
- Las **00 UTC tienen pesos aparte**, porque ahí el modelo de arranque `init00` es casi perfecto.
- Para el test, los pesos se ajustan con los 3 cortes.
- **Corrección del 25 nov:** el optimizador SLSQP a veces no se movía del punto de partida (pesos 1/m; en T dejó 1/3 cuando el óptimo era 0.10/0.45/0.45). Se reemplazó por una solución exacta: NNLS sobre la matriz de Gram de los errores (w'Gw con Σw = 1).

### 2.3 Regla de decisión para subir a Kaggle

Se sube solo si cumple las tres condiciones:
1. CV ≥ mejor CV + 0.003;
2. IC 90 % de la diferencia > 0 (bootstrap por días; Diebold‑Mariano como refuerzo);
3. el corte 3 no empeora más de 0.005.

Si se elige entre muchas variantes, hay que verificar con **selección anidada**: elegir con los cortes 1–2 y medir en el corte 3.

### 2.4 Qué tanto predice la CV al público (aprendido con 19 envíos)

- **Cambios grandes y con explicación física se transfieren bien:**
  - 00 UTC: +0.0063 de CV → +0.0047 en el público;
  - LightGBM → ensamble: +0.029 → +0.027;
  - B1 lineal: +0.0031 → +0.0025;
  - B1 con red: +0.014 → +0.012 y +0.017 (las dos bases).
- **Entre ensambles parecidos** (diferencias de ~0.001–0.003), la CV temporal ordenó al revés en el público. Una vara alternativa (validar los pesos dejando días fuera) ordenó bien 7 envíos (Pearson 0.95) y **falló en el 8.º**: predijo 0.501–0.503 y salió 0.497. Con los 8, ninguna vara supera Pearson 0.57.
  - **Conclusión:** a esa escala domina el ruido del público (~10 días; sd ≈ 0.017 para un solo modelo y ~0.002–0.003 para la diferencia entre dos ensambles parecidos) y el cambio de estación. No perseguimos el público con variantes chicas.

---

## 3. Modelos y arquitectura

### 3.1 Piezas base

| Pieza | Descripción | CV sola |
|---|---|---|
| Climatología / GFS interpolado | Referencias | 0.14 / −0.12 |
| **MOS** (`mos_full`) | Ridge por píxel sobre el GFS vecino; es la base B de los modelos residuales | 0.390 |
| **`init00`** | Ridge por píxel solo con las horas 00 UTC (16 celdas GFS vecinas, T corregida por altura). A esa hora, T baja de 0.33 a 0.09 y U/V de ~0.20 a ~0.06 | (solo 00 UTC) |
| LightGBM residual (`gbm_resid_sin_eof`) | Residuo sobre el MOS con kernels de relieve (Sobel, Laplaciano, TPI multiescala, abrigo de Winstral, Gabor) | 0.444 |
| **Rango reducido** (`rrr_opt2`) | Regresión de rango reducido: 228 patrones espaciales, λ = 451, 126 componentes del GFS en t−3, t y t+3, más γ y medias del dominio (Optuna) | 0.4564 |
| **U‑Net v1** (`unet_optuna_6s`) | U‑Net residual sobre el MOS, FiLM por variables globales (hora, γ, medias), ConvGRU sobre 24 h de GFS en la grilla gruesa, pérdida = métrica oficial, EMA 0.995. Optuna con 65 ensayos: ancho 64/32, dropout 0.17, lr 1.2e‑3, 24 épocas, ruido de entrada 0.11 | 0.4771 (6 semillas) |
| U‑Net CNN (`unet_opt30_cnn_6s`) | Igual, con un codificador CNN en vez de ConvGRU | 0.4702 |
| **U‑Net v2** (`unet_v2`) | Optuna v2 de Jorge: ventana muy larga (−24 a +3 h), ancho 96/64, dropout 0.39, lr 6.6e‑4, batch 16, 32 épocas | 0.4720 |
| U‑Net sobre la base MOS + rango reducido (`unet_brrr_6s`) | Residuo sobre una base más fuerte, con cross‑fitting | 0.4720 (6 semillas) |

**Ensamble liviano** (6 piezas: MOS, rango reducido, U‑Net v1, v2, brrr y CNN, más `gfs_interp` e `init00` a las 00 UTC), con pesos encogidos al promedio (λ = 0.5): **CV 0.4962**. Existe también un ensamble "23 libre" con los 23 modelos del registro y pesos libres: CV 0.4917, pero **público 0.50032**.

### 3.2 B1: dos etapas (la mejora principal, +0.017 de CV)

**Diagnóstico que la motivó:**
- **Oráculo:** con la gran escala *verdadera* del WRF (bloques de 21 km), un modelo **lineal** llega a **0.675**; con el GFS, a 0.432.
- **Descomposición del error del ensamble:** gran escala (promedios de bloque) contra detalle fino (dentro del bloque). Con bloques de 21 km, el detalle fino era el 39–66 % según la variable.
- **Lectura:** el detalle fino del WRF, *dada* la gran escala, es una relación limpia y aprendible. Las redes entrenadas desde el GFS lo aprenden con ruido.

**Etapa 1 (gran escala):** el pronóstico del ensamble promediado en bloques de 5×5 px (≈15 km → grilla 14×7) o de 7×7 (≈21 km → 10×5).

**Etapa 2, versión lineal:** ridge de (gran escala verdadera estandarizada, 392 entradas; hora en one‑hot × 3) → 9,800 salidas, con λ = 100. Se aplica a la gran escala de la etapa 1.

**Etapa 2, versión red (`scripts/run_b1.py`):**
- **Arquitectura:** U‑Net de 72×36 → 36×18 → 18×9 con bloques FiLMRes (FiLM por la hora en sin/cos de 24 h y de 12 h).
- **Entradas (20 canales):**
  - gran escala estandarizada e interpolada a 3 km (4);
  - DEM, DEM relativo al bloque, latitud y longitud (4);
  - **GFS interpolado bilineal a 3 km en t−3, t y t+3** (12).
- **Salida:** corrección × desvío, sumada a la gran escala interpolada. Pérdida = métrica oficial.
- **Entrenamiento:**
  - con la gran escala **verdadera** del WRF, en todas las horas del train de cada corte;
  - más **ruido gaussiano = factor × σ del error de la etapa 1**, por celda y variable, estimado con el OOF de los *otros* cortes;
  - ancho 32, dropout 0.1, AdamW (lr 2e‑3, wd 1e‑4), OneCycle, 30 épocas, batch 32, EMA 0.995;
  - 3–6 semillas.
- **Curva del ruido** (CV de la red sola, base liviana):

  | Factor de ruido | 0 | 0.5 | 1 | 1.5 | **2** | 3 | 4 | 6 |
  |---|---|---|---|---|---|---|---|---|
  | CV | 0.4934 | 0.4964 | 0.5022 | 0.5034 | **0.5038** | 0.5015 | 0.4986 | 0.4937 |

  (Con ruido 0, 0.5 y 1 sin el GFS: 0.4934, 0.4964 y 0.4960. El GFS como entrada suma ~+0.004 en la mezcla.)
- **Mezcla final:** stacking honesto de [base, B1 lineal, B1 red 15 km, B1 red 21 km], con las 00 UTC aparte (sin eso, B1 diluía la hora más precisa: 0.893 → 0.872 a las 00 UTC).
- **B1 iterado:** la etapa 1 es la mezcla ya mejorada, y se vuelve a aplicar B1. Junto con 6 semillas por red suma +0.0008 / +0.0011.

**Recorrido de B1 (CV, base liviana):**

| Paso | CV |
|---|---|
| Base liviana | 0.4962 |
| + B1 lineal | 0.4998 |
| + B1 red (sin GFS, ruido 0.5) | 0.5027 |
| + GFS en la red (ruido 1) | 0.5066 |
| + 00 UTC aparte en la mezcla | 0.5074 |
| + ruido 2 | 0.5108 |
| + segunda red con bloques de 21 km | 0.5123 |
| + 6 semillas + B1 iterado | **0.5131** |

Todas las mejoras se dieron en los 3 cortes y con IC 90 % > 0.

### 3.3 Reentreno final con pesos guardados (para el producto)

- **Pesos de las 4 redes base:** reentrenadas solo con el ajuste final por Jorge (`scripts/pesos_finales.py`), en `motor/redes/`.
- **Motor de inferencia:** `src/hackathon/motor.py` reproduce MOS, rango reducido e `init00` sin el `train.npz` (diferencia ≤ 6e‑5).
- **Redes B1:** reentrenadas en Modal (12 de ruido 2 y 6 iteradas, ~7 min de GPU). La predicción del test sale de esos pesos (`scripts/b1_final.py`).
- **Submission final del producto `ens_final_liviano_b1`:** CV 0.5131, **público 0.51542**.
- **Error encontrado al verificar:** los pesos del ensamble guardados en JSON estaban redondeados a 3 decimales. Sumaban 0.999 o 1.001 y, con T en Kelvin, sesgaban T en ±0.28 K. Se corrigió normalizando los pesos al combinar.

---

## 4. Historial de envíos (público de Kaggle)

| Envío | CV | Público |
|---|---|---|
| `gbm_resid_sin_eof` | 0.444 | 0.44995 |
| `ens_promedio_diverso` | 0.473 | 0.47661 |
| `ens_stack_todos` (v3a) | 0.4808 | 0.47859 |
| `ens_stack_00utc` | 0.4871 | 0.48327 |
| `ens_jorge_6s_cnn` | 0.4901 | 0.48758 |
| `ens_rrr` | 0.4909 | 0.49236 |
| `ens_rrr_opt` | 0.4928 | 0.49509 |
| `ens_brrr` | 0.4934 | 0.49593 |
| `ens_brrr6s` | 0.4936 | 0.49711 |
| `ens_v2` | 0.4943 | 0.49944 |
| `ens_liviano` | 0.4950 | 0.49902 |
| `ens_liviano_enc` | 0.4962 | 0.49797 |
| `ens_23_libre` | 0.4917 | 0.50032 |
| `ens_38_h3b2` (38 modelos, pesos por hora × altura) | 0.4909 | 0.49743 |
| `ens_23_libre_b1` (B1 lineal) | 0.4948 | 0.50286 |
| `ens_23_libre_gfs_r2_gfs_r2_b7` | 0.5093 | 0.51528 |
| `ens_liviano_enc_gfs_r2_gfs_r2_b7` | 0.5123 | 0.51452 |
| **`ens_23_libre_…_it_r2_b7_iter`** (6 semillas + iterado) | 0.5105 | **0.51599** (mejor) |
| **`ens_final_liviano_b1`** (producto, solo pesos guardados) | 0.5131 | **0.51542** |

**Leaderboard público (25 nov, 9 p. m.):** SciTeX 0.51599 · wslm 0.50840 · NoTeX 0.50556 · AAATeX 0.49669 · ShadowBytes 0.49619. Baseline de los organizadores: 0.42782.

**Finales previstas:** (1) `ens_23_libre_…_iter` (0.51599), (2) `ens_final_liviano_b1` (0.51542, la que usa la app).

---

## 5. Diagnóstico del error que queda (modelo de CV 0.5123)

**Por variable:**

| | RH | T | U | V |
|---|---|---|---|---|
| RMSE / c | 0.335 | 0.383 | 0.568 | 0.665 |
| Parte de la pérdida | 17 % | 20 % | 29 % | 34 % |

**Por escala (bloques de 15 km):** la gran escala es el **71 / 55 / 49 / 51 %** del MSE (RH/T/U/V). B1 redujo un 3–11 % ambas escalas. Con la gran escala perfecta, el techo sería ~0.673 (inalcanzable).

**Por hora UTC (RMSE/c medio):** 00 → 0.107; 03 → 0.470; 06 → 0.523; 09 → 0.551; 12 → 0.544; 15 → 0.487; 18 → 0.476; **21 → 0.568**.

**Por altura:**
- < 3,000 m: T 0.437 y V 0.733, ~15–20 % peor que en la puna.
- > 4,500 m: la RH es la peor (0.381).

**Por corte:** 0.533 / 0.507 / 0.497. Junio es más difícil que mayo (transición a la estación seca).

---

## 6. Todo lo que probamos y NO sumó (con validación honesta)

### 6.1 Antes de B1 (24–25 nov)

| Idea | Resultado |
|---|---|
| Optuna de LightGBM (8 h) | Mejor LightGBM (0.448), +0.0001 en el ensamble |
| Sol en laderas y eje del valle (LightGBM) | −0.0001 en el ensamble |
| Pesos por antigüedad | Empeora la U‑Net; nada en el corte 3 |
| Pesos adversariales (semejanza al test) | Sin mejora |
| Corrección de sesgo de RH según la sequedad del GFS | Empeora |
| Pesos del ensamble por hora, régimen, altura o terreno | −0.0016 a 0.0000 |
| Más semillas de las redes base | −0.0001 a +0.0003 |
| Pérdida alineada al gradiente de la métrica global | −0.0001 |
| Especialista de viento rotado al eje del valle | −0.0003 |
| U‑Net con atención (transformer en el cuello) | −0.0001 |
| Análogos (vecinos del GFS) | +0.0001 |
| Pseudo‑etiquetas del test | Mixto: +0.0013/+0.0018 en el corte 3, empeora el 2 |
| LightGBM con forzamiento (GFS a las 00 UTC, saltos de ciclo) | −0.0001 |
| Rango reducido no lineal (Random Fourier Features) | +0.0000 |
| Bagging por semanas de la U‑Net | −0.0008 |
| Ajuste fino con los últimos 21 días | ~0 |
| `unet_v2_brrr` (v2 sobre la base MOS + rango reducido) | +0.0001 |
| U‑Net chica regularizada (0.9–2 M parámetros) | −0.0002 / −0.0004 |
| Mapa aprendible por píxel (Rasp y Lerch) | ±0.0000 |
| SWA | Equivalente a la EMA que ya usamos |
| Encoger hacia la climatología por píxel‑hora | −0.0030 |

### 6.2 Combinación de modelos (25 nov)

| Idea | Resultado |
|---|---|
| Búsqueda exhaustiva: 62,832 combinaciones de 3–7 modelos | Máximo +0.0001 sobre el liviano encogido |
| Caruana, promedio de los k mejores, mejor subconjunto por variable y hora | 0.4835–0.4944, todos peor que el liviano encogido (0.4963) |
| Stacking "libre" de 23 modelos | Honesto 0.4917, sin corregir 0.5011: inflación +0.009 |
| Búsqueda con 105 piezas tras B1 (pools grandes, selección voraz, 6,370 subconjuntos) | Máximo +0.0006; la selección anidada da **corte 3 por debajo** del actual |

### 6.3 Variantes de B1 (tandas 1–8 en Modal, 61 variantes)

| Idea | Aporte en la mezcla |
|---|---|
| Red más ancha (64), 60 épocas, ruido 1.75/2.5, dropout 0.2, lr más bajo | ≤ +0.0003 |
| Ruido realista (bootstrap de errores reales de la etapa 1) | +0.0001 a +0.0006 |
| Relieve fijo (pendientes, TPI a 3/9/21 px) | 0.0000 |
| Refinador a 3 km (entrada = pronóstico completo) | +0.0001 a +0.0002 |
| Especialista de viento (pérdida solo U, V) | +0.0001 / +0.0002 |
| GFS ±6 h | No mejora sobre ±3 h |
| **Literatura:** relieve según la dirección del viento (Wind‑Topo/MicroMet: Sx, desvío, forzamiento orográfico, viento a lo largo/a través del valle), forzamiento solar y estabilidad (gradiente vertical del GFS, N², Froude) | **0.0000** |

### 6.4 Otras pruebas sobre el modelo final

| Idea | Resultado |
|---|---|
| Suavizado temporal (promediar con ±3 h, sin cruzar las 00 UTC) | 0.0000 |
| Corrección de sesgo residual por píxel y hora | **−0.0017** (el sesgo de mayo no es el de junio) |
| Etapa 1 dedicada lineal (GFS con desfases + GFS a las 00 UTC) | Gran escala con un MSE ~45 % mayor que el ensamble (RH 76 vs 51); mezclarla resta |
| Emulador alineado al reinicio (estado de las 00 UTC + GFS de 00, h−3, h, h+3; ridge por hora) | **40–70 % peor** que el ensamble en la gran escala, a todas las horas; mezcla −0.0016 |

---

## 7. Reflexiones

1. **Las mejoras grandes vinieron de entender el proceso físico, no de más capacidad.** El reinicio a las 00 UTC y B1 salieron de diagnósticos (dónde está el error y por qué), no de probar arquitecturas.
2. **B1 funciona porque separa un problema ruidoso en dos limpios.** La relación entre la gran escala y el detalle de 3 km dentro del WRF es casi determinista (oráculo 0.675). La relación GFS → WRF está dominada por la deriva interna. Aprender la primera con datos "perfectos" y aplicarla a una gran escala imperfecta (perfect prognosis) evita que la red aprenda ruido.
3. **El ruido óptimo ≈ 2× el error real** sugiere que la red debe "desconfiar" de la gran escala más de lo que la estadística del error indica. Tal vez el error real tiene estructura (sesgos condicionales) que el ruido gaussiano iid no imita. Aun así, el ruido bootstrap (realista) no fue mejor.
4. **El GFS como entrada de la etapa 2 sumó mucho** (~+0.004). La etapa 2 no es solo "dibujar el relieve": también corrige la gran escala con información del GFS.
5. **La deriva interna del WRF es el techo.**
   - Ni la etapa 1 dedicada ni el emulador alineado al reinicio pudieron predecirla mejor que el ensamble.
   - El estado de las 00 UTC no aporta información nueva, porque es casi el GFS de esa hora.
   - La literatura confirma que los emuladores reproducen la estadística, no la variabilidad caótica de un modelo regional.
6. **Las capas físicas de la literatura no transfieren a emular un WRF de 3 km.** Esos trabajos comparan contra estaciones, que sienten el relieve fino; el terreno del WRF a 3 km ya está suavizado, y la red aprende las interacciones relevantes desde el viento del GFS y el DEM.
7. **La maldición del ganador es real y medible.**
   - La inflación al elegir entre muchas combinaciones fue de +0.005 a +0.009.
   - Nos protegió la validación anidada.
   - Dos veces cometimos el error de creerle al público o a una vara nueva, y lo documentamos.
8. **El cambio de estación (húmeda → seca) es el gran riesgo no medido.** La CV de mayo–junio no lo captura del todo. El público (10 días de jul–ago) ha sido consistente con la CV para cambios grandes, lo que tranquiliza para el privado.
9. **El cómputo no fue el cuello de botella; la información sí.** Modal (paralelismo) aceleró la exploración de días a horas (~US$22 en total). Las ideas ganadoras corrían en CPU o en una GPU modesta.

---

## 8. Conclusiones

1. **Mejor modelo:** base (ensamble de MOS, rango reducido, U‑Nets) + B1 lineal + redes B1 (GFS, ruido 2, bloques de 15 y 21 km, 6 semillas) + B1 iterado, con stacking convexo por variable y las 00 UTC aparte. **CV 0.5131; público 0.51599 / 0.51542.**
2. **Techo práctico con el GFS y estas técnicas:** CV ~0.513, público ~0.516. Las últimas 50 ideas sumaron menos de +0.001 en conjunto.
3. **El modelo del producto ya está armado con pesos guardados**, cumple la regla 3 y cuesta solo −0.0006 frente al mejor.
4. **Ventaja actual en el público:** +0.0076 sobre el 2.º. En el privado (~23 días), el ruido de la diferencia entre equipos es menor, pero no despreciable.
5. **Prioridad restante:** el producto (65 pts) y la reproducibilidad (repo público, README, reporte, video).

---

## 9. Producto (Qasa: alerta de heladas para la puna)

- **Usuario:** criadores de alpacas y ovinos sobre 4,000 m (Cátac, Conococha, Recuay, Chiquián, Cordillera Negra). Decisión: resguardar crías antes de la noche.
- **Por qué la puna:**
  - el WRF casi nunca hiela bajo 3,500 m;
  - sobre 4,500 m hiela el 13–45 % de las madrugadas.
- **Probabilidad de helada calibrada:**
  - logística por banda de altura sobre la mínima nocturna predicha (03, 06, 09 y 12 UTC), validada fuera de muestra en 43 noches;
  - Brier skill score a 0 °C: +0.00 (< 3,500 m), +0.18 (3,500–4,000), +0.29 (4,000–4,500), **+0.51 (> 4,500 m)**; a −3 °C, sobre 4,500 m: +0.56;
  - error de la mínima: 1.59 / 1.13 / 1.06 / 0.99 °C por banda.
- **Arquitectura:**
  - GFS de Open‑Meteo → motor (`src/hackathon/motor.py`) con los pesos de la final;
  - campos de 3 km → probabilidad por píxel y zona → mapa y aviso listo para WhatsApp (Streamlit, `app/qasa_app.py`).
- **Pendiente:**
  - llevar B1 al motor de la app (hoy usa la base liviana);
  - zonas reales con usuarios;
  - validación con estaciones del SENAMHI (solo en el producto);
  - README, `REPORTE_PRODUCTO.md` y video ≤ 3 min;
  - hacer público el repo antes del 8 dic.
- **Rendimiento:** el motor con redes corre las 108 h de pronóstico en ~10 s en CPU (Jorge) o ~90 s en una MacBook M2, con un pico de 0.6–1.1 GiB de RAM.

---

## 10. Preguntas abiertas para el experto

1. **Deriva interna del WRF:** ¿hay alguna forma, dentro de las reglas (solo GFS + DEM), de predecir mejor la gran escala que el WRF desarrolla después del reinicio? ¿O es irreducible en la práctica con ~130 días de datos?
2. **¿Por qué el ruido óptimo es ~2× el error real de la etapa 1?** ¿Conviene un ruido con estructura (por ejemplo, condicionado a la hora o al régimen) o un nivel de ruido dado como entrada (estilo FFDNet)?
3. **Cambio de estación:** ¿qué harían para protegerse en el privado (julio–agosto) sin poder validarlo? ¿Autoentrenamiento, pesos por semejanza, transformar la RH (punto de rocío)?
4. **Elección de las 2 finales:** ¿la de mejor público (23 libre, CV 0.5105) más la del producto (liviano, CV 0.5131), o las dos de mejor CV?
5. **Producto:** ¿cómo validar de forma convincente la probabilidad de helada con estaciones del SENAMHI con pocas noches, y cómo comunicar la incertidumbre a pastores con baja conectividad?
6. ¿Hay alguna idea estructural (como las 00 UTC o B1) que se nos esté escapando?

---

## 11. Dónde está cada cosa (repo)

| Tema | Archivo |
|---|---|
| Contexto del equipo, envíos, protocolo | `docs/CONTEXTO_EQUIPO.md` |
| Bitácora completa de experimentos | `docs/BITACORA_MODELADO.md` |
| Investigación del techo, oráculo, literatura | `docs/INVESTIGACION_MEJORAS.md` |
| Plan después de B1 y literatura revisada | `docs/PLAN_METRICA_POST_B1.md` |
| Spec del producto | `docs/SPEC_PRODUCTO.md` |
| B1: red, lanzador de Modal, submissions, final | `scripts/run_b1.py`, `scripts/modal_b1.py`, `scripts/b1_submission.py`, `scripts/b1_final.py` |
| Redes base y motor del producto | `src/hackathon/nn.py`, `src/hackathon/motor.py`, `scripts/pesos_finales.py` |
| Ensamble (stacking convexo exacto) | `src/hackathon/ensemble.py` |
| App | `app/qasa_app.py`, `app/qasa/` |

**Cómputo usado:** Kaggle (~21.5 h de GPU esta semana), una RTX 2080 de un integrante, una MacBook M2 (CPU/MPS) y Modal (~US$22; 61 variantes de B1 en paralelo en GPU A10).
