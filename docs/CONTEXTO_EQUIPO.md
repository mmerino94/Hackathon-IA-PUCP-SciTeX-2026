# Contexto para el equipo SciTeX · Hackathon IA PUCP 2026

Actualizado el 24 de noviembre de 2026. Este documento resume lo que ya sabemos y lo que ya está hecho. Explica cómo medir un modelo nuevo para decidir, con seguridad estadística, si vale la pena subirlo a Kaggle. Léanlo completo antes de modelar: les ahorra días.

---

## 1. El reto en un párrafo

Hay que entrenar un modelo que convierta el pronóstico global **GFS** (grilla 17×13, celdas de ~27 km) en los mapas que calcularía el modelo físico **WRF** (grilla 70×35, celdas de 3 km). Son 4 variables sobre la Cordillera Blanca: humedad relativa (RH, %), temperatura (T, K) y viento U y V (m/s). La evaluación tiene dos partes:

- **Kaggle (35 pts de la preselección):** proporcional a nuestro score en el leaderboard **privado**.
- **Producto (65 pts):** un aplicativo que use el GFS actual (Open-Meteo) con **el mismo modelo** de la submission final, para un usuario concreto. Se reparte en valor para el usuario (20), uso del modelo y funcionamiento (15), originalidad (10), reproducibilidad (10) y video (10).

**Fechas:**

| Hito | Fecha |
|---|---|
| Cierre de inscripciones (Luma) | Lun 7 dic, 23:59 |
| **Cierre de Kaggle y del formulario de entregables** | **Mar 8 dic, 23:59 (Lima)** |
| Anuncio de finalistas | Jue 10 dic |
| Final presencial | Sáb 12 dic, 2–5 p. m. |

**Enlaces:**
- Repo del equipo: https://github.com/mmerino94/Hackathon-IA-PUCP-SciTeX-2026. **Es privado** para que los otros equipos no vean nuestro trabajo. Para entrar, acepten la invitación que les llega por correo de GitHub; si no la tienen, pásenle su usuario de GitHub a Manuel. Lo volveremos público el 7–8 dic, justo antes de enviar el formulario, porque las bases piden la URL de un repo público. **No lo hagan público antes ni compartan el código fuera del equipo:** las bases prohíben compartir código o predicciones entre equipos.
- Kaggle: https://www.kaggle.com/competitions/hackathon-ia-pucp-2026
- Bases y guía: carpeta de Drive de la organización. Si hay contradicción, **prevalecen las bases**: por ejemplo, el video es de **máximo 3 min**.

## 2. Dónde estamos

**Leaderboard público (25 nov, 5:10 a. m.): 1.º lugar (equipo SciTeX, 0.49944).** Le siguen AAATeX (0.49669), NoTeX (0.49026), Los ByteChofas (0.48836) y Apu3k (0.48648). El baseline de los organizadores está en 0.42782.

| Submission subida (24–25 nov) | CV (nuestra validación) | Público Kaggle |
|---|---|---|
| `ens_23_libre_nivel`: 23 libre con la red B1 de nivel de ruido como entrada (propuesta de los expertos) en lugar de r2 | 0.5110 | 0.51475 |
| `ens_mega_liviano_enc`: 15 de 202 piezas elegidas por CV honesto (26 nov) | 0.5137 (en muestra 0.5150) | 0.51527 |
| `ens_mega_muestra`: las 202 piezas con pesos libres por hora ("sin honestidad") | en muestra 0.5206 | 0.51451 |
| **`ens_final_liviano_b1`** ← **FINAL DEL PRODUCTO**: liviano + B1 armado SOLO con pesos guardados (4 redes de Jorge en `motor/redes/`; redes B1 reentrenadas en Modal en `motor/b1/redes/`, mezcla en `motor/b1/mezcla.json` y B1 lineal en `motor/b1/lineal.npz`, armados con `scripts/exportar_b1.py`) | 0.5131 | **0.51542** |
| **`ens_23_libre_gfs_r2x6_..._it_r2_b7_iter`**: lo anterior con 6 semillas por red + B1 iterado (la etapa 1 es la mezcla ya mejorada) | 0.5105 | **0.51599** ← mejor público, **1.º** |
| `ens_23_libre_gfs_r2_gfs_r2_b7`: `ens_23_libre` + B1 lineal + 2 redes B1 (GFS, ruido 2, bloques de 15 y 21 km), 00 UTC aparte | 0.5093 | 0.51528 |
| `ens_liviano_enc_gfs_r2_gfs_r2_b7`: lo mismo sobre el liviano encogido (candidata para el producto) | **0.5123** | 0.51452 |
| `ens_23_libre_b1`: `ens_23_libre` + B1 sencillo (gran escala 5×5 del ensamble → detalle fino lineal entrenado con el WRF real; mezcla por variable) | 0.4948 (+0.0031 vs su base) | 0.50286 |
| `ens_38_h3b2`: 38 modelos (registro + descartados), pesos por 3 grupos de hora × 2 bandas de altura | 0.4909 (dejando 1 día fuera: 0.5011) | 0.49743 |
| **`ens_23_libre`**: stacking de los 23 modelos con pesos libres (prueba de la maldición del ganador) | 0.4917 (0.5011 sin corregir) | 0.50032 |
| `ens_liviano_enc`: el liviano con pesos encogidos al promedio (λ = 0.5) | **0.4962** | 0.49797 |
| `ens_liviano`: solo 6 piezas (MOS, rango reducido, U‑Net v1, v2, brrr y CNN) | 0.4950 | 0.49902 |
| `ens_v2`: lo anterior + U‑Net de Optuna v2 de Jorge (`unet_v2`) | 0.4943 | 0.49944 |
| `ens_brrr6s`: `ens_brrr` con `unet_brrr` de 6 semillas | 0.4936 | 0.49711 |
| `ens_brrr`: lo anterior + U‑Net entrenada sobre la base MOS + rango reducido (`unet_brrr`) | 0.4934 | 0.49593 |
| `ens_rrr_opt`: lo anterior con la regresión de rango reducido optimizada con Optuna (`rrr_opt2`) | 0.4928 | 0.49509 |
| `ens_rrr`: + regresión de rango reducido + 2.ª y 3.ª red de Optuna + CNN con 6 semillas | 0.4909 | 0.49236 |
| `ens_jorge_6s_cnn`: ensamble de las 00 UTC + U‑Net de Optuna con 6 semillas + U‑Net CNN de Jorge | 0.4901 | 0.48758 |
| `ens_stack_00utc`: v3a + modelo de arranque a las 00 UTC (`init00`) | 0.4871 | 0.48327 |
| `ens_stack_todos` v3a: U‑Net de Optuna (3 semillas) + LightGBM + redes previas | 0.4808 | 0.47859 |
| `ens_promedio_diverso` v2: LightGBM + U‑Net CNN + U‑Net ConvGRU | 0.473 | 0.47661 |
| `gbm_resid_sin_eof`: LightGBM residual | 0.444 | 0.44995 |

**Lo que más subió el score hoy, en orden:**
1. **Optuna de la red** (65 ensayos en la GPU de Kaggle): la U‑Net pasó de 0.435 a 0.472. Ayudaron la ventana larga, el codificador ConvGRU, el ancho 64 y más regularización.
2. **El reinicio del WRF a las 00 UTC** (ver sección 4): +0.006 en minutos y sin GPU.
3. **Más semillas y la red CNN de Jorge** (RTX 2080): +0.003.

**Noche del 24 nov:** probamos las ideas de dos expertos externos.
- La **regresión de rango reducido** sumó, y más todavía optimizada con Optuna. El resto no (ver la tabla "Lo que probamos y NO sumó").
- **La U‑Net sobre una base más fuerte** (MOS + rango reducido, con cross‑fitting) sumó **+0.0006** y mejoró los cortes 2 y 3: es el envío actual (`ens_brrr`, público 0.49593).
- No sumaron: bagging por semanas (−0.0008), ajuste fino (~0), LightGBM con forzamiento (−0.0001) y la versión CNN de `unet_brrr` (−0.0003).
- 3 semillas más de `unet_brrr`: la red sola sube de 0.4649 a 0.4720, pero el ensamble solo +0.0002. No pasaba la regla; lo subimos para verlo y dio 0.49711.

**Mañana del 25 nov:** la **Optuna v2 de Jorge** (42 ensayos; ganó ventana muy larga, ancho 96/64, dropout 0.39, lr 6.6e‑4, batch 16, 32 épocas) dio `unet_v2`: 0.4720 sola (0.5011 / 0.4538 / 0.4625). En el ensamble suma **+0.0008** (IC90 [+0.0002, +0.0013], DM p = 0.047; cortes +0.0017 / −0.0003 / +0.0009). No llega al +0.003 de la regla, pero es significativo y lo subimos: **público 0.49944**, nuestro mejor envío.
- Siguiente paso: la misma cfg v2 sobre la base MOS + rango reducido (`unet_v2_brrr`, Jorge, en curso).
- **Ensamble liviano:** con solo 6 piezas rinde igual que el de 15 (CV 0.4950, público 0.49902). Encogiendo sus pesos al promedio sube a CV **0.4962** (+0.0012, IC90 [+0.0008, +0.0016]); en el público dio 0.49797, una diferencia que está dentro del ruido. Es el candidato para el aplicativo y para una de las 2 finales.

**Producto (borrador para revisar): [`docs/SPEC_PRODUCTO.md`](SPEC_PRODUCTO.md).** Qasa, alertas de heladas con probabilidad calibrada para criadores de la puna, corregidas con el SENAMHI. Incendios y trekking quedan como fase 2.

**Investigación del techo (25 nov): ver [`docs/INVESTIGACION_MEJORAS.md`](INVESTIGACION_MEJORAS.md).**
- 0.6 no es alcanzable solo con el GFS. El techo realista está en ~0.52–0.53; el objetivo para estas 2 semanas es una CV de 0.500–0.505.
- Experimento oráculo: si conociéramos el WRF promediado a ~21 km, un modelo lineal llegaría a 0.675; con el GFS llega a 0.432. El cuello de botella es la deriva propia del WRF después de arrancar a las 00 UTC (variabilidad interna), no el detalle fino.
- Hoja de ruta: `unet_v2_brrr`, una U‑Net más chica y regularizada, SWA, un mapa aprendible por píxel y un corte de estrés estacional. El resto del tiempo, al producto.

**Respuestas de los organizadores (25 nov):** se pueden usar las horas futuras del GFS. La climatología y el DEM pueden ir con los pesos. **El producto debe usar los pesos de una de las 2 submissions finales** (indicar cuál en el README). El repo debe ser público antes del cierre o se pierde ese puntaje. Las estaciones del SENAMHI solo pueden usarse en el producto.
- **Conclusión:** el modelo está en rendimientos decrecientes (últimas mejoras: +0.0019, +0.0006, +0.0002). Toca priorizar el producto (65 pts).
- La tabla completa está en [`experiments/RESULTADOS.md`](../experiments/RESULTADOS.md).

## 3. La data (convenciones que todos deben respetar)

| Archivo | Contenido |
|---|---|
| `train.npz` | `X` (2935, 17, 13, 4) GFS · `Y` (2935, 70, 35, 4) WRF · `times`. Va del 18 feb al 30 jun 2024. |
| `test.npz` | `X` (792, 17, 13, 4) · `times`. Va del 2 jul al 4 ago 2024; no trae `Y`. |
| `static.npz` | `dem` (70, 35) en metros, coordenadas de ambas grillas |

- Variables siempre en este orden: **RH, T, U, V**.
- **GFS: fila 0 = norte. WRF y DEM: fila 0 = sur.** Columna 0 = oeste en ambas. Es el error más común.
- `times` está en **UTC** (Lima = UTC − 5).
- **Hay huecos:** faltan 281 h en train y 24 h en test. Las ventanas t−1, t−2… se buscan **por fecha y hora, no por índice**.
- Kaggle evalúa solo las horas **00, 03, …, 21 UTC** del test: 264 h × 2,450 píxeles = 646,800 filas. Las demás horas del test sirven como contexto.
- Al aplanar píxeles usamos `p = fila * 35 + columna`.

## 4. Lo que aprendimos de la data (EDA: `train/eda_inicial.ipynb`)

1. **El test es otra estación.** El train va de febrero a junio (fin de lluvias); el test es julio y agosto (época seca). En las tardes del test la RH del GFS baja a ~37 %, contra ~62 % en el train. Un clasificador separa las horas de train y de test con **AUC = 0.996** (validación adversarial). Consecuencia: los modelos deben **seguir al GFS**, no anclarse al promedio histórico.
2. **El relieve manda en T.** La temperatura baja −4.1 °C por km (r = −0.93). Los errores grandes de T están en el **fondo de los valles**, por el aire frío que se acumula de noche; en Huaraz un modelo lineal apenas iguala a la climatología.
3. **El viento es lo más difícil.** El GFS tiene la mitad de la variabilidad del WRF y en relieve complejo casi no se correlaciona con él. U y V son el **62 % de lo que nos falta** para llegar a 1.0.
4. **El WRF se reinicia cada día a las 00 UTC desde el GFS** (hallazgo del 24 nov).
   - Entre las 23 y las 00 UTC los mapas del WRF dan un salto de 2–3 veces el cambio de cualquier otra hora.
   - A las 00 UTC el GFS interpolado acierta el viento casi perfecto (error 0.13 en unidades de la métrica, contra ~0.9 el resto del día).
   - Después, el WRF "corre solo" y genera sus propios vientos de valle, así que **el error crece con las horas**. La peor hora es las 21 UTC (4 p. m. en Lima).
   - El GFS no se reinicia: es una serie continua.
   - **Cómo lo usamos:** `scripts/run_init00.py` ajusta una ridge por píxel solo con las horas 00 UTC, con las 16 celdas GFS vecinas y la T corregida por altura. A esa hora baja el error de T de 0.33 a 0.09 y el de U y V de ~0.20 a ~0.06. `compare.py` arma un ensamble aparte para esa hora.
5. **Trampas:**
   - Los flips y rotaciones como aumento de datos están **prohibidos** aquí: la geografía es fija y U/V cambian de signo.
   - No usar el día del año como feature: el test está fuera del rango del train.
   - Acumular medias en **float64**: en float32 la media de millones de valores ~283 K se desvía.

## 5. Qué funciona (resultados de validación)

| Modelo | CV total | Comentario |
|---|---|---|
| Ensamble con 00 UTC aparte + redes de 6 semillas + rango reducido optimizado + U‑Net sobre base MOS+RRR de 6 semillas + U‑Net v2 (subido, `ens_v2`) | **0.4943** | Mejor actual |
| **U‑Net de Optuna v2** (`unet_v2`, Jorge, 3 semillas: ventana muy larga, ancho 96/64, dropout 0.39) | 0.4720 | Casi igual que la v1 sola (0.4716), pero **+0.0008** en el ensamble: se equivoca distinto. Tarda el triple (125 min con 3 semillas en la RTX 2080) |
| **U‑Net sobre base MOS + rango reducido** (`unet_brrr`, 3 semillas) | 0.4649 | Sola rinde menos que la U‑Net de Optuna, pero **+0.0006** en el ensamble (cortes 2 y 3: +0.0014 y +0.0020). Con 6 semillas sube a 0.4720 sola, pero el ensamble solo gana +0.0002. `scripts/run_rrr_base.py` + `run_nn.py --base rrr` |
| **Regresión de rango reducido optimizada** (`rrr_opt2`: 228 patrones, λ = 451, 126 componentes del GFS en t−3, t y t+3, más γ y las medias del dominio) | **0.4564** | Familia lineal: patrones espaciales de cómo el WRF corrige al MOS. Sola supera a LightGBM; **+0.0019** en el ensamble, consistente en los 3 cortes. `scripts/optuna_rrr.py` |
| Regresión de rango reducido sin optimizar (`rrr`, K = 128, λ = 300) | 0.4488 | +0.0004 en el ensamble; reemplazada por la optimizada |
| Ensamble con 00 UTC aparte (`ens_stack_00utc`) | 0.4871 | +0.006 sobre v3a |
| Ensamble v3a (stacking por variable) | 0.4808 | +0.009 sobre el mejor individual de ese momento |
| **U‑Net de Optuna, 6 semillas** (`unet_optuna_6s`) | **0.4771** | El mejor individual (0–2 en Kaggle, 3–5 de Jorge) |
| U‑Net de Optuna, 3 semillas | 0.4716 | |
| U‑Net de Optuna con codificador CNN, 6 semillas | 0.4702 | Aporta diversidad; la mejor en el corte 3 |
| 2.ª y 3.ª configuración de Optuna (`opt45`, `opt31`), 3 semillas | 0.470 | Casi no suman: se equivocan igual que la mejor |
| Ensamble v2 (promedio diverso) | 0.473 | El que subimos primero |
| LightGBM residual sobre MOS, sin EOF | 0.444 | Sigue aportando en T, U y V dentro del ensamble |
| U‑Net residual + ConvGRU (24 h de memoria, sin ajustar) | 0.435 | |
| U‑Net residual + codificador CNN | 0.427 | |
| MOS (ridge por píxel) | 0.390 | Es la base **B** de los modelos residuales |
| Climatología / GFS crudo | 0.14 / −0.12 | Referencias |

Claves que explican el resultado:

- **Predecir el residuo `Y − B`, donde B es el MOS.** B se mueve con el GFS, así que el modelo no se rompe con el cambio de estación.
- **Kernels sobre el relieve:** Sobel (pendiente y orientación), Laplaciano (curvatura), TPI multiescala, abrigo de Winstral en 8 direcciones y Gabor. El Laplaciano y el TPI de 36 km están entre las 3 features más importantes para T.
- **Pérdida igual a la métrica oficial**, en las redes.
- **Sin las EOF** (componentes principales estacionales): mismo score y menos riesgo de extrapolar.
- **Tratar aparte las 00 UTC**, la hora en que arranca el WRF.

**Lo que probamos y NO sumó** (no repetir sin una idea nueva):

| Idea | Resultado |
|---|---|
| Optuna de LightGBM (8 h de CPU) | Mejor individual (0.448), pero **+0.0001** en el ensamble |
| Sol en las laderas y eje del valle como features de LightGBM | +0.0006 individual y **−0.0001** en el ensamble |
| Pesos por antigüedad (Jorge) | Mejora MOS y LightGBM, pero empeora la U‑Net; +0.002 en el ensamble y nada en el corte 3 |
| Pesos adversariales | Sin mejora |
| Corregir el sesgo de RH según qué tan seco viene el GFS | Empeora con validación en los 3 cortes |
| Ensamble con pesos por hora o por régimen (noche/día) | **−0.0005 a −0.0016**: se sobreajusta |
| **Más semillas de las redes actuales** | Ya saturado: con todas las redes en el ensamble, 3 semillas extra aportan **−0.0001 a +0.0003** |
| Estado inicial del WRF como dato para las demás horas | Cota superior chica, incluso con el dato real |
| Forzamiento del WRF por fronteras cada 6 h (hipótesis de los expertos) | El GFS interpolado cada 6 h no predice mejor el viento que la serie horaria. El estado de las 00 UTC y los saltos de ciclo ayudan a modelos sin memoria, pero la ConvGRU ya ve las 24 h previas |
| U‑Net con pérdida alineada a la métrica global (MSE ponderado por 1/RMSE global) | 0.4688 sola; −0.0001 en el ensamble |
| Especialista de viento rotado al eje del valle | Predice el viento peor que la red general (U 1.70 contra 1.63); −0.0003 |
| U‑Net con atención (transformer en el cuello de botella) | 0.4656 sola; −0.0001 |
| Análogos (K vecinos del GFS por hora del día) | 0.4461 sola; +0.0001 |
| Pseudo‑etiquetas del test | Mixto: ayuda en el corte 3 (+0.0013 a +0.0018) y empeora el corte 2. No pasa la regla |
| LightGBM con features de forzamiento (GFS a las 00 UTC del día y saltos de ciclo) | 0.4450 solo; −0.0001 en el ensamble |
| Rango reducido no lineal (Random Fourier Features) | Igual que la lineal (+0.0000); nos quedamos con la lineal, más simple |
| Rango reducido con el estado de las 00 UTC o los saltos de ciclo, y otras variantes | ≤ +0.0001 |
| Bagging por semanas de la U‑Net (`unet_bag`) | 0.4617 sola; −0.0008 en el ensamble |
| Ajuste fino con los últimos 21 días | Diferencia despreciable |
| U‑Net CNN sobre base MOS + rango reducido (`unet_brrr_cnn`) | 0.4603 sola; −0.0003 |
| Pesos del ensamble por altura o por valle/ladera/cresta | −0.0010 y +0.0000 |
| Encoger hacia la climatología por píxel‑hora | −0.0030 |

## 6. La métrica oficial

```
score = 1 − ¼ · ( RMSE_RH/25.360 + RMSE_T/2.0652 + RMSE_U/2.6776 + RMSE_V/2.0876 )
```

- Hay un RMSE por variable, sobre todos los píxeles y todas las horas evaluadas juntas, en unidades originales.
- Los denominadores son **constantes fijas**: el RMSE de la climatología en el test.
- Mayor es mejor: 0 = climatología, 1 = perfecto.

**Cuánto vale cada mejora:**

| Mejora | Score |
|---|---|
| −0.1 K en T | +0.012 |
| −0.1 m/s en V | +0.012 |
| −0.1 m/s en U | +0.009 |
| −1 punto % en RH | +0.010 |

1 K de error en T "pesa" lo mismo que 12 puntos de RH. **No entrenen con un MSE crudo sobre las 4 variables:** la RH, con números grandes, domina la pérdida.

## 7. Protocolo de validación (obligatorio antes de subir algo)

### 7.1 Cortes de origen móvil

Nunca usen un split aleatorio: horas seguidas son casi idénticas y la validación sale inflada. Usamos 3 cortes temporales. Cada corte **entrena solo con su pasado**:

| Corte | Valida | Entrena con |
|---|---|---|
| 1 | 16–31 may | 18 feb – 15 may |
| 2 | 1–15 jun | 18 feb – 31 may |
| 3 (confirmación) | 16–30 jun | 18 feb – 15 jun |

- Se valida **solo en las horas 00, 03, …, 21 UTC**, como Kaggle.
- El score se calcula con los **denominadores oficiales**, no con la climatología de la validación. El starter usa la de la validación y por eso marcaba 0.34 cuando en Kaggle sacaba ~0.40.
- **CV total** = score sobre los 3 cortes juntos (46 días). Reportar también cada corte.
- El **corte 3** es el más parecido al test. Ni Optuna ni el ajuste de hiperparámetros lo usan: queda para confirmar.
- **Prohibido el early stopping sobre la validación.** Se fija el número de épocas o árboles de antemano, o se elige con los cortes 1–2.
- El modelo para Kaggle se **reentrena con todo el train** (18 feb – 30 jun) usando esa misma configuración.

### 7.2 Calibración: ¿la CV predice Kaggle?

Sí. Llevamos 12 subidas:

| Envío | CV | Público | Público − CV |
|---|---|---|---|
| LightGBM | 0.444 | 0.44995 | +0.006 |
| Ensamble v2 | 0.473 | 0.47661 | +0.004 |
| Ensamble v3a | 0.4808 | 0.47859 | −0.002 |
| Ensamble con 00 UTC | 0.4871 | 0.48327 | −0.004 |
| Ensamble con 6 semillas y CNN | 0.4901 | 0.48758 | −0.002 |
| Ensamble con rango reducido (`ens_rrr`) | 0.4909 | 0.49236 | +0.001 |
| Ensamble con rango reducido optimizado (`ens_rrr_opt`) | 0.4928 | 0.49509 | +0.002 |
| + U‑Net sobre base MOS + rango reducido (`ens_brrr`) | 0.4934 | 0.49593 | +0.003 |
| `unet_brrr` con 6 semillas (`ens_brrr6s`) | 0.4936 | 0.49711 | +0.004 |
| + U‑Net de Optuna v2 (`ens_v2`) | 0.4943 | 0.49944 | +0.005 |
| Ensamble liviano de 6 piezas (`ens_liviano`) | 0.4950 | 0.49902 | +0.004 |
| Liviano con pesos encogidos (`ens_liviano_enc`) | 0.4962 | 0.49797 | +0.002 |

- **B1 con red (25 nov, tarde, Modal):** la etapa 2 como U‑Net entrenada con la gran escala real del WRF (+ ruido del tamaño del error de la etapa 1) y, además, el GFS en t−3, t y t+3 como entrada (`b1_gfs_r1`). Mezclada con la base y B1 lineal: CV **0.5066** (liviano) y 0.5020 (`23_libre`), +0.010 sobre las bases de la mañana, en los 3 cortes. Submissions: `ens_23_libre_b1_gfs_r1.csv` y `ens_liviano_enc_b1_gfs_r1.csv`. Se corre en paralelo con `scripts/modal_b1.py`.
- **B1 sencillo (25 nov, 3 p. m.): +0.003 en CV y +0.0025 en el público.** El 34–61 % del error es de gran escala y el resto es detalle fino; con la gran escala verdadera, un modelo lineal reproduce el detalle fino mucho mejor que las redes (oráculo 0.675). Promediar el ensamble en bloques 5×5 (15 km) y bajarlo a 3 km con una regresión lineal entrenada con el WRF real, mezclada ~50/50 con el ensamble, suma +0.0036 al liviano encogido y +0.0031 a `ens_23_libre`, en los 3 cortes y en las 16 configuraciones probadas. Siguiente: etapa 2 no lineal (U‑Net entrenada con gran escala real + ruido).
- **Lección del 25 nov (tarde): entre ensambles parecidos, ni la CV ni el público resuelven diferencias de ~0.003.** `ens_23_libre` (CV temporal 0.4917) sacó 0.50032, por encima de los ensambles con mejor CV; eso sugirió validar los pesos dejando días fuera, que ordenaba bien los 7 envíos previos (Pearson 0.95). Con esa vara, `ens_38_h3b2` era el mejor (0.5011) y se predijo 0.501–0.503 en el público: sacó 0.49743. Con los 8 envíos, ninguna vara predice bien el público entre ensambles (Pearson 0.12 a 0.57). Los 8 ensambles recientes caen entre 0.4951 y 0.5003 en el público: ahí domina el ruido del público (~10 días) y el cambio de estación. No perseguir el público con variantes de la combinación; solo los cambios grandes (≥ 0.005 en CV) se reprodujeron de forma confiable.
- La CV ordenó bien todos los pares que difieren más de ~0.002. Con diferencias de ~0.001 (liviano contra completo, encogido contra liviano), el público ya no resuelve el orden: es ruido.
- **El público es muy ruidoso.** Remuestreando nuestra validación, el score de un mismo modelo con 10 días al azar tiene una desviación estándar de **0.017**. En el privado (~23 días) es 0.009. Por eso el último envío subió +0.0048 en el público cuando la CV subió +0.0008.
- Las mejoras con explicación física se transfieren bien: 00 UTC dio +0.0063 en CV y +0.0047 en el público.
- El público siempre quedó a menos de 0.006 de la CV.
- Una diferencia grande, como LightGBM → ensamble (+0.029 en CV), se reprodujo en Kaggle (+0.027).
- Una diferencia chica, como v2 → v3a (+0.0075 en CV), apareció más pequeña en el público (+0.002). Es lo esperable: el público usa solo ~10 días y no puede resolver diferencias menores a ~0.01. El privado (70 % de los días) es el que cuenta y se parece más a nuestra CV de 46 días.

**Decidimos con la CV, no con el público.**

### 7.3 Regla de decisión: ¿subo o no subo?

**Primero, la condición de entrada:** solo se plantea subir un modelo si su métrica en la CV es **mejor que la del mejor modelo que ya tenemos** (hoy, **0.4962** del ensamble subido `ens_liviano_enc`; para subir algo nuevo hace falta **≥ 0.4992**; la cifra vigente está en `experiments/RESULTADOS.md`). Si no la supera, ni se propone: se registra y, como mucho, se prueba dentro del ensamble. Subir algo peor solo para "ver qué da" en el público gasta un envío del equipo y no nos dice nada útil.

Si la supera, se sube a Kaggle solo si cumple las tres condiciones:

1. **CV total ≥ mejor CV actual + 0.003.**
2. **La mejora es real:** en el bootstrap por días, el IC 90 % de la diferencia contra el mejor actual queda **por encima de 0**, o la probabilidad de que supere al mejor es ≥ 0.9. Diebold‑Mariano con p < 0.10 refuerza.
3. **No empeora el corte 3** más de 0.005.

Si un modelo individual no supera al ensamble, **no se sube solo**. Se registra y se prueba **dentro del ensamble**: muchas veces un modelo peor aporta diversidad.

Si la diferencia es menor a 0.003, no se sube: el público no daría información útil y se gasta un envío.

### 7.4 Código mínimo (sin depender del repo)

```python
import numpy as np, pandas as pd

OFICIAL = np.array([25.360, 2.0652, 2.6776, 2.0876])           # RH, T, U, V
CORTES = [("2024-05-16", "2024-06-01"), ("2024-06-01", "2024-06-16"), ("2024-06-16", "2024-07-01")]

tr = np.load("data/train.npz")
X, Y = tr["X"], tr["Y"]                                         # Y: (n, 70, 35, 4)
t = pd.to_datetime(tr["times"].astype(str), format="%Y%m%d%H")

def score_oficial(pred, true):
    """pred, true: (n, 70, 35, 4) en unidades físicas."""
    rmse = np.sqrt(((pred.astype(np.float64) - true) ** 2).reshape(-1, 4).mean(0))
    return 1 - (rmse / OFICIAL).mean(), rmse

def corte(k):
    ini, fin = map(pd.Timestamp, CORTES[k])
    train = np.asarray(t < ini)                                           # todas las horas del pasado
    val = np.asarray((t >= ini) & (t < fin) & (t.hour % 3 == 0))         # solo horas evaluadas
    return train, val

# Validación cruzada de un modelo cualquiera
oof_pred, oof_true, oof_dias = [], [], []
for k in range(3):
    train, val = corte(k)
    modelo = entrenar(X[train], Y[train], t[train])             # ← su modelo
    P = predecir(modelo, X[val], t[val])                        # (n_val, 70, 35, 4)
    print(f"corte {k + 1}: {score_oficial(P, Y[val])[0]:.4f}")
    oof_pred.append(P); oof_true.append(Y[val]); oof_dias.append(t[val].strftime("%Y-%m-%d"))
oof_pred, oof_true = np.concatenate(oof_pred), np.concatenate(oof_true)
oof_dias = np.concatenate(oof_dias)
print("CV total:", round(score_oficial(oof_pred, oof_true)[0], 4))

def bootstrap_dif(pa, pb, true, dias, n=2000, seed=0):
    """IC 90 % de score(A) − score(B) remuestreando días completos."""
    u, inv = np.unique(dias, return_inverse=True)
    def sse(p):
        se = ((p.astype(np.float64) - true) ** 2).reshape(len(p), -1, 4).sum(1)
        S = np.zeros((len(u), 4)); np.add.at(S, inv, se); return S
    A, B, c = sse(pa), sse(pb), np.bincount(inv) * 70 * 35
    s = lambda S, c: 1 - (np.sqrt(S.sum(0) / c.sum()) / OFICIAL).mean()
    rng = np.random.default_rng(seed)
    difs = [s(A[i], c[i]) - s(B[i], c[i]) for i in (rng.integers(0, len(u), len(u)) for _ in range(n))]
    return s(A, c) - s(B, c), np.percentile(difs, [5, 95]), np.mean(np.array(difs) > 0)
```

Para comparar contra nuestro mejor modelo actual, pídanle a Manuel su `oof.npy` (`artifacts/models/<modelo>/`) o corran el pipeline del repo (sección 8). Las filas OOF están en orden temporal: corte 1, luego 2, luego 3, solo horas evaluadas.

## 8. Cómo usar el repo

Como el repo es privado, primero acepten la invitación de GitHub; `git clone` les pedirá iniciar sesión (con `gh auth login` o un token).

```bash
git clone https://github.com/mmerino94/Hackathon-IA-PUCP-SciTeX-2026.git
cd Hackathon-IA-PUCP-SciTeX-2026
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
kaggle competitions download -c hackathon-ia-pucp-2026 && unzip hackathon-ia-pucp-2026.zip -d data/

python scripts/run_mos.py                       # baselines + base B de cada corte (~2 min) → artifacts/
python scripts/run_init00.py                    # modelo de arranque del WRF a las 00 UTC (~2 min)
python scripts/run_gbm.py --name gbm_resid_sin_eof --drop eof,media_                    # ~20–45 min
python scripts/run_nn.py  --name unet_optuna --seeds 0 1 2 \
  --cfg "$(python -c 'import json;print(json.dumps(json.load(open("experiments/optuna/unet_best.json"))["cfg"]))')"
                                                # mejor red (Optuna); ~50 min en GPU T4, varias horas en CPU
python scripts/compare.py                       # tabla, IC, Diebold-Mariano, ensambles y submissions/
```

Estructura:

| Ruta | Qué hay |
|---|---|
| `src/hackathon/data.py` | Carga, orientación, interpolación, ventanas por timestamp, cortes |
| `src/hackathon/features.py` | Kernels del relieve y física derivada (presión de vapor, RH a la altura fina, viento contra la ladera, gradiente térmico dinámico) |
| `src/hackathon/mos.py` | MOS por píxel con cross-fitting (base B) |
| `src/hackathon/gbm.py`, `nn.py` | LightGBM residual; U‑Net residual (CNN o ConvGRU), FiLM, pérdida = métrica |
| `src/hackathon/metrics.py` | Score oficial, bootstrap por días, Diebold‑Mariano |
| `src/hackathon/ensemble.py` | Pesos convexos por variable, evaluación honesta |
| `scripts/optuna_*.py` | Búsqueda de hiperparámetros (objetivo: cortes 1–2) |
| `experiments/` | Resultados versionados; `experiments/optuna/` tiene la mejor configuración de la red y las 3 mejores |

**Para sumar un modelo nuevo al ensamble**, guárdenlo con el registro y `compare.py` lo incluye solo:

```python
from hackathon import registry
from hackathon.data import load, oof_rows, test_rows
d = load()
# oof:  (len(oof_rows(d)), 2450, 4) → predicciones de los 3 cortes, cada uno entrenado solo con su pasado
# test: (len(test_rows(d)), 2450, 4) → modelo reentrenado con TODO el train, horas evaluadas del test
registry.save(d, "mi_modelo", oof, test, {"familia": "…", "autor": "…"})
```

Pesos y CSV no se suben a GitHub (`artifacts/` y `submissions/` están en `.gitignore`). Se comparten por Drive si hace falta.

## 9. Reglas de coordinación

- **Los envíos a Kaggle son por equipo** (10 al día, según el contador de Kaggle) y se reinician a las **7:00 p. m. de Lima** (medianoche UTC). Solo se propone un envío si la CV supera a la del mejor modelo actual (sección 7.3). Antes de subir, avisen en el grupo e indiquen la CV y la prueba estadística. En la descripción del envío pongan el nombre del modelo y su CV.
- **El equipo de Kaggle se llama SciTeX** y debe coincidir exactamente con el nombre de Luma.
- **Solo la data oficial** para entrenar y predecir. Se permiten modelos preentrenados públicos y features derivadas.
- Commits pequeños y descriptivos en `main`. Nada de claves de API en el código.
- **Congelamiento del modelo: 3–4 dic.** Después solo se toca el producto, el reporte y el video.

## 10. Qué falta y cómo repartirnos

| Frente | Qué hay que hacer | Peso |
|---|---|---|
| **Producto** (lo más urgente) | Elegir el usuario y la decisión concreta (heladas en valles para agricultores, viento y frío para andinistas, riesgo por distrito para municipios). Construir la app sobre `app/gfs_forecast.py` con **nuestros pesos**. Agregar la probabilidad de helada (el modelo puede dar incertidumbre). Caché de Open‑Meteo. | 65 pts |
| Modelo | `unet_v2` sobre la base MOS + rango reducido (Jorge) → ensamble final. **Elegir a mano los 2 envíos finales** (mejor CV + uno robusto o liviano). Reentrenar los modelos finales con `--save-weights` para el producto. `train/submission_notebook.ipynb` reproducible en Kaggle | 35 pts |
| Entregables | README del producto, `REPORTE_PRODUCTO.md` (6 preguntas), video ≤ 3 min, formulario antes del 8 dic 23:59 | Admisibilidad |
| Validación con usuarios | Hablar con 2–3 usuarios reales (agricultor, guía, municipalidad) para el pitch | Valor + originalidad |

Si quieren probar ideas de modelo, sigan la sección 7. Si su idea mejora la CV de nuestro mejor modelo y cumple la regla de decisión, se plantea subirla. Si no, no se sube.
