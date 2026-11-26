# Bitácora de modelado · Equipo SciTeX · Hackathon IA PUCP 2026

Documento de registro de todo lo hecho para la competencia de Kaggle: los datos, la metodología, cada camino probado con su métrica y las decisiones tomadas. Actualizado el **25 de noviembre de 2026, 5:15 a. m.** (Lima).

Documentos relacionados:
- [`docs/CONTEXTO_EQUIPO.md`](CONTEXTO_EQUIPO.md): guía corta para el equipo, con la regla de decisión y el código de validación.
- [`experiments/RESULTADOS.md`](../experiments/RESULTADOS.md): tabla viva de modelos.
- [`docs/INVESTIGACION_MEJORAS.md`](INVESTIGACION_MEJORAS.md): diagnóstico del techo, experimento oráculo, revisión de literatura y hoja de ruta (25 nov).

---

## 1. Resumen ejecutivo

| | |
|---|---|
| **Tarea** | Downscaling: convertir el pronóstico global GFS (17 × 13 celdas, ~27 km) en los mapas del modelo regional WRF (70 × 35 píxeles, 3 km), para RH, T, U y V, en la Cordillera Blanca (Áncash, Perú) |
| **Mejor envío** | `ens_v2`: CV **0.4943**, público **0.49944** |
| **Posición** (25 nov, 5:10 a. m.) | **1.º** en el público. Le sigue AAATeX con 0.49669 |
| **Baseline de la organización** | 0.42782 |
| **Mejor modelo individual** | U‑Net residual con ConvGRU ajustada con Optuna, 6 semillas: CV 0.4771 |
| **Hallazgo clave** | El WRF se reinicia cada día a las 00 UTC desde el GFS. Tratar esa hora aparte dio +0.006 |
| **Evolución del CV** | 0.138 (climatología) → 0.390 (MOS) → 0.444 (LightGBM) → 0.473 (1.er ensamble) → 0.4808 (Optuna) → 0.4871 (00 UTC) → 0.4901 (semillas y CNN) → 0.4909 (rango reducido) → 0.4928 (rango reducido con Optuna) → 0.4934 (U‑Net sobre base MOS + rango reducido) → 0.4936 (6 semillas) → 0.4943 (U‑Net de Optuna v2) |

---

## 2. Los datos

### 2.1 Origen

| Fuente | Qué es | Resolución |
|---|---|---|
| **GFS** (NOAA, EE. UU.) | Pronóstico meteorológico **global**. Es la salida de un modelo, no una observación | 0.25° (~27 km), cada hora |
| **WRF** | Simulación meteorológica **regional** de alta resolución, corrida para el reto. Es la **etiqueta** | ~0.027° (3 km), cada hora |
| **DEM** | Modelo digital de elevación del terreno | 3 km, fijo |

### 2.2 Archivos

| Archivo | Tamaño en disco | Contenido |
|---|---|---|
| `train.npz` | 109.6 MB | `X`, `Y`, `times` |
| `test.npz` | 1.4 MB | `X`, `times` (sin `Y`) |
| `static.npz` | 10 KB | `dem`, coordenadas, nombres de variables |
| `sample_submission.csv` | 26.3 MB | Formato de envío |

### 2.3 Arreglos: forma, tipo y peso

| Arreglo | Forma | Tipo | Memoria | Significado de cada eje |
|---|---|---|---|---|
| `train/X` | (2935, 17, 13, 4) | float32 | 10.4 MB | hora × fila GFS × columna GFS × variable |
| `train/Y` | (2935, 70, 35, 4) | float32 | 115.1 MB | hora × fila WRF × columna WRF × variable |
| `train/times` | (2935,) | texto `<U10` | 0.1 MB | `'YYYYMMDDHH'` en UTC, p. ej. `'2024021800'` |
| `test/X` | (792, 17, 13, 4) | float32 | 2.8 MB | igual que `train/X` |
| `test/times` | (792,) | texto `<U10` | <0.1 MB | igual que `train/times` |
| `static/dem` | (70, 35) | float32 | 10 KB | altura en metros |
| `static/wrf_lats`, `wrf_lons` | (70,), (35,) | float32 | — | latitud por fila y longitud por columna del WRF |
| `static/gfs_lats`, `gfs_lons` | (17,), (13,) | float32 | — | latitud y longitud del GFS |
| `static/vars` | (4,) | texto | — | `['RH', 'T', 'U', 'V']` |

**En formato de tabla, aplanando píxeles y horas:**
- **Y del train:** 2,935 h × 2,450 píxeles = **7,190,750 filas** × 4 columnas (RH, T, U, V).
- **X del train:** 2,935 h × 221 celdas = 648,635 filas × 4 columnas.
- **Envío:** 264 h × 2,450 píxeles = **646,800 filas** × 5 columnas (`id`, `RH`, `T`, `U`, `V`).

### 2.4 Variables

| Variable | Unidad | GFS train (mín / media / máx) | GFS test | WRF train (etiqueta) |
|---|---|---|---|---|
| **RH**: humedad relativa a 2 m | % | 10.0 / 79.3 / 100 | 6.0 / **70.2** / 100 | 0.0 / 73.6 / 100 |
| **T**: temperatura a 2 m | K | 263.5 / 288.4 / 308.9 | 263.5 / 286.8 / 309.9 | 259.1 / 282.9 / 302.4 |
| **U**: viento de oeste a este a 10 m | m/s | −8.1 / −0.44 / 9.0 | −8.4 / −0.87 / 8.3 | **−19.8** / −0.30 / **26.9** |
| **V**: viento de sur a norte a 10 m | m/s | −7.0 / 1.06 / 10.6 | −9.6 / 1.01 / 10.0 | **−17.6** / −0.36 / 17.5 |

Lo que muestra la tabla:
- El WRF tiene **vientos mucho más extremos** que el GFS: el relieve los canaliza.
- El WRF es **más frío en promedio** (282.9 K contra 288.4 K), porque resuelve las alturas reales.
- El GFS del test es **más seco**: RH media de 70.2 contra 79.3.

### 2.5 Tiempo

| | Desde | Hasta | Horas | Esperadas | Faltan | Días |
|---|---|---|---|---|---|---|
| Train | 18 feb 2024 00 UTC | 30 jun 2024 23 UTC | 2,935 | 3,216 | 281 | 123 |
| Test | 2 jul 2024 00 UTC | 4 ago 2024 23 UTC | 792 | 816 | 24 | 33 |

- Kaggle evalúa solo las horas **00, 03, 06, 09, 12, 15, 18 y 21 UTC** del test: 33 días × 8 = **264 horas**. Las demás horas del test sirven como contexto.
- El leaderboard **público** usa ~30 % de los días y el **privado** ~70 %; el privado define el resultado.
- **Estación:** el train es fin de la época de lluvias y transición (feb–jun); el test es plena época seca (jul–ago).

### 2.6 Geografía

| Grilla | Latitud | Longitud | Cubre |
|---|---|---|---|
| WRF (etiqueta) | −10.26° a −8.40° | −78.03° a −77.10° | Cordillera Blanca, Callejón de Huaylas (Recuay, Huaraz, Carhuaz, Yungay, Caraz) y parte de la Cordillera Negra. ~105 × 210 km |
| GFS (entrada) | −11.25° a −7.25° | −79.0° a −76.0° | Desde la costa (Chimbote) hasta el borde amazónico (Huánuco) |

- **Relieve:** de 115 m a 5,782 m, con una media de 3,457 m.
- **Convenciones:**
  - GFS: fila 0 = **norte**.
  - WRF y DEM: fila 0 = **sur**.
  - Columna 0 = oeste en ambas.
  - Al aplanar: `p = fila * 35 + columna`.

### 2.7 Formato del envío

`id = AAAAMMDDHH_fila_columna` (p. ej. `2024070200_00_00`), con columnas `RH, T, U, V` en unidades originales. Son 646,800 filas.

---

## 3. Métrica y validación

### 3.1 Métrica oficial

```
score = 1 − ¼ · ( RMSE_RH/25.360 + RMSE_T/2.0652 + RMSE_U/2.6776 + RMSE_V/2.0876 )
```

- Hay un RMSE por variable, sobre todos los píxeles y horas evaluadas.
- Los denominadores son el RMSE de la climatología en el test. Lo verificamos contra `sample_submission`.
- Mayor es mejor: 0 = climatología y 1 = perfecto.
- **Valor marginal:**
  - −0.1 K en T vale +0.012;
  - −0.1 m/s en V, +0.012;
  - −0.1 m/s en U, +0.009;
  - −1 punto de RH, +0.010.

### 3.2 Validación cruzada de origen móvil

| Corte | Valida | Entrena con | Uso |
|---|---|---|---|
| 1 | 16–31 may | 18 feb – 15 may | Selección y Optuna |
| 2 | 1–15 jun | 18 feb – 31 may | Selección y Optuna |
| 3 | 16–30 jun | 18 feb – 15 jun | **Confirmación**: Optuna no lo ve |

- **Reglas de la validación:**
  - Solo se evalúan las horas 00–21 UTC cada 3 h.
  - Se usan los denominadores oficiales.
  - No hay early stopping sobre la validación.
  - El modelo final se reentrena con todo el train.
- **CV total:** el score sobre los 46 días de validación juntos.
- **Pruebas estadísticas:**
  - IC 90 % por **bootstrap de días completos**;
  - **Diebold‑Mariano** con la corrección de Harvey‑Leybourne‑Newbold sobre la pérdida diaria.
- **Regla para subir un envío:**
  1. CV ≥ mejor + 0.003;
  2. IC 90 % de la diferencia > 0, o probabilidad de mejora ≥ 0.9;
  3. el corte 3 no empeora más de 0.005.

### 3.3 Calibración: CV contra público

| Envío | CV | Público | Público − CV |
|---|---|---|---|
| `gbm_resid_sin_eof` | 0.444 | 0.44995 | +0.006 |
| `ens_promedio_diverso` v2 | 0.473 | 0.47661 | +0.004 |
| `ens_stack_todos` v3a | 0.4808 | 0.47859 | −0.002 |
| `ens_stack_00utc` | 0.4871 | 0.48327 | −0.004 |
| `ens_jorge_6s_cnn` | 0.4901 | 0.48758 | −0.002 |
| `ens_rrr` | 0.4909 | 0.49236 | +0.001 |
| `ens_rrr_opt` | 0.4928 | 0.49509 | +0.002 |
| `ens_brrr` | 0.4934 | 0.49593 | +0.003 |
| `ens_brrr6s` | 0.4936 | 0.49711 | +0.004 |
| `ens_v2` | 0.4943 | 0.49944 | +0.005 |

La CV ordenó bien los 10 envíos y el público siempre quedó dentro de ±0.006. Las mejoras con explicación física se transfieren mejor al público.

---

## 4. Metodología

### 4.1 Flujo completo

```
GFS 17×13 (+ horas vecinas)          Relieve 70×35
        │                                 │
        ▼                                 ▼
 Interpolación bilineal a 3 km    26 canales del terreno (kernels)
        │                                 │
        └──────────────┬──────────────────┘
                       ▼
      Física derivada (T y RH a la altura real, viento contra la ladera…)
                       │
                       ▼
          MOS: ridge por píxel  →  base B (primer borrador)
                       │
        ┌──────────────┼──────────────────────────┐
        ▼              ▼                          ▼
  LightGBM del    U‑Net del residuo        init00: modelo de arranque
  residuo Y − B   (ConvGRU/CNN, FiLM)      (solo 00 UTC)
        │              │                          │
        └──────┬───────┘                          │
               ▼                                  ▼
   Stacking convexo por variable         Stacking aparte a las 00 UTC
   (resto de horas)                      (+ GFS interpolado + init00)
               └──────────────┬───────────────────┘
                              ▼
                     Envío (646,800 filas)
```

### 4.2 Features

**Estáticas del relieve (26 canales):**

| Grupo | Canales | Qué captura |
|---|---|---|
| Altura | `dem` | El efecto principal en T: −4.1 °C por km (r = −0.93) |
| Sobel | pendiente, orientación norte y este | Laderas al sol o en sombra; flujo pendiente arriba |
| Laplaciano | σ = 1, 2, 4 celdas | Curvatura: fondo de valle (acumula aire frío) contra cresta |
| TPI | σ = 1.5, 3, 6, 12 celdas | Posición relativa: valle o cumbre a distintas escalas |
| Winstral Sx | 8 direcciones | Abrigo del viento según de dónde sople |
| Gabor | 0°, 45°, 90° y 135° | Orientación de valles y cordilleras |
| dz vs. GFS | z − z suavizado (σ = 4) | Cuánto difiere la altura real de la que "ve" el GFS |
| Posición | fila, columna | Ubicación |

**Dinámicas (por hora):**
- GFS interpolado en t y en horas vecinas (t−24 h … t+3 h, según el modelo).
- Gradiente térmico dinámico γ: regresión por hora de la T del GFS contra la altura de cada celda. Capta las inversiones nocturnas.
- Física derivada:
  - T corregida por altura;
  - presión de vapor (Magnus) y RH recalculada a la altura real;
  - rapidez del viento;
  - viento contra la ladera (u·∂z/∂x + v·∂z/∂y);
  - abrigo de Winstral en la dirección del viento.
- Armónicos de la hora, promedios del dominio y EOF del GFS. Las EOF se retiraron después, por el riesgo de extrapolar.

**Totales:**
- LightGBM usa 73 features.
- La U‑Net usa 70 canales finos.
- El ConvGRU recibe 6 canales gruesos por paso, en 27 pasos horarios (t−23 h … t+3 h).

### 4.3 Modelos

| Modelo | Descripción | Tamaño o costo |
|---|---|---|
| **MOS** (`mos_full`) | Ridge por píxel y variable, con lags (−3, −1, 0, +1, +3) y física derivada. Intercepto sin penalizar y cálculo en float64. λ elegido por cross‑fitting temporal de 5 bloques | ~2 min en CPU |
| **LightGBM residual** | Aprende Y − B en pares (hora, píxel) muestreados (20 %). Un modelo por variable | 15–45 min en CPU |
| **U‑Net residual** (`DownscaleNet`) | U‑Net sobre la grilla fina (rellenada a 72 × 36) con GroupNorm; codificador del GFS completo (CNN o **ConvGRU**) proyectado con `grid_sample`; condicionamiento FiLM por variables globales; salida = B + cabeza × c_k, con la cabeza iniciada en cero; **pérdida = la métrica oficial**; pesos EMA; OneCycle; ruido en las entradas | 3.4 M parámetros (13.7 MB); ~4.4 min por ajuste en una T4 |
| **init00** | Ridge por píxel solo con las horas 00 UTC: 16 celdas GFS vecinas (U y V juntos, por si hay rotación) más T y RH corregidas por altura | ~1.5 min en CPU |
| **Análogos** | K vecinos por hora del día en 30 componentes principales del GFS (t−3, t, t+3); corrige al MOS con lo que hizo el WRF en esas horas | 30 s en CPU |

### 4.4 Ensamble

- **Stacking convexo por variable:** pesos ≥ 0 que suman 1, optimizados con SLSQP sobre datos centrados y escalados.
- **Evaluación honesta:** los pesos se ajustan con 2 cortes y se evalúan en el tercero.
- **Dos grupos de horas:**
  - las 00 UTC, con su propio stacking, que incluye el GFS interpolado e `init00`;
  - el resto, con pesos ajustados sin las 00 UTC.
- **Semillas:** las redes se promedian por semilla antes de entrar al ensamble.

### 4.5 Búsqueda de hiperparámetros (Optuna)

| Estudio | Cómputo | Ensayos | Resultado |
|---|---|---|---|
| Red v1 | GPU T4 de Kaggle, 6.5 h | 65 (38 completos, 27 podados) | Mejor de los cortes 1–2: 0.4563. Eligió ventana larga, ConvGRU, ancho 64, dropout 0.17, ruido 0.107 y lr 1.2e‑3 |
| LightGBM | CPU de Kaggle, 8 h | — | Mejor de los cortes 1–2: 0.4572. Eligió árboles grandes (459 hojas), lr 0.022 y λ = 23 |
| Red v2 | GPU RTX 2080 (Jorge), esta noche | En curso | Rango ampliado: ancho 96–128, ventanas de 24 h, más regularización |

Configuración: TPE multivariado, MedianPruner y objetivo = promedio de los cortes 1–2. Corregimos un error: el top 3 incluía ensayos podados, que solo tenían el score del corte 1.

---

## 5. Caminos probados y métricas

### 5.1 Referencias y modelos base

| Modelo | Corte 1 | Corte 2 | Corte 3 | **CV** |
|---|---|---|---|---|
| GFS interpolado sin corregir | — | — | — | −0.118 |
| Climatología | 0.220 | 0.063 | 0.155 | 0.138 |
| Sesgo por píxel y hora | 0.340 | 0.316 | 0.317 | 0.323 |
| MOS básico | 0.381 | 0.354 | 0.345 | 0.360 |
| **MOS completo** (base B) | 0.414 | 0.386 | 0.370 | **0.390** |

### 5.2 Modelos individuales

| Modelo | Corte 1 | Corte 2 | Corte 3 | **CV** | Aporte al ensamble | Decisión |
|---|---|---|---|---|---|---|
| **U‑Net ConvGRU Optuna, 6 semillas** | 0.500 | 0.463 | 0.469 | **0.4771** | Pieza principal (pesa 38–63 %) | ✅ |
| U‑Net ConvGRU Optuna, 3 semillas | 0.494 | 0.458 | 0.463 | 0.4716 | Reemplazada por la de 6 | ✅ |
| U‑Net CNN Optuna, 6 semillas | 0.486 | 0.459 | 0.467 | 0.4702 | Diversidad; la mejor en el corte 3 | ✅ |
| U‑Net 3.ª de Optuna (`opt31`) | 0.489 | 0.462 | 0.460 | 0.4701 | ~+0.0002 | ✅ (marginal) |
| U‑Net 2.ª de Optuna (`opt45`) | 0.492 | 0.455 | 0.463 | 0.4696 | ~+0.0002 | ✅ (marginal) |
| **U‑Net sobre base MOS + rango reducido** (`unet_brrr`, 3 semillas; base con cross‑fitting en 5 bloques) | 0.475 | 0.456 | 0.465 | 0.4649 | **+0.0006** (cortes 2 y 3: +0.0014 y +0.0020) | ✅ |
| `unet_brrr` con 6 semillas | 0.483 | 0.463 | 0.471 | 0.4720 | +0.0002 sobre la de 3 | ✅ (subido a pedido) |
| **U‑Net de Optuna v2** (`unet_v2`, Jorge, 3 semillas; ventana muy larga, ancho 96/64, dropout 0.39, lr 6.6e‑4, batch 16, 32 épocas) | 0.501 | 0.454 | 0.463 | 0.4720 | **+0.0008** (IC90 [+0.0002, +0.0013]) | ✅ |
| U‑Net CNN sobre base MOS + rango reducido, 3 semillas | 0.470 | 0.448 | 0.464 | 0.4603 | −0.0003 | ❌ |
| U‑Net con bagging por semanas | — | — | — | 0.4617 | −0.0008 | ❌ |
| **Regresión de rango reducido optimizada** (`rrr_opt2`): 228 patrones, λ = 451, 126 componentes del GFS + γ y medias del dominio | 0.482 | 0.446 | 0.443 | **0.4564** | **+0.0019** | ✅ |
| Regresión de rango reducido inicial (`rrr`): 128 patrones y una ridge por hora sobre la PCA del GFS | 0.476 | 0.438 | 0.433 | 0.4488 | +0.0004 | Reemplazada |
| Rango reducido no lineal (Random Fourier Features) | 0.482 | 0.445 | 0.443 | 0.4567 | +0.0000 | ❌ |
| LightGBM con features de forzamiento | 0.478 | 0.429 | 0.430 | 0.4450 | −0.0001 | ❌ |
| U‑Net con pérdida alineada a la métrica global | 0.496 | 0.452 | 0.460 | 0.4688 | −0.0001 | ❌ |
| Especialista de viento rotado al eje del valle (solo U y V) | — | — | — | U 1.70 / V 1.56 | −0.0003 | ❌ |
| U‑Net con atención (transformer en el cuello de botella, 4.5 M parámetros), 3 semillas | 0.489 | 0.450 | 0.460 | 0.4656 | −0.0001 | ❌ |
| U‑Net con más peso a las horas evaluadas (`eval_weight` = 2) | 0.493 | 0.454 | 0.461 | 0.4691 | −0.0001 | ❌ |
| U‑Net alineada a la corrida (`run_align`) | 0.485 | 0.459 | 0.461 | 0.4682 | 0.0000 | ❌ |
| LightGBM de Optuna | 0.482 | 0.435 | 0.430 | 0.4482 | +0.0001 | ⚪ (queda, sin peso) |
| Análogos (K = 20, misma hora) | 0.472 | 0.434 | 0.433 | 0.4461 | +0.0001 | ❌ |
| LightGBM con sol en laderas y eje de valle | 0.475 | 0.431 | 0.430 | 0.4450 | −0.0001 | ❌ |
| LightGBM residual sin EOF | 0.475 | 0.431 | 0.429 | 0.4444 | Aporta en T, U y V | ✅ |
| LightGBM residual con EOF | 0.472 | 0.432 | 0.427 | 0.4434 | Pequeño | ✅ |
| LightGBM con pesos adversariales | 0.472 | 0.430 | 0.426 | 0.4422 | Pequeño | ⚪ |
| LightGBM con pesos por cercanía | 0.472 | 0.423 | 0.426 | 0.4396 | ~0 | ⚪ |
| U‑Net ConvGRU sin ajustar, 1 semilla | 0.454 | 0.421 | 0.430 | 0.4347 | Pequeño | ✅ |
| U‑Net CNN sin ajustar, 1 semilla | 0.431 | 0.416 | 0.437 | 0.4274 | Diversidad | ✅ |

**Modelo de arranque `init00`.** Error a las 00 UTC, en unidades de la métrica:

| | RH | T | U | V |
|---|---|---|---|---|
| GFS interpolado | 0.339 | 1.153 | 0.134 | 0.144 |
| Ensamble general | 0.217 | 0.325 | 0.184 | 0.214 |
| **init00 + stacking de las 00 UTC** | **0.166** | **0.088** | **0.060** | **0.066** |

### 5.3 Evolución del ensamble

| Versión | Qué cambió | CV | Δ | Público |
|---|---|---|---|---|
| v2 `ens_promedio_diverso` | Promedio del mejor LightGBM y las 2 redes | 0.473 | — | 0.47661 |
| v3a `ens_stack_todos` | + U‑Net de Optuna (3 semillas), stacking por variable | 0.4808 | +0.0075 | 0.47859 |
| `ens_stack_00utc` | + `init00` y stacking aparte a las 00 UTC | 0.4871 | +0.0063 | 0.48327 |
| — | Pesos generales ajustados sin las 00 UTC | 0.4878 | +0.0007 | — |
| `ens_jorge_6s_cnn` | + 6 semillas de la ConvGRU + CNN de Jorge | **0.4901** | +0.0030 | **0.48758** |
| `ens_rrr` | + `opt45`, `opt31`, CNN de 6 semillas y regresión de rango reducido | 0.4909 | +0.0008 | 0.49236 |
| `ens_rrr_opt` | Rango reducido optimizado con Optuna (3 rondas) | 0.4928 | +0.0019 | 0.49509 |
| `ens_brrr` | + U‑Net entrenada sobre la base MOS + rango reducido (`unet_brrr`, 3 semillas) | **0.4934** | +0.0006 | **0.49593** |
| `ens_brrr6s` | `unet_brrr` con 6 semillas | 0.4936 | +0.0002 | 0.49711 |
| `ens_v2` | + U‑Net de Optuna v2 de Jorge | **0.4943** | +0.0008 | **0.49944** |

### 5.4 Ideas descartadas (con su evidencia)

| Idea | Resultado | Por qué no funcionó |
|---|---|---|
| Pesos por antigüedad (Jorge) | MOS 0.390 → 0.403; LightGBM 0.4445 → 0.4485; U‑Net 0.451 → 0.438; ensamble +0.002 y nada en el corte 3 | Ayuda a los lineales pero perjudica a la red, que es la que más pesa |
| Pesos adversariales (AUC 0.996, potencia 0.35) | Sin mejora | El cambio de estación no se corrige repesando el pasado |
| Corregir el sesgo de RH según qué tan seco viene el GFS | +0.0006 en el corte 3, pero −0.0008 a −0.0038 validando en los 3 cortes | El sesgo no depende de la sequedad del GFS (correlación −0.1) |
| Stacking por hora | −0.0016 | Se sobreajusta: el tamaño efectivo es de ~46 días |
| Stacking por régimen (noche/día) | −0.0002 a −0.0006 | Igual que el anterior |
| Suavizado espacial de la predicción | −0.0001 a −0.064 | El ensamble ya es nítido |
| Restar el sesgo por píxel y hora de los otros cortes | −0.002 a −0.025 | El sesgo no es estable entre cortes |
| Estado inicial del WRF como dato para las demás horas | Cota superior: solo RH mejora 0.04 a las 03–09 UTC, incluso con el dato real | El WRF "olvida" su arranque rápido |
| Más semillas de las redes actuales | De 3 a 6: +0.0055 la red sola, pero −0.0001 a +0.0003 en el ensamble actual | El ensamble ya promedia muchas redes parecidas |
| Más LightGBM o AutoGluon | El LightGBM de Optuna aportó +0.0001 | Los árboles sobre las mismas features se equivocan igual |
| Pseudo‑etiquetas (la red entrena también con las horas de validación, usando como etiqueta el ensamble; peso 0.5, 3 semillas) | Mezcla 80/20 ensamble + red: −0.0008 en el corte 2 y +0.0013 en el corte 3. Mezcla 50/50: −0.0034 y +0.0018 | Resultado mixto: ayuda en el corte más parecido al test, pero no de forma consistente. No pasa la regla |
| Forzamiento por fronteras cada 6 h (hipótesis de los expertos) | El GFS interpolado cada 6 h no mejora el viento; el estado de las 00 UTC y los saltos de ciclo solo ayudan a modelos sin memoria larga | La ConvGRU ya ve las 24 h previas del GFS |
| Bagging por semanas de la U‑Net | 0.4617 sola; −0.0008 en el ensamble | Cada red ve menos datos y pierde más de lo que gana en diversidad |
| Ajuste fino con los últimos 21 días | Diferencia despreciable | Las semanas recientes no traen información que la red no tenga |
| Rango reducido con el estado de las 00 UTC, saltos de ciclo u otras variantes | ≤ +0.0001 | La versión lineal optimizada ya capta lo que aporta esta familia |
| U‑Net CNN sobre base MOS + rango reducido | 0.4603 sola; −0.0003 | Se equivoca igual que la ConvGRU sobre la misma base |
| Foundation models (Aurora, Prithvi, Chronos, TabPFN) | No probados | Esperan otras variables o resoluciones, o no aplican al problema |
| Flips, rotaciones o día del año | No aplicables | Rompen la geografía o extrapolan fuera del train |

---

## 6. Hallazgos del diagnóstico

1. **El WRF se reinicia cada día a las 00 UTC desde el GFS.**
   - El salto 23 → 00 UTC es de 2–3 veces el cambio de otras horas.
   - A las 00 UTC el GFS interpolado acierta el viento (0.13 contra ~0.9 el resto).
   - Después el error crece con las horas desde el arranque; la peor es las **21 UTC** (V: 0.90).
   - El GFS de entrada **no** se reinicia: es una serie continua con pequeños saltos cada 6 h por sus ciclos.
2. **Dónde está el error que queda.** Aporte de cada variable:

   | RH | T | U | V |
   |---|---|---|---|
   | 17 % | 21 % | 29 % | **34 %** |

   **El viento es el 62 %.**
3. **Error persistente en el día.**
   - Entre 28 % y 45 % del error es un sesgo que dura todo el día en cada píxel: cada corrida del WRF deriva a su manera. Es en buena parte **irreducible** solo con el GFS.
   - Error común a todo el dominio en cada hora: RH 17 %, T 9 %, U y V ~3 %.
4. **Dónde falla en el espacio.**
   - El 10 % de los píxeles concentra el 33–37 % del error del viento.
   - T falla más en el quintil más bajo de altura, el fondo de los valles (1.06 contra 0.82).
5. **Cambio de estación.**
   - Validación adversarial: AUC 0.996.
   - RH del GFS: 79 % en el train contra 70 % en el test.
   - El sesgo de RH del ensamble crece corte a corte: +0.4, −1.0 y −2.8.
6. **La hora del día es crítica.** En los análogos, usar horas vecinas en vez de la misma hora baja el CV de 0.45 a 0.41.

---

## 7. Infraestructura y cómputo

| Recurso | Uso | Velocidad de referencia |
|---|---|---|
| MacBook Air M2, 8 GB (MPS) | EDA, MOS, LightGBM, init00, análogos, ensamble y pruebas cortas | U‑Net: 12 s por época en MPS contra 66 s en CPU |
| Kaggle GPU T4 | Optuna de la red, redes de 3 semillas, atención y pseudo‑etiquetas | U‑Net de Optuna: ~53 min por 3 semillas × 4 ajustes |
| Kaggle CPU | Optuna de LightGBM | 8 h |
| RTX 2080 de Jorge | Semillas 3–5, pruebas A/B y Optuna v2 | ~13 min por semilla (GRU) y ~9 min (CNN), con los 3 cortes y el ajuste final |

- **Código en Kaggle:** el repo es privado, así que el código se sube como dataset privado `mmerinoh92/hackathon-pucp-codigo`. Va aplanado, con un `MANIFEST_SCITEX.json` que reconstruye las carpetas.
- **Lo que no va a GitHub:** datos, predicciones (`.npy`), pesos y CSV de envío. Viven en `artifacts/` y `submissions/`, y se comparten por Drive o Kaggle.

---

## 8. En curso y pendiente

| Tarea | Estado |
|---|---|
| U‑Net con atención, 3 semillas | Terminado: 0.4656 sola y −0.0001 en el ensamble. Descartada |
| Pseudo‑etiquetas | Terminado: resultado mixto (ver 5.4). Descartado por ahora |
| U‑Net sobre base MOS + rango reducido | Terminado: +0.0006, subido como `ens_brrr` (público 0.49593) |
| 3 semillas más de `unet_brrr` y su versión CNN | Terminado (25 nov, 1:38 a. m.): +0.0002 (subido: 0.49711) y −0.0003 |
| Optuna v2 de la red | Terminado: `unet_v2`, +0.0008, subido como `ens_v2` (público 0.49944) |
| `unet_v2` sobre la base MOS + rango reducido (`unet_v2_brrr`) | Terminado (25 nov): sola CV 0.4646; en el liviano encogido +0.0001 (IC90 [−0.0003, 0.0005]); reemplazando a `unet_brrr_6s` −0.0004. No entra |
| Búsqueda exhaustiva de ensambles (25 nov) | Terminado: 62,832 combinaciones de 3–7 modelos del pool más ~40 procedimientos (Caruana, top‑k, mejor subconjunto por variable y hora, stacking con λ). Ninguno supera al liviano encogido (0.4963) por más de +0.0001. Con selección anidada (elegir con los cortes 1–2 y medir en el 3), los mejores bajan ~0.001 en el corte 3. El ensamble actual está en una meseta: más métrica solo puede venir de modelos nuevos |
| U‑Net chica y mapa por píxel (kernel `hackathon-pucp-regul`, 25 nov) | Terminado: `unet_small32` 0.4649, `unet_pix` 0.4713, `unet_small48` 0.4678 solas; en el liviano encogido −0.0002, 0.0000 y −0.0004 (las tres juntas −0.0006). No entran |
| B1 sencillo: gran escala 5×5 del ensamble → detalle fino con ridge entrenado con el WRF real (25 nov) | Terminado: +0.0036 sobre el liviano encogido y +0.0031 sobre `ens_23_libre` (los 3 cortes, IC90 > 0). Subido como `ens_23_libre_b1`: público **0.50286** |
| B1 con etapa 2 en red (`scripts/run_b1.py`; U‑Net entrenada con la gran escala real + ruido) | Terminado (25 nov): 3 semillas, sobre base + B1 lineal suma +0.0025–0.0028 (los 3 cortes) |
| Tandas 1–2 en Modal (10 variantes en paralelo, ~US$4) | Terminado: **dar el GFS (t−3, t, t+3) a la etapa 2 con ruido 1.0** (`b1_gfs_r1`) es lo mejor: base + B1 lineal + `b1_gfs_r1` = **0.5066** en el liviano (+0.0039 sobre la red sin GFS, los 3 cortes) y 0.5020 en `23_libre`. Sin ruido empeora; más ancho o más épocas no ayudan; 21 km rinde algo peor que 15 km. Sumar varias variantes da ≤ +0.0002 |
| Tandas 3–4 en Modal (ruido 1.5–6, GFS ±6 h, bloques de 21 km, semillas) | Terminado: el ruido óptimo es **2** (sola, liviano: r1 0.5022 → r1.5 0.5034 → **r2 0.5038** → r3 0.5015 → r4 0.4986 → r6 0.4937). GFS ±6 h y más semillas no suman. Mezcla con **00 UTC aparte** (+0.0008: con pesos globales B1 diluía la precisión de init00) y dos redes de ruido 2 (bloques de 15 y 21 km): **CV 0.5123** (liviano) y **0.5093** (`23_libre`), los 3 cortes |
| Tandas 5–7 en Modal (ruido realista, relieve, refinador, especialista en viento, ajuste fino, B1 iterado, semillas) | Terminado: solo suman **6 semillas + B1 iterado** (+0.0008 liviano, +0.0011 `23_libre`, los 3 cortes); subido: público **0.51599**. Lo demás ≤ +0.0003. Prueba barata del emulador alineado a las 00 UTC: 40–70 % peor que el ensamble en la gran escala → descartado |
| Tanda 8 en Modal: ideas de la literatura (relieve según la dirección del viento tipo Wind‑Topo/MicroMet, forzamiento solar, estabilidad/Froude) | Terminado: solas rinden 0.4947–0.5024 (la red base, 0.5038); dentro de la mezcla subida aportan **0.0000** (±0.0001) en ambas bases. La red ya extrae del viento del GFS y del relieve lo que esas capas explicitan, y el WRF a 3 km es suave (los papers miden contra estaciones). Descartado |
| Propuestas de 3 expertos externos (26 nov, `docs/expertos/`): diagnósticos D1–D6, stacking por escala (B2), calibración de la gran escala, tanda 9 en Modal (σ por hora, error de Berkson, nivel de ruido como entrada estilo FFDNet) | Terminado. Diagnósticos: la etapa 1 es mucho más suave que la verdad (Var(ĉ)/Var(c) 0.27–0.9; pendiente de V 0.72–0.80), el error de gran escala tiene n efectivo 7–20 de 98 celdas y no hay alarma de extrapolación en el test (desacuerdo test/validación 0.8–1.0). B2 −0.0001; ruido por hora sin reentrenar 0.0000; calibración posterior −0.0002 a −0.0064. Tanda 9: Berkson **mucho peor** (0.40–0.49 sola: encoge hacia la media de todas las horas y aplasta el ciclo diario); σ por hora ≈ igual; **ruido con errores reales + nivel como entrada + k elegido por hora** es lo único que suma: +0.0003 (liviano, 0.5134) y +0.0006 (`23_libre`, 0.5110), en los 3 cortes, bajo el umbral de envío. Techo confirmado |
| Mega ensamble con las 202 piezas (26 nov, Modal CPU) | Honesta (15 piezas): CV 0.5137 → público **0.51527**. En muestra (202 piezas, pesos por hora): 0.5206 → público **0.51451**. Ninguna supera al mejor (0.51599): meseta confirmada; maximizar en muestra se sobreajusta (−0.006 entre muestra y público) |
| Reentrenar los modelos finales con `--save-weights` | **Hecho para el modelo del producto (25 nov, 9 p. m.)**: `scripts/b1_final.py` + `modal_b1.py --tanda final1/final2`. Submission `ens_final_liviano_b1` armada solo con pesos guardados: público **0.51542** (CV 0.5131). El 26 nov la app pasó a usar A' (etapa 1 profunda + B1, público 0.51938): `motor/b1/` (`src/hackathon/b1.py`), armado y verificado con `scripts/exportar_b1.py` |
| `train/submission_notebook.ipynb` reproducible en Kaggle | Pendiente |
| Producto (65 pts), README, `REPORTE_PRODUCTO.md` y video ≤ 3 min | Pendiente; es lo más urgente |

---

## 9. Cómo reproducir

```bash
python scripts/run_mos.py          # baselines + base B de cada corte
python scripts/run_init00.py       # modelo de arranque de las 00 UTC
python scripts/run_gbm.py --name gbm_resid_sin_eof --drop eof,media_
CFG=$(python -c 'import json;print(json.dumps(json.load(open("experiments/optuna/unet_best.json"))["cfg"]))')
python scripts/run_nn.py --name unet_optuna_6s --seeds 0 1 2 3 4 5 --cfg "$CFG"
CFG_CNN=$(python -c 'import json;c=json.load(open("experiments/optuna/unet_best.json"))["cfg"];c["coarse"]="cnn";print(json.dumps(c))')
python scripts/run_nn.py --name unet_opt30_cnn_6s --seeds 0 1 2 3 4 5 --cfg "$CFG_CNN"
python scripts/compare.py          # tabla, pruebas, ensambles y submissions/
```

Las semillas, los cortes y las versiones de las librerías están fijados (`requirements.txt`). En GPU distinta, los resultados varían en el cuarto decimal.
