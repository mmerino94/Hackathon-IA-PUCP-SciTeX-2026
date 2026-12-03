# Resultados de modelado · v5 (26 nov 2026)

Métrica: score oficial `1 − ¼ Σ_k RMSE_k / c_k` con los denominadores oficiales del test.

Validación: 3 cortes de origen móvil (cada uno entrena solo con su pasado), solo horas 00, 03, …, 21 UTC.

| Corte | Validación | Entrena con |
|---|---|---|
| 1 | 16–31 may | 18 feb – 15 may |
| 2 | 1–15 jun | 18 feb – 31 may |
| 3 (confirmación, Optuna no lo ve) | 16–30 jun | 18 feb – 15 jun |

**Mejor público (26 nov):** `ens_etapa1dp_simple` (A', el modelo del producto), con CV 0.5179 y público **0.51938** (1.º).

**Segunda final propuesta:** `ens_23dp` (B'), con CV 0.5165 y público 0.51937.

**Estado:** la métrica quedó cerrada el 26 nov (ver abajo).

> Las secciones del 24 nov (tabla, calibración y aprendizajes) quedan como registro. El detalle del 25 nov está en `docs/BITACORA_MODELADO.md`.

## 26 nov: etapa 1 profunda y cierre de la métrica

**Resultado:** `ens_etapa1dp_simple` (A') llegó a **público 0.51938** (1.º), con CV 0.5179 (cortes 0.5369 / 0.5123 / 0.5046). Es el modelo del producto: 4 piezas, todas con pesos guardados. El detalle está en `docs/MODELO_PRODUCTO_DP.md`.

### Por qué atacar la etapa 1

B1 baja la gran escala (medias de bloques de 5×5 y 7×7 píxeles) a 3 km. Si recibe la gran escala verdadera del WRF, el B1 lineal llega a ~0.71. Si recibe la del ensamble, se queda en 0.4977. Lo que falta está en la gran escala, no en el detalle fino.

### La red de etapa 1 (`scripts/run_etapa1.py`)

- **Qué predice:** solo la gran escala: bloques 5×5 (grilla 14×7) y 7×7 (grilla 10×5). Promediar 25 o 49 píxeles quita el detalle fino, así que la red aprende una señal más limpia que las redes de 3 km.
- **Entrada:** el GFS en 11 horas, de t−12 a t+6, más las 00 UTC del día.
- **Configuración:** ancho 96, dropout 0.25, weight decay 0.01, 40 épocas, ruido 0.2 en la entrada y 5 semillas.
- **Dónde corrió:** en Kaggle (GPU T4), con `scripts/kaggle_etapa1_profunda.py`. Con el reentreno de B1 tardó 134 min.
- **Cómo se combina:** por variable con la gran escala del ensamble liviano. Los pesos honestos de la red en el bloque 5 son 0.69 (RH), 0.53 (T), 0.51 (U) y 0.61 (V).

Métrica sobre la grilla gruesa:

| Gran escala | Bloque 5×5 | Bloque 7×7 |
|---|---|---|
| Ensamble liviano (la de antes) | 0.6278 | 0.6727 |
| Red de etapa 1 sola | 0.6330 | 0.6763 |
| **Combinación honesta** | **0.6394** (+0.0116; por corte +0.011 / +0.010 / +0.014) | **0.6829** (+0.0102) |

### Efecto en la métrica final

Se reentrenó B1 sobre la gran escala combinada. Así queda cada pieza sola:

| Pieza | Sobre la etapa 1 vieja | Sobre la etapa 1 nueva |
|---|---|---|
| B1 lineal | 0.4977 | 0.5093 |
| Redes r2 ×6 | 0.5057 | 0.5090 |
| Redes r2_b7 ×6 | 0.5062 | 0.5088 |

La mezcla de 4 piezas (base, B1 lineal, r2 y r2_b7, con las 00 UTC aparte) sube **+0.0051** frente a la misma receta con la etapa 1 vieja. Su IC 90 % es [0.0034, 0.0068], y por corte la mejora es +0.0040 / +0.0041 / +0.0072. Frente a final-2 sube +0.0048.

### Envíos de referencia y del día

| Envío | Qué es | CV | Público |
|---|---|---|---|
| final-1 (25 nov) | 23 libre + B1 (lineal, r2 y r2_b7 ×6, iteradas) | 0.5105 | 0.51599 |
| final-2 (25 nov) | liviano + B1, con pesos guardados | 0.5131 | 0.51542 |
| `ens_ultimo_liviano_enc_D` | final-2 + más semillas + B1 lineal temporal + red con nivel de ruido | 0.5139 (+0.0008) | 0.51517 |
| **`ens_etapa1dp_simple` (A')** | liviano + B1 sobre la etapa 1 profunda (producto) | **0.5179** | **0.51938** |
| `ens_23dp` (B') | la misma receta sobre la base 23 libre | 0.5165 (+0.0061 vs final-1) | 0.51937 |

### Lo que no sumó (cierre de la métrica)

- **Búsqueda de 33 configuraciones de la red** (`scripts/etapa1_busqueda.py`, Modal A10): la mejor supera a la elegida por solo +0.0005 a +0.001 en la gran escala (0.6394 contra 0.6384 en la misma evaluación).
- **Combinar la red con otras configuraciones de la búsqueda:** +0.0017 en la gran escala. Con la transferencia observada (+0.0116 en la gran escala dio +0.005 en la final), serían unos +0.0007 en la métrica final, por debajo de la regla de subida.
- **Otras familias para la etapa 1** (`scripts/etapa1_otras.py`), con origen móvil:

  | Familia | Sola (bloque 5) | Al sumarla a la combinación |
  |---|---|---|
  | Ridge sobre PCs del GFS | 0.5439 | −0.0003 |
  | LightGBM por EOF | 0.5001 | −0.0006 |

- **A' + B' en una sola mezcla:** CV 0.5174, −0.0006 frente a A' sola. La correlación de sus errores es 0.996.
- **Último intento D:** +0.0008 de CV y −0.0003 en el público (0.51517 contra 0.51542).

### Qué aprendimos

1. **El cuello de botella era la gran escala, no el detalle fino.** Una red dedicada solo a la gran escala, combinada con la del ensamble, dio el mayor salto desde B1.
2. **Los cambios estructurales se transfieren al público y los chicos no:**
   - A': CV +0.0048 → público +0.0040;
   - B': CV +0.0061 → público +0.0034;
   - D: CV +0.0008 → público −0.0003.
3. **La métrica queda cerrada.** Afinar la red, combinar redes parecidas y otras familias rinden ≤ +0.001 en la final.

### Finales recomendadas para Kaggle

**A'** (`ens_etapa1dp_simple`, el producto) y **B'** (`ens_23dp`).
- Son casi iguales (correlación de errores 0.996), así que elegir las dos da poca cobertura.
- Aun así, las alternativas más distintas (final-1, final-2 y D) están al menos 0.004 por debajo en CV.

## Tabla (estado del registro al 24 nov)

| Modelo | Corte 1 | Corte 2 | Corte 3 | **CV total** | IC 90 % | RMSE RH | RMSE T | RMSE U | RMSE V |
|---|---|---|---|---|---|---|---|---|---|
| ens_stack_00utc | 0.512 | 0.484 | 0.476 | **0.4905** | [0.475, 0.505] | 8.80 | 0.845 | 1.577 | 1.447 |
| ens_stack_robusto | 0.507 | 0.471 | 0.472 | **0.4832** | [0.468, 0.497] | 8.90 | 0.878 | 1.585 | 1.459 |
| ens_stack_todos | 0.507 | 0.472 | 0.472 | **0.4831** | [0.468, 0.497] | 8.89 | 0.879 | 1.586 | 1.459 |
| ens_promedio_diverso | 0.506 | 0.468 | 0.470 | **0.4812** | [0.466, 0.495] | 8.93 | 0.889 | 1.591 | 1.458 |
| unet_optuna_6s | 0.500 | 0.463 | 0.469 | **0.4771** | [0.461, 0.492] | 8.91 | 0.893 | 1.609 | 1.475 |
| unet_opt30_cnn_6s | 0.486 | 0.459 | 0.467 | **0.4702** | [0.456, 0.484] | 9.15 | 0.910 | 1.622 | 1.486 |
| unet_opt31 | 0.489 | 0.462 | 0.460 | **0.4701** | [0.455, 0.485] | 9.12 | 0.901 | 1.623 | 1.497 |
| unet_opt45 | 0.492 | 0.455 | 0.463 | **0.4696** | [0.454, 0.484] | 9.07 | 0.906 | 1.627 | 1.498 |
| gbm_optuna | 0.482 | 0.435 | 0.430 | **0.4482** | [0.433, 0.462] | 9.90 | 0.953 | 1.666 | 1.530 |
| gbm_resid_sin_eof | 0.475 | 0.431 | 0.429 | **0.4444** | [0.429, 0.459] | 9.99 | 0.954 | 1.685 | 1.539 |
| gbm_resid | 0.472 | 0.432 | 0.427 | **0.4434** | [0.428, 0.457] | 10.06 | 0.963 | 1.677 | 1.539 |
| gbm_resid_adv | 0.472 | 0.430 | 0.426 | **0.4422** | [0.427, 0.456] | 10.11 | 0.964 | 1.678 | 1.543 |
| gbm_resid_cercania | 0.472 | 0.423 | 0.426 | **0.4396** | [0.425, 0.454] | 10.15 | 0.973 | 1.687 | 1.544 |
| unet_gru_s0 | 0.454 | 0.421 | 0.430 | **0.4347** | [0.417, 0.451] | 9.80 | 0.970 | 1.727 | 1.587 |
| unet_cnn_s0 | 0.431 | 0.416 | 0.437 | **0.4274** | [0.412, 0.442] | 9.99 | 0.970 | 1.761 | 1.606 |
| mos_full | 0.414 | 0.386 | 0.370 | **0.3902** | [0.376, 0.404] | 10.26 | 1.227 | 1.782 | 1.618 |

- `ens_stack_00utc` es un ensamble general, con pesos ajustados sin las 00 UTC, más un ensamble aparte para las 00 UTC que incluye el GFS interpolado y `init00`.
- Referencias del mismo esquema: GFS interpolado sin corregir −0.118; climatología 0.138.

## Calibración CV contra el público

| Envío | CV | Público | Público − CV |
|---|---|---|---|
| gbm_resid_sin_eof | 0.444 | 0.44995 | +0.006 |
| ens_promedio_diverso v2 | 0.473 | 0.47661 | +0.004 |
| ens_stack_todos v3a | 0.4808 | 0.47859 | −0.002 |
| ens_stack_00utc | 0.4871 | 0.48327 | −0.004 |
| ens_jorge_6s_cnn | 0.4901 | 0.48758 | −0.002 |

## Qué aprendimos (24 nov)

1. **El WRF se reinicia cada día a las 00 UTC desde el GFS.** Un modelo de arranque por píxel (`init00`) más un ensamble aparte para esa hora dieron **+0.006**. A las 00 UTC el error bajó así: T de 0.33 a 0.09, U y V de ~0.20 a ~0.06.
2. **Optuna de la red:** de 0.435 a 0.472 con 3 semillas, y 0.477 con 6. Ganaron la ventana larga, el ConvGRU, el ancho 64 y más regularización. Quedó en el borde del rango, así que viene una v2 con el rango ampliado.
3. **Las semillas y variantes de la misma red ya están saturadas en el ensamble:** aportan entre −0.0001 y +0.0004.
4. **No sumaron:**
   - el Optuna de LightGBM: +0.0001;
   - sol en laderas y eje del valle: −0.0001;
   - corrección del sesgo de RH: empeora con validación en los 3 cortes;
   - pesos por hora o por régimen: −0.0005 a −0.0016;
   - pesos por antigüedad: no ayudan en el corte 3.
5. **El viento es el 62 % de lo que falta.** El error crece con las horas desde el arranque del WRF; el peor momento es las 21 UTC.

## Pendiente (24 nov)

- Jorge prueba `run_align` (memoria desde las 00 UTC) y `eval_weight` (más peso a las horas evaluadas) con las semillas 0–2. Se comparan contra 0.4716.
- Optuna v2 en Kaggle (`--space v2`), priorizando lo que gane.
- Reentrenar los modelos finales con `--save-weights` para el producto.
