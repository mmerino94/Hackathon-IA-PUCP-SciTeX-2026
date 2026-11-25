# Resultados de modelado · v4 (24 nov 2026, 4:30 p. m.)

Métrica: score oficial `1 − ¼ Σ_k RMSE_k / c_k` con los denominadores oficiales del test.

Validación: 3 cortes de origen móvil (cada uno entrena solo con su pasado), solo horas 00, 03, …, 21 UTC.

| Corte | Validación | Entrena con |
|---|---|---|
| 1 | 16–31 may | 18 feb – 15 may |
| 2 | 1–15 jun | 18 feb – 31 may |
| 3 (confirmación, Optuna no lo ve) | 16–30 jun | 18 feb – 15 jun |

**Mejor subido (25 nov):** `ens_brrr`, con CV 0.4934 y público **0.49593** (1.º).

**Mejor interno:** 0.4936, con `unet_brrr` de 6 semillas. Son +0.0002, así que no pasa el umbral y no se sube.

**Umbral para el próximo envío:** CV ≥ 0.4964.

> La tabla de abajo es la del 24 nov (4:30 p. m.); el detalle posterior está en `docs/BITACORA_MODELADO.md`.

## Tabla (estado actual del registro)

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

## Qué aprendimos hoy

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

## Pendiente

- Jorge prueba `run_align` (memoria desde las 00 UTC) y `eval_weight` (más peso a las horas evaluadas) con las semillas 0–2. Se comparan contra 0.4716.
- Optuna v2 en Kaggle (`--space v2`), priorizando lo que gane.
- Reentrenar los modelos finales con `--save-weights` para el producto.
