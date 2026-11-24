# Resultados de modelado · v3a (24 nov 2026, 9:30 a. m.)

Métrica: score oficial `1 − ¼ Σ_k RMSE_k / c_k` con los denominadores oficiales del test.

Validación: 3 cortes de origen móvil (se entrena con todo lo anterior a cada corte), solo horas 00, 03, …, 21 UTC.

| Corte | Validación | Entrena con |
|---|---|---|
| 1 | 16–31 may | 18 feb – 15 may |
| 2 | 1–15 jun | 18 feb – 31 may |
| 3 (confirmación, Optuna no lo ve) | 16–30 jun | 18 feb – 15 jun |

`cv_total` es el score sobre los tres cortes juntos (46 días). El IC 90 % se calcula por bootstrap de días completos.

**Mejor actual: `ens_stack_todos` v3a, CV 0.4808, público 0.47859.**

## Tabla

| Modelo | Corte 1 | Corte 2 | Corte 3 | **CV total** | IC 90 % | RMSE RH | RMSE T | RMSE U | RMSE V |
|---|---|---|---|---|---|---|---|---|---|
| **ens_stack_todos** (v3a, subido) | 0.506 | 0.468 | 0.469 | **0.481** | [0.465, 0.495] | 8.88 | 0.887 | 1.600 | 1.461 |
| ens_stack_robusto | 0.507 | 0.467 | 0.470 | 0.481 | [0.465, 0.495] | 8.88 | 0.886 | 1.600 | 1.461 |
| ens_promedio_diverso (gbm_sin_eof + unet_optuna + unet_cnn) | 0.501 | 0.464 | 0.470 | 0.478 | [0.463, 0.492] | 9.00 | 0.886 | 1.610 | 1.470 |
| *ens_promedio_diverso v2 (subido antes)* | 0.496 | 0.460 | 0.465 | 0.473 | [0.458, 0.488] | 9.15 | 0.894 | 1.617 | 1.481 |
| **unet_optuna** (3 semillas) | 0.494 | 0.458 | 0.463 | **0.472** | [0.456, 0.487] | 8.93 | 0.905 | 1.633 | 1.489 |
| gbm_resid_sin_eof | 0.475 | 0.431 | 0.429 | 0.444 | [0.429, 0.459] | 9.99 | 0.954 | 1.685 | 1.539 |
| gbm_resid | 0.472 | 0.432 | 0.427 | 0.443 | [0.428, 0.457] | 10.06 | 0.963 | 1.677 | 1.539 |
| gbm_resid_adv | 0.473 | 0.430 | 0.426 | 0.442 | [0.427, 0.456] | 10.11 | 0.964 | 1.678 | 1.543 |
| gbm_resid_cercania | 0.472 | 0.423 | 0.426 | 0.440 | [0.425, 0.454] | 10.15 | 0.973 | 1.687 | 1.544 |
| unet_gru_s0 | 0.454 | 0.421 | 0.430 | 0.435 | [0.417, 0.451] | 9.80 | 0.970 | 1.727 | 1.587 |
| unet_cnn_s0 | 0.431 | 0.416 | 0.437 | 0.427 | [0.412, 0.442] | 9.99 | 0.970 | 1.761 | 1.606 |
| mos_full | 0.414 | 0.386 | 0.370 | 0.390 | [0.376, 0.404] | 10.26 | 1.227 | 1.782 | 1.618 |
| mos_basic | 0.381 | 0.354 | 0.345 | 0.360 | [0.345, 0.374] | 11.14 | 1.286 | 1.847 | 1.689 |
| sesgo_pixel_hora | 0.340 | 0.316 | 0.317 | 0.323 | [0.300, 0.347] | 13.59 | 1.275 | 1.924 | 1.742 |

Referencias del mismo esquema:
- GFS interpolado sin corregir: −0.118.
- Climatología: 0.138. En validación no es 0 porque los denominadores son los del test.

## Pruebas estadísticas

**v3a contra el ensamble v2 ya subido:**
- Diferencia: +0.0075, con IC 90 % [+0.006, +0.009].
- Probabilidad de que supere al v2: 1.00. Diebold‑Mariano: p < 0.001.
- Diferencia por corte: +0.010, +0.009 y +0.004.
- Cumple la regla de decisión y se subió.

**Contra el mejor modelo individual (unet_optuna):**

| Modelo | Diferencia | IC 90 % de la diferencia | Diebold‑Mariano p |
|---|---|---|---|
| ens_stack_todos | +0.009 | [+0.007, +0.012] | < 0.001 |
| ens_stack_robusto | +0.009 | [+0.007, +0.012] | < 0.001 |
| ens_promedio_diverso | +0.006 | [+0.003, +0.009] | 0.005 |
| gbm_resid_sin_eof | −0.027 | [−0.032, −0.022] | < 0.001 |
| unet_gru_s0 | −0.037 | [−0.042, −0.032] | < 0.001 |

## Pesos del stacking v3a (RH, T, U, V)

| Modelo | RH | T | U | V |
|---|---|---|---|---|
| unet_optuna | 0.63 | 0.39 | 0.38 | 0.43 |
| gbm_resid_sin_eof | 0.00 | 0.30 | 0.15 | 0.19 |
| mos_full | 0.15 | 0.00 | 0.06 | 0.14 |
| unet_cnn_s0 | 0.13 | 0.20 | 0.12 | 0.12 |
| unet_gru_s0 | 0.07 | 0.12 | 0.14 | 0.12 |
| gbm_resid + gbm_resid_adv | 0.02 | 0.00 | 0.15 | 0.01 |

## Calibración CV contra el público

| Envío | CV | Público | Público − CV |
|---|---|---|---|
| gbm_resid_sin_eof | 0.444 | 0.44995 | +0.006 |
| ens_promedio_diverso v2 | 0.473 | 0.47661 | +0.004 |
| ens_stack_todos v3a | 0.4808 | 0.47859 | −0.002 |

La CV ordena bien los modelos. Diferencias menores a ~0.01 no se resuelven en el público, que usa ~10 días.

## Qué aprendimos

1. **Optuna en la red fue el salto más grande del día: de 0.435 a 0.472.** Ayudaron:
   - la ventana larga (GFS desde t−12 h);
   - el ancho 64;
   - más regularización (dropout ~0.17 y ruido de entrada ~0.10);
   - promediar 3 semillas.

   La configuración está en `experiments/optuna/unet_best.json`.
2. **El ensamble sigue sumando (+0.009 sobre la mejor red).** La red domina RH. LightGBM sigue aportando en T, U y V.
3. **Los kernels del relieve importan.** En LightGBM, el Laplaciano (curvatura) y el TPI de 36 km están entre las 3 features más usadas para T.
4. **Quitar las EOF no cuesta nada y es más seguro.** La EOF2 es el modo estacional que separa train de test (validación adversarial con AUC = 0.996).
5. **Los pesos adversariales y por cercanía no mejoran la validación.** Se mantienen solo como cobertura.

## Pendiente

- Optuna de LightGBM (CPU de Kaggle): mejores parámetros reentrenados con más datos. Con eso se arma el ensamble final del día.
