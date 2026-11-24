# Resultados de modelado · v2 (24 nov 2026, 7:30 a. m.)

Métrica: score oficial `1 − ¼ Σ_k RMSE_k / c_k` con los denominadores oficiales del test.
Validación: 3 cortes de origen móvil (se entrena con todo lo anterior a cada corte), solo horas 00, 03, …, 21 UTC:

| Corte | Validación | Entrena con |
|---|---|---|
| 1 | 16–31 may | 18 feb – 15 may |
| 2 | 1–15 jun | 18 feb – 31 may |
| 3 (confirmación, Optuna no lo ve) | 16–30 jun | 18 feb – 15 jun |

`cv_total` = score sobre los tres cortes juntos (46 días). IC 90 % por bootstrap de días completos.

## Tabla

| Modelo | Corte 1 | Corte 2 | Corte 3 | **CV total** | IC 90 % | RMSE RH | RMSE T | RMSE U | RMSE V |
|---|---|---|---|---|---|---|---|---|---|
| **ens_stack_todos** | 0.497 | 0.463 | 0.462 | **0.473** | [0.458, 0.488] | 9.15 | 0.898 | 1.612 | 1.479 |
| **ens_promedio_diverso** | 0.496 | 0.460 | 0.465 | **0.473** | [0.458, 0.488] | 9.15 | 0.894 | 1.617 | 1.481 |
| **ens_stack_robusto** | 0.497 | 0.460 | 0.463 | **0.473** | [0.458, 0.488] | 9.18 | 0.895 | 1.615 | 1.479 |
| gbm_resid_sin_eof | 0.475 | 0.431 | 0.429 | 0.444 | [0.429, 0.459] | 9.99 | 0.954 | 1.685 | 1.539 |
| gbm_resid | 0.472 | 0.432 | 0.427 | 0.443 | [0.428, 0.457] | 10.06 | 0.963 | 1.677 | 1.539 |
| gbm_resid_adv | 0.473 | 0.430 | 0.426 | 0.442 | [0.427, 0.456] | 10.11 | 0.964 | 1.678 | 1.543 |
| gbm_resid_cercania | 0.472 | 0.423 | 0.426 | 0.440 | [0.425, 0.454] | 10.15 | 0.973 | 1.687 | 1.544 |
| unet_gru_s0 | 0.454 | 0.421 | 0.430 | 0.435 | [0.417, 0.451] | **9.80** | 0.970 | 1.727 | 1.587 |
| unet_cnn_s0 | 0.431 | 0.416 | 0.437 | 0.427 | [0.412, 0.442] | 9.99 | 0.970 | 1.761 | 1.606 |
| mos_full | 0.414 | 0.386 | 0.370 | 0.390 | [0.376, 0.404] | 10.26 | 1.227 | 1.782 | 1.618 |
| mos_basic | 0.381 | 0.354 | 0.345 | 0.360 | [0.345, 0.374] | 11.14 | 1.286 | 1.847 | 1.689 |
| sesgo_pixel_hora | 0.340 | 0.316 | 0.317 | 0.323 | [0.300, 0.347] | 13.59 | 1.275 | 1.924 | 1.742 |

Referencias del mismo esquema:
- GFS interpolado sin corregir: −0.118.
- Climatología: 0.138. En validación no es 0 porque los denominadores son los del test.

## Pruebas estadísticas contra el mejor modelo individual (gbm_resid_sin_eof)

| Modelo | Diferencia | IC 90 % de la diferencia | Diebold‑Mariano p |
|---|---|---|---|
| ens_stack_todos | +0.029 | [+0.026, +0.032] | < 0.001 |
| ens_promedio_diverso | +0.029 | [+0.025, +0.033] | < 0.001 |
| ens_stack_robusto | +0.029 | [+0.026, +0.032] | < 0.001 |
| gbm_resid (con EOF) | −0.001 | [−0.004, +0.002] | 0.65 (empate) |
| unet_gru_s0 | −0.010 | [−0.017, −0.003] | 0.08 |
| unet_cnn_s0 | −0.017 | [−0.025, −0.009] | 0.009 |

## Qué aprendimos

1. **Los ensambles ganan con claridad (+0.029).** LightGBM y las redes son complementarios. LightGBM es mejor en T, U y V; las redes son mejores en RH y en el corte 3, el más parecido al test.
2. **Los kernels del relieve importan.** En LightGBM, el Laplaciano (curvatura) y el TPI de 36 km están entre las 3 features más usadas para T.
3. **Quitar las EOF no cuesta nada y es más seguro.** La EOF2 es el modo estacional que separa train de test (validación adversarial con AUC = 0.996). Sin ella el score se mantiene (0.444 vs. 0.443) y el modelo extrapola con menos riesgo.
4. **La memoria temporal ayuda.** El ConvGRU con 24 h de historia supera al codificador CNN (+0.007) y tiene el mejor RMSE en RH.
5. **Los pesos adversariales y por cercanía no mejoran la validación.** Se mantienen solo como cobertura.

## Pendiente (en Kaggle)

- Optuna de la red (T4): mejor configuración con 3 semillas.
- Optuna de LightGBM (CPU): mejores parámetros reentrenados con más datos.
- Con esos resultados se arma el ensamble final (v3).
