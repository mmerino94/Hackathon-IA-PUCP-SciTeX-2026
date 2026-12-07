# Modelo del producto con etapa 1 profunda (A')

**Submission:** `ens_etapa1dp_simple.csv` · **público 0.51938** · **CV honesto 0.5179** (0.5369 / 0.5123 / 0.5046).
Reemplaza a final-2 (CV 0.5131, público 0.51542). Todo se arma con pesos guardados (regla 3).

## Qué cambia respecto de final-2

Solo la etapa 1 (la gran escala que recibe B1) y las redes B1. La base liviano (motor + `motor/redes`) y el B1 lineal (`b1_lineal_final.npz`, en la app `motor/b1/lineal.npz`) son **los mismos** de final-2.

1. **Base liviano** → campo de 3 km `Yb`. Igual que en final-2.
2. **Red de etapa 1** (`src/hackathon/etapa1_red.py`, clase `Red`; la usan la app y el entrenamiento): predice solo la gran escala (bloques 5×5 → 14×7 y 7×7 → 10×5) desde el GFS. Promedia 5 semillas.
   - Inferencia: `hackathon.etapa1_red.predecir_pesos(X, tiempos, carpeta, "dp")`.
     - `X`: GFS crudo `(n, 17, 13, 4)` en orden temporal.
     - `tiempos`: índice horario.
   - Necesita la serie con **12 h antes y 6 h después** de cada hora a predecir, y la hora 00 UTC del día. Si falta alguna, usa la más cercana, igual que en el entrenamiento.
   - Entrenamiento: `scripts/run_etapa1.py`, con `--cfg '{"width": 96, "dropout": 0.25, "wd": 0.01, "epochs": 40, "ruido_x": 0.2}'` y semillas 0–4. Corrió en Kaggle (GPU T4) con `scripts/kaggle_etapa1_profunda.py`.
3. **Gran escala combinada** ("mixdp"), por bloque y variable:
   `mix = w_base · gruesa(Yb) + w_red · red`, con los pesos de `etapa1_mixdp_pesos.json` (`b5` y `b7`; RH, T, U, V). RH se recorta a [0, 100]. Los pesos salen de `scripts/etapa1_combinar.py --nombre mixdp --piezas etapa1_final_liviano_enc etapa1_dp`.
4. **B1 lineal:** `b1_lineal_final.npz` aplicado a `mix` (bloque 5). Es el mismo archivo y la misma fórmula de final-2.
5. **12 redes B1**, con el mismo código de final-2 (`B1Net`, `run_b1.Datos`, `run_b1.predecir`), pero con estos pesos y con `mix` como entrada:
   - `dp_r2` = promedio de `b1_gfs_r2_kaggle_pesos/pesos_s0-2.pt` + `b1_gfs_r2_s345_kaggle_pesos/pesos_s3-5.pt` (bloque 5);
   - `dp_r2_b7` = ídem con `..._b7_...` (bloque 7).
6. **Mezcla final:** `pesos_final_dp.json`, con piezas `base`, `b1_lineal`, `dp_r2`, `dp_r2_b7`, grupos `00utc` y `resto`, y pesos por variable **sin redondear** que suman 1. En la app es `motor/b1/mezcla.json`.

## Archivos

Los pesos no van en git. Están en la carpeta `modelo_dp` del Drive del equipo, que replica estas rutas.

| Archivo | Ruta en el repo |
|---|---|
| Pesos de la etapa 1: `etapa1_dp_pesos_s0-4.pt` y `etapa1_dp_normalizacion.npz` | `artifacts/models/etapa1_dp/` |
| Redes B1: `b1_gfs_r2_kaggle_pesos/`, `_s345`, `_b7` y `_b7_s345` | `artifacts/models/<misma carpeta>/` |
| `etapa1_mixdp_pesos.json`, `pesos_final_dp.json` | `artifacts/b1/` |
| Calibración de helada `calibracion_tmin_dp.json` | `artifacts/producto/`; en la app, `motor/calibracion_tmin.json` |

`b1_lineal_final.npz` se regenera exacto con `scripts/b1_final.py sub`.

## Verificación

`python scripts/b1_final_dp.py` rearma el test **solo desde los pesos** (CPU) y lo compara con lo usado en la submission:

| Pieza | Diferencia máxima | Diferencia media |
|---|---|---|
| Red de etapa 1 | 9e-5 | 2e-6 |
| Gran escala combinada | 6e-5 | 4e-6 |
| Redes B1 | 3e-4 | 3e-5 |
| **Submission completa vs `ens_etapa1dp_simple.csv`** | **0.001** (redondeo a 3 decimales) | **2e-5** |

Al pasar la red a `src/hackathon/etapa1_red.py` se volvió a correr (26 nov). La submission, la mezcla, el OOF honesto y la normalización salieron **idénticos byte a byte**. Corre en ~35 s en CPU (Mac M2).

Para comparar la app fila por fila, usa una tolerancia de ~0.002. Las diferencias entre GPU y CPU son de ese orden.

## Helada (`calibracion_tmin_dp.json`, recalibrada con el OOF honesto de A')

`scripts/calibrar_heladas.py --oof artifacts/b1/oof_honesto_final_dp.npy --salida artifacts/producto/calibracion_tmin_dp.json`. El error de la mínima nocturna y el BSS a 0 °C son similares a los de final-2 y mucho mejores que los de la calibración sin B1:

| Zona | Error de la mínima (°C) | BSS 0 °C |
|---|---|---|
| 3,500–4,000 m | 1.108 | 0.326 |
| 4,000–4,500 m | 1.016 | 0.387 |
| > 4,500 m | 0.980 | 0.533 |
