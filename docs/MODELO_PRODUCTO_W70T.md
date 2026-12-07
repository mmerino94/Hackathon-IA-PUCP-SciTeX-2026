# Modelo del producto: W70T sin B' + 0.6 %RH

**Submission final:** `ens_W70T_sinBp_RH060.csv` · **público 0.52739** · **CV honesto 0.52583** (cortes 0.5410 / 0.5212 / 0.5154).

Reemplaza a A' (`docs/MODELO_PRODUCTO_DP.md`, público 0.51938). Es una de las dos submissions finales: el producto usa sus pesos, como pide la regla del 25 nov. Todo se arma con pesos guardados y con los datos oficiales del train; no se reentrena nada.

## Uso en la app

```python
from hackathon.w70t import ModeloW70T

modelo = ModeloW70T("artifacts/producto_w70t/modelo_w70t")   # se carga una vez
r = modelo.predecir(X, tiempos)         # X (n, 17, 13, 4) GFS crudo; tiempos UTC, horarios y crecientes
r["Y"]        # (m, 2450, 4): RH %, T K, U m/s, V m/s a 3 km; píxel p = fila·35 + columna, igual que en Kaggle
r["tiempos"]  # las m horas predichas: las de X a las 00, 03, …, 21 UTC
```

- **Base liviano:** `predecir` llama al motor de la app (`motor/` y `motor/redes/`). Si la app ya calculó el campo del motor, se pasa con `base=Yb`, con forma (n, 2450, 4) y en las mismas horas de X.
- **En `app/qasa/pronostico.py`:** `pronosticar()` cambia `combinar(...)` por `ModeloW70T(...).predecir(X, times)["Y"]`.
  - Las horas de salida son solo las de cada 3 h (ver «Horas» abajo).
- **SENAMHI:** `motor/senamhi.json` de `main` se ajustó con el motor de A'. Hay que reajustarlo con este modelo (`scripts/ajustar_senamhi.py`, en `main`) y actualizar las cifras de validación del reporte.
- **Heladas:** `app/qasa/heladas.py` debe leer `calibracion_tmin_w70t.json` (incluida en la carpeta de pesos) en vez de `motor/calibracion_tmin.json`. Usa las mismas horas, 03–12 UTC, así que no cambia nada más.

### Horas

- **Solo cada 3 h:** el modelo predice a las 00, 03, …, 21 UTC, las horas que evalúa Kaggle. Los mapas por hora y los pesos de mezcla solo existen para ellas.
- **El GFS sí entra completo:** las horas intermedias del GFS se usan como contexto.
- **Historia:** X debe traer al menos **24 h antes** de la primera hora que importa y, si se puede, **6 h después** de la última. La etapa 1 mira 12 h atrás y 6 h adelante, y la 00 UTC del día; el motor mira 24 h atrás. `pronostico.py` ya pide 30 h de historia.
  - Las horas del borde sin historia salen distintas. Es el mismo relleno que se usó en el entrenamiento.
- **Fechas:** las horas no pueden caer dentro del train oficial (18 feb – 30 jun 2024), porque el contexto es «train oficial + horas nuevas».

### Requisitos

- **Código del repo:** `src/hackathon/` y tres módulos de `scripts/` que el modelo importa: `etapa1_fisica.py`, `run_etapa1.py` y `run_b1.py`.
- **Datos oficiales:** `data/train.npz`, `data/test.npz` y `data/static.npz`. Dan las normalizaciones y las climatologías, igual que en el entrenamiento.
- **Motor:** `motor/` y `motor/redes/`, los mismos de antes.
- **Pesos:** en el Drive del equipo; no van en git.
  - `modelo_w70t/` (722 MB) va en `artifacts/producto_w70t/modelo_w70t/`.
  - `motor_redes/` (322 MB, las 4 U-Net de la base, las mismas de antes) va en `motor/redes/`.
- **Recursos:**
  - Torch en CPU basta.
  - Al cargar, las piezas lineales se reajustan con la verdad del train en ~1 min. Esto evita guardar ~1.5 GB de coeficientes.
  - Una ventana de 10 días tarda **~9 min con 8 CPU** (medido en Modal), así que conviene correrlo como tarea programada cada 6 h, cuando sale el GFS, y que la app lea el resultado guardado.
  - En Modal corrió con 32 GB de RAM. El mínimo no se midió.

## Cadena

Cada mitad es una mezcla convexa por variable, con 00 UTC aparte.

1. **Base liviano:** el motor de la app produce el campo de 3 km `Yb`.
2. **Gran escala de A' (mixdp):** `(1 − α)·gruesa(Yb) + α·red de A'`, con `etapa1_dp` de 5 semillas, en bloques de 15 y 21 km. Usa los mismos pesos que A'.
3. **Etapa 1 con canales físicos:** cuatro redes de 8 semillas cada una, que se combinan con mixdp como `mixfis* = mixdp + α·(red − mixdp)`.
   - `fisz` y `fiszm` usan estandarización global y van a la mitad A'''.
   - `fisb` y `fisbm` usan estandarización por celda y hora y van a la mitad A5.
4. **U-Net de B1:** 6 semillas por bloque sobre cada `mixfis*`. Las U-Net `b1fzn` y `b1fbn` también reciben las bandas de altura de `fiszm` y `fisbm`.
5. **Piezas lineales:**
   - B1 lineal y temporal (t − 3, t, t + 3) sobre cada `mixfis*`.
   - B1 lineal de bandas y secuencial (bandas + contraste de valle), con las bandas combinadas de la base y de las redes `fiszv` / `fisbv` (8 semillas cada una).
6. **Mitades:**
   - A''' usa el B1 lineal global.
   - A5 usa el B1 lineal por hora y antigüedad.
   - Cada una tiene 11 piezas.
7. **Salida:**
   - `W70 = 0.7·A''' + 0.3·A5`.
   - Se resta el sesgo de T por hora (W70T).
   - Se suma 0.6 a RH y se recorta a [0, 100].

No lleva las piezas B' (base 23 libre), que no tienen pesos. Eso cuesta −0.0001 en el CV y en el público: 0.52739 frente a 0.52749.

## Archivos (`modelo_w70t/`)

| Carpeta / archivo | Contenido |
|---|---|
| `w70t_parametros.json` | Lo que depende del OOF: α de las grandes escalas, pesos de las bandas combinadas, pesos de mezcla de cada mitad, 0.7, sesgo de T por hora y + 0.6 |
| `etapa1_dp/` | Red de A' (5 semillas) y su normalización |
| `etapa1_fis/` | `fisz`, `fiszm`, `fisb`, `fisbm` (8 semillas cada una), `fiszva`/`fiszvb` y `fisbva`/`fisbvb` (4 + 4 semillas) |
| `b1/` | 16 carpetas `b1f{z,zn,b,bn}_r2{,_b7}{,_s345}` con 3 semillas cada una (48 U-Net) |
| `calibracion_tmin_w70t.json` | Calibración de helada recalculada con el OOF honesto de este modelo |

Scripts:
- `scripts/exportar_w70t.py` arma la carpeta desde la cadena que hizo la submission.
- `scripts/verificar_w70t.py` comprueba el paquete.
- Los dos corren en Modal: `scripts/modal_b1.py` y `scripts/modal_w70t.py`.

## Verificación (`scripts/verificar_w70t.py`, 2 dic)

Rearma el test **solo desde los pesos**, con la misma función que usará la app, y lo compara etapa por etapa con lo que entró en la submission.

| Etapa | Diferencia máxima | Diferencia media |
|---|---|---|
| Base liviano del motor | 6e-5 | 4e-7 |
| Gran escala mixdp | 6e-5 | 3e-6 |
| Gran escalas `mixfis*` | 2e-3 | 1e-4 |
| U-Net de B1 (cada pieza) | 0.03 (RH %) | 1e-3 |
| Mitades A''' / A5 | 0.010 | 3e-4 |
| **Modelo final contra `ens_W70T_sinBp_RH060.csv`** | **RH 0.008 %, T/U/V 0.002** | **RH 8e-4, T 1e-4** |

- **De dónde salen las diferencias:** las redes se corrieron en GPU para la submission y aquí en CPU. Son del orden de 1e-4 del error del modelo y no mueven la métrica.
- **Tolerancia para la app:** 0.01 en RH y 0.003 en T, U y V.
- **Prueba de ventana:** se le dieron solo 10 días de GFS, como en la app, con la base calculada por el motor dentro de la ventana. Las 68 horas interiores salieron **idénticas** a las del test completo (diferencia 0). El modelo no depende de qué otras horas lleguen.

## Helada (`calibracion_tmin_w70t.json`)

Se recalibró con el OOF honesto del modelo:

```
scripts/calibrar_heladas.py --oof oof_honesto_w70t.npy --salida artifacts/producto/calibracion_tmin_w70t.json
```

| Zona | Error de la mínima (°C) | BSS 0 °C | Con A' (error / BSS) |
|---|---|---|---|
| 3,500–4,000 m | 1.10 | 0.30 | 1.108 / 0.326 |
| 4,000–4,500 m | 1.01 | 0.36 | 1.016 / 0.387 |
| > 4,500 m | 0.94 | 0.54 | 0.980 / 0.533 |

A −3 °C, la zona sobre 4,500 m tiene BSS 0.57.

## Entrenamiento reproducible

`train/submission_notebook.ipynb` entrena este modelo desde cero con la data oficial y escribe su `submission.csv`.

- **Pasos:** llama a los scripts de `scripts/`.
  - El ensamblado final es `scripts/armar_w70t.py`, que reproduce la submission con diferencia 0.000 sobre los artefactos originales.
  - La base liviano sale de `scripts/base_liviano.py`.
- **Tiempo:** ~10 h en una A10.
- **Ejecución en Modal:** `scripts/modal_notebook.py --modo completo`; con `--modo prueba` hace 1 época y 1 semilla para revisar la cadena (31 min).
- **Regeneración:** el notebook se regenera con `scripts/crear_notebook.py`.
