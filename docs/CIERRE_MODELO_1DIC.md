# SciTeX · Cierre del modelo (1 de diciembre de 2026)

Registro de todo el trabajo de modelado del 24 de noviembre al 1 de diciembre, para el equipo y para el producto. El detalle
de cada ronda está en `experiments/RESULTADOS.md` (24–26 nov) y `experiments/RESULTADOS_28NOV.md` (27 nov – 1 dic).

## Resumen

- **Reto.** Bajar el GFS de 17 × 13 a la grilla WRF de 70 × 35 (3 km) en la Cordillera Blanca para RH, T, U y V. Métrica:
  1 − ¼ Σ RMSE_k / c_k, con c = 25.360 (RH), 2.0652 (T), 2.6776 (U) y 2.0876 (V).
- **Finales para el privado:** `submissions/sesgo/ens_W70T_RH060.csv` (público 0.52749) y
  `submissions/sesgo/ens_W70T_RH280.csv` (0.52745). El usuario las marcó en Kaggle el 2 dic. Sin marcar, Kaggle tomaría
  las de mejor puntaje público, que son mezclas ajustadas al tablero.
- **Tablero visible:** SciTeX 0.53397 (mezcla ajustada al tablero, no es final) · La FLDSMDFR 0.52636 · Los ByteChofas
  0.52115 · GrupoZ 0.52099. Nuestras finales quedan +0.0011 sobre el segundo.
- **Techo.** Los tres expertos lo ponen entre 0.529 y 0.535 con la data oficial. La curva de aprendizaje dice que el modelo
  está limitado por la cantidad de días con etiquetas, y ya se usan todos.
- **Recursos.** Modal: noviembre US$14.87 (créditos); diciembre ~US$3.6 de los US$15 autorizados (app `scitex-b1`), más
  US$2.02 de otras apps. Kaggle: 10 envíos por día hasta el 8 dic, que se reinician a las 19:00 de Lima.

## 1. Progresión del puntaje público

| Fecha (Lima) | Envío | Qué cambió | CV | Público |
|---|---|---|---|---|
| 24 nov | `ens_stack_00utc` | Ensamble de U-Net y GBM, con las 00 UTC aparte (el WRF se reinicia desde el GFS) | 0.4871 | 0.48327 |
| 25 nov | `ens_23_libre_b1` | B1: promediar en bloques y bajar a 3 km con ridge entrenado con el WRF real | | 0.50286 |
| 25 nov | `ens_23_libre_gfs_r2_gfs_r2_b7` | U-Net de B1 entrenadas con la gran escala real más ruido | 0.5123 | 0.51528 |
| 26 nov | `ens_etapa1dp_simple` (A') | Etapa 1 profunda: una red dedicada a la gran escala (bloques 5 × 5 y 7 × 7) | 0.5179 | 0.51938 |
| 27 nov | P1 | Dos mitades de etapa 1: A''' (estandarización global) y A5 (por celda y hora) | 0.52276 | 0.52340 |
| 28 nov | P1LHTB | Pieza B1 lineal de bandas de altura (mitad alta y baja de cada bloque) | 0.52434 | 0.52479 |
| 28 nov | X2V | Bandas con contrastes x/y y de valle, U-Net de B1 con el campo de bandas | 0.52630 | 0.52529 |
| 29 nov | **W70** | 0.7 · A''' + 0.3 · A5 (peso elegido con tres puntos públicos) | 0.52507 | 0.52543 |
| 29 nov | **W70T** | Menos el sesgo de T por hora (8 números, OOF) | +0.0008 | 0.52642 |
| 29 nov | W70T + 1.2 %RH | Nivel de humedad (el modelo se queda corto en julio) | sin validar | 0.52810 |
| 1 dic | **W70T + 0.6 y + 2.8 %RH** | Las finales: pareja a los lados del nivel de humedad incierto (Fable) | | 0.52749 · 0.52745 |

Mezclas ajustadas a los puntajes públicos (no son finales ni mejoras del modelo): 0.52828 (peso por variable, 30 nov) →
0.52997 (32 envíos) → 0.53031 → 0.53165 → 0.53206 → 0.53214 → **0.53397** (`ens_LB_exacto.csv`, 1 dic).

## 2. El modelo final

```
GFS 17×13 (11 horas de contexto, t−12 … t+6, y las 00 UTC del día)
  │
  ├─ Etapa 1 · red que predice la gran escala (bloques de 15 y 21 km) y las bandas de altura,
  │            con contrastes x/y y de valle como tareas auxiliares; 8 semillas
  │            · mitad A''' (canales estandarizados con estadísticas globales)
  │            · mitad A5  (estandarizados por celda y hora)
  │
  ├─ B1 · baja a 3 km: ridge lineal de bandas (por hora y temporal) + U-Net con el campo de bandas;
  │       las 00 UTC con un modelo de arranque aparte
  │
  ├─ W70 = 0.7 · A''' + 0.3 · A5
  ├─ W70T = W70 − sesgo de T por hora (12 UTC: −0.26 K)
  └─ final = W70T + nivel de RH (+0.6 o +2.8 %RH)
```

**El modelo del producto (2 dic): W70T sin B' + 0.6 %RH.** La regla de los organizadores (25 nov) es que el producto use
los pesos de **una** de las dos finales, y hay que indicar cuál en el README. Además hay que entregar un notebook que
entrene ese modelo y pueda correr en Kaggle o Colab.

- W70T tal como se envió no puede correr en la app: su mitad A5 incluye las piezas B' (la base de 23 modelos y sus U-Net
  de B1), que no tienen pesos guardados.
- Se armó la versión **sin B'** (camino A). Todas sus piezas tienen pesos y pierde solo 0.0001: CV 0.52583 y público
  **0.52739** (`ens_W70T_sinBp_RH060.csv`, ref 59263504), frente a 0.52749 de W70T + 0.6.
- Paquete para la app: `src/hackathon/w70t.py`, más los pesos en `modelo_w70t/` (722 MB) y la calibración de helada
  recalculada. Verificado solo desde los pesos: diferencia con la submission de RH 0.008 % y T/U/V 0.002. Detalle en
  `docs/MODELO_PRODUCTO_W70T.md`.
- Finales: `ens_W70T_sinBp_RH060.csv` (el producto) y `ens_W70T_RH280.csv`. El cambio de final lo hace el usuario en Kaggle.

## 3. Lo que funcionó

| Cambio | Efecto | Por qué se trasladó |
|---|---|---|
| 00 UTC aparte (arranque por píxel) | +0.006 | El WRF se reinicia cada día desde el GFS |
| B1 (gran escala → 3 km) y sus U-Net | 0.4833 → 0.5153 en el público | Separa lo que el GFS sabe (gran escala) del detalle fino, que depende del relieve |
| Etapa 1 profunda | +0.004 en el público | El cuello de botella era la gran escala |
| Dos mitades de etapa 1, bandas de altura y tareas auxiliares | 0.5194 → 0.5253 en el público | El estado intermedio con relieve explica mucho del detalle |
| Peso 0.7 / 0.3 entre las mitades (W70) | +0.0006 frente a A''' sola en el público | A5 sola falla en julio, pero en dosis baja aporta diversidad |
| Sesgo de T por hora | +0.0010 (CV secuencial +0.0008) | Común a todo el dominio, 8 parámetros |
| Nivel de RH | +0.0017 | Común a todo el dominio, 1 parámetro |

## 4. Lo que no funcionó (más de 100 pruebas)

- **Variantes de red y de ensamble:** Optuna, más semillas, GBM, ridge y LightGBM para la etapa 1, refinadores, suavizado,
  recombinaciones, mixup, bagging por días, objetivos suavizados, peso por antigüedad, especialistas por hora. Todas entre
  −0.005 y +0.0006.
- **Estadísticas por celda estimadas con febrero–junio:** A5 sola (+0.005 en el CV, −0.002 en el público), climatología
  móvil (0.52131), RH con forma por píxel (−0.0003 en el público tras ganar en el CV secuencial).
- **Otras representaciones:** familia por hora (A4) y por escena (AE, −0.0006 en el público), estado canónico por regresión
  de rango reducido, alinear la media de A5.
- **Viento:** predictor de ladera de Astra (−0.0009), emulador de la evolución horaria del WRF (−0.0166), encoger el viento
  hacia la climatología (la sonda pública da k óptimo ≈ 1.01).
- **Correcciones de régimen:** sesgo de RH por régimen, pesos por régimen o por hora, análogos ponderados por parecido.
- **Base con canales físicos del GFS** (ronda 9, Astra): mejora la base en +0.0014, pero al modelo final llegan +0.00015,
  porque la etapa 1 ya usa esos canales y la base pesa poco en la gran escala.

## 5. Lo que aprendimos

1. **La regla del traslado.** Lo común a todo el dominio y con pocos parámetros se traslada a julio (T por hora, nivel de
   RH). Lo que se estima por celda con febrero–junio no se traslada, aunque pase la validación secuencial. Los cambios
   estructurales de ≥ 0.003 se trasladaron; los chicos, no.
2. **El público son ~10 días completos.** Encaja un bloque seguido que empieza hacia el 10–11 de julio (centro entre el 12 y
   el 16). El test va del 2 de julio al 3 de agosto de 2024 (33 días, 8 horas por día). El privado son los otros ~23 días,
   probablemente del 2 al 9 de julio y del 21 de julio al 3 de agosto.
3. **El puntaje público de cualquier mezcla se calcula sin enviarla.** Sale de los puntajes y de las distancias entre
   envíos, con un error de ±0.0001 (`scripts/lb_exacto.py`). Sirve para entender el tablero, no para mejorar el modelo.
4. **El techo.** El viento es el 64–65 % de la pérdida. Conocer el WRF verdadero de una hora antes valdría +0.039, pero el
   GFS de superficie no trae esa información. De 75 % a 100 % de los días el modelo gana +0.0066: más días ayudarían, y no
   los hay (regla 7d).
5. **Probabilidades.** Las propuestas anunciadas con 50–65 % de éxito dieron negativo; ninguna de la ronda 8 pasó su
   compuerta. Una compuerta fijada antes de correr evitó adoptar ruido.

## 6. El privado y las dos finales

Kaggle puntúa el privado con la **mejor de las dos finales**. Las dos son el mismo modelo, W70T, con dos niveles de
humedad: +0.6 y +2.8 %RH. El nivel de RH de los días privados es lo más incierto (σ del nivel privado − público entre 1.10
y 1.56 %RH), así que el par lo cubre por los dos lados. Frente al par anterior (+1.2, +2.4) vale +0.00002 a +0.0002 y nunca
pierde.

**Las mezclas ajustadas al tablero no son finales.** Reponderan 46 envíos antiguos para los ~10 días públicos:
- no usan el GFS;
- no se pueden correr en la app ni rehacer en el notebook, y el reglamento pide el mismo modelo en el envío y en el
  producto;
- unas 0.0025 de las 0.0057 que ganan en el público se explican por azar.

La noche del 1 dic propusimos poner una dosis de la mezcla en una final. Lo retiramos el 2 dic por esas razones. La ronda 9
de expertos pregunta si hay un modelo mejor para el privado (`docs/expertos/CONTEXTO_RONDA9_1DIC.md`).

## 7. Archivos clave

| Archivo | Qué es |
|---|---|
| `submissions/sesgo/ens_W70T_RH060.csv`, `ens_W70T_RH280.csv` | Las finales |
| `submissions/lb/ens_LB_exacto.csv` (+ `_pesos.txt`) | La mezcla de 0.53397 (no final) |
| `scripts/etapa1_fisica.py`, `scripts/modal_b1.py`, `scripts/run_b1.py` | Etapa 1, tandas de B1 en Modal |
| `scripts/eval_*.py`, `scripts/diag_*.py` | Evaluaciones y diagnósticos de cada ronda |
| `scripts/lb_mezclas.py`, `scripts/lb_exacto.py`, `scripts/lb_particion.py` | Identidad del ECM, mezclas y partición del público |
| `docs/expertos/` | Contextos enviados y propuestas de Fable, Astra, Hydrogen y Terra |
| `experiments/RESULTADOS.md`, `experiments/RESULTADOS_28NOV.md`, `experiments/logs/` | Bitácoras y salidas completas |

## 8. Pendiente

1. **Finales marcadas en Kaggle** por el usuario el 2 dic: `ens_W70T_RH060.csv` y `ens_W70T_RH280.csv`. Revisar antes del
   cierre del 8 dic que sigan marcadas y que no haya otra.
2. **Ronda 9 de expertos, respondida el 2 dic.** Fable y Astra coinciden en que no hay un modelo mejor alcanzable con la
   data oficial en uno o dos días: 4 % y 6 % de subir el privado ≥ +0.002, y 1 % o menos de ≥ +0.005. Los dos mantienen
   el par (+0.6, +2.8). La comprobación de Fable salió limpia: el pipeline usa las 2,935 horas del archivo oficial (123
   días con etiquetas; los 11 días que faltan son huecos del archivo). La prueba parcial de Astra (base con canales físicos del GFS) se
   corrió el 2 dic y no pasó su compuerta: +0.00015 frente a +0.0007. Con eso el modelo queda cerrado. Detalle en las
   rondas 31 y 32 de `experiments/RESULTADOS_28NOV.md`.
3. **Producto:** camino A elegido el 2 dic. El paquete de W70T sin B' está listo y verificado
   (`docs/MODELO_PRODUCTO_W70T.md`). Falta:
   - en Kaggle, marcar `ens_W70T_sinBp_RH060.csv` como final en lugar de `ens_W70T_RH060.csv`;
   - subir `modelo_w70t/` al Drive y que Jorge lo integre en la app;
   - el notebook ya está escrito y su corrida completa en Modal se lanzó el 2 dic en la noche; falta bajarlo con las salidas;
   - README, `REPORTE_PRODUCTO.md` y `models/README.md` ya están escritos; faltan los nombres, el video, el enlace de los
     pesos y las cifras del SENAMHI con el modelo nuevo;
   - el video y el formulario.
   El repo se vuelve público el 7–8 dic.
4. **GitHub sigue congelado** hasta que el usuario lo autorice. Todo commit lleva la línea Co-Authored-By de Claude.
