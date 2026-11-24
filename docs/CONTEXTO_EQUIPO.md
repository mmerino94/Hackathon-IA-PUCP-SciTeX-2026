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

**Leaderboard público: 1.º lugar (equipo SciTeX, 0.47859).** Le siguen Backprop Bros (0.45605) y Los ByteChofas (0.43759). El baseline de los organizadores está en 0.42782.

| Submission subida (24 nov) | CV (nuestra validación) | Público Kaggle |
|---|---|---|
| **`ens_stack_todos` v3a**: stacking por variable de la U‑Net de Optuna (3 semillas) + LightGBM + redes previas | **0.4808** | **0.47859** ← mejor actual |
| `ens_promedio_diverso` v2: promedio de LightGBM + U‑Net CNN + U‑Net ConvGRU | 0.473 | 0.47661 |
| `gbm_resid_sin_eof`: LightGBM residual | 0.444 | 0.44995 |

**Optuna de la red: terminado.** 65 configuraciones probadas en la GPU de Kaggle. La mejor U‑Net con 3 semillas sacó **0.4716** de CV ella sola; la anterior sacaba 0.435. Lo que más ayudó:
- ventana temporal larga (GFS desde t−12 h, fino desde t−6 h);
- codificador ConvGRU;
- ancho 64;
- dropout ~0.17 y ruido de entrada ~0.10.

**Corriendo ahora:** Optuna de LightGBM en la CPU de Kaggle, que termina hacia las 10:45 del 24 nov. Con eso se arma el ensamble final del día. La tabla completa está en [`experiments/RESULTADOS.md`](../experiments/RESULTADOS.md).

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
3. **El viento es lo más difícil.** El GFS tiene la mitad de la variabilidad del WRF y en relieve complejo casi no se correlaciona con él.
4. **Trampas:**
   - Los flips y rotaciones como aumento de datos están **prohibidos** aquí: la geografía es fija y U/V cambian de signo.
   - No usar el día del año como feature: el test está fuera del rango del train.
   - Acumular medias en **float64**: en float32 la media de millones de valores ~283 K se desvía.

## 5. Qué funciona (resultados de validación)

| Modelo | CV total | Comentario |
|---|---|---|
| Ensamble v3a (stacking por variable) | **0.4808** | +0.009 sobre el mejor individual; IC 90 % [+0.007, +0.012] |
| U‑Net residual + ConvGRU, ajustada con Optuna (3 semillas) | 0.4716 | El mejor individual; pesa 38–63 % del ensamble según la variable |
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

Sí. Llevamos 3 subidas:

| Envío | CV | Público | Público − CV |
|---|---|---|---|
| LightGBM | 0.444 | 0.44995 | +0.006 |
| Ensamble v2 | 0.473 | 0.47661 | +0.004 |
| Ensamble v3a | 0.4808 | 0.47859 | −0.002 |

- La CV **ordenó bien los 3 modelos**.
- El público siempre quedó a menos de 0.006 de la CV.
- Una diferencia grande, como LightGBM → ensamble (+0.029 en CV), se reprodujo en Kaggle (+0.027).
- Una diferencia chica, como v2 → v3a (+0.0075 en CV), apareció más pequeña en el público (+0.002). Es lo esperable: el público usa solo ~10 días y no puede resolver diferencias menores a ~0.01. El privado (70 % de los días) es el que cuenta y se parece más a nuestra CV de 46 días.

**Decidimos con la CV, no con el público.**

### 7.3 Regla de decisión: ¿subo o no subo?

**Primero, la condición de entrada:** solo se plantea subir un modelo si su métrica en la CV es **mejor que la del mejor modelo que ya tenemos** (hoy, **0.4808** del ensamble `ens_stack_todos` v3a; la cifra vigente está en `experiments/RESULTADOS.md`). Si no la supera, ni se propone: se registra y, como mucho, se prueba dentro del ensamble. Subir algo peor solo para "ver qué da" en el público gasta un envío del equipo y no nos dice nada útil.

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
| Modelo | Optuna de la red ya integrado (v3a). Falta el Optuna de LightGBM, el ensamble final y `train/submission_notebook.ipynb` reproducible en Kaggle | 35 pts |
| Entregables | README del producto, `REPORTE_PRODUCTO.md` (6 preguntas), video ≤ 3 min, formulario antes del 8 dic 23:59 | Admisibilidad |
| Validación con usuarios | Hablar con 2–3 usuarios reales (agricultor, guía, municipalidad) para el pitch | Valor + originalidad |

Si quieren probar ideas de modelo, sigan la sección 7. Si su idea mejora la CV de nuestro mejor modelo y cumple la regla de decisión, se plantea subirla. Si no, no se sube.
