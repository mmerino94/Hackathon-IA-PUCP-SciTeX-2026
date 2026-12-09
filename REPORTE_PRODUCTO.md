# Reporte del producto · SciTeX

**Integrantes:** Manuel Antonio Merino Huaman, Jorge Armando Laban Hijar, Alondra Rosangela Villavicencio Acosta, José Jamir Sánchez Hinostroza
**Producto:** Qasa, alerta de heladas para la puna de Áncash. En línea: **https://qasa.scitex.com.pe** y el bot de Telegram [@qasa_heladas_bot](https://t.me/qasa_heladas_bot). En local (ver README): `python app/qasa_web.py` y abrir http://127.0.0.1:8765
**Video pitch:** [https://youtu.be/iufTmtViDt4](https://youtu.be/iufTmtViDt4)

---

## 1. ¿Qué modelo o arquitectura usaron?

Es un modelo en dos escalas.

1. **Base de 3 km:** un ensamble liviano de 6 piezas. Lo forman un MOS por píxel, una regresión de rango reducido y 4 U-Net residuales sobre esa base (con el GFS en 9–12 horas y el relieve), más un modelo de arranque para las 00 UTC.
2. **Etapa 1, la gran escala:** redes que leen el GFS de 17×13 en 11 horas (t − 12 … t + 6). Además del GFS reciben canales físicos (gradientes, divergencia, vorticidad, advección, déficit de presión de vapor). Predicen tres cosas: la gran escala en bloques de 15 y 21 km, la temperatura y la humedad sobre y bajo la mediana de altura de cada bloque, y el contraste valle–ladera.
3. **B1, la bajada a 3 km:** se hace con ridges y U-Net. Los ridges aprenden con la gran escala verdadera del WRF.
4. **Mezcla final:** convexa por variable y con las 00 UTC aparte. Lleva al final una corrección del sesgo de temperatura por hora y del nivel de humedad.

**Pérdida y validación:**
- Las redes optimizan el error cuadrático con los pesos de la métrica (RMSE / climatología de cada variable).
- Validamos con tres cortes temporales con origen móvil (16–31 may, 1–15 jun y 16–30 jun 2024): cada uno entrena solo con lo anterior.
- Todo lo que se ajusta (pesos de mezcla, sesgos, calibraciones) tiene su versión honesta por corte.
- Probamos más de 100 variantes y las comparamos con el mismo CV y con remuestreo por días.

| | |
|---|---|
| Arquitectura | Ensamble de dos escalas: base MOS + rango reducido + U-Net; etapa 1 con canales físicos; B1 con ridge y U-Net |
| Parámetros / tamaño de los pesos | 122 redes (1.0 GB en float32) + coeficientes lineales (16 MB) |
| Score en el leaderboard público | **0.52739** (submission final `ens_W70T_sinBp_RH060.csv`, la que usa el producto) |
| Score en tu validación local | **0.52583** (CV honesto de los 3 cortes: 0.5410 / 0.5212 / 0.5154) |
| Tiempo de inferencia (24 horas de pronóstico) y hardware | ~9 min por corrida de hasta 10 días, con 8 CPU y sin GPU. Se corre cada 6 h, cuando sale el GFS; la app lee el resultado guardado |

## 2. ¿Para quién es y qué problema le resuelve?

**Usuarios:**
- Los criadores de la puna de Áncash (Cátac, Conococha, Recuay, Chiquián, Pastoruri). En Áncash se crían sobre todo ovinos (680,686 cabezas, el 5.º rebaño del país) y vacunos (275,292); las alpacas son pocas (5,066) (INEI, IV CENAGRO 2012).
- Los técnicos de agencias agrarias y municipalidades que les reenvían avisos.

**El problema:** las heladas golpean sobre todo a las crías y a las madres preñadas. El Estado entrega cobertizos en Áncash para protegerlas (Agro Rural) y el SENAMHI incluye a Áncash en sus alertas de heladas, pero esas alertas son por región: el criador decide cuándo encerrar a su rebaño sin saber si en su pampa helará esa noche.

**Qué cambia con Qasa:** antes de las 5 p. m. sabe si esa noche helará en su zona, a qué hora y con qué seguridad. Con eso decide encerrar a las crías y a las madres preñadas, dejar heno y agua o no hacer nada.

En el WRF, las madrugadas bajo 0 °C son el 13–45 % sobre los 4,500 m y casi nunca en el valle. El riesgo está en la puna y cambia de noche a noche.

## 3. ¿Cuál es la propuesta de valor del producto?

Un aviso de helada **para tu zona y para esta noche**, con la probabilidad, la hora más fría y qué hacer, a 3 km en vez de por región. Llega con horas de anticipación, en lenguaje sencillo, con audio y frases en quechua. Llega por Telegram cada tarde a las 5 p. m. (@qasa_heladas_bot), sin registrar el número.

Sobre los 4,500 m, la probabilidad calibrada de helada mejora la puntuación de Brier en 54 % frente a la climatología de esa altura, y en 57 % a −3 °C (validación fuera de muestra).

## 4. ¿Por qué tu producto es diferente a algo usual?

- **Modelo propio:** usa el modelo con el que compite en Kaggle. No es un mapa de pronóstico global interpolado.
- **Probabilidades calibradas por altura:** cuando dice 70 %, heló cerca del 70 % de las veces.
- **Corrección con estaciones reales:** en el fondo de los valles el aire frío se junta y el WRF no lo ve. En el punto de cada estación del SENAMHI (Pachacoto y Recuay), Qasa corrige la mínima con sus mediciones para acercarse a la helada real y no solo a la del modelo; se ve en el mapa.
- **Dice qué hacer:** el aviso sale en el lenguaje del criador e indica la acción, no solo la temperatura.

## 5. ¿Cómo usa el producto la salida de tu modelo?

1. Cada 6 h baja de Open-Meteo el GFS actual (horas pasadas + 72 h) y lo guarda en caché.
2. El modelo (`src/hackathon/w70t.py`, los pesos de la submission final) produce mapas de 3 km de RH, T, U y V cada 3 h. Para la curva horaria de la noche, la app interpola las horas intermedias guiándose por el GFS horario (posproceso, sin pesos nuevos).
3. Toma la mínima nocturna de cada píxel (03–12 UTC = 22–07 h local).
4. La convierte en probabilidad de bajar de 0 °C y de −3 °C con una logística por banda de altura, calibrada con el OOF honesto del mismo modelo.
5. En el punto de cada estación del SENAMHI la corrige: `mínima real = a + c·mínima del modelo + e·HR de la noche` (coeficientes en `motor/senamhi.json`, ajustados con el modelo final). El mapa muestra esa noche corregida en cada estación; el aviso por zona usa la salida del modelo.
6. Asigna a cada zona un nivel (sin aviso, atención, helada, helada fuerte), la hora más fría y el texto del aviso.
7. La app web tiene tres pantallas con una sola marca: **Su noche** (`/`, el aviso del criador y la lupa que compara el GFS de 27 km con la salida del modelo a 3 km), **Mapa** (`/mapa`, toda la puna y la noche hora a hora) y **Cómo funciona** (`/metodologia`).

## 6. Limitaciones y próximos pasos

**Limitaciones:**
- **El modelo aprende del WRF, no de la realidad.** En los fondos de valle con noches despejadas, el WRF (y por eso el modelo) sale 3–5 °C más cálido. Con el modelo final (W70T), en Pachacoto el modelo sin corregir no avisó ninguna de las 80 heladas observadas en 184 noches; con la corrección del SENAMHI avisa el 81 % con 3 % de falsas alarmas. En Recuay avisa el 72 % de 25 heladas, con 40 % de falsas alarmas. Validación fuera de muestra, dejando un periodo fuera cada vez (jul–ago 2024, dic 2024 y nov 2025–ene 2026); detalle en `motor/senamhi.json`.
- **No hay estaciones sobre los 3,750 m.** Por eso, en la puna alta la corrección no está validada.
- **Datos de entrenamiento:** cubren solo feb–jun de 2024 y el modelo no vio la temporada seca más fría.
- **Resolución temporal:** el modelo da una salida cada 3 horas. Las horas intermedias son interpoladas; el aviso se decide solo con las horas del modelo.

**Próximos pasos:**
- Validar los umbrales y el texto con criadores y técnicos.
- Avisos en quechua validados con hablantes (hoy son un borrador).
- Más estaciones, incluso de la puna alta (INAIGEM).
- Riesgo de incendio para ago–nov y frío en campamentos para guías de montaña.
