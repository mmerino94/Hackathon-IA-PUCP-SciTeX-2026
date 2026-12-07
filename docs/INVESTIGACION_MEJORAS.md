# Investigación: ¿cuánto más puede subir la métrica? · Equipo SciTeX

Fecha: 25 de noviembre de 2026. El informe junta tres cosas:

- diagnósticos propios sobre nuestra validación (CV temporal de 3 cortes, 46 días);
- un experimento "oráculo";
- tres revisiones de literatura con referencias verificadas (DOI comprobados en Crossref o arXiv).

---

## 1. Resumen ejecutivo

1. **Llegar a 0.6 no es realista solo con el GFS.**
   - Hace falta bajar un **21 %** el error normalizado total.
   - Todo lo que hicimos desde el MOS hasta hoy movió el modelo base unas 0.10. Las últimas diez ideas, en conjunto, menos de 0.01.
   - La literatura y nuestros datos coinciden: entre el **60 y el 85 % del error de viento** que queda es variabilidad interna del WRF, que no se puede predecir desde el GFS.
2. **El cuello de botella es el estado de gran escala del WRF, no el detalle fino.**
   - Si conociéramos el WRF promediado a ~21 km, un modelo *lineal* llegaría a **0.675**.
   - Con el GFS, ese mismo modelo llega a 0.432, y todo nuestro ensamble, a 0.495.
   - Esa brecha es la deriva propia del WRF desde que arranca cada día a las 00 UTC.
3. **Techo realista con el GFS: ~0.52–0.53. Objetivo para las 2 semanas: CV 0.500–0.505.**
   - Hoy estamos en 0.4943–0.4962 de CV y 0.49944 en el público.
   - Los equipos independientes también convergen en ~0.50 (AAATeX 0.4967), otro indicio de techo común.
4. **Dónde invertir:**
   - **Modelo:** regularizar y diversificar con pocas piezas, sin agregar capacidad. Las sección 7 lo ordena por ganancia y costo.
   - **Producto (65 pts):** ahí rinde más cada hora. Además, la respuesta de los organizadores obliga a que la app use los pesos de una de las 2 submissions finales.

---

## 2. Dónde estamos

| Envío | Piezas | CV | Público |
|---|---|---|---|
| `ens_v2` (completo + U‑Net v2 de Jorge) | 15 | 0.4943 | **0.49944** (1.º) |
| `ens_liviano` | 6 | 0.4950 | 0.49902 |
| `ens_liviano_enc` (liviano con pesos encogidos al promedio) | 6 | **0.4962** | 0.49797 |

- Calibración: 12 envíos.
  - Cuando la diferencia en CV es mayor de ~0.002, el público siempre coincidió en el orden.
  - Con diferencias de ~0.001, el público no resuelve: su ruido es ±0.017 con ~10 días.
- Evolución de la CV: 0.390 (MOS) → 0.444 (LightGBM) → 0.473 → 0.4808 (Optuna) → 0.4871 (00 UTC) → 0.4901 → 0.4928 (rango reducido) → 0.4943 → 0.4962.

---

## 3. Diagnóstico del error que queda

Todo esto se calcula sobre el ensamble liviano (CV 0.4950).

### 3.1 Por variable

| | RH | T | U | V |
|---|---|---|---|---|
| RMSE / c | 0.343 | 0.404 | 0.582 | 0.690 |
| Parte del error total | 17 % | 20 % | 29 % | 34 % |
| GFS interpolado (referencia) | 0.631 | 1.746 | 0.918 | 1.178 |

El viento es el **63 %** del error. Frente a interpolar el GFS, ya lo bajamos un 37–41 %; T, un 77 %; y RH, un 46 %.

### 3.2 Por hora (UTC; en Lima, −5 h)

| Hora UTC | Hora local | Score | U | V |
|---|---|---|---|---|
| 00 | 19 h | **0.905** | 0.060 | 0.066 |
| 03 | 22 h | 0.514 | 0.612 | 0.618 |
| 06 | 01 h | 0.463 | 0.629 | 0.695 |
| 09 | 04 h | 0.431 | 0.633 | 0.741 |
| 12 | 07 h | 0.436 | 0.648 | 0.746 |
| 15 | 10 h | 0.490 | 0.577 | 0.722 |
| 18 | 13 h | 0.501 | 0.578 | 0.728 |
| 21 | 16 h | **0.412** | 0.672 | 0.888 |

- A las 00 UTC el WRF arranca desde el GFS y casi lo resolvemos (0.905).
- **Tres horas después el error ya está en su meseta.** Es la firma del spin‑up: el WRF desarrolla su propia estructura de mesoescala.
- Las horas peores son dos:
  - la madrugada (04–07 h local: régimen estable y vientos de drenaje);
  - la tarde (16 h local: viento de valle y convección).

### 3.3 Por escala espacial

| | RH | T | U | V |
|---|---|---|---|---|
| Parte del MSE en la media de todo el dominio | 18 % | 9 % | 3 % | 3 % |
| Parte del MSE a escala ≥ 15 km (bloques de 5×5 px) | 71 % | 56 % | 49 % | 51 % |

- Si conociéramos el error medio del dominio, el score solo subiría a 0.512.
- Si conociéramos el error a escala ≥ 15 km, subiría a **0.662**.
- En viento, entre 03 y 21 UTC, el 32–40 % del MSE está a escala ≥ 21 km; el resto es más fino.

### 3.4 ¿Es error de nuestros modelos o error que nadie puede predecir?

| Indicador | Valor | Lectura |
|---|---|---|
| Correlación de errores entre la U‑Net y el rango reducido (lineal) | 0.84–0.88 | Familias muy distintas se equivocan casi igual |
| Correlación de errores entre la U‑Net y LightGBM | 0.84–0.89 | Lo mismo |
| Correlación entre variantes de la U‑Net | 0.91–0.96 | Más semillas o configuraciones parecidas ya no suman |
| Correlación del error entre t y t+3 h del mismo día | RH 0.62, T 0.46, U 0.36, V 0.43 | El WRF de cada día sigue su propia trayectoria |
| Parte del error en el 20 % de días peores | 25 % | El error está repartido en todos los días, no en pocos eventos extremos |
| Varianza predicha / varianza del WRF | RH 0.94, T 0.99, U 0.87, V 0.84 | En viento predecimos "suave". Para RMSE es lo correcto: la media condicional es óptima |

### 3.5 Experimento oráculo ("marco perfecto", Doury et al. 2023; Annau et al. 2023)

Usamos la misma regresión ridge lineal con tres entradas distintas:

| Entrada | Score | RH | T | U | V |
|---|---|---|---|---|---|
| GFS en t | 0.432 | 0.399 | 0.491 | 0.633 | 0.748 |
| **WRF real promediado a ~21 km (oráculo)** | **0.675** | 0.183 | 0.252 | 0.402 | 0.462 |
| Nuestro ensamble (con GFS) | 0.495 | 0.343 | 0.404 | 0.582 | 0.690 |

**Conclusión:** bajar al detalle fino (de 21 km a 3 km) no es el problema; incluso un modelo lineal lo hace bien. El problema es saber qué estado de gran escala tiene el WRF ese día. Ese estado se aparta del GFS por la dinámica propia del modelo regional, su variabilidad interna (Giorgi & Bi 2000; Alexandru et al. 2007; Doury et al. 2023), que se satura en horas a escala convectiva (Hohenegger & Schär 2007).

### 3.6 ¿Qué haría falta para 0.6?

- Σ RMSE/c tendría que pasar de 2.02 a 1.60 (−21 %).
- Escenarios, con RH y T como están hoy:

| Fracción irreducible del MSE de viento | Score máximo |
|---|---|
| 50 % | ~0.58 |
| 75 % (valor central de la literatura) | ~0.53 |

- Para 0.6, menos del ~40 % del error de viento tendría que ser irreducible y además RH y T tendrían que mejorar mucho. Eso contradice:
  - el crecimiento del error en 3 h;
  - la correlación de 0.85 entre familias de modelos;
  - la literatura de variabilidad interna.

---

## 4. Lo que dice la literatura

### 4.1 Emuladores de deep learning de modelos regionales

- **CorrDiff** (Mardani et al. 2025; ERA5 25 km → WRF 2 km en Taiwán, 24 000 h, 12 canales que incluyen 500 y 850 hPa):
  - la U‑Net mejora el viento solo un **5–6 %** sobre interpolar, frente al 34 % en T2m;
  - la difusión no mejora el error puntual.
- **Arquitecturas:**
  - en ClimaX (Nguyen et al. 2023) la diferencia entre U‑Net, ResNet y ViT es menor al 2.5 %, y el preentrenamiento no aporta;
  - un FNO rinde igual que una U‑Net (Jiang et al. 2023).
- **Pocos datos:** con poca variabilidad muestreada, una regresión lineal supera a ClimaX en 3 de 4 variables (Lütjens et al. 2025). Eso respalda nuestra regresión de rango reducido.
- **Lo que sí bajó el error:** predecir el residuo sobre una base, añadir relieve de alta resolución y regularizar con weight decay y dropout (Höhlein et al. 2020). Ya lo hacemos.

### 4.2 Viento y temperatura en montaña

- Las mejoras de −25 a −40 % de MAE (Wind‑Topo; Dupuy et al. 2023) salen de dos cosas que no son nuestro caso:
  - pares anidados de la *misma* corrida, con unas 10× más datos;
  - generalización a sitios nuevos.
- En un dominio fijo, el modelo ya aprende el sesgo de cada píxel. Por eso nuestros descriptores de sol y del eje del valle no sumaron.
- **Andes:** en la estación seca (test) se espera más viento (+1 m/s en Shallap), HR 15–19 puntos más baja, menos convección y otro acoplamiento con el flujo en altura (Gurgiser et al. 2013; Garreaud 2009). Por eso conviene que los modelos sigan al GFS, como hacen nuestros residuales.

### 4.3 Post‑proceso y ensambles

- Sobre una base fuerte, la literatura gana ~3 % adicional de RMSE (~+0.015) con **diversidad real y pesos simples**, no con ajuste fino (Rasp & Lerch 2018; Schulz & Lerch 2022).
- **"Forecast combination puzzle"** (Smith & Wallis 2009): los pesos estimados suelen perder contra el promedio por error de estimación. Por eso funcionó encoger los pesos.
- **Reducir varianza rinde más que adaptarse a lo reciente** (Lang et al. 2020). Explica el fracaso de los pesos por recencia, el fine‑tuning y el bagging.
- **Cambio de distribución:** el ensamble rinde más justo cuando hay cambio (Malinin et al. 2021, reto Shifts).

---

## 5. Qué caminos subieron la métrica y cuáles no

| Patrón | Ideas | Por qué |
|---|---|---|
| ✅ **Entender cómo se generó el dato** | Tratar aparte las 00 UTC (+0.006) | Es información estructural que ningún modelo descubre solo |
| ✅ **Residuo sobre una base más fuerte** | MOS → U‑Net residual; base MOS + rango reducido | El modelo solo aprende lo que falta y sigue al GFS cuando cambia la estación |
| ✅ **Diversidad real de sesgo inductivo** | Rango reducido lineal (+0.0019); U‑Net v2 con ventana larga y mucha regularización (+0.0008) | Errores menos correlacionados |
| ✅ **Reducir varianza** | Semillas (hasta saturar), ensamble liviano, pesos encogidos (+0.0012) | Con ~46 días efectivos, estimar menos rinde más |
| ❌ **Adaptar al pasado reciente o a la estación** | Pesos por recencia o adversariales, fine‑tuning, pseudo‑etiquetas, bagging por semanas | Suben la varianza; repesar el pasado no corrige el cambio de estación |
| ❌ **Más capacidad o complejidad** | Atención/transformer, especialista de viento, pérdida global | Los datos limitan, no la arquitectura |
| ❌ **Más de lo mismo** | Más semillas, Optuna de LightGBM, configuraciones parecidas | Se equivocan igual (correlación 0.94–0.96) |
| ❌ **Stacking más granular** | Pesos por hora, régimen, altura (−0.0010) o tipo de terreno (+0.0000) | Sobreajuste con pocos días |
| ❌ **Encoger hacia la climatología** | Climatología por píxel‑hora en el stacking (−0.0030) | La climatología no sigue la estación; el GFS sí |
| ❌ **Descriptores estáticos de terreno** | Sol en laderas, eje del valle | El dominio es fijo; cada píxel ya tiene su sesgo aprendido |

---

## 6. Respuestas de los organizadores (25 nov) y su efecto

1. Se pueden usar las horas futuras del GFS, con cuidado en los huecos. ✅ El código usa la hora disponible más cercana.
2. Climatología y DEM junto a los pesos. ✅
3. **El producto debe usar los pesos de una de las 2 submissions finales**, y hay que indicar cuál en el README o en `REPORTE_PRODUCTO.md`. Un ensamble vale si ese mismo ensamble generó la submission.
   - Hay que reentrenar con `--save-weights` el ensamble elegido.
   - Después, generar con esos pesos la submission, subirla y marcarla como final.
   - El **ensamble liviano** es el candidato natural.
4. Repo público antes del cierre: si no, se pierde todo el puntaje del repo. Tarea fija para el 7 de diciembre.
5. Se pueden calibrar con estaciones del SENAMHI solo en el producto. Es una oportunidad para la alerta de heladas.

---

## 7. Hoja de ruta para seguir subiendo, gradual y priorizada

Ganancias esperadas en CV. Cada paso pasa por la regla de decisión (IC90 > 0 y que el corte 3 no empeore).

### Nivel A: barato, esta semana

| # | Idea | Evidencia | Costo | Ganancia esperada |
|---|---|---|---|---|
| A1 | **`unet_v2_brrr`**: la v2 sobre la base MOS + rango reducido (Jorge, en curso) | Juntamos las dos piezas que más sumaron | 2 h en la GPU de Jorge | +0.0005 a +0.0015 |
| A2 | **Pesos encogidos al promedio** en el ensamble final (hecho: CV +0.0012) | Smith & Wallis 2009; Claeskens 2016 | Listo | Ya medido |
| A3 | **U‑Net más chica y más regularizada** (0.5–1 M parámetros, más weight decay y dropout) | Lütjens 2025; Höhlein 2020; la v2 sumó por su dropout de 0.39 | 1–2 h de GPU | +0.0005 a +0.002 |
| A4 | **SWA** (promediar pesos de las últimas épocas) | Izmailov 2018 | Una línea de código | 0 a +0.001 |
| A5 | **Mapa aprendible por píxel** (embedding de 4–8 canales de 70×35 en la entrada de la U‑Net) | Rasp & Lerch 2018; Schulz & Lerch 2022 | 1 h de GPU | 0 a +0.002 (diversidad) |
| A6 | **Corte de estrés estacional** (entrenar con feb–abr y validar en junio) para elegir las 2 finales | Doury 2023; Vannitsem 2021 | CPU | Robustez en el privado |

### Nivel B: costo medio, solo si A deja margen

| # | Idea | Evidencia | Costo | Ganancia esperada |
|---|---|---|---|---|
| B1 | **Modelo en dos etapas**: (1) predecir el WRF de gran escala (10×5 o sus EOF) desde la secuencia del GFS; (2) U‑Net de "marco perfecto" a 3 km entrenada con WRF degradado y ruido | Nuestro oráculo (0.675); Doury 2023; Annau 2023 | 1 día | Incierta, +0.001 a +0.003 por diversidad |
| B2 | **Un miembro que prediga punto de rocío** y derive la HR con la T predicha | Zanetta 2023; Hofer 2010 | 0.5 día | Robustez de RH en la estación seca |
| B3 | **PCA del rango reducido ajustada con el GFS de train + test** (sin etiquetas) | Transductivo; la data oficial lo permite | Minutos | Pequeña |

### Nivel C: no recomendado (con evidencia)

- **GAN o difusión:** no mejoran el RMSE y alucinan estructura (Mardani 2025; Tomasi 2025; Annau 2023).
- **Transformers, operadores neuronales o más atención:** ganan 2 % o menos incluso con mucha data, y lo nuestro ya dio −0.0001.
- **Modelos fundacionales** (ClimaX, Prithvi, Aurora): las bases (7a) permiten modelos públicos, pero esperan variables en altura y resoluciones que la data oficial no trae. Alimentarlos con ERA5 u otros datos violaría la regla 7d (solo data oficial), y el preentrenamiento aportó ~0. *(Corregido el 27 nov: antes decía que «chocan con la regla d» solo por haberse entrenado con ERA5; eso no está en las bases.)*
- **Restricciones de conservación** (Harder 2023): suponen que el GFS es el promedio del WRF, y no lo es.
- **Más semillas, stacking por hora o terreno, recencia, encoger hacia la climatología:** ya medido, no suma.

**Expectativa honesta:** si todo el nivel A funciona, CV ~0.500–0.505. Cada +0.001 cuesta horas de GPU, mientras el producto vale 65 pts. Recomendamos limitar el modelo a A1–A6 y dedicar el resto del tiempo al producto.

---

## 8. Referencias (verificadas)

[abs] = verificado solo con el resumen. [pre] = preprint sin revisión por pares.

**Emuladores y downscaling con deep learning**
- Doury, Somot, Gadat, Ribes, Corre (2023). Regional climate model emulator based on deep learning. *Clim. Dyn.* 60:1751–1779. doi:10.1007/s00382-022-06343-9
- van der Meer, de Roda Husman, Lhermitte (2023). *JAMES* 15:e2022MS003593. doi:10.1029/2022MS003593 [abs]
- Baño‑Medina, Manzanas, Gutiérrez (2020). *GMD* 13:2109–2124. doi:10.5194/gmd-13-2109-2020
- Höhlein, Kern, Hewson, Westermann (2020). *Meteorol. Appl.* 27:e1961. doi:10.1002/met.1961
- Sha, Gagne, West, Stull (2020). *JAMC* 59:2057–2073. doi:10.1175/JAMC-D-20-0057.1
- Mardani et al. (2025). Residual corrective diffusion modeling for km‑scale atmospheric downscaling (CorrDiff). *Commun. Earth Environ.* 6:124. doi:10.1038/s43247-025-02042-5
- Tomasi, Franch, Cristoforetti (2025). *GMD* 18:2051. doi:10.5194/gmd-18-2051-2025
- Leinonen, Nerini, Berne (2021). *IEEE TGRS* 59:7211–7223. doi:10.1109/TGRS.2020.3032790
- Harris, McRae, Chantry, Dueben, Palmer (2022). *JAMES* 14:e2022MS003120. doi:10.1029/2022MS003120 [abs]
- Harder et al. (2023). Hard‑constrained deep learning for climate downscaling. *JMLR* 24. https://jmlr.org/papers/v24/23-0158.html
- Nguyen et al. (2023). ClimaX. ICML. arXiv:2301.10343
- Sinha, Benton, Emami (2025). *Environ. Data Sci.* 4:e21. doi:10.1017/eds.2025.11
- Jiang et al. (2023). *JAMES* 15:e2023MS003800. doi:10.1029/2023MS003800 [abs]
- Lütjens, Ferrari, Watson‑Parris, Selin (2025). *JAMES* 17:e2024MS004619. doi:10.1029/2024MS004619
- Annau, Cannon, Monahan (2023). *AIES* 2. doi:10.1175/AIES-D-23-0015.1
- Rampal et al. (2024). *AIES* 3:e230066. doi:10.1175/AIES-D-23-0066.1 [abs]
- Watt & Mansfield (2024). arXiv:2404.17752 [pre]

**Terreno complejo, Andes y predictibilidad**
- Dupuy, Durand, Hedde (2023). *NPG* 30:553–570. doi:10.5194/npg-30-553-2023
- Dujardin & Lehning (2022). Wind‑Topo. *QJRMS* 148:1368–1388. doi:10.1002/qj.4265
- Le Toumelin et al. (2023). DEVINE. *AIES* 2. doi:10.1175/AIES-D-22-0034.1
- Le Toumelin, Gouttevin, Galiez, Helbig (2024). *NPG* 31:75–97. doi:10.5194/npg-31-75-2024
- Winstral, Jonas, Helbig (2017). *J. Hydrometeor.* 18:335–348. doi:10.1175/JHM-D-16-0054.1
- Jiménez & Dudhia (2012). *JAMC* 51:300–316. doi:10.1175/JAMC-D-11-084.1
- Hohenegger & Schär (2007). *BAMS* 88:1783–1794. doi:10.1175/BAMS-88-11-1783
- Zhang, Snyder, Rotunno (2003). *JAS* 60:1173–1185. doi:10.1175/1520-0469(2003)060<1173:EOMCOM>2.0.CO;2
- Giorgi & Bi (2000). *JGR* 105:29503–29521. doi:10.1029/2000JD900269
- Alexandru, de Elía, Laprise (2007). *MWR* 135:3221–3238. doi:10.1175/MWR3456.1
- Lucas‑Picher, Caya, de Elía, Laprise (2008). *Clim. Dyn.* 31:927–940. doi:10.1007/s00382-008-0384-8 [abs]
- Wang et al. (2018). *Clim. Dyn.* 50:4539–4559. doi:10.1007/s00382-017-3889-1
- Bassett et al. (2020). *JGR‑Atmos.* 125:e2019JD031286. doi:10.1029/2019JD031286
- Kleczek, Steeneveld, Holtslag (2014). *BLM* 152:213–243. doi:10.1007/s10546-014-9925-3
- Rosales et al. (2022). *Atmosphere* 13:344. doi:10.3390/atmos13020344
- Mateo et al. (2022). *ESSD* 14:2865–2882. doi:10.5194/essd-14-2865-2022
- Gurgiser et al. (2013). *The Cryosphere* 7:1787–1802. doi:10.5194/tc-7-1787-2013
- Garreaud (2009). *Adv. Geosci.* 22:3–11. doi:10.5194/adgeo-22-3-2009

**Post‑proceso, ensambles y competencias**
- Glahn & Lowry (1972). *J. Appl. Meteor.* 11:1203–1211. doi:10.1175/1520-0450(1972)011<1203:TUOMOS>2.0.CO;2
- Vannitsem et al. (2021). *BAMS* 102:E681–E699. doi:10.1175/BAMS-D-19-0308.1
- Rasp & Lerch (2018). *MWR* 146:3885–3900. doi:10.1175/MWR-D-18-0187.1
- Schulz & Lerch (2022). *MWR* 150:235–257. doi:10.1175/MWR-D-21-0150.1
- Lerch & Baran (2017). *JRSS‑C* 66:29–51. doi:10.1111/rssc.12153
- Lang et al. (2020). *NPG* 27:23–34. doi:10.5194/npg-27-23-2020
- Tippett et al. (2008). *J. Climate* 21:4384–4398. doi:10.1175/2008JCLI2150.1
- Breiman (1996). Stacked regressions. *Mach. Learn.* 24:49–64. doi:10.1007/BF00117832
- Smith & Wallis (2009). *Oxf. Bull. Econ. Stat.* 71:331–355. doi:10.1111/j.1468-0084.2008.00541.x
- Claeskens et al. (2016). *IJF* 32:754–762. doi:10.1016/j.ijforecast.2015.12.005
- Malinin et al. (2021). Shifts. arXiv:2107.07455
- McGovern et al. (2015). *BAMS* 96:1388–1395. doi:10.1175/BAMS-D-14-00006.1
- Zanetta et al. (2023). *AIES* 2. doi:10.1175/AIES-D-22-0089.1 [abs]
- Rasp et al. (2024). WeatherBench 2. *JAMES* 16. doi:10.1029/2023MS004019
- Izmailov et al. (2018). SWA. UAI. arXiv:1803.05407
- Buciluǎ, Caruana, Niculescu‑Mizil (2006). Model compression. KDD. doi:10.1145/1150402.1150464

---

*Scripts de los diagnósticos: en la carpeta temporal de la sesión (no van al repo). Las cifras se pueden reproducir con `registry` y `honest_stack` sobre las predicciones fuera de muestra.*
