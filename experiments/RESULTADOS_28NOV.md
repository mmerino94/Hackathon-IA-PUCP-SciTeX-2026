# Resultados del 28 de noviembre de 2026 (meta 0.53)

**Validación:** CV honesto con origen móvil (3 cortes, 351 horas, ~44 días). Todo el cómputo corrió en Modal.
**Récord público:** 0.53397 (1 dic, mezcla de envíos calibrada en los días públicos, `lb_exacto.py`; no es final). Segundo el 1 dic: La FLDSMDFR, 0.52636. **Finales desde el 1 dic: W70T + 0.6 %RH (0.52749) y W70T + 2.8 %RH (0.52745)** (antes +1.2 y +2.4). El 27 nov: 0.52340. Primeros en el tablero.

---

## 1. Envíos del día

| Envío | Qué es | CV | Público |
|---|---|---|---|
| P1 (27 nov) | Promedio de A''' y A5 + B' | 0.52276 | 0.52340 |
| P1L | P1 con el B1 lineal de A5 + B' ponderado por antigüedad (τ = 60 días) | 0.52286 | 0.52362 |
| P1HT | P1 con el B1 lineal por hora (λ_h = 3000) y pieza lineal temporal (t−3, t, t+3) | 0.52346 | 0.52396 |
| P1LHT | Las dos combinadas | 0.52362 | 0.52415 |
| P1LHTB | + pieza B1 lineal de **bandas de altura** (Fable B.1) | 0.52434 | 0.52479 |
| P1LHTBM | Bandas de la etapa 1 entrenada también con contrastes x/y (tarea auxiliar) | 0.52527 | 0.52507 |
| P1BM2 | + piezas B1 sobre la gran escala de esa etapa 1 | 0.52552 | 0.52497 |
| X2 | + U-Net de B1 que reciben el campo de bandas predichas | 0.52609 | 0.52518 |
| **X2V** | X2 con las bandas de la etapa 1 entrenada también con el contraste de valle (Terra VCS) + pieza secuencial | **0.52630** | **0.52529** |
| A5U | Solo la mitad A5 (por celda y hora) de X2V | 0.52746 | 0.52286 |
| A3U | Solo la mitad A''' (estandarización global) de X2V | 0.52260 | 0.52486 |
| **W70** (29 nov UTC) | **0.7 × mitad A''' + 0.3 × mitad A5 de X2V** (peso elegido con la curva de los 3 puntos públicos) | 0.52507 | **0.52543** |
| A5W (29 nov UTC) | Mitad A5 con climatología móvil de 21 días (etapa 1 `bmw5`), sola | 0.52476 | 0.52131 |
| **W70T** (30 nov UTC) | **W70 + corrección del sesgo de T por hora** (media OOF de los 3 cortes; 12 UTC −0.26 K) | +0.0008 (cortes 1–2, secuencial) | **0.52642** |
| **W70T + RH** (30 nov UTC) | **W70T + 1.2 %RH** (la mitad del sesgo de RH del último corte, −2.4); cobertura para la 2.ª final | no validada (el sesgo de RH cambia de signo entre cortes) | **0.52810** |
| W70T + 2.4 (30 nov UTC) | W70T + 2.4 %RH (el sesgo completo del último corte); candidata a 2.ª final, pareja con W70T + 1.2 | no validada | 0.52792 |

CSV en `submissions/` (`ens_P1L.csv` … `ens_X2V.csv`, `ens_A5U.csv`, `ens_A3U.csv`).

## 2. Aprendizajes

1. **El estado intermedio es la palanca.** Separar cada bloque de 15 km en su mitad alta y su mitad baja (por el DEM) sube el
   oráculo del B1 lineal de 0.7128 a 0.7470. La etapa 1 puede predecir esas bandas: el B1 lineal solo gana +0.0032.
2. **Las tareas auxiliares ayudan hasta cierto punto.** Entrenar también los contrastes este-oeste y norte-sur mejora las bandas y
   la gran escala (+0.0013 a 15 km). Agregar terciles, laderas o más estados no suma.
3. **Las U-Net de B1 con el campo de bandas** son las mejores piezas individuales del proyecto (0.517 contra 0.512).
4. **El traslado al público depende de la familia, no del tipo de cambio:**

   | Familia | Δ CV desde ayer | Δ público | Traslado |
   |---|---|---|---|
   | A''' (estandarización global) | +0.0027 | +0.0023 (0.52254 → 0.52486) | ~85 % |
   | A5 (por celda y hora) | +0.0032 | +0.0002 (0.52271 → 0.52286) | ~5 % |

   Lo frágil en julio–agosto es la estandarización por celda y hora con climatología fija de feb–jun. En el test, los
   6 canales por celda y hora llegan con 11–17 % más de dispersión que en validación (con media móvil de 21 días: 3–8 %).
5. **El 50/50 entre mitades no es óptimo.** Con los tres puntos públicos (A5 sola 0.52286, 50/50 0.52529, A''' sola 0.52486),
   el peso óptimo de A''' es ≈ 0.65–0.70 (público esperado ≈ 0.5254–0.5255).
6. **La caída del traslado entre pasos no es solo ruido:** P(ruido) = 8.7 % con 10 días en bloques de 3.

## 3. Lo que no sumó (con números)

| Prueba | Resultado |
|---|---|
| Peso por antigüedad en las redes (etapa 1 y U-Net de B1) | −0.0003 a −0.0048 |
| U-Net de B1 con gran escala en t−3, t, t+3 | −0.0017 a −0.0031 cada una; en la mezcla −0.00005 |
| B1 lineal con coeficientes por régimen continuo | −0.0014 a −0.053 |
| B1 lineal con asimetría, mapa por sector de viento, ventana t±6 | ≤ +0.0001 |
| TAS-L (etapa 1 con pérdida a 3 km a través del B1 lineal de bandas) | +0.00001 |
| Más tareas auxiliares (terciles, laderas) | −0.0004 a +0.0001 |
| 12 semillas en las U-Net con bandas | +0.00003 |
| GFS 17×13 completo en el B1 lineal (Hydrogen) | −0.0048 a −0.0001 en el oráculo |
| Contrastes x/y en ajuste secuencial (Fable B.1) | −0.0001 a 0.0000 |
| Contraste de valle como entrada (Terra VCS) | 0.0000 (sus bandas sí: +0.0002) |
| λ < 100 en el B1 lineal | −0.0001 a −0.0010 |
| Mapa por hora con armónicos | −0.0004 a +0.00005 |
| RH vía presión de vapor | 0.0000 con el estado predicho |
| Etapa 1: objetivos suavizados, mixup por hora, bagging por días, peso a horas evaluadas, geometría solar | −0.0022 a +0.0006; ninguna pasa la compuerta |
| Suavizado temporal de la salida | −0.00025 |

## 4. Versión liviana para el producto

Lineales + U-Net con bandas (6 semillas), sin las 24 U-Net viejas ni la base 23 libre: **CV 0.52600 (−0.0001 frente a X2)**.
Solo piezas lineales: −0.0033.

**Climatología móvil (ronda 12): rechazada.** Reduce el corrimiento de los canales en el test, pero la mitad A5 móvil saca 0.52131
en el público, peor que la fija (0.52286). Lo que no generaliza a jul–ago es la representación por celda y hora en sí.

**Ronda 13 (28 nov, noche): nada más suma.**

| Prueba | Resultado |
|---|---|
| Bandas de la mitad global promediadas de 3 redes (fiszm, fiszv, fiszb) o como 3 piezas | −0.0001 / −0.0002 |
| Pesos distintos por variable entre las mitades | Sin base: la deriva de A5 − A''' en el test es solo de RH por la tarde (−0.2 a −0.33 %RH) |
| Etapa 1 global con peso ×3 a las horas evaluadas (`bm3_ev`) | Gran escala 15 km −0.0005, 21 km −0.0003 |

**Ronda 14 (29 nov, tarde): peso por variable entre las mitades, medido en el público.** 8 envíos (los del día vencían).
Cada envío cambia el peso de una sola variable y deja las otras tres como W70. Como el puntaje se suma por variable, cada uno
mide exactamente el efecto de ese cambio. Mitades reconstruidas de `ens_w_A3_100.csv` y W70 (error máximo 0.001); CSV en
`submissions/pv/`.

| Variable | w = 0.4 | w = 1.0 | Óptimo (cuadrática) | Ganancia en el óptimo |
|---|---|---|---|---|
| RH | 0.52542 | 0.52532 | 0.57 | +0.00001 |
| T | 0.52538 | 0.52521 | 0.61 | +0.00001 |
| U | 0.52526 | 0.52537 | 0.77 | +0.00001 |
| V | 0.52530 | 0.52525 | 0.68 | +0.00000 |

W70 = 0.52543. Con el óptimo de cada variable: +0.00003, sin valor. 0.7 ya es casi óptimo en las cuatro: la mitad A5 pierde
de forma pareja en todas las variables, no en una sola.

**Ronda 14b (CV, `scripts/eval_grupos.py`): pesos de la mezcla por grupo.** Por 8 horas −0.0004; 00 / noche / día −0.0001;
mitades o tercios de altitud −0.0001; banda alta/baja −0.0001; 8 horas × altitud −0.0005. La mezcla actual (00 UTC aparte)
es la mejor: más grupos sobreajustan.

**Ronda 15 (CV, `scripts/eval_sesgo.py`): sesgo de temporada de W70 (predicción − verdad).**

| Variable | Corte 0 | Corte 1 | Corte 2 | Corrección con los cortes anteriores (1 ← 0, 2 ← 0–1) |
|---|---|---|---|---|
| RH (%RH) | +1.28 | −0.48 | −2.40 | −0.0006 a −0.0017 (cambia de signo: no) |
| **T (K)** | +0.09 | +0.03 | +0.14 | **por hora ×1.0: +0.0003 y +0.0014 (media +0.0008)** |
| U, V (m/s) | ±0.1 | | | ≤ 0 |

T sale sobreestimada sobre todo a las 12 UTC (07 h local): +0.26, +0.27 y +0.27 K en los 3 cortes. Hipótesis: la
regularización de los mapas lineales empuja la hora más fría hacia la media del día. Corrección candidata (media OOF de los
3 cortes, se resta a T): 00 0.012 · 03 0.081 · 06 0.019 · 09 0.007 · **12 0.264** · 15 0.133 · 18 0.124 · 21 0.049 K.
CSV: `submissions/sesgo/ens_W70_sesgo_T_hora_100.csv` (público **0.52642**, +0.0010 sobre W70; el CV secuencial predecía +0.0008). Es un posproceso tipo MOS,
validado solo con el pasado; también sirve para el producto. W70 (OOF y test) quedó guardado en `_ultimo/w70_oof_test.npz`.
Por altitud (2, 3 o 5 grupos), por banda o por píxel no suma (`scripts/diag_sesgo_t.py`): +0.00056 a +0.00082 contra
+0.00083 solo por hora. A las 12 UTC el sesgo es casi igual en valles y cumbres (+0.29, +0.26, +0.25 K por tercio).

**Ronda 16 (29 nov, noche): más posprocesos sobre W70T, todos validados en secuencia (corte 1 ← 0, corte 2 ← 0–1).**
Solo la corrección de T por hora era real; el resto no pasa:

| Prueba | Corte 1 · corte 2 | Script |
|---|---|---|
| Fuerza de la corrección de T ×1.25 / ×1.5 / ×2; más peso al corte reciente | −0.0002 a −0.0016 en el corte 1 | `diag_recal.py` |
| Recalibración de amplitud (anomalía espacial y media del dominio, por hora o global) | γ ≈ 0; todas ≤ 0 en promedio | `diag_recal.py` |
| Patrón espacial del sesgo (sin el nivel) | −0.0002 a −0.0148 | `diag_patron.py` |
| Rotación del viento (C de 2×2) | C ≈ 0; ≤ 0 | `diag_patron.py` |
| RH coherente con la corrección de T (Clausius-Clapeyron) | −0.0001 · +0.0007: el corte 2 sube por la deriva de RH, no por física (la RH de 12 UTC no sale baja: +0.78, −0.09, −0.58) | `diag_calib.py` |
| Calibración por deciles de la predicción | todas < 0 | `diag_calib.py` |
| Sesgo de T condicionado a la RH o al viento predichos | mixtos | `diag_sesgo_cond.py` |

Perfil del error por hora (`diag_horas.py`): las 00 UTC ya están casi perfectas (RMSE/c 0.07–0.16; 0.2–3 % del ECM). Lo
peor es el viento V de la tarde (21 UTC: 0.84; 21 % del ECM de V) y la RH de la madrugada (09–12 UTC: ~19 % cada hora).

**Ronda 17 (29 nov, noche): U-Net de B1 especialistas por franja horaria** (tanda `esp` de `modal_b1.py`, opción
`horas_train` de `run_b1.py`; noche 02–13 UTC, día 14–22 UTC; receta de las U-Net con bandas, 3 semillas; ~US$0.50;
`scripts/eval_esp.py`). En sus propias horas rinden menos que la U-Net general: −0.0013 a −0.0042. Sumadas a W70:
±0.00002. La U-Net general ya distingue la hora (FiLM) y el especialista pierde los datos de las otras horas.

**Ronda 18 (29 nov, noche): opción 1a, U-Net de la base con canales físicos del GFS** (Fable B.2, versión corta;
`scripts/run_nn_fis.py`, copia aparte que no toca `src/hackathon/nn.py`; base MOS subida al volumen en `_mos/`;
`scripts/eval_basefis.py`; ~US$0.75).

| U-Net | CV con canales físicos (3 semillas) | Original (6 semillas) | Correlación de errores |
|---|---|---|---|
| CNN (`unetfis_cnn`) | 0.47008 | 0.47024 | 0.946 |
| GRU (`unetfis_gru`) | 0.47462 | 0.47715 | 0.937 |

Sumadas a W70 como piezas extra: −0.0001 (en una mitad) y −0.0002 (en ambas). Los canales físicos no mejoran la base, así
que rehacer la cadena completa (opción 1b, US$8–12) tampoco pagaría. Descartado.

**Ronda 19 (29 nov, 21 h Lima): cobertura de humedad, aprobada por el usuario.** Un solo envío: W70T + 1.198 %RH
(`submissions/sesgo/ens_W70T_RH120.csv`) → público **0.52810** (+0.0017 sobre W70T). Por el tamaño de la mejora, el sesgo
de RH en los ~10 días públicos ronda −1.7 %RH (el modelo se queda corto en humedad), en la línea del último corte del CV
(−2.4). No está validado en el CV y el privado (~23 días) puede diferir: marcar como finales W70T + RH y W70T (Kaggle toma
la mejor de las dos en el privado). No seguir ajustando el desplazamiento contra el público: eso sí sería sondeo.

**Ronda 20 (29 nov, noche): tercera familia, aprobada por el usuario.** Etapa 1 `bmvh`: los 6 canales cinemáticos
estandarizados por hora del día, con μ y σ comunes a todas las celdas (`estd_hora`, opción `fis_anom_modo` en
`etapa1_fisica.py`) → fishv. U-Net con bandas: tanda `bndh` (b1fhn). Evaluación: `scripts/eval_fam3.py`. ~US$1.5.

| | Gran escala 15 km | CV de la mitad | Público (sola, sin correcciones) | Público − CV |
|---|---|---|---|---|
| A''' (global) | 0.64375 | 0.52260 | 0.52486 | +0.00226 |
| **A4 (por hora)** | **0.64314** | **0.52163** | **0.52388** | **+0.00225** |
| A5 (por celda y hora) | 0.64886 | 0.52788 | 0.52286 (versión de X2) | −0.0046 |

Errores de A4 y A''': correlación 0.9984 (A''' y A5: 0.9915). Todas las mezclas con A4 bajan el CV (−0.00004 a −0.0026).
Descartada. Hallazgo: A4 se traslada igual que A''', así que lo que hace fallar a A5 en jul–ago es la climatología **por
celda**, no restar el ciclo diario. Para el producto: evitar climatologías por celda (Fable ya lo advirtió para diciembre).

**Ronda 21 (29 nov, noche): pruebas de la ronda 7 de expertos (Astra, Fable, Hydrogen y DeepSeek).** CPU, ~US$0.20.
Scripts `diag_sesgo_rh_r7.py` y `diag_techo_r7.py`.

| Propuesta | Resultado |
|---|---|
| Fable P2 · nivel de RH de julio con la relación lenta GFS → WRF | No pasa su compuerta (1 de 4 casos). Para el test estima un sesgo de +4.1 %RH (signo contrario al público, −1.7); con corrección encogida, cortes −0.0002 / 0.0000 / +0.0020 |
| Hydrogen P1 · sesgo de RH según el régimen del GFS (ridge por hora) | −0.0004 / −0.0007 (λ = 50) y −0.0004 / −0.0009 (λ = 200) |
| DeepSeek P2 · ridge por hora sobre T y RH | −0.0035 / −0.0010 |
| Astra P2 · residuo ponderado por parecido de días | −0.0028 / −0.0005; soporte del test 52 % (su compuerta pide 80 %) |
| Fable P1 · σ del sesgo privado frente al público | Serie diaria OOF: 44 días, desvío 2.79, autocorrelación 0.57. σ = 1.10 si los días públicos son al azar; 2.92 si son los 10 primeros |
| Hydrogen P2 · bandas de valle/cresta (TPI) y de pendiente | Oráculo 0.747 → 0.757 (TPI), 0.763–0.764 (pendiente x o y), 0.776 (todo). Es la idea de las «laderas» de la ronda 6 (oráculo 0.771), cuya versión predicha empeoró la mezcla (0.52527 → 0.52488) |
| Astra · techo del viento a las 15–21 UTC | Bandas verdaderas +0.043; con la pendiente dentro de la banda, +0.050 (la pendiente aporta +0.0066). Pasa sus compuertas de techo, pero falta predecirlo y las pruebas parecidas (laderas, sector, régimen) no convirtieron |

Pareja de finales (centro −1.7 %RH; Δ esperado en el privado frente a W70T + 0 y W70T + 1.2): (+1.2, +2.6) +0.00045 / +0.00079;
(+1.2, +3.0) +0.00045 / +0.00110; (+0.8, +2.6) +0.00048 / +0.00118 (días al azar / público = primeros 10 días).
Recomendación: mantener W70T + 1.2 y cambiar la segunda final de W70T + 0 a W70T + 2.4 a 3.0.
Envío W70T + 2.4: público 0.52792. Con 0 (0.52642), +1.2 (0.52810) y +2.4 (0.52792), el óptimo público queda en ~+1.7
(sesgo de los días públicos ≈ −1.7, como se estimó). No se envía +1.7: sería ajustar contra el público (+0.00015). **Finales:
W70T + 1.2 (`ens_W70T_RH120.csv`) y W70T + 2.4 (`ens_W70T_RH240.csv`)**, que rodean ese óptimo; marcarlas en Kaggle antes del cierre.

**Ronda 22 (29 nov, medianoche): corrección de RH con forma («nivel × forma»). Gana en el CV y pierde en el público.**
Scripts `diag_forma_rh.py` y `diag_forma_t.py`; CSV en `submissions/forma/`.

Idea: en vez de sumar lo mismo a toda la RH, repartir el mismo promedio según la sensibilidad de cada píxel al error medio
del dominio (regresión por el origen del residuo sobre el residuo medio del instante) y según el decil de la RH predicha.

| Forma (× 1.0) | CV sin el corte: cortes 0 · 1 · 2 | CV solo con el pasado: 1 ← 0 · 2 ← 0–1 |
|---|---|---|
| Píxel | +0.00044 · +0.00031 · +0.00133 | +0.00025 · +0.00133 |
| Píxel × decil (la enviada) | +0.00099 · +0.00032 · +0.00140 | +0.00031 · +0.00140 |
| Píxel × hora × decil | +0.00120 · +0.00033 · +0.00114 | +0.00035 · +0.00114 |
| Hora | +0.00013 · +0.00001 · −0.00017 | 0.00000 · −0.00017 |
| Decil | +0.00051 · +0.00002 · +0.00012 | +0.00008 · +0.00012 |

**Público: W70T + 1.2 con forma (píxel × decil) = 0.52779, contra 0.52810 de la corrección pareja (−0.00031).** La covarianza
implícita entre la forma del CV y el sesgo de julio es ≈ 0: en julio el sesgo de RH no sigue el patrón por píxel de mayo–junio.
Es la misma lección que con A5: lo que se estima por celda en feb–jun no se traslada a jul–ago; lo que es común a todo el
dominio (sesgo de T por hora, nivel de RH) sí. No se envió la versión de +2.4.

La misma forma para T (sesgo por hora × sensibilidad del píxel) no suma ni en el CV (−0.0006 a +0.0002).
Ajustar con el público el nivel de T, U o V no conviene: σ (privado − público) = 0.049 K, 0.060 y 0.049 m/s, del mismo
tamaño que los niveles por corte (≤ 0.12); para la RH el nivel (1.7) sí supera a su σ (1.10).

**Ronda 23 (30 nov, madrugada): variante ajustada al tablero, aprobada por el usuario.** Con los tres puntajes públicos de la
humedad pareja (0 → 0.52642, +1.2 → 0.52810, +2.4 → 0.52792) se despeja el RMSE público de RH (7.55 con +1.2) y el óptimo:
+1.685 %RH. Con eso y el peso por variable medido en el público (RH 0.57, T 0.61, U 0.77, V 0.68):
`submissions/sesgo/ens_W70Tpv_RH168.csv` → **público 0.52828** (lo previsto: 0.52828). Es un ajuste contra los ~10 días
públicos, no una mejora del modelo: **no va como final**. Las finales siguen siendo `ens_W70T_RH120.csv` y
`ens_W70T_RH240.csv`, y hay que marcarlas a mano: sin marcar, Kaggle tomaría 0.52828 y 0.52810 y se perdería la cobertura de +2.4.

**Ronda 24 (30 nov, madrugada): ¿alguna mezcla de nuestros 50 envíos con puntaje sacaría más en el público?**
`scripts/lb_mezclas.py` (local, sin envíos; log `experiments/logs/lb_mezclas.log`). Usa la identidad
ECM(Σ w·p) = Σ w·ECM − ½ Σ w_k w_l ‖p_k − p_l‖²/n y los puntajes públicos de cada envío. Comprobada con 4 envíos que son
mezcla exacta de otros: error de −0.00012 a +0.00010.

| Mezcla | Público previsto | Lectura |
|---|---|---|
| Base (0.52828) + un solo envío, el mejor: 11 % de `ens_mega_muestra` (202 piezas, 26 nov) | +0.00020 | Del tamaño del error del cálculo |
| Base + cualquier otro envío | ≤ +0.00007 | Nada |
| Mezcla conjunta de 32 envíos, pesos ajustados a los puntajes públicos (ridge) | +0.0019 (Σ\|c\| = 4.6) a +0.0036 (Σ\|c\| = 26) | No fiable: extrapola con pesos grandes de ambos signos y ajusta 32 coeficientes a ~10 días públicos |

Conclusión previa al envío: la mezcla conjunta sería sobreajuste al tablero y no serviría como final.

**Envío de la mezcla conjunta (pedido por el usuario): `submissions/lb/ens_LB32_r1e3.csv` → público 0.52997** (previsto
0.53014; +0.00169 sobre la base). El cálculo resultó preciso también con pesos grandes (Σ|c| = 4.6); lo que sigue sin
saberse es cuánto de esa ganancia vale en el privado, porque los pesos salen de ~10 días públicos. Pesos guardados junto al
CSV (`*_pesos.txt` en los pasos siguientes). Recalculado desde la nueva base, el paso siguiente (contracción 1e-3) prevé
0.53044: `submissions/lb/ens_LB_paso2.csv` → **público 0.53031** (enviado con el visto bueno del usuario). Las finales no
cambian: W70T + 1.2 y W70T + 2.4, marcadas a mano.

**Ronda 25 (1 dic, mañana): tablero, partición del público y pruebas pendientes de la ronda 7.** El usuario fija como meta
0.55 con hasta US$15 más de Modal. Tablero del 1 dic: SciTeX 0.53031 (mezcla ajustada al tablero; finales 0.52810 y 0.52792),
La FLDSMDFR 0.52581 (subió +0.0046 con un envío el 1 dic 04:49 UTC), Los ByteChofas 0.52050, wslm 0.52009, GrupoZ 0.51922.
El margen de las finales sobre el segundo baja de +0.0068 a +0.0023. Documento para Fable, Astra y Hydrogen:
`docs/expertos/CONTEXTO_RONDA8_1DIC.md` (copia en Descargas); respuesta esperada `PROPUESTA_<NOMBRE>_RONDA8.md`.

*El público son días completos, no filas al azar* (`scripts/lb_particion.py`, local, sin envíos; log
`experiments/logs/lb_particion.log`). Con los 8 envíos «pv» del 29 nov (peso entre familias 0.4 y 1.0 en una sola variable)
la segunda diferencia del ECM público de cada variable vale 0.18 × la distancia² pública entre mitades.

| Variable | S(0.4) − S(0.7) | S(1.0) − S(0.7) | Distancia² entre mitades, todas las filas | Coef. de variación entre días |
|---|---|---|---|---|
| RH | −0.00001 | −0.00011 | 1.004 | 0.41 |
| T | −0.00005 | −0.00022 | 0.0167 | 0.34 |
| U | −0.00017 | −0.00006 | 0.0353 | 0.44 |
| V | −0.00013 | −0.00018 | 0.0321 | 0.41 |

RH público de W70 (despejado con los envíos 0 / +1.2 / +2.4): RMSE 7.68 (7.64–7.73 por redondeo), residuo medio +1.68 %RH;
con +1.2 queda en 7.51. Distancia pública / total en RH: 1.04 (0.94–1.13). Para T, U y V, si las filas fueran al azar los
RMSE / c públicos saldrían 0.325, 0.481 y 0.534 y la suma de las cuatro variables daría 1.64 cuando el puntaje exige 1.90:
cociente 0.87 (0.85–0.89 por redondeo), no 1.00 → **filas al azar descartado**. Con el reparto del CV, en los días públicos
las familias se separan un 13–24 % más que en el promedio del test (10 días al azar de 33: p5–p95 0.82–1.19). Un bloque
seguido de ~10 días desde el 10–11 de julio cuadra con las cuatro variables, pero no es concluyente (2 restricciones, 2
parámetros). Consecuencia: lo ajustado al tablero se ajusta a ~10 días que no son los del privado; las finales no cambian.

*Astra · viento de ladera a las 15, 18 y 21 UTC* (`scripts/diag_viento_r8.py`, CPU; log `experiments/logs/diag_viento_r8.log`).
Ridge de rango 4 (λ = n/4) de 72 predictores del GFS (3 × 3 regiones; historia desde las 06 y las 12 UTC) hacia las
coordenadas de U y V en la base de bandas (y pendiente dentro de la banda); se inyecta con peso 0.25 sobre W70. La
comprobación con coordenadas verdaderas reproduce el techo (+0.04302 y +0.04960).

| Variante (peso 0.25) | Δ score | Cortes 0 · 1 · 2 | IC 90 % |
|---|---|---|---|
| 1 · bandas, GFS instantáneo | −0.00078 | −0.00055 · −0.00038 · −0.00140 | [−0.00130, −0.00027] |
| 2 · bandas, historia de la mañana | −0.00072 | −0.00054 · −0.00030 · −0.00133 | [−0.00119, −0.00024] |
| 3 · bandas + pendiente, historia (principal) | −0.00087 | −0.00062 · −0.00041 · −0.00159 | [−0.00144, −0.00032] |

**No pasa la compuerta.** Las coordenadas del predictor son peores que las que ya tiene W70 (RMSE 4.49 contra 3.68 en U y
4.30 contra 3.65 en V) y sus errores están correlacionados 0.81–0.83: el peso óptimo es ≈ 0.02. Aporte de la historia
+0.00005; de la pendiente −0.00015. Ningún rango (1 a completo), λ (0.25 n a 4 n) ni peso (0.1: −0.00003) da positivo.

*Hydrogen P4 · GBDT local sobre el residuo de la etapa 1* (`scripts/diag_gbdt_r8.py`, imagen con scikit-learn; log
`experiments/logs/diag_gbdt_r8.log`). HistGradientBoosting por variable, común a los 98 bloques, con 172 predictores
(vecindad 3 × 3 del GFS con 18 canales, relieve del bloque, hora y la predicción de la red); validación secuencial.

| α | Corte 1 (← corte 0) | Corte 2 (← cortes 0–1) | Ambos |
|---|---|---|---|
| 0.10 | −0.00090 | +0.00034 | −0.00029 |
| 0.25 | −0.00310 | +0.00052 | −0.00133 |
| 0.50 | −0.00895 | −0.00008 | −0.00461 |

**No pasa** (pedía ≥ +0.0015 en la gran escala de 15 km en cada corte). En muestra baja el residuo de V un 10–15 %; fuera
de muestra solo mejora algo T (el sesgo por hora que ya se corrige aparte).

*Hydrogen P3 · familia «por escena»* (`estd_escena` y variantes `bmve`, `bmve14` y `bmve_ref` en `scripts/etapa1_fisica.py`;
cribado con semillas 10–14 en 3 GPU, ~US$0.8; `scripts/eval_r8.py`; logs `etapa1_r8.log` y `eval_r8.log`). Los canales
físicos se estandarizan dentro de cada instante (media y desvío espaciales de la escena 17 × 13), sin estadísticas del train.

| Variante | 15 km | Bandas | B1 lineal de bandas, sola | Correlación con el control (3 km) | Combinada con el control |
|---|---|---|---|---|---|
| bmve (6 cinemáticos por escena) | −0.00006 | −0.00013 | −0.00013 | 0.9969 | +0.00026 (+0.0003 · +0.0004 · +0.0001) |
| **bmve14 (los 14 por escena)** | +0.00017 | +0.00039 | **+0.00028** (+0.0003 · +0.0004 · +0.0002; IC 90 % [−0.0004, +0.0010]) | **0.9947** | **+0.00083** (+0.0009 · +0.0010 · +0.0006) |
| q_ref (por celda y hora, la de A5) | +0.00369 | +0.00466 | +0.00458 | 0.9871 | +0.00453 |

bmve rinde como el control, así que su +0.0003 al combinarse es lo que da pasar de 5 a 10 semillas; el efecto propio de
bmve14 queda en ~+0.0005 (3 de 3 cortes). No pasa la compuerta de Hydrogen (correlación < 0.994 y mejora significativa
sola), pero era la única prueba del día con signo positivo y no depende de la estación; por eso se corrió la versión
completa (abajo).

*Versión completa de la familia «por escena»* (etapa 1 final `bmve14` → `fisev`, 8 semillas; `combinar_e1.py fisev fiseva fisevb`:
gran escala de 15 km combinada 0.64321, contra 0.64375 de la global y 0.64314 de la familia por hora; tanda `bnde`, U-Net
b1fen 0.5114–0.5119; `scripts/eval_fam4.py`, log `eval_fam4.log`; mitades en `_ultimo/fam4_mitades.npz`).

| Mitad | CV | Cortes | Correlación de errores con A''' |
|---|---|---|---|
| A''' (global) | 0.52260 | | |
| A4 (por hora, ronda 20) | 0.52163 | 0.53685 · 0.51782 · 0.51020 | 0.9984 |
| **AE (por escena)** | **0.52187** | 0.53657 · 0.51877 · 0.51021 | **0.9973** |
| A5 (por celda y hora) | 0.52788 | | 0.9915 |

Mezclas w3·A''' + w4·AE + 0.3·A5: 60/10/30 y 50/20/30 → 0.52510 (+0.00003 sobre W70, 0.52507); 35/35/30 → 0.52505 (−0.00002,
IC 90 % [−0.0003, +0.0002]; cortes −0.0005 · +0.0005 · −0.0001); sin A5 (70/30/0) → 0.52266. **Descartada:** la señal del
cribado (+0.0005 en una pieza) no llega a la mezcla. Con esto, las tres propuestas pendientes de la ronda 7 quedan
cerradas sin ganancia; el mejor modelo sigue siendo W70T + RH (finales 0.52810 y 0.52792).

**Envío pedido por el usuario (1 dic, 15:55 UTC):** `submissions/fam4/ens_fam4_50_20_30.csv` (0.5·A''' + 0.2·AE + 0.3·A5, T por
hora y +1.198 %RH) → **público 0.52749, −0.00061 frente a la final (0.52810)**; el CV decía +0.00003. El control
`ens_fam4_70_0_30.csv` reproduce la final (dif. máx. 0.001). Con la identidad del ECM (término cuadrático +0.00022 para el
20 %), AE rinde ~0.004 menos que A''' en los días públicos, contra 0.0007 menos en el CV: la familia por escena tampoco
parece trasladarse a julio, aunque no use estadísticas del train (una sola medición; en el CV la mezcla 35/35/30 varió de
−0.0005 a +0.0005 por corte). Envíos usados el 1 dic UTC: 1 de 10.

Gasto del día en Modal: ~US$2.3 (app scitex-b1) de los US$15 que autorizó el usuario. En diciembre hay además US$2.02 de
otras apps del usuario.

**Ronda 26 (1 dic, mediodía): propuestas de la ronda 8 de Fable, Astra y Hydrogen.** Copias en
`docs/expertos/PROPUESTA_{FABLE,ASTRA,HYDROGEN}_RONDA8.md`. Los tres coinciden en el techo con la data oficial: Fable
0.529–0.532 (0.54 por mérito < 2 %; 0.55 < 0.5 %), Astra 0.530–0.535 (~1 % para +0.0219) e Hydrogen 0.531–0.534. Todo lo
comprobable se corrió en CPU (centavos); nada pasa su compuerta.

| Propuesta | Resultado | Veredicto |
|---|---|---|
| Hydrogen P2 (paso A) · alinear la media temporal de A5 con la de A''' por píxel y hora (`diag_alinea_r8.py`) | A5 sola: −0.0016 / −0.0022 / −0.0008 por corte; W70 con la A5 alineada: −0.0007. La parte «media» de la distancia entre familias no es mayor en el test que en el CV (15 días: 0.13–0.36 en ambos), así que no hay deriva de nivel que alinear | No pasa (pedía ≥ +0.0010 en el corte 2). Paso B (seudoetiquetas, GPU) no se corre |
| Hydrogen P1 (paso A) · estado «canónico» por ridge de rango reducido (`diag_r8b.py`) | Oráculo con K = 32: 0.574 (PCA 0.582); K = 196: 0.670 (PCA 0.711). Predicción lineal sola 0.426; correlación con A''' 0.838; como pieza de A''': −0.0014 | No pasa (pedía oráculo > 0.73). Paso B (GPU) no se corre |
| Astra · emulador de la evolución horaria del WRF, piloto con ridge común a los bloques (`eval_trayectoria_wrf.py`) | RMSE / c de las bandas de viento: GFS 0.937 · control directo 0.884 · **evolución libre 0.917** · W70 0.496 · con el WRF verdadero de la hora anterior 0.397. Mezcla: −0.0166 (α óptimo 0); el diagnóstico con WRF verdadero, +0.0392 | No pasa: la memoria existe, pero no se alcanza desde el GFS. Vía cerrada, como fijó Astra |
| Fable 2.1 · encoger U y V hacia la climatología con un solo k (`diag_r8b.py`) | En el CV k óptimo = 0.975 (cortes 0.987 / 0.898 / 1.070), ganancia +0.00009; k = 0.9 da −0.0007. Desvío de k entre ventanas de 10 días: 0.065, así que su compuerta pide k ≤ 0.80 en el público. En el test la distancia² a la climatología es 1.5–1.7 veces la del CV: la sonda k = 0.9 daría −0.0022 si el óptimo es 1 y +0.0022 si es 0.9 | Sin apoyo en el CV. Sonda pública (1 envío, CSV `_ultimo/ens_W70T_RH120_k90.csv`) a decisión del usuario |
| Fable 3.3 · ensanchar la pareja de finales a (+0.6, +2.8) | Cuentas de Fable reproducidas. Con la serie diaria OOF, σ(privado − público) = 1.10 con días al azar, 2.92 con los 10 primeros y **1.26–1.56 con un bloque central**. `lb_particion.py`: de los bloques seguidos de 10 días solo cuadran los que empiezan el día 8 o 9 (10–11 de julio); los primeros y los últimos 10 días quedan descartados. Ganancia de (+0.6, +2.8): +0.00002 (al azar) a +0.0002 (bloque central) | Nunca pierde, pero vale ≤ +0.0002. A decisión del usuario (2 envíos y volver a marcar) |
| Fable 3.2 · CV de horizonte largo | Fable y Astra recomiendan no correrlo | Cerrado |
| Fable 1.5 · curva de aprendizaje (50 / 75 / 100 % de los días) | Sin correr (~US$0.7). Mide el techo; no sube el puntaje | Opcional |

El control B del emulador es la medida más directa del techo: conocer el estado del WRF una hora antes valdría +0.039; el
GFS de superficie no lo trae. Finales sin cambio: W70T + 1.2 (0.52810) y W70T + 2.4 (0.52792).

**Ronda 27 (1 dic, mediodía): «haz A, B y C» del usuario.**

*A · sonda del viento de Fable.* `submissions/sonda/ens_W70T_RH120_k90.csv` (W70T + 1.2 %RH con U y V encogidos hacia la
climatología por píxel y hora, k = 0.9) → **público 0.52548, −0.00262 frente a la final (0.52810)**. Con la identidad
cuadrática (Σ F·D = 0.218 con las distancias de todo el test): **k óptimo de julio ≈ 1.01** (1.00 a 1.02 si la distancia
pública difiere ±10–15 %) y ganancia en el óptimo +0.00002. No pasa la compuerta (pedía ≥ +0.0008 y k ≤ 0.80). La amplitud
del viento del modelo es la correcta también en julio; no se toca.

*B · finales ensanchadas (Fable 3.3).* `submissions/sesgo/ens_W70T_RH060.csv` → **0.52749** (previsto 0.52749) y
`submissions/sesgo/ens_W70T_RH280.csv` → **0.52745** (previsto 0.52744). Cinco puntos de la curva de humedad: 0 → 0.52642 ·
+0.6 → 0.52749 · +1.2 → 0.52810 · +2.4 → 0.52792 · +2.8 → 0.52745 (RMSE público 7.68, residuo medio +1.68). **Finales nuevas:
W70T + 0.6 y W70T + 2.8**; frente a (+1.2, +2.4) valen +0.00002 (días al azar) a +0.0002 (bloque central) y nunca pierden.
El usuario debe marcarlas a mano en Kaggle (y desmarcar las anteriores si las había marcado). Envíos del 1 dic UTC: 4 de 10.

*C · curva de aprendizaje (Fable 1.5).* Opción `frac_dias` en `scripts/etapa1_fisica.py` (se quitan bloques de 5 días al
azar; sorteo anidado y común a las semillas; épocas en proporción para igualar los pasos); variantes `lc50a/b` y `lc75a/b`
(familia global bmv3, semillas 10–14, 3 cortes) contra `bmve_ref` (100 %). `scripts/eval_curva_r8.py`, logs
`etapa1_curva_r8.log` y `eval_curva_r8.log`. Red sola, sin combinar con el ensamble:

| Días de entrenamiento | Gran escala de 15 km | 21 km | Bandas | A 3 km (B1 lineal de bandas) |
|---|---|---|---|---|
| 50 % (dos sorteos) | 0.61771 (0.62522 · 0.61019) | 0.66313 | 0.58807 | 0.48974 |
| 75 % (dos sorteos) | 0.63290 (0.63235 · 0.63344) | 0.67726 | 0.60435 | 0.50602 |
| 100 % | 0.63951 | 0.68218 | 0.61157 | 0.51330 |
| Ganancia 50 → 75 % | +0.0152 | +0.0141 | +0.0163 | +0.0163 |
| **Ganancia 75 → 100 %** | **+0.0066** | +0.0049 | +0.0072 | **+0.0073** |

Lectura con la tabla de Fable (< 0.003 techo medido · 0.003–0.006 limitado por datos · > 0.006 techo mal estimado): **el
sistema está limitado por la cantidad de días con etiquetas**, no solo por la información del GFS. Extrapolando
error(n) = a + b·n^(−α): con el exponente ajustado (α ≈ 1.3–1.4) faltarían +0.013 a +0.016 con datos infinitos; con α = 1,
+0.020 a +0.022. Con un traslado de ~65 % a la mezcla final, eso sería 0.536–0.542: más datos del mismo tipo sí llevarían
cerca de 0.54. Pero ya se usa el 100 % de los días oficiales (123 con etiquetas de 134 de calendario; ronda 31) y la regla 7d no permite traer más, así
que el techo práctico no cambia. Lo que sí cambia es el diagnóstico: las palancas que quedan son las que «equivalen a más
datos», y las probadas (ruido suave +0.0013; mixup, bagging y objetivos suavizados ≤ 0) ya están agotadas.

Gasto del 1 dic en Modal: ~US$3.6 (app scitex-b1) de los US$15 autorizados.

**Ronda 28 (1 dic, 12:40 Lima): paso 3 de las mezclas ajustadas al tablero, pedido por el usuario («sube las tres»).**
`scripts/lb_mezclas.py` con los 67 envíos puntuados (los 4 del día añaden direcciones), base `ens_LB_paso2.csv` (0.53031),
50 candidatos (opción `todos`); log `experiments/logs/lb_mezclas_paso3.log`.

| Archivo (`submissions/lb/`) | Contracción | Σ\|c\| | Previsto | **Público** | Error |
|---|---|---|---|---|---|
| `ens_LB_paso3_r1e3.csv` | 1e-3 | 3.0 | 0.53076 | **0.53073** | −0.00003 |
| `ens_LB_paso3_r3e4.csv` | 3e-4 | 7.7 | 0.53128 | **0.53114** | −0.00014 |
| `ens_LB_paso3_r1e4.csv` | 1e-4 | 16.4 | 0.53205 | **0.53165** | −0.00040 |

El mayor peso va a alejarse de la mezcla con la familia por escena (`ens_fam4_50_20_30`, −0.4 a −2.2), que el público
castigó. **Récord visible: 0.53165.** No son mejoras del modelo ni finales: ajustan pesos a los ~10 días públicos.
**Finales: `ens_W70T_RH060.csv` y `ens_W70T_RH280.csv`, a marcar a mano** (sin marcar, Kaggle tomaría estas mezclas).
Tablero: SciTeX 0.53165 · La FLDSMDFR 0.52581 · GrupoZ 0.52061 · Los ByteChofas 0.52050. Envíos del 1 dic UTC: 7 de 10.

**Paso 4 (1 dic, 12:44 Lima, «subelo»):** `submissions/lb/ens_LB_paso4_r1e4.csv` (contracción 1e-4, 53 candidatos, base
`ens_LB_paso3_r1e4.csv`; log `lb_mezclas_paso4.log`) → **público 0.53206** (previsto 0.53247; esperado 0.5320–0.5322 tras
descontar el error de los pasos anteriores). **Récord visible: 0.53206.** Rinde +0.0004 sobre el paso 3: la técnica se
agota. No es final. Envíos del 1 dic UTC: 8 de 10.

**Paso 5 (1 dic, 12:48 Lima, «sube 1, el más agresivo»):** `submissions/lb/ens_LB_paso5_r1e4.csv` (contracción 1e-4, 54
candidatos, base `ens_LB_paso4_r1e4.csv`; log `lb_mezclas_paso5.log`) → **público 0.53214** (previsto 0.53256). Solo
+0.00008 sobre el paso 4: la técnica está agotada con los envíos actuales. **Récord visible: 0.53214**; no es final.
Tablero a esa hora: SciTeX 0.53214 · **La FLDSMDFR 0.52636** (subió de 0.52581 a las 17:46 UTC) · GrupoZ 0.52099. El margen
de las finales (0.52749 y 0.52745) sobre el segundo queda en +0.0011. Envíos del 1 dic UTC: 9 de 10.

**Ronda 29 (1 dic, 13:20 Lima): «el submission más agresivo» pedido por el usuario → público 0.53397.**
`scripts/lb_exacto.py` (local; logs `lb_exacto_ajusta.log` y `lb_exacto_mezcla.log`). Tres cambios frente a `lb_mezclas.py`:

1. **Distancias en los días públicos.** Se calculan las distancias entre los 72 envíos día por día (33 días × 4 variables) y
   se ajustan pesos por día (una «campana»: eps + gaussiana) y el reparto del error entre T, U y V para que la identidad
   cuadre en las 19 mezclas exactas con puntaje (pv, desplazamientos de RH, promedios, mezclas LB). Los puntajes no
   distinguen bien entre «todo el test» y un bloque central (χ² 50 contra 35), así que la mezcla final promedia 5 modelos.
2. **Linealización por perfil.** La diferencia de puntaje de cada envío con W70 se reparte entre variables en proporción a su
   distancia a W70 en cada una (exacto cuando solo cambia una variable). Esto explicaba casi todo el error de los pasos
   agresivos anteriores: el residuo de las relaciones baja de 6.6e-5 a 3.5e-5 con todas las filas.
3. **Archivos fiables.** Se excluyen 6 CSV locales modificados después de enviarse (`ens_promedio_diverso`,
   `gbm_resid_sin_eof`, `ens_stack_todos`, `ens_stack_00utc`, `ens_23_libre_gfs_r2_gfs_r2_b7`,
   `ens_liviano_enc_gfs_r2_gfs_r2_b7`): con ellos el cálculo prometía 0.557, un artefacto de archivo y puntaje que no casan.

El modelo reproduce las mezclas ya puntuadas con error ≤ 0.00015 (paso 5: 0.53199–0.53208 contra 0.53214 real). Con los 35
envíos buenos (S ≥ 0.514) el óptimo es 0.5323: ahí ya no quedaba margen. Lo que suma es añadir como direcciones los 11
ensambles antiguos limpios (S 0.488–0.503) con pesos moderados (−0.31 a +0.36) y contracción proporcional a su
incertidumbre de linealización. `submissions/lb/ens_LB_exacto.csv` (46 direcciones, contracción 3e-6 + 1000·e²):
previsto 0.53414 → **público 0.53397** (error −0.00017). **Récord visible: 0.53397.** No es final ni mejora del modelo.
Tablero: SciTeX 0.53397 · La FLDSMDFR 0.52636 · Los ByteChofas 0.52115 · GrupoZ 0.52099. Envíos del 1 dic UTC: 10 de 10.
**Finales: `ens_W70T_RH060.csv` y `ens_W70T_RH280.csv`, a marcar a mano.**

**Ronda 30 (1 dic, 22:30 Lima): cierre del modelo y pedido de la ronda 9 (privado).** El usuario cierra la parte del
modelo y pide una última ronda a los expertos, ahora para subir el privado. Registro completo en
`docs/CIERRE_MODELO_1DIC.md`; pedido en `docs/expertos/CONTEXTO_RONDA9_1DIC.md`, solo a Fable y Astra (Hydrogen no pasó
ninguna compuerta en las rondas 7 y 8).

*Corrección de una cuenta anterior.* Le había dicho al usuario que marcar la mezcla del tablero como final podía costar
0.005 en el privado si no se traslada. Eso vale cara a cara. Pero Kaggle toma la mejor de las dos finales, así que con la
mezcla en una sola final el peor caso es perder la cobertura del nivel de humedad: 0.0005 a 0.0008. Cuentas (local):

- Desvío de `ens_LB_exacto.csv` frente a W70T + 1.2, sin la media: RH 1.19, T 0.113, U 0.208, V 0.191. Su nivel de RH queda
  en +1.67, el óptimo público.
- Costo de moverse en una dirección que solo es ruido: Q = Σ F_v·D_v² = 0.0049, con F_v = 1 / (8 · RMSE_v · c_v).
- Ganancia pública sobre la final centrada: 0.0057, así que L = 0.0106. Cara a cara empata con τ = 0.46.
- Privado esperado frente al par actual, con δ ~ N(0, 1.4) para el nivel de RH:

| Par de finales | τ = 0 | 0.25 | 0.5 | 0.75 | 1 |
|---|---|---|---|---|---|
| +0.6 y (+2.8 con 30 % de la mezcla) | −0.0002 | +0.0002 | +0.0006 | +0.0012 | +0.0017 |
| +0.6 y (+2.8 con 50 % de la mezcla) | −0.0005 | +0.0001 | +0.0008 | +0.0017 | +0.0028 |
| +1.7 y la mezcla entera | −0.0008 | −0.0008 | −0.0004 | +0.0023 | +0.0049 |
| La mezcla a +0.6 y a +2.8 | −0.0049 | −0.0022 | +0.0004 | +0.0031 | +0.0057 |

La decisión depende de τ, que no se conoce. Se pide a Fable la distribución previa y el diseño de la simulación con mayo y
junio. Finales sin cambio hasta entonces: `ens_W70T_RH060.csv` y `ens_W70T_RH280.csv`.

*Retractación (2 dic).* El usuario preguntó por qué se seguían proponiendo mezclas si lo que se busca es un modelo mejor.
Tiene razón:
- la mezcla del tablero no es un modelo: repondera 46 envíos para los días públicos, sin usar el GFS;
- no se puede correr en la app ni rehacer en el notebook, y el reglamento pide el mismo modelo en el envío y en el producto.

Se descarta cualquier dosis de la mezcla en las finales; la tabla de arriba queda solo como registro. La ronda 9 se
reescribió para preguntar si hay un modelo mejor para el privado. También se corrigió una nota del producto: si la app
corre la familia global sin A5, no sería el modelo enviado. Lo más simple es que la app corra W70T con el nivel de RH de
una de las finales.

**Ronda 31 (2 dic, 11:00 Lima): respuestas de la ronda 9.** `docs/expertos/PROPUESTA_{FABLE,ASTRA}_RONDA9.md`. Los dos
responden que no hay un modelo mejor alcanzable con la data oficial en uno o dos días.

| | Fable | Astra |
|---|---|---|
| Probabilidad de subir el privado ≥ +0.002 | 4 % | 6 % |
| Probabilidad de ≥ +0.005 | menos de 1 % | 1 % |
| Única propuesta | Contar si el pipeline deja fuera horas con etiquetas (5 min) | Base liviana con canales físicos (B.2 completa), con una prueba parcial antes: Δ ≥ +0.0007 para entrenar y ≥ +0.003 para cambiar una final |
| Par de finales | Mantener (+0.6, +2.8), simétrico: vale +0.0005 a +0.0010 frente a una sola final | Mantener: el signo del nivel de RH privado es indeterminado |
| Modelo de la app | El de la final 1 (+0.6). W70T si corre bien y los canales de A5 están en rango en diciembre; si no, las dos finales pasan a A'''T (−0.0006 en el público, 0.04 puntos de 100) | W70T completo, con +0.6 |
| No harían | Seudoetiquetas (2 %), B.2 completa (2 %), otro nivel de RH (3 %), par asimétrico, mezclas del tablero | Seudoetiquetas, emulador, nivel de RH con el tablero, correcciones por celda, mezclas |

Otros números de Fable: con la curva de aprendizaje, un día más con etiquetas vale ~+0.0001 (para +0.002 harían falta ~28
días; para +0.005, ~113); con el par actual, 65–70 % de quedar primeros si el rival no mejora; quedar 0.005 detrás cuesta
0.33 puntos de 100.

*Comprobación de Fable (`scripts/diag_horas_r9.py`, local; lectura de `data.py`, `etapa1_bandas_final.py`, `run_b1.py`,
`run_nn.py`).*

- `train.npz` trae 2,935 horas de las 3,216 del 18 feb al 30 jun. Las 281 que faltan son huecos del archivo oficial:
  11 días sin ninguna hora (21–25 mar, 24–27 abr, 31 may y 22 jun; 264 h) y 17 horas sueltas en 9 días parciales.
- **Días con etiquetas: 123** (114 completos y 9 parciales), no 134. Los 134 son días de calendario. El pedido de la ronda 9
  decía «134 días»; el error no cambia las conclusiones.
- El pipeline no descarta nada. La etapa 1, el B1 y la base entrenan con todas las horas anteriores al corte
  (`np.where(tr)[0]`): 1,880, 2,239 y 2,599 en los cortes y 2,935 en el ajuste final. Las 230 horas con el contexto
  t−12 … t+6 incompleto se conservan, con la hora disponible más cercana (`shift_idx`). No hay NaN. El modelo de las 00 UTC
  usa solo las 123 filas de esa hora, por diseño.
- **Horas recuperables: 0. Con la compuerta de Fable (< 72 horas), no se hace nada.**

*Prueba de Astra: sin correr.* La ronda 18 ya midió la ruta directa a 3 km con los mismos cortes: −0.0001 (una mitad) y
−0.0002 (ambas), con peso ~0 para las piezas físicas en el viento. Falta la ruta de la gran escala de la base, que pesa
~0.33 frente a la red de etapa 1. Fable estima el total en ~+0.0003 y la compuerta de Astra pide +0.0007. Las predicciones
`unetfis_*` están en el volumen de Modal, no en local. Recomendación al usuario: no correrla y cerrar el modelo.

**Ronda 32 (2 dic, 11:40 Lima): prueba parcial de Astra, pedida por el usuario («busca el mejor modelo con esa
propuesta»).** `scripts/eval_basefis_r9.py`, log `experiments/logs/eval_basefis_r9.log`. Modal, CPU, 10 min, US$0.11.

*Qué se midió.* Las dos redes de la base liviana que ya tienen versión con canales físicos del GFS (`unetfis_gru` por
`unet_optuna_6s` y `unetfis_cnn` por `unet_opt30_cnn_6s`; 3 semillas contra 6) entran en la base, y el cambio se sigue
hasta W70T por las dos rutas:

- **directa:** la base es una pieza de la mezcla de cada mitad;
- **escala:** la gran escala de la base entra en mixdp → mixfis{z, zm, b, bm} (bloques de 15 y 21 km) → B1 lineal,
  temporal y U-Net; y sus bandas entran en las bandas combinadas → B1 lineal de bandas y secuencial.

Se recalculó exacto la base, las mezclas de gran escala (α honesto por corte; las guardadas se reproducen con error
1.5e-5), las piezas lineales y los pesos de la mezcla. Las U-Net de B1 no guardan pesos por corte, así que su cambio se
calculó con los pesos del ajuste final (48 redes): f(gran escala nueva) − f(gran escala original). Control: W70 original
0.52507252, idéntico al guardado.

*Compuerta fijada antes de correr* (en el encabezado del script): variante S (sustitución) con las dos rutas, Δ ≥ +0.0007
en W70T + 0.6 %RH, positivo en al menos 2 de 3 cortes, positivo en el más reciente y positivo con + 2.8. Zona intermedia
propia (+0.0005 a +0.0007): completar las semillas 3–5 y repetir. La variante A (adición) solo informa.

| | Base a 3 km | Gran escala de la base, 15 km | W70T + 0.6 | Por corte | IC 90 % | W70T + 2.8 |
|---|---|---|---|---|---|---|
| Original | 0.49630 | 0.62796 | 0.52592 | | | 0.52284 |
| S · solo la ruta directa | | | +0.00003 | +0.00005 / −0.00009 / +0.00014 | [−0.00005, +0.00011] | +0.00006 |
| S · solo la ruta de gran escala | | | +0.00013 | +0.00007 / −0.00001 / +0.00033 | [−0.00002, +0.00028] | +0.00017 |
| **S · las dos rutas** | 0.49773 | 0.62939 | **+0.00015** | +0.00010 / −0.00009 / +0.00045 | [−0.00004, +0.00034] | +0.00021 |
| A · las dos rutas | 0.49755 | 0.62932 | +0.00002 | +0.00006 / −0.00027 / +0.00030 | [−0.00015, +0.00020] | +0.00006 |

- **No pasa la compuerta:** +0.00015 frente a +0.0007, y el IC 90 % no llega a +0.0007. Tampoco cae en la zona intermedia.
  Según el protocolo de Astra, se elige W70T y se cierra.
- **Por qué no llega.** Los canales físicos sí mejoran la base (+0.0014 a 3 km con solo dos redes y la mitad de semillas),
  pero al modelo final llega la décima parte. La base pesa 14–28 % en la gran escala combinada ((1 − α) de mixdp por
  (1 − α) de mixfis) y poco en la mezcla final, y la etapa 1 ya usa esos mismos canales. La gran escala de mixfisz sube
  de 0.64228 a 0.64267.
- Δ RMSE / c por variable en S: RH −0.0001, T −0.00004, U −0.0004, V −0.0001.
- Por hora, las 00 UTC bajan −0.0023 igual en S y en A: la mezcla de las 00 UTC se ajusta con ~44 filas y es inestable.
  Con las 00 UTC del original, S da +0.00020 y A +0.00007 (`sse_*` en `_ultimo/basefis_r9.npz`). No cambia el veredicto.
- **Versión completa** (las 4 redes, 6 semillas): costaría US$3–4 y medio día, y falta regenerar la base RRR de
  `unet_brrr_6s`. Con el traslado medido daría ~+0.0003 (0 a +0.0007): menos de lo que el público distingue (±0.001) y
  lejos del +0.003 que Astra pide para cambiar una final. Coincide con lo que estimó Fable (+0.0003). No se corre.
- Nota: el ensamble liviano rehecho con el registro actual difiere del guardado el 26 nov (máx |dif| 1.12). La prueba
  trabaja con diferencias sobre la base guardada, así que no la afecta.

Gasto de Modal en diciembre (app scitex-b1): US$3.70 de los US$15 autorizados.

**Ronda 33 (2 dic, tarde): W70T sin B', la versión con pesos guardados para la app.** `scripts/eval_sinBp.py`, log
`experiments/logs/eval_sinBp.log`, Modal CPU (~US$0.05). La mitad A5 se arma sin las piezas B' (base 23 libre, B1 lineal
sobre mixdp23 y U-Net `b1d23`, sin pesos guardados); todo lo demás tiene pesos.

| | W70 CV | W70T + 0.6 | Cortes (W70T + 0.6) | W70T + 2.8 |
|---|---|---|---|---|
| Con B' (finales actuales) | 0.52507 | 0.52592 | 0.54110 / 0.52134 / 0.51548 | 0.52284 |
| Sin B' | 0.52498 | 0.52583 | 0.54104 / 0.52115 / 0.51544 | 0.52274 |
| Diferencia | −0.00009 | **−0.00010** (IC90 −0.00013 a −0.00007) | | −0.00010 |

- En el test cambia muy poco: RMS de la diferencia RH 0.036 %RH, T 0.015 K, U 0.008, V 0.007 m/s.
- El centro de RH no cambia (+1.67 frente a +1.68): el par + 0.6 / + 2.8 sigue valiendo.
- CSV: `submissions/sesgo/ens_W70T_sinBp_RH060.csv` y `ens_W70T_sinBp_RH280.csv`. **Enviado `ens_W70T_sinBp_RH060.csv` (2 dic, 12:09 Lima, ref. 59263504): público 0.52739**
  (−0.00010 frente a 0.52749, igual que en el CV). Propuesta: marcarlo como final en lugar de `ens_W70T_RH060.csv`.


**Ronda 34 (2 dic, noche): paquete del modelo del producto (W70T sin B' + 0.6).** Detalle en `docs/MODELO_PRODUCTO_W70T.md`.

- **Inferencia:** `src/hackathon/w70t.py` (`ModeloW70T.predecir(X, tiempos)`) va del GFS crudo a la salida final. El
  contexto es «train oficial + horas nuevas», así que las normalizaciones salen del train, igual que en el entrenamiento.
- **Piezas lineales:** se reajustan exactas al cargar, porque dependen solo de la verdad del train. Así no hay que guardar
  ~1.5 GB de coeficientes.
- **Exportación:** `scripts/exportar_w70t.py` (log `exportar_w70t.log`) produce `modelo_w70t/`: 101 archivos de pesos,
  722 MB, y `w70t_parametros.json` (α, pesos de las bandas, pesos de mezcla, sesgo de T y + 0.6).
  - Control: los pesos exportados rehacen la submission con diferencia 0.000.
  - Los α rehacen las grandes escalas guardadas con diferencia 1.5e-5.
- **Verificación solo desde los pesos:** `scripts/verificar_w70t.py` (log `verificar_w70t.log`, Modal CPU, 23 min).
  - Base del motor: 6e-5.
  - Grandes escalas `mixfis*`: 2e-3.
  - U-Net de B1: hasta 0.03 %RH.
  - **Final contra `ens_W70T_sinBp_RH060.csv`: RH 0.008 %, T/U/V 0.002** (media RH 8e-4); las diferencias vienen de GPU contra CPU.
  - Prueba de ventana: con 10 días de GFS, las 68 horas interiores salen idénticas al test completo.
- **Helada:** recalibrada con el OOF honesto del modelo (CV 0.52583), en `calibracion_tmin_w70t.json`.
  - Error de la mínima: 1.10 / 1.01 / 0.94 °C.
  - BSS a 0 °C: 0.30 / 0.36 / 0.54 (A': 0.33 / 0.39 / 0.53).
- **Tiempo:** una ventana de 10 días tarda ~9 min con 8 CPU. Conviene correrlo como tarea programada cada 6 h.


**Ronda 35 (2–3 dic): entregables.**
- **`train/submission_notebook.ipynb`:** lo genera `scripts/crear_notebook.py`. Reentrena desde cero W70T sin B' (base liviano, motor, etapa 1, 16 U-Net de B1) en una carpeta de trabajo aparte, guarda el log de cada paso y retoma lo hecho si se corta.
  - Scripts nuevos: `scripts/armar_w70t.py` (ensamblado limpio; sobre los artefactos originales da CV 0.52583 y diferencia 0.000 con `ens_W70T_sinBp_RH060.csv`) y `scripts/base_liviano.py` (OOF honesto de la base, `motor/ensamble.json` y test desde el motor).
  - `SCITEX_EPOCAS` en `run_nn`, `run_etapa1`, `run_b1` y `etapa1_bandas_final`: solo para la prueba rápida; sin la variable no cambia nada.
  - Prueba rápida en Modal A10 (`scripts/modal_notebook.py --modo prueba`, 1 época y 1 semilla): la cadena completa corre en 31 min.
  - Corrida completa lanzada el 2 dic en la noche (~10 h).
- **README.md, REPORTE_PRODUCTO.md y models/README.md reescritos.** Faltan los marcadores: nombres, video, enlace de los pesos y las cifras del SENAMHI con el modelo nuevo.
- **Pesos para el Drive:** `artifacts/producto_w70t/modelo_w70t/` (672 MB) y `artifacts/producto_w70t/motor_redes/` (322 MB).

## 5. Abierto (2 dic)

- **Finales marcadas en Kaggle por el usuario (2 dic, mediodía):** `ens_W70T_RH060.csv` (0.52749, ref. 59215318) y
  `ens_W70T_RH280.csv` (0.52745, ref. 59215328). La línea de comandos de Kaggle no muestra la selección, así que la
  comprobación es visual (pestaña Submissions). Revisarla otra vez antes del cierre del 8 dic.
- **El modelo queda cerrado** (ronda 32): la única prueba que quedaba, la de Astra, no pasó su compuerta.
- **Producto (2 dic, noche): camino A.** La app pasa a W70T sin B' + 0.6 (público 0.52739). El paquete está listo y
  verificado (ronda 34). Falta: marcar `ens_W70T_sinBp_RH060.csv` como final en lugar de `ens_W70T_RH060.csv` (lo hace
  el usuario en Kaggle), subir `modelo_w70t/` al Drive y que Jorge lo integre.
- Notebook reproducible con las constantes declaradas (8 de T por hora y 2 de RH), README, video y formulario.

## 6. Archivos

| Archivo | Qué es |
|---|---|
| `scripts/diag_reciente.py`, `eval_rec.py` | Peso por antigüedad |
| `scripts/diag_b1hora.py`, `eval_temporal.py`, `eval_b1lin.py` | B1 lineal por hora, temporal y combinaciones |
| `scripts/diag_ronda5.py`, `diag_estados.py`, `diag_ronda6.py` | Oráculos de estados, momentos, terciles, valle, GFS completo |
| `scripts/etapa1_fisica.py` | Variantes bnd*, bm*, bmx*, bmt*, bmv*, q_*, bmw5 |
| `scripts/etapa1_bandas_final.py` | Etapa 1 final con bandas (OOF + test + pesos) |
| `scripts/run_b1.py` | Opciones `rec_tau`, `temporal_cg`, `bandas_cg` |
| `scripts/eval_bandas*.py`, `eval_estados_final.py`, `eval_bndu.py`, `eval_secuencial.py` | Piezas de bandas y mezclas |
| `scripts/eval_ronda6.py`, `eval_r11.py`, `diag_r11_lineal.py`, `diag_lambda.py` | Traslado, versiones livianas y ronda 11 |
| `scripts/eval_pesos_mitades.py` | Mezclas w·A''' + (1 − w)·A5 |
| `experiments/logs/*.log` | Salidas completas |
