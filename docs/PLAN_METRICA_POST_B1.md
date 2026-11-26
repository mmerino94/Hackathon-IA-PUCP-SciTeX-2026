# Plan para seguir subiendo la métrica (después de B1)

25 nov 2026, 6 p. m. · Mejor modelo: liviano + B1 lineal + dos redes B1 (GFS, ruido 2, bloques de 15 y 21 km), 00 UTC aparte. **CV 0.5123.** Esta mañana era 0.4962.

---

## 1. Diagnóstico del mejor modelo

**Dónde está el error (RMSE/c y peso en la pérdida):**

| | RH | T | U | V |
|---|---|---|---|---|
| RMSE/c | 0.335 | 0.383 | 0.568 | 0.665 |
| Peso en la pérdida | 17 % | 20 % | **29 %** | **34 %** |

El viento es el 63 % de lo que perdemos.

**Por escala** (bloques de 15 km): el 49–71 % del error sigue siendo de gran escala. B1 bajó el error un 3–11 % en ambas escalas. Si la gran escala fuera perfecta, el score sería 0.673; es un techo teórico, no alcanzable.

**Por hora UTC (RMSE/c medio):**

| 00 | 03 | 06 | 09 | 12 | 15 | 18 | 21 |
|---|---|---|---|---|---|---|---|
| 0.107 | 0.470 | 0.523 | 0.551 | 0.544 | 0.487 | 0.476 | **0.568** |

El error crece al alejarse del reinicio del WRF (00 UTC). El peor momento es la tarde (21 UTC = 4 p. m.).

**Por altura:** en los fondos de valle (< 3,000 m), T y viento tienen ~15–20 % más error que en la puna (T 0.437 contra ~0.36). En la puna alta (> 4,500 m), la RH es la peor (0.381).

## 2. Qué aprendimos hoy (principios)

1. **Las ganancias vinieron de estructura física y regularización, no de capacidad.** 00 UTC, B1, GFS en la etapa 2 y ruido. Redes más grandes, más épocas, mapa por píxel y SWA no sumaron.
2. **La capa que combina está saturada.** Pesos por hora (−0.0004), 3 grupos de hora (−0.0001), combinar las dos bases (−0.0012) y más variantes de B1 (≤ +0.0004). No insistir.
3. **La etapa 1 dedicada lineal es mucho peor que el ensamble.** Error de gran escala en RH: 76 contra 51; mezclarla resta. Lo que el ensamble no capta de la gran escala parece ser la deriva interna del WRF, impredecible desde el GFS. Baja prioridad.
4. **El ruido óptimo es ~2 veces el error real de la etapa 1** (1 → 1.5 → 2 sube; 3, 4 y 6 bajan). Entrenar con entrada ruidosa equivale a regularizar (Bishop, 1995). Que convenga tanto ruido sugiere que nuestro ruido gaussiano independiente es una mala imitación del error real, que tiene estructura espacial y correlación entre variables.
5. **La diversidad útil viene de cambiar la estructura** (bloque de 15 contra 21 km: +0.0015), no de más semillas (+0.0004).

## 3. Oportunidades, priorizadas

| # | Idea | Por qué (evidencia) | Experimento | Costo | Ganancia esperada |
|---|---|---|---|---|---|
| **P1** | **Ruido realista en B1**: en vez de ruido gaussiano, sumar a la gran escala verdadera **errores reales** de la etapa 1, tomados al azar del OOF de otros cortes (bootstrap de residuos) | Principio 4: el ruido actual es una imitación burda; uno con la forma real debería regularizar mejor | `ruido_tipo = bootstrap`, factores 1, 1.5 y 2, bloques de 15 y 21 km | 1 tanda Modal (~US$3) | +0.001 a +0.004 |
| **P2** | **Refinador a 3 km**: la etapa 2 recibe el pronóstico **completo** del ensamble (no solo su gran escala) + GFS + relieve, entrenada con el WRF real más errores bootstrap a 3 km | Generaliza B1 a todas las escalas: el ensamble también tiene artefactos finos (B1 bajó el error fino 5–10 %) | Nueva entrada en `run_b1.py`; 3–5 variantes | ~US$4 | 0 a +0.005 (incierta) |
| **P3** | **Relieve más rico en la etapa 2**: pendientes (∂z/∂x, ∂z/∂y), posición topográfica (TPI) a 2–3 escalas, orientación | Viento = 63 % de la pérdida (canalización, sotavento); valles 15–20 % peor (pozos de aire frío) | 4–8 canales estáticos nuevos | ~US$2 | +0.0005 a +0.002 |
| P4 | Diversidad estructural barata: misma receta con otras entradas de GFS (sin t+3, o con t−6) y otras semillas para las 2 mejores | Principio 5 | 3–4 variantes | ~US$2 | +0.0003 a +0.001 |
| — | No seguir: etapa 1 dedicada, redes más grandes, más grupos de hora, mezclar bases, U‑Nets base nuevas | Principios 1–3 | — | — | ~0 |

## 4. Metodología (el ciclo que funcionó hoy)

1. **Diagnóstico con números:** dónde está el error (escala, variable, hora, altura), antes de proponer.
2. **Hipótesis con sentido físico**, ligada a ese diagnóstico.
3. **Sonda barata primero:** una versión lineal en CPU, en minutos, cuando se pueda (así nació B1, y así se descartó la etapa 1 dedicada).
4. **Tanda en Modal:** 5–10 variantes × 3 semillas × 2 bases, en paralelo (~40 min, US$2–4).
5. **Evaluación honesta en la mezcla final:**
   - 00 UTC aparte;
   - mejora en los 3 cortes con IC90 > 0;
   - si se elige entre varias variantes, verificar eligiendo con los cortes 1–2 y midiendo en el 3.º.
6. **Subir a Kaggle solo mejoras ≥ +0.002 consistentes**, y anotar cuánto se transfirió al público (tabla CV → público).
7. **Seguir una dirección mientras suba** (como el ruido: 1 → 1.5 → 2) **y parar cuando baje** (3, 4, 6).

## 5. Calendario

| Fecha | Qué |
|---|---|
| 26–27 nov | P1 (ruido realista) y P3 (relieve) en una tanda; P2 (refinador) en otra |
| 28 nov – 2 dic | Combinar lo que funcione; semillas extra de lo mejor; elegir las 2 finales |
| 3–4 dic | **Congelar.** Reentreno final con pesos guardados en Modal (todas las piezas en paralelo) y motor del producto |
| 5–8 dic | Producto, README, `REPORTE_PRODUCTO.md`, video |

**Expectativa:** si P1–P3 funcionan, CV de 0.512 a ~0.515–0.520. El salto grande ya lo dio B1. Lo que queda son mejoras más chicas y acumulables.

---

Referencia: Bishop, C. M. (1995). Training with noise is equivalent to Tikhonov regularization. *Neural Computation*, 7(1), 108–116.

---

## 6. Literatura revisada (25 nov, noche) y qué aplicar

Dos revisiones en paralelo: una sobre métodos estructurales (emuladores de modelos regionales, cambio de distribución) y otra sobre viento y temperatura en montaña. Citas verificadas; las marcadas con (r) solo se verificaron por el resumen. Los tamaños de efecto de abajo son estimaciones nuestras, no resultados de los papers.

| Prioridad | Idea | Evidencia | Por qué aquí | Efecto esperado |
|---|---|---|---|---|
| **1** | **Relieve que depende de la dirección del viento del GFS**: exposición/abrigo a barlovento (Sx a 6, 15 y 30 km), pendiente en la dirección del viento, desvío por el terreno (θd), viento "primera aproximación" rotado y escalado (MicroMet), proyección del viento sobre el eje del valle | Wind‑Topo: MAE 1.77 → 1.21 m/s contra COSMO‑1 (Dujardin y Lehning, 2022) (r); CNN que emula WRF 9 → 1 km: MAE 1.02 → 0.69 m/s (Dupuy et al., 2023); DEVINE mejorado (Helbig et al., 2026, preprint) | Nuestro relieve estático no sumó: falta la **interacción** dirección × terreno, que con 130 días la red no aprende sola. El viento es el 63 % de la pérdida | +0.001 a +0.004 (confianza media) |
| **2** | **Forzamiento térmico y solar**: posición del sol, insolación acumulada desde el amanecer, horas desde la puesta | Circulación valle‑montaña térmica en la cuenca del Santa (Rosales et al., 2022); las CNN reproducen flujos térmicos solo si tienen un forzante explícito (Helbig et al., 2026) | Ataca la hora peor (21 UTC = 4 p. m.). La declinación solar del test (jul–ago) ya está cubierta por mayo–junio | +0.0005 a +0.002 (baja–media) |
| **3** | **Estabilidad y gradiente vertical desde el GFS**: pendiente T–altura y RH–altura entre celdas, contraste cresta–valle, número de Froude | Selección de predictores de vientos de valle (Dupuy et al., 2019) (r); gradientes que cambian con la estación y la hora (Minder et al., 2010) (r); Cordillera Blanca (Hofer et al., 2010, 2015) (r) | T en valles es nuestro punto débil; la estabilidad cambia en la época seca | +0.0005 a +0.002 (baja–media) |
| **4** | **Manejo del cambio de estación**: pesos por semejanza al test (razón de densidades suavizada w^λ) para los pesos del ensamble y del entrenamiento, y CV ponderada para elegir | Shimodaira (2000); Sugiyama et al. (2007): la CV normal tiene sesgo bajo cambio de distribución; Yamada et al. (2013) para AUC ~1 | La AUC train/test es 0.996. Podría ayudar sobre todo en el privado, pero la CV de mayo–junio no lo puede confirmar | Incierto; solo como prueba en el público |
| 5 | Nivel de ruido como entrada de la etapa 2 (estilo FFDNet; Zhang et al., 2018), elegido por hora | El ruido óptimo global fue 2×; probablemente no es el mismo a las 03 que a las 21 UTC | — | +0.0005 a +0.002 (baja) |

**No hacer** (con evidencia):
- forzar que el promedio de los bloques coincida con la etapa 1 (Harder et al., 2023: en WRF real casi no cambia y con entradas inconsistentes empeora ~23 %);
- pérdidas espectrales (afilan pero suben el RMSE);
- predecir rapidez y dirección por separado;
- penalidades de conservación de masa;
- emuladores autorregresivos tipo StormCast (necesitan muchos más datos).

Referencias completas en la síntesis del 25 nov (Dujardin y Lehning 2022, doi:10.1002/qj.4265; Dupuy et al. 2023, doi:10.5194/npg-30-553-2023; Helbig et al. 2026, doi:10.5194/egusphere-2026-5871; Liston y Elder 2006, doi:10.1175/JHM486.1; Rosales et al. 2022, doi:10.3390/atmos13020344; Shimodaira 2000, doi:10.1016/S0378-3758(00)00115-4; Sugiyama et al. 2007, JMLR 8; Yamada et al. 2013, doi:10.1162/NECO_a_00442; Harder et al. 2023, JMLR 24; Zhang et al. 2018, doi:10.1109/TIP.2018.2839891; Minder et al. 2010, doi:10.1029/2009JD013493; Hofer et al. 2015, doi:10.5194/gmd-8-579-2015).
