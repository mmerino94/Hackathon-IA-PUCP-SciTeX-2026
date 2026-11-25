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
