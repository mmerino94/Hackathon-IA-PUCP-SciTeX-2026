# Terra · Respuestas para el cierre de la métrica (30 nov)
**SciTeX | Hackathon IA PUCP 2026 | Respuesta a `RESPUESTA_EXPERTOS_27NOV_RONDA4.md`, §5**  
**Fecha de elaboración:** 27 de noviembre de 2026.  
**Decisión propuesta:** A5 + A''' como finales; una única prueba adicional (A6); cierre el lunes 30.

## 1. ¿Ruido del público o estación?

No se puede identificar esa diferencia con los cinco scores públicos agregados. A5−A''' vale **+0.0042 en CV y −0.00008 en público**: discrepancia de −0.00428. Ambas explicaciones pueden coexistir. El IC90 de CV [+0.0030,+0.0055] no es un intervalo predictivo para julio–agosto. A4 y el desplazamiento de e/VPD son evidencia compatible con sensibilidad estacional, no prueba causal de su caída. La etapa 1 aislada pierde su ventaja en el corte 3, pero A5 completo gana +0.0030 ahí: no son resultados contradictorios; cambian la combinación y B1.

**Diagnóstico CPU, sin envíos:** guardar SSE y conteos por día, variable y modelo (A', A'', A''', A4, A5), usando exactamente las mismas filas. Simular 10–11 días de público extraídos sin reemplazo de OOF (también del tercio similar), y repetir con bloques contiguos de 1, 3 y 5 días. Si se desconoce la partición, añadir escenarios de muestreo por hora y por fila, manteniendo las mismas máscaras para todos los modelos. En cada réplica recalcular `S = 1 − mean_k(sqrt(sum SSE_k / sum N_k)/c_k)` con los denominadores oficiales. Estimar la frecuencia de Δ(A5,A''') ≤ −0.00008 y los cuantiles de la discrepancia respecto al Δ del conjunto de origen. Comparar también el vector de diferencias de las cinco versiones bajo la misma máscara; no ajustar máscaras ni pesos para reproducir el público. Estos son escenarios de ruido bajo una población OOF, **no probabilidades identificadas del privado**. Si la reversión es rara bajo todos los escenarios plausibles, aumenta la sospecha de cambio estacional; si es frecuente, el ruido es compatible. Ninguno demuestra causalidad. Confirmar con organizadores el mecanismo de partición (sin pedir las identidades de las filas). No usar el público para elegir variantes.

## 2. ¿Validar julio–agosto sin etiquetas?

El tercio parecido (+0.0048; IC90 [+0.0025,+0.0073]) es una buena prueba secundaria, no un sustituto de la CV. Un clasificador casi perfecto indica escaso solapamiento; los 14 días seleccionados no necesariamente representan julio–agosto. Nueve son del corte 2 y solo cuatro del 3. Los odds p/(1−p) pueden degenerar; el ponderado ya empeoró en su experimento (§3).

Mantendría un tablero **prefijado**: CV completa, corte 3, tercio parecido y cobertura. Para este último, calcular distancias del test a vecinos OOF usando resúmenes diarios robustamente escalados (RH, e/VPD, amplitud térmica, U/V, divergencia, vorticidad y deformación; pocos rasgos, sin fechas explícitas). Separar por día/bloque y ajustar escalas solo con el histórico de cada corte; las etiquetas del test nunca intervienen. Reportar cobertura respecto a distancias train→validación, no solo p adversarial; como sensibilidad, ponderar pérdidas por similitud con pesos acotados y publicar `ESS=(sum w)^2/sum(w²)` (si ESS < 15 días, no usar para decidir). Para los pesos, sumar SSE ponderado y dividir por conteos ponderados antes de la raíz. Estratificar por sequedad predefinida y reportar Δ con bootstrap pareado por bloques de días. Un modelo de distancia no demuestra invariancia de P(Y|X). No optimizar umbrales, rasgos ni pesos con el score público ni reutilizar el corte 3 como confirmación independiente.

## 3. ¿Normalización que siga a la estación? Sí: única propuesta A6 (climatología móvil con anclaje)

**Hipótesis.** A5 resolvió el patrón fijo de seis canales; A4 mostró que centrar humedad con una climatología fija amplifica la deriva. Recuperar la anomalía local de e y VPD sin perder su magnitud absoluta puede mejorar la generalización. No transformaría los seis canales ganadores ni añadiría más física. El efecto esperado es principalmente robustez, no una ganancia garantizada.

**Implementación única** (`etapa1_fisica.py`, `canales_gfs`, `DatosF`, `RedF`): conservar A5 íntegro y añadir solo dos canales adaptativos por cada lag t−3,t,t+3 (seis canales extra), manteniendo también e/VPD globales originales. Para canal c∈{e,VPD}, celda p y timestamp s con hora UTC h:

```text
mu0, sigma0 = estadísticos por celda/hora del train del corte (shrinkage 0.5 de A5)
H = valores GFS válidos de la misma hora h en los 14 días calendario anteriores a s
n = len(H)
si n < 7: z_adapt = 0  # canal auxiliar neutro; la rama global se conserva
si n >= 7:
    a = n/(n+3)  # contracción fija; no optimizar con test
    mu = (1-a)*mu0 + a*mean(H)
    z_adapt = clip((x[s]-mu)/max(sigma0, epsilon_c), -5, 5)
```

`epsilon_c` es un piso de escala positivo fijado desde el train (p. ej., 0.1 × mediana de escalas positivas del canal). No estimar desviación móvil con 14 observaciones; evitar amplificar ruido. Estadísticos en float64; timestamps reales, sin rellenar huecos como días consecutivos. Calcular la ventana para cada timestamp de lag, no para la hora objetivo. No usar WRF para normalizar. Los estadísticos fijos se estiman exclusivamente dentro del train externo; las ventanas móviles recorren el GFS cronológicamente, incluso durante validación/test, con los valores históricos oficiales disponibles, nunca WRF. Al inicio y ante huecos aplicar el mismo fallback; excluir o señalar la fase de calentamiento en diagnósticos. No actualizar pesos con datos del test. Aunque se permiten lags futuros del GFS, usar solo historial anterior a cada timestamp para el centro móvil. Para Qasa, verificar disponibilidad de 14 días de GFS histórico con ciclos/resolución equivalentes; no sustituirlos por reanálisis u observaciones. Sin equivalencia operativa, no migrar a A6.

**Compuerta:** medir primero desplazamiento de e/VPD (medias, dispersión, fracción fuera de ±3 y ±5, cobertura por hora) en CV y test, sin elegir parámetros por etiquetas. Si no reduce el desplazamiento sin colapsar variabilidad, parar. Cribado con 3 semillas pareadas A5/A6, mismos hiperparámetros, misma combinación y proxy. Exigir ≥+0.0010 en gran escala respecto de A5, ≥2/3 cortes favorables, ninguno <−0.0010 y proxy positivo; confirmar con 5 semillas nuevas si pasa. Solo entonces reentrenar B1 y evaluar pipeline íntegro. Para sustituir una final exigir +0.003 de CV **sobre A5** (≥0.5271), IC90 pareado >0, tres cortes positivos, corte 3 y tercio similar sin deterioro; revisar además bootstrap de bloques de 3–5 días. Costos aproximados según su historial: CPU + US$0.1–0.3 cribado (A10), US$0.2–0.6 confirmación, US$1–3 pipeline final si pasa; total orientativo US$1.3–3.9, sin garantizar tarifas. Prior subjetivo de superar +0.003: bajo (5–15 %, no calibrado); rango de planificación −0.001 a +0.002, no intervalo estadístico. No probar más ventanas, arquitecturas ni variantes si falla. El riesgo es eliminar información de sequedad real o retrasar el centro ante un cambio abrupto; conservar niveles globales y evaluar extremos mitiga, no elimina, ese riesgo.

## 4. Finales: A5 + A'''

Sí. A5 gana +0.0062 sobre A' y +0.0042 sobre A''' con evidencia pareada; A''' aporta una representación menos dependiente de climatología local. No promediar: el promedio cae a 0.5226 en CV. La diferencia pública de 0.00008 no ordena confiablemente. Repetir el bootstrap de 23 días del privado para esta pareja (no reutilizar el 0.996 de A'/B'); evaluar si realmente diversifica y recordar que el premio de seleccionar el máximo depende de las diferencias pareadas, no de la correlación de errores por sí sola.

**Condición reglamentaria:** Qasa todavía usa A', y debe utilizar exactamente una final. Migrar preferentemente a A5 y verificar predicción reproducible desde pesos, normalizadores serializados y calibración de heladas fuera de muestra, con el mismo protocolo histórico de GFS en CPU. Si A5 no cumple esos controles, migrar a A''' si sí los cumple. Si ninguna migración es viable a tiempo, mantener A' como final de producto y A5 como segunda. No elegir A5 por la tabla pública.

## 5. ¿Seguir o cerrar el lunes 30? Cerrar

Ejecutar únicamente A6, con compuertas y límite de tiempo; si no supera la regla, cerrar sin otra ronda. A5 ya pasa la regla original respecto de A'. No la relajar por ganancias pequeñas ni reabrir FNO, transportes, Helmholtz, más semillas, ruido B1, calibración espectral o búsqueda de ensambles: los resultados son negativos o redundantes. TAS y ClimaX siguen sin demostración; no los iniciaría ahora por costo de integración, incertidumbre normativa (preentrenados) y riesgo de sobreajuste. El producto vale 65 puntos: reservar del 30 nov al 3–4 dic para migración, recalibración y verificación de pesos/notebook; entrega 8 dic, 23:59 Lima. La prioridad es un modelo que funcione en Qasa, no otro récord marginal.

*Alcance:* propuestas y cifras basadas en su documento (§§0–5) y rondas anteriores. No inspeccioné código, matrices OOF ni datos originales, no ejecuté A6 ni bootstrap. No se puede garantizar una ganancia en el privado ni confirmar su partición con estos agregados.
