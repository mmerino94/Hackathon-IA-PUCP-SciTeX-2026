# SciTeX · Ronda 9, la última: ¿hay un modelo mejor para el privado? (Fable y Astra)

1 de diciembre de 2026, noche · revisado el 2 de diciembre · Equipo SciTeX

> Continúa `CONTEXTO_RONDA8_1DIC.md`. Es la última ronda sobre el modelo: después el equipo pasa al producto. El objetivo
> es **un modelo mejor para el puntaje privado**, no una decisión con el tablero. La primera versión de este pedido giraba
> en torno a poner una dosis de la mezcla del tablero en una final. La retiramos: esa mezcla no es un modelo y no se puede
> reproducir en la app ni en el notebook (sección 2.2).

## Resumen

- **La pregunta del equipo:** ¿es posible encontrar un modelo con mejor métrica que el que ya tenemos? Si el modelo es
  mejor de verdad, el público y el privado suben juntos.
- **Dónde estamos.** Las finales (W70T + 0.6 y + 2.8 %RH) sacan 0.52749 y 0.52745 en el público. El segundo equipo está
  en 0.52636. Desde el 29 de noviembre ningún cambio del modelo lo subió.
- **Lo que dice el techo.**
  - Los tres expertos lo ponen entre 0.529 y 0.535 con la data oficial.
  - La curva de aprendizaje dice que el modelo está limitado por la cantidad de días con etiquetas. Con días infinitos
    llegaría a 0.536–0.542, pero ya se usan los 134 días y la regla 7d no permite traer más.
  - Conocer el WRF de una hora antes valdría +0.039, y el GFS no trae esa información (control B de Astra).
- **Qué pedimos.**
  - A los dos: su respuesta directa a la pregunta, con probabilidades, y como máximo una propuesta de modelo.
  - A Fable: el par de finales, que ahora son modelo puro.
  - A Astra: qué distingue físicamente los días privados y si el GFS del test lo deja ver.

## 1. Estado al 1 de diciembre, noche

| Tablero público | Puntaje | Nota |
|---|---|---|
| SciTeX | 0.53397 | Mezcla ajustada al tablero, no es un modelo ni una final. Finales: 0.52749 y 0.52745 |
| La FLDSMDFR | 0.52636 | Subió de 0.52581 el 1 dic |
| Los ByteChofas | 0.52115 | |
| GrupoZ | 0.52099 | |

| Envío nuestro | Público | Qué es |
|---|---|---|
| W70T | 0.52642 | 0.7 · A''' + 0.3 · A5, menos el sesgo de T por hora |
| W70T + 0.6 %RH | **0.52749** | **Final 1** |
| W70T + 1.2 %RH | 0.52810 | Final anterior |
| W70T + 2.4 %RH | 0.52792 | Final anterior |
| W70T + 2.8 %RH | **0.52745** | **Final 2** |

Curva pública de la humedad: 0 → 0.52642 · +0.6 → 0.52749 · +1.2 → 0.52810 · +2.4 → 0.52792 · +2.8 → 0.52745. El óptimo
público está en +1.68 %RH (RMSE público de RH 7.68 sin corrección).

Recursos que quedan: unos US$11 de Modal, 10 envíos por día hasta el 8 dic y uno o dos días de trabajo antes del producto.

## 2. Lo que pasó desde la ronda 8

### 2.1 Sus propuestas de la ronda 8

| Experto | Propuesta | Resultado | Veredicto |
|---|---|---|---|
| Fable | 2.1 · Encoger U y V hacia la climatología con un solo k | CV: k óptimo 0.975 (+0.00009). Sonda pública con k = 0.9: 0.52548, −0.0026 → k óptimo de julio ≈ 1.01 | No pasa; la amplitud del viento es correcta |
| Fable | 3.3 · Ensanchar la pareja de finales a (+0.6, +2.8) | Público 0.52749 y 0.52745, tal como se previó | **Adoptada** |
| Fable | 1.5 · Curva de aprendizaje | Sección 3.3 | Limitado por datos; no hay más días (regla 7d) |
| Fable | 3.2 · CV de horizonte largo | No se corrió, como recomendaron Fable y Astra | Cerrada |
| Astra | Emulador de la evolución horaria del WRF | Bandas de viento, RMSE / c: evolución libre 0.917, W70 0.496. Mezcla −0.0166. Control B (WRF verdadero de la hora anterior): +0.039 | No pasa; vía cerrada |
| Hydrogen | Alinear la media de A5 con la de A''' | W70 con la A5 alineada: −0.0007 | No pasa |
| Hydrogen | Estado canónico por regresión de rango reducido | Oráculo con K = 32: 0.574 (PCA 0.582); como pieza, −0.0014 | No pasa |
| Los tres | Techo con la data oficial | Fable 0.529–0.532 · Astra 0.530–0.535 · Hydrogen 0.531–0.534 | Coincidimos |

### 2.2 Las mezclas del tablero, y por qué quedan fuera

Con la identidad del ECM de la ronda 8 (`scripts/lb_exacto.py`) mezclamos 46 envíos antiguos con pesos ajustados a sus
puntajes públicos y llegamos a 0.53397. No es un modelo:

- no usa el GFS: solo repondera respuestas que ya habíamos enviado, para los ~10 días públicos;
- no se puede correr en la app ni rehacer en el notebook reproducible, y el reglamento pide que el producto use el mismo
  modelo que el envío;
- unas 0.0025 de las 0.0057 que gana en el público se explican por el azar de elegir entre 46 direcciones con 10 días.

Por eso las finales son el modelo puro. Lo único que dejamos de ese trabajo es la estimación de dónde caen los días
públicos (sección 3.1).

## 3. Lo que sabemos del privado y del techo

### 3.1 Los días

El test va del 2 de julio al 3 de agosto de 2024: 33 días, 8 horas por día. El público son días completos, no filas al azar
(ronda 8, sección 3.3). Encaja un bloque seguido de ~10 días que empieza hacia el 10–11 de julio (centro entre el 12 y el 16;
no es concluyente). Si es así, **el privado son los días del 2 al 9 de julio y del 21 de julio al 3 de agosto**: tiene más
días de la estación seca avanzada que el público.

Para el nivel de RH, σ(privado − público) vale 1.10 si los días públicos son al azar y 1.26–1.56 si son un bloque central.
Para los niveles de T, U y V vale 0.049 K, 0.060 y 0.049 m/s, del tamaño de las correcciones mismas, así que no se tocan con
el tablero.

### 3.2 Qué se trasladó y qué no

| Cambio | CV | Público | Tipo |
|---|---|---|---|
| Sesgo de T por hora | +0.0008 | +0.0010 | Común al dominio, 8 parámetros |
| Nivel de RH | sin validar | +0.0017 | Común al dominio, 1 parámetro |
| A5 sola (climatología por celda y hora) | +0.005 | −0.002 | Por celda, febrero–junio |
| RH con forma por píxel | +0.0003 a +0.0014 | −0.0003 | Por celda |
| Familia por escena (20 %) | +0.00003 | −0.0006 | Representación |

Los cambios estructurales de ≥ 0.003 se trasladaron; los chicos, no.

### 3.3 Dónde está el techo

- **El viento es el 64–65 % de la pérdida.** Con las bandas de viento verdaderas a las 15–21 UTC se ganaría +0.043 (+0.050
  con la pendiente dentro de la banda). Las versiones predichas (laderas, sector, régimen) no convirtieron.
- **Control B:** con el WRF verdadero de la hora anterior, +0.039. La memoria existe, pero no se alcanza desde el GFS.
- **Curva de aprendizaje** (Fable 1.5; red sola, familia global, se quitan bloques de 5 días al azar):

| Días de entrenamiento | Gran escala de 15 km | A 3 km (B1 lineal de bandas) |
|---|---|---|
| 50 % | 0.61771 | 0.48974 |
| 75 % | 0.63290 | 0.50602 |
| 100 % (134 días) | 0.63951 | 0.51330 |
| Ganancia 75 → 100 % | +0.0066 | +0.0073 |

  Extrapolando error(n) = a + b·n^(−α), con días infinitos faltarían +0.013 a +0.022 en la etapa 1, es decir 0.536–0.542
  al final. Más días del mismo tipo sí ayudarían, pero no los hay.
- **Lo que «equivale a más datos» y ya probamos:** ruido suave en la gran escala (+0.0013, adoptado), mixup, bagging por
  días, objetivos suavizados (≤ 0), más semillas, Optuna.
- **Fable B.2, versión corta:** U-Net de la base con canales físicos del GFS. CV 0.47008 frente a 0.47024, con correlación
  de errores 0.946. La versión completa (reentrenar la base liviana con canales físicos globales) no se corrió.

## 4. Pedido de la ronda 9

### 4.1 Para los dos

1. **Su respuesta directa:** ¿hay un modelo mejor alcanzable con la data oficial en uno o dos días? Den su probabilidad de
   que un cambio de modelo suba el privado en ≥ +0.002 y en ≥ +0.005 sobre las finales actuales, con el argumento. «No» es
   una respuesta válida y útil.
2. **Como máximo una propuesta de modelo**, con:
   - qué información usa que el modelo actual no usa, o qué parte del error reduce, con nuestros números;
   - por qué se trasladaría a julio y agosto (sección 3.2);
   - la prueba de descarte más barata: menos de un día y de US$5, mejor en CPU;
   - una compuerta fijada antes de correr;
   - cómo corre en la app (CPU, segundos) y en el notebook;
   - el riesgo para el 2–9 de julio y el 21 de julio – 3 de agosto.
3. **Qué no harían.**

Ideas sin correr, por si quieren opinar:

- autoentrenamiento con seudoetiquetas sobre el GFS del test (paso B de Hydrogen en la ronda 8): son 33 días de julio y
  agosto sin etiquetas. ¿Equivale a más datos o solo copia al modelo maestro?
- la versión completa de Fable B.2 (sección 3.3);
- una corrección del nivel de RH común al dominio, guiada por el GFS del test. Fable P2 de la ronda 7 (relación lenta
  GFS → WRF) no pasó su compuerta: 1 de 4 casos.

### 4.2 Sobre todo para Fable: las dos finales

1. **El par.** Hoy son W70T + 0.6 y + 2.8 %RH. Frente a (+1.2, +2.4) valen +0.00002 (días al azar) a +0.0002 (bloque
   central) y nunca pierden. ¿Lo mantienen, o lo pondrían asimétrico?
2. **Si su propuesta pasa,** ¿la ponen en las dos finales o en una sola? Kaggle toma la mejor de las dos.
3. **El objetivo.** El puntaje de Kaggle (35 de 100 puntos) es proporcional al privado frente al mejor: quedar segundos por
   0.005 cuesta ~0.3 puntos. ¿Maximizar el privado esperado, o pesar también la probabilidad de quedar primeros?
4. **El modelo de la app.** El reglamento pide el mismo modelo en el envío y en el producto. ¿La app corre W70T (A5
   incluida) con el nivel de RH de una de las finales, o conviene que las finales sean una versión más simple que la app
   pueda correr?

### 4.3 Sobre todo para Astra: la física de los días privados

1. ¿Qué cambia en la Cordillera Blanca entre el centro de julio (público) y el 2–9 de julio y el 21 de julio – 3 de agosto
   (privado)? Por ejemplo, el avance de la estación seca, los friajes o los regímenes de viento.
2. ¿Hay un diagnóstico con el GFS del test (sin etiquetas, así que vale) que diga si el nivel de RH de los días privados
   está por encima o por debajo del público (+1.68)? Con eso pondríamos el par de finales de forma asimétrica.
3. ¿Hay un régimen en los días privados donde el modelo sea débil y que admita una corrección común al dominio, con pocos
   parámetros?

### Restricciones

- Solo la data oficial (regla 7d). El GFS del test sin etiquetas cuenta como oficial.
- Unos US$11 de Modal y uno o dos días de trabajo.
- **Las finales son el modelo:** el mismo que corre en la app (CPU, segundos) y en el notebook reproducible. Nada de
  mezclas ajustadas al tablero.
- Nada de estadísticas por celda estimadas con febrero–junio, salvo con un argumento de por qué esta vez sí se trasladarían.
- Por favor, den probabilidades que estén dispuestos a defender. En la ronda 7 las propuestas con 50–65 % anunciado dieron
  negativo; en la ronda 8 ninguna pasó su compuerta.

### Formato de la respuesta

Un archivo `PROPUESTA_<NOMBRE>_RONDA9.md` con:

1. su respuesta a la pregunta y sus dos probabilidades (≥ +0.002 y ≥ +0.005);
2. como máximo una propuesta, con los seis puntos de la sección 4.1;
3. el par de finales que elegirían, con números (Fable obligatorio, Astra opcional);
4. lo que no harían.

Fable responde además la sección 4.2 y Astra la 4.3.

## Anexo: archivos nuevos desde la ronda 8

| Archivo | Qué hace |
|---|---|
| `scripts/diag_alinea_r8.py`, `scripts/diag_r8b.py` | Hydrogen P2 (paso A), encoger el viento (Fable 2.1), estado canónico |
| `scripts/eval_trayectoria_wrf.py` | Emulador de Astra y control B |
| `scripts/eval_curva_r8.py` | Curva de aprendizaje |
| `scripts/lb_exacto.py` | Identidad del ECM con distancias por día y días públicos ajustados (no es parte del modelo) |
| `docs/CIERRE_MODELO_1DIC.md` | Registro completo del modelado del 24 nov al 1 dic |
