# Spec del producto · Qasa: alerta de heladas para la puna de Áncash

**Estado:** borrador para revisión del equipo (25 nov 2026).
**Entregables relacionados:** `README.md` (cómo instalar y ejecutar), `REPORTE_PRODUCTO.md` (6 preguntas del jurado) y video ≤ 3 min.
**Cierre del formulario:** martes 8 de diciembre, 23:59. **Final presencial:** sábado 12 de diciembre.

---

## 1. En una frase

> *Esta tarde sabrás si esta noche helará en tu zona de pastoreo, a qué hora y con qué seguridad, para que resguardes a tus crías a tiempo.*

*Qasa* significa "helada" en quechua.

---

## 2. Problema y usuario

| | |
|---|---|
| **Usuario principal** | Criadores de alpacas y ovinos de la puna del dominio: Cátac, Conococha, Recuay, Chiquián y la puna de la Cordillera Negra |
| **Usuario intermedio** | Agencias agrarias, municipalidades y técnicos de campo que reenvían el aviso a los criadores |
| **Decisión** | Antes de las 5 p. m.: encerrar crías y hembras gestantes en el cobertizo, repartir heno o suplemento, o no hacer nada |
| **Qué usan hoy** | El aviso del SENAMHI por departamento o región, o nada |
| **Por qué importa** | Las heladas elevan hasta ×4 la mortalidad de crías de alpaca, y no hay seguro pecuario para los criadores afectados. El Midagri invirtió más de S/ 326 millones en cobertizos, así que la infraestructura existe; falta saber *cuándo* usarla |

**Por confirmar (prioridad 1):** los casos documentados son de Puno, Junín, Pasco y Ayacucho. Hay que confirmar con datos locales cuánto ganado hay en la puna de nuestro dominio (agencia agraria de Recuay o Huaraz, INAIGEM, comunidad de Cátac). Si no se confirma, el mismo motor sirve a otro usuario de la puna (pastores de ovinos, comunidades campesinas) sin cambios técnicos.

**Por qué la puna, con evidencia del WRF (feb–jun):**

| Altura | Madrugadas con T < 0 °C | Píxeles del dominio |
|---|---|---|
| < 3,500 m (valle) | 0 % | 1,011 |
| 3,500–4,000 m | 0–0.4 % | 436 |
| 4,000–4,500 m | 0.5–8 % | 669 |
| > 4,500 m | **13–45 %** | 334 |

En el valle, el WRF casi nunca hiela, así que un producto para agricultores del valle diría siempre "sin riesgo". En la puna, el riesgo es real y cambia de noche a noche.

**Cobertura del dominio:** latitud −10.26 a −8.40 y longitud −78.03 a −77.10. Incluye Caraz, Yungay, Carhuaz, Huaraz, Recuay, Cátac, Pastoruri, Conococha y Chiquián.

---

## 3. Riesgo de originalidad: el ejemplo oficial también es una alerta de heladas

El repositorio base trae `app/ejemplo_producto.py`, una "alerta de heladas" que marca los píxeles con T mínima < 0 °C. Otros equipos probablemente partirán de ahí. **Qasa tiene que ser claramente más que eso.** Estos diferenciadores son obligatorios en el MVP:

| | Ejemplo oficial | Qasa |
|---|---|---|
| Modelo | Interpolación + corrección por altura (relleno) | Nuestro ensamble (1.º en Kaggle), el mismo de una submission final |
| Salida | Sí/no por píxel | **Probabilidad calibrada** de T < 0 °C y < −3 °C, con su confiabilidad medida |
| Cuándo | Mínima del periodo | **Hora más fría** y hora de inicio de la helada, para las próximas 3 noches |
| Realidad | Lo que diría el modelo | **Corregido con estaciones del SENAMHI** (permitido por los organizadores), que es la helada real |
| Usuario | Genérico | Criador de puna; el aviso dice **qué hacer** |
| Canal | Imagen PNG | Mapa interactivo + **aviso de texto listo para WhatsApp** |
| Confianza | — | Validación histórica: aciertos y falsas alarmas contra estaciones |

---

## 4. Historias de usuario (MVP)

1. **Como criador**, a las 4–5 p. m. quiero recibir un mensaje corto que diga si esta noche hiela en mi zona, qué tan fuerte, a qué hora y qué hacer.
2. **Como técnico de la agencia agraria**, quiero ver un mapa de las próximas 3 noches para decidir a qué comunidades avisar primero.
3. **Como técnico**, quiero saber qué tan confiable es el aviso: cuántas veces acertó en el pasado.
4. **Como evaluador del jurado**, quiero instalar y correr el producto en pocos pasos y ver que usa el modelo de la competencia con datos de hoy.

---

## 5. Alcance

**Dentro del MVP**
- Pronóstico de 72 h (3 noches) con el GFS actual de Open‑Meteo, actualizado cada 6 h y guardado en caché.
- Mapas de 3 km: T mínima nocturna y probabilidad de helada (0 °C y −3 °C).
- Hora más fría y hora de inicio por zona.
- Selector de zona: lista de 6–10 zonas de puna predefinidas (polígonos o radios sobre el dominio) más clic en el mapa.
- Aviso de texto en español simple, con botón "copiar / abrir en WhatsApp" (`wa.me`); sin integración automática.
- Panel "¿Qué tan confiable es?": calibración de las probabilidades y validación contra el SENAMHI.
- Modo "fecha pasada" para la demo y la validación (archivo histórico del GFS en Open‑Meteo; solo para el producto).

**Fuera del MVP (fase 2, solo en el pitch)**
- Riesgo de incendio (índice Hot‑Dry‑Windy) para la temporada ago–nov (idea de Jorge).
- Frío en campamentos para guías de montaña (idea de Alondra).
- Envío automático por WhatsApp o SMS, y avisos en quechua.

---

## 6. Qué ve el usuario

**Interfaz web (HTML/CSS/JavaScript)**

El portal muestra la portada original de Glaciar sin editar su HTML. Sus botones de sección se añaden al encabezado solo al mostrarla; Ventana horaria y Estrés térmico son páginas separadas con controles para volver a la portada o cambiar de sección. Ejecutar `python app/qasa_web.py`; los datos vienen de `/api/forecast`.

```
┌─────────────────────────────────────────────────────────────┐
│ Portada Glaciar intacta, con sus secciones originales       │
│             [Ventana horaria] [Estrés térmico]              │
├─────────────────────────────────────────────────────────────┤
│ Ventana horaria: curva, umbral, horas críticas y plan       │
│                    [Pronóstico] [Estrés térmico]             │
├─────────────────────────────────────────────────────────────┤
│ Estrés térmico: viento U/V, punto de rocío y helada         │
│                    [Pronóstico] [Ventana horaria]            │
└─────────────────────────────────────────────────────────────┘
```

**Aviso de texto**
> ❄️ *Qasa · Helada fuerte esta noche en la puna de Cátac (80 %).* La más fría a las 5 a. m., −4 °C. Resguarda crías y gestantes en el cobertizo. Mañana: 45 %.

**Reglas del aviso (borrador)**

| Probabilidad (0 °C) | Nivel | Mensaje de acción |
|---|---|---|
| < 30 % | Sin aviso | — |
| 30–60 % | Atención | Tener listo el cobertizo y el heno |
| > 60 % | Helada | Resguardar crías y gestantes |
| P(< −3 °C) > 50 % | Helada fuerte | Resguardar todo el rebaño joven y reforzar alimentación |

Los umbrales y las acciones se validan con los usuarios en las entrevistas.

---

## 7. Arquitectura técnica

```
app/gfs_forecast.py   GFS actual de Open-Meteo (17×13×4, horas pasadas + 72 h futuras), con caché de 6 h
        │
src/hackathon/inferencia.py (predict.py)
        │  1. Normaliza igual que en el entrenamiento (estadísticas guardadas con los pesos)
        │  2. Base: MOS + rango reducido (coeficientes guardados)
        │  3. Redes del ensamble liviano (U‑Net v1, v2, brrr y CNN; pesos guardados)
        │  4. Pesos del ensamble (JSON) + tratamiento aparte de las 00 UTC
        ▼
Y: (horas, 70, 35, 4) RH, T, U, V · fila 0 = sur
        │
app/qasa/probabilidad.py   T mínima nocturna → P(T < 0 °C) y P(T < −3 °C) calibradas
app/qasa/senamhi.py        corrección por sesgo de estación (solo sesgos guardados en el repo)
app/qasa/avisos.py         zonas, niveles, hora más fría y texto del aviso
        ▼
Qasa_Alertas_de_heladas_para_el_ganado_Glaciar_v2_12.html (portada original, sin cambios)
app/qasa_portal.html             contenedor con navegación entre páginas
app/qasa_ventana_horaria.html    ventana de acción horaria
app/qasa_estres_termico.html     indicadores térmicos y tipo de helada
app/qasa_web.py                 servidor HTML y API local del modelo
```

**Contratos de datos**
- Entrada GFS: `(horas, 17, 13, 4)` con RH en %, T en K y U, V en m/s, en UTC. Las redes necesitan **24 h de historia y 3 h futuras**, así que se piden ≥ 30 horas pasadas.
- Huecos en la serie: se usa la hora disponible más cercana (`shift_idx`); los organizadores pidieron cuidarlos.
- Salida: `(horas, 70, 35, 4)` en unidades físicas, fila 0 = sur (como en Kaggle).

**Modelo (regla 3 de los organizadores)**
- El producto usa **exactamente el ensamble que generó una de las 2 submissions finales**: el ensamble liviano de 6 piezas (CV 0.4950–0.4962), y se indica cuál en el README y en `REPORTE_PRODUCTO.md`.
- Pasos:
  1. Reentrenar solo el ajuste final de las redes con `--save-weights` (Kaggle, ~1.5 h).
  2. Guardar los coeficientes del MOS y del rango reducido, las estadísticas y los pesos del ensamble.
  3. **Generar la submission con esos mismos pesos**, subirla y marcarla como final.
- Peso en disco: ~21 redes de 14–30 MB. Se guardan en float16 (cada archivo < 100 MB). Si el repo queda muy pesado, se usa un *release* de GitHub y un script de descarga.
- Meta de tiempo: menos de 5 min en CPU para 72 h. La app nunca calcula mientras el usuario espera: lee la caché.

---

## 8. Probabilidad calibrada

- **Variable:** T mínima nocturna por píxel, entre las 00 y las 13 UTC (19 h a 8 h local).
- **Método:**
  1. Con las predicciones fuera de muestra de los 3 cortes, calcular el error de la mínima nocturna, error = WRF − predicción, por banda de altura (4 bandas) y noche.
  2. Calcular P(T < u) = F_error(u − T̂_min), con la distribución empírica (o normal) de ese error.
  3. Corregir con el SENAMHI (sección 9) para pasar de "helada del WRF" a "helada real".
- **Validación:**
  - Brier score y diagrama de confiabilidad en los 3 cortes ("cuando decimos 70 %, heló ~70 %").
  - Se muestra en la app y en el reporte.
- **Error de partida:** el RMSE de T de noche es ~0.9–1.0 °C; hay que confirmarlo para la mínima nocturna.

---

## 9. Corrección y validación con el SENAMHI (solo en el producto)

- **Permitido por los organizadores (25 nov):** usar estaciones públicas del SENAMHI para corregir la salida en el producto, nunca en Kaggle ni para entrenar el modelo. **En el repo solo se guardan los sesgos calculados, no los datos originales.**
- **Pasos:**
  1. Listar las estaciones del dominio que tengan temperatura mínima diaria, por ejemplo en Huaraz, Recuay, Chiquián o cerca de la puna (Jorge).
  2. Correr Qasa en modo "fecha pasada" (GFS histórico de Open‑Meteo) sobre periodos con observaciones.
  3. Calcular el sesgo por estación o por altura entre la mínima predicha y la observada.
  4. Medir aciertos (POD), falsas alarmas (FAR) y Brier de las noches con helada.
- **Si no se consiguen datos del SENAMHI a tiempo,** el producto funciona igual con la calibración contra el WRF (sección 8) y lo decimos como limitación.

---

## 10. Métricas de éxito

| Dimensión | Métrica | Meta |
|---|---|---|
| Modelo | Score de Kaggle (público y privado) | Mantener el top 1–2 |
| Probabilidad | Brier score y confiabilidad en los 3 cortes | Mejor que la climatología; curva cerca de la diagonal |
| Realidad | POD y FAR contra el SENAMHI en noches con helada | Reportarlos con honestidad |
| Producto | Anticipación del aviso | ≥ 12 h antes de la hora más fría |
| Producto | Instalación | ≤ 3 comandos con el README |
| Usuarios | Entrevistas | 2–3 (criador o técnico agrario, INAIGEM) + 1 testimonio para el video |

---

## 11. Cumplimiento de reglas (checklist)

- [ ] El producto usa los pesos de una submission final y se indica cuál en el README y en el reporte.
- [ ] Repo **público antes del 8 dic**. Lo hacemos el **7 dic**: si no, se pierde todo el puntaje del repo.
- [ ] Kaggle solo con data oficial. Open‑Meteo y el SENAMHI solo en el producto.
- [ ] Del SENAMHI se guardan solo los sesgos, no los datos originales.
- [ ] Open‑Meteo: una descarga cuenta como ~221 llamadas. Caché de 6 h; nunca descargar en cada request.
- [ ] README con instalación y ejecución en pocos pasos; `REPORTE_PRODUCTO.md` con las 6 preguntas; video ≤ 3 min.

---

## 12. Plan y responsables

| Fechas | Entregable | Responsable |
|---|---|---|
| 26–28 nov | Reentrenar con pesos guardados, submission final desde esos pesos, `inferencia.py` | Manuel (con Claude) |
| 26–30 nov | Confirmar usuario: ganado en la puna del dominio, contactos (agencia agraria, INAIGEM, Cátac) | Alondra |
| 26–30 nov | Estaciones del SENAMHI en el dominio y sus datos de temperatura mínima | Jorge |
| 29 nov–2 dic | Probabilidad calibrada, zonas, avisos, app en Streamlit | Manuel (con Claude) |
| 1–3 dic | Corrección y validación con el SENAMHI | Jorge + Manuel |
| 3–4 dic | **Congelar modelo y app**; README y `REPORTE_PRODUCTO.md` | Todo el equipo |
| 4–6 dic | Entrevistas, guion y grabación del video (≤ 3 min) | Alondra + equipo |
| 7 dic | **Repo público**, revisión final de los entregables | Manuel |
| 8 dic | Formulario | Manuel |
| 12 dic | Pitch y demo en vivo (si somos finalistas) | Todo el equipo |

---

## 13. Riesgos y mitigaciones

| Riesgo | Mitigación |
|---|---|
| Parecer "otra alerta de heladas" como el ejemplo oficial | Diferenciadores obligatorios de la sección 3: probabilidad calibrada, SENAMHI, acción concreta y modelo propio |
| No hay ganado documentado en nuestra zona | Confirmarlo esta semana; si no, pasar a pastores de ovinos o comunidades de puna, con el mismo motor |
| El WRF no ve las inversiones térmicas en el fondo de los valles | Enfocar el producto en la puna (> 3,800 m) y declararlo como limitación |
| El modelo se validó en feb–jun y la demo es en diciembre | Diciembre (lluvias) se parece más a feb–mar del train que la estación seca; lo decimos en el pitch |
| El repo queda muy pesado con los pesos | float16, solo el ensamble liviano, o *release* de GitHub |
| Falla Open‑Meteo en la demo | Caché de la última corrida y modo "fecha pasada" como respaldo |
| No se consiguen datos del SENAMHI | Calibración contra el WRF y limitación declarada |

---

## 14. Preguntas abiertas para el equipo

1. ¿Confirmamos este usuario (criadores de puna) o preferimos otro de la puna?
2. ¿Qué zonas de puna exactas mostramos? Se necesitan 6–10 con nombre local.
3. ¿El nombre *Qasa* les gusta? Hay que verificar el término con un hablante de quechua ancashino.
4. ¿Quién graba el video y quién presenta el pitch?
