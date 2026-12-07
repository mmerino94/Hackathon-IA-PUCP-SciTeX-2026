# Diagnóstico web de Qasa · 6 dic 2026

Lo revisé en la rama `version-merino`, con la web app conectada al modelo W70T y corriendo en local.

- **Vistas:** `/ganadero`, `/main` (Pronóstico), `/ventana-horaria`, `/estres-termico`, `/metodologia` y `/portal`.
- **Pantallas:** celular de 375 px (emulado de verdad, con toque), tablet de 768 px y escritorio de 1440 px.
- **Revisión técnica:** errores de consola, desbordes, peso de los archivos, fuentes, paleta, contraste y etiquetas.

---

## 0. Veredicto

**El diseño es de muy buen nivel, pero el producto promete más de lo que hace hoy.**

- **Lo mejor es `/ganadero`:** es clara, cálida y en el idioma del criador. En 3 segundos dice si hiela esta noche, lo más frío y a qué hora, y qué hacer. Además tiene audio y quechua, y eso diferencia de verdad.
- **La vista técnica (`/main`) es elegante y editorial:** tiene un mapa real de 3 km, recuadro por zona y niveles de aviso.
- **El riesgo principal no es estético, es de credibilidad.** Varias pantallas afirman cosas que la app todavía no hace:
  - la corrección con el SENAMHI;
  - las alertas por Telegram;
  - el formulario, que dice "suscrito" sin enviar nada;
  - "Avisarme por WhatsApp".

  Un jurado que pruebe la app lo nota en un minuto. **Esto va primero (P0).**
- **Hay dos marcas en una:** la del criador (tierra, cálida) y la técnica (azul, fría), sin un hilo visual común ni una entrada que ordene a quién va cada una.

---

## 1. Propósito y propuesta de valor

| Pregunta | Hoy | Diagnóstico |
|---|---|---|
| ¿Para quién es? | `/ganadero` le habla al criador ("su estancia", "su rebaño"). `/main` le habla a un técnico o al jurado | Bien separado, pero **la raíz `/` abre la vista técnica**. El criador, que es el usuario principal, entra por la puerta equivocada |
| ¿Qué problema resuelve? | "Que la helada no sorprenda a su rebaño" | Excelente frase: clara, emocional y verdadera |
| ¿Qué lo hace distinto? | Repartido: "cada 3 km", "2,450 puntos", "SENAMHI", "Telegram cada tarde" | El diferencial real no está dicho en una sola línea: **IA a 3 km que ve la helada de la quebrada que el pronóstico global de 27 km no ve, con probabilidad calibrada y en el idioma del criador**. Hay que decirlo arriba y con evidencia (un número validado) |
| ¿Qué hago ahora? | `/ganadero`: "No necesita guardar al rebaño". `/main`: "Recibir alertas por Telegram" | En `/ganadero` la acción es perfecta. En `/main` el CTA principal lleva a algo que no existe (ver §6) |

**Recomendaciones:**
1. **Convertir `/` en una portada corta** con la promesa y dos puertas grandes: «Soy criador → ver mi zona» y «Soy técnico o institución → ver el mapa». En celular, ofrecer de entrada la del criador.
2. **Una sola frase de valor con prueba**, por ejemplo: «Detecta la helada de su quebrada, que el pronóstico global no ve: probabilidad calibrada a 3 km, cada tarde a las 5.» Debajo, una sola cifra validada: la mejora frente a la climatología (Brier +54 % sobre los 4,500 m) o, cuando esté, la del SENAMHI.

---

## 2. Identidad de marca

| Elemento | `/ganadero` | `/main` y vistas técnicas | Diagnóstico |
|---|---|---|---|
| Logo | Montañas blancas + «Qasa \| Alerta de heladas / La noche de su rebaño» sobre franja azul noche | Montañas negras + «Qasa / ALERTA DE HELADAS» en mono espaciado | Dos versiones del logo. Hay que elegir una, con su versión clara y oscura |
| Motivo gráfico | Franja de grecas andinas (zigzag rojo y ocre) | Curvas de nivel en líneas finas | Los dos son buenos y con sentido. Conviene usarlos en ambas: las curvas como fondo técnico y la greca como firma de marca |
| Tono de color | Tierra: crema `#F5EFE6`, marrón `#69452E`, ocre | Frío: blanco y gris azulado, azul `#1E5AA8`, azul noche `#0F1B2A` | Comparten el azul noche y el azul. Falta que el marrón tierra aparezca también en la técnica (ya está, tímido, en «su rebaño») |
| Voz | Cálida, de usted, con quechua | Editorial, de usted, con títulos poéticos («El frío baja por la quebrada») | Coherente y muy buena. Cuidar que la poesía no tape el dato |
| Fotos | Propia del equipo (alpacas pastando) | Unsplash (alpacas en nieve, nevados) | Bien elegidas y verosímiles. La de `/main` no tiene crédito ni licencia visible; las otras sí |

**Hay tres vocabularios de nivel de aviso, y es el problema de marca más serio:**

| Dónde | Escala |
|---|---|
| `/ganadero` | No hiela · Hiela · Hiela fuerte |
| Mapa y recuadro de `/main` | Sin aviso · Atención · Helada · Helada fuerte |
| «Cuando llega el aviso» en `/main` | Bajo <30 % · Moderado 30–60 % · Alto 60–85 % · Extremo ≥85 % |

La tercera escala **no coincide con la regla real del servidor**, que es:
- Atención: p(0 °C) ≥ 30 %;
- Helada: p(0 °C) > 60 %;
- Helada fuerte: p(−3 °C) > 50 %.

El umbral de 85 % no existe en el código. Hay que dejar **una escala con sus nombres, colores e íconos**, igual en todo el producto y en el futuro mensaje de Telegram.

---

## 3. Tipografía

| Familia | Uso | Diagnóstico |
|---|---|---|
| **Instrument Serif** (condensada) | Titulares y cifras grandes («4°», «+1,5°») | Da personalidad editorial y se lee bien en tamaño grande. Combina bien con Manrope |
| **Manrope** | Texto y botones | Buena elección: humanista, legible y con buenos acentos |
| **JetBrains Mono** | Etiquetas técnicas en mayúsculas espaciadas («ZONA DE PUNA», «PASO 3 · SENAMHI») | Abusada: aparece **39 veces** en `/main`, con tamaños de **9–11 px**. A esa medida, en mayúsculas espaciadas y gris, se lee mal en un celular al sol |

**Formato de números inconsistente**, y además genera ambigüedad:
- «4,645 m» en la portada y «4 650 m» en el recuadro del mapa: distinta cifra y distinto separador para la misma zona.
- «+1,5°» con coma decimal, junto a «4,645 m» con coma de miles. «4,645» puede leerse como cuatro coma seis.
- «4.0 °C» con punto en Ventana horaria y «4°» en `/ganadero`.

**Recomendación:** seguir el uso peruano. Punto decimal, coma de miles o espacio fino, un solo redondeo por contexto y siempre «°C». Por ejemplo: «4,650 m · mínima 1.5 °C».

---

## 4. Paleta y contraste

Cuento ~500 valores de color distintos en `/main`: es un export de una herramienta de diseño y no hay *design tokens*. Contrastes medidos (WCAG):

| Par | Contraste | Veredicto |
|---|---|---|
| Texto suave `#6E6257` sobre crema (`/ganadero`) | 5.2 | ✅ AA |
| Marrón quechua `#69452E` sobre crema | 7.4 | ✅ AAA |
| Gris `#55657A` sobre blanco azulado (técnica) | 5.6 | ✅ AA |
| Azul marca `#1E5AA8` sobre blanco | 6.8 | ✅ AA |
| **Blanco sobre celeste Telegram** (botón «Recibir alertas por Telegram», «Muy pronto…») | **2.6** | ❌ No llega ni a 3:1 para texto grande |
| **Gris claro `#9FB1C4` sobre blanco** (puntos y leyendas) | **2.2** | ❌ Solo vale para decoración |
| Naranja `#E07A35` sobre blanco (etiqueta «HELADA» en Metodología) | 3.0 | ⚠️ Solo para texto grande |
| Botón verde «Activar alertas gratis» | 4.9 | ✅ Pero es otro verde más, fuera de la paleta |

**Recomendación:** definir 12–14 tokens (fondo, superficie, texto, texto suave, marca, tierra y los 4 niveles de aviso) y usarlos en todas las vistas. Para el botón de Telegram, usar azul noche con el ícono de Telegram, o un celeste más oscuro (`#1B7DB8` o menos).

---

## 5. UX y UI por vista

### `/ganadero` (la mejor)
**Lo bueno**
- Elegir la zona con botones grandes y recordarla.
- Un titular de decisión: «Esta noche **no hiela**».
- «Lo más frío: 4° a las 4 de la madrugada».
- «Qué hacer» con ícono, «Escuchar el aviso» (excelente para baja alfabetización) y quechua.
- Funciona muy bien en celular: sin desbordes ni errores.

**A mejorar**
1. **Repite «No hiela» tres veces:** en la portada, en «Así será la noche» («No hiela esta noche») y en las tarjetas. Bastan la portada y la curva.
2. **La curva de la noche es pequeña y abstracta:** sin eje de temperatura y con la línea de 0 °C lejos. Para el criador funcionaría mejor una tira de 5 horas (7 p. m., 10 p. m., 1 a. m., 4 a. m., 7 a. m.) con ícono y número grande.
3. **Las «Próximas noches» son ambiguas.** Esta noche se llama «sábado 5 al domingo 6» y la siguiente tarjeta dice «Domingo 6». Mejor «Mañana · dom 6 → lun 7» con el nivel en color.
4. **Falta la hora de actualización:** «Actualizado hoy 4:30 p. m. · próximo 10:30 p. m.». Da confianza y explica por qué cambia.
5. **El saludo depende de la hora:** decía «Buenos días» a la 1 a. m.
6. **«Muy pronto: este aviso en su celular»** parece un botón activo (grande y de color) pero no hace nada. O se conecta con el bot, o se presenta como aviso de estado y no como botón.
7. **En escritorio, la columna izquierda termina a media altura** y deja un hueco. Se puede subir el «Escuchar» y fijar la foto.

### `/main` (Pronóstico técnico)
**Lo bueno**
- Portada potente.
- Mapa real de 3 km con leyenda de cuántas celdas hay por nivel y zonas clicables.
- Recuadro por zona completo: mínima, hora, P(0 °C), P(−3 °C), nivel y curva.
- Sección «Cómo funciona» en 4 pasos, muy didáctica.

**A mejorar**
1. **Menú sobrecargado:** 3 pestañas, 3 anclas, «Experiencia ganadera» y «Recibir alertas», 8 elementos en total. **En celular ocupa 3 filas (~240 px)** antes del contenido. Se necesita un menú compacto o hamburguesa.
2. **El selector de zona está duplicado:** en el recuadro de la portada y en el del mapa, con cifras distintas para la misma zona (4,645 m frente a 4 650 m).
3. **Las píldoras de zona se cortan en celular:** «Conoco…», «Llangan…», «P. Olímpi…». Mejor un `select` o un carrusel horizontal con el nombre completo.
4. **En celular la página mide ~9,000 px.** El mapa y el recuadro de la zona quedan muy abajo. Conviene acortar o plegar «Cómo funciona».
5. **Texto técnico a la vista:** «Motor w70t · celdas de 3 km». Mejor «Modelo SciTeX (submission final) · actualizado 4:30 p. m.».
6. **La fecha histórica `dd/mm/aaaa`** aparece al lado del selector de noche sin explicar para qué sirve. Debería ir en un «modo demostración» aparte.
7. **Faltan estados vacíos y de error.** Cuando no hay helada, «Plan sugerido» muestra «No identificada / Sin cruce del umbral / No identificada». Mejor un mensaje positivo: «Esta noche no hace falta resguardo».

### `/ventana-horaria` y `/estres-termico`
**Lo bueno**
- Buena idea, sobre todo para técnicos y extensionistas.
- Los avisos de responsabilidad son correctos («no es un índice veterinario», «orientación, no garantía»).

**A mejorar**
1. **Las dos repiten la misma tabla de 14 filas.** La tabla puede ir plegada como «Ver datos hora a hora» o mostrarse solo en una.
2. **El eje Y de los gráficos tiene marcas desiguales** (9°, 6°, 3°, **1°**, −2°): hay que revisar la escala.
3. **La sensación térmica tiene huecos** («—» a las 21:00 y 22:00) y la línea se corta sin explicación en el gráfico. Falta una nota del tipo «fuera del rango del índice».
4. **Las fotos ocupan medio pantallazo y pesan 3.4 MB y 2.7 MB** (ver §8).
5. **La relación con la promesa no se ve:** ¿cuándo uso esta vista? Falta una línea arriba: «Para planificar el encierro y la salida a pastar».

### `/metodologia`
**Lo bueno**
- Honesta: tiene «Límites y próximos pasos» y explica el sesgo cálido del WRF en las pampas.

**A mejorar**
1. **❌ Desborda en celular:** el ancho real es 630 px en una pantalla de 375 px. El gráfico de estaciones y la nota de fuentes se cortan.
2. **❌ Las cifras son de un modelo anterior** (jul 2024, «+3,0 °C en Pachacoto»). El método que describe (restar un sesgo por estación) **no es el que usa el producto**, que usa la regresión de `scripts/ajustar_senamhi.py`. Hay que rehacerla con el W70T y el reajuste de Jorge.
3. **El título «Comprobado con el SENAMHI» es más fuerte que la evidencia.** La misma página reconoce que las lecturas no coinciden noche a noche. Mejor «Contrastado con estaciones del SENAMHI».

### `/portal` y `/portada-original`
- Son restos de iteraciones anteriores: hay que quitarlas o redirigirlas.
- `Qasa_Alertas_..._v2_12.html` pesa 1.2 MB y duplica `/main`.

---

## 6. Promesa frente a realidad (crítico para el jurado)

| Lo que dice la app | Lo que pasa hoy | Riesgo | Qué hacer |
|---|---|---|---|
| «Aviso por Telegram cada tarde», botón principal «Recibir alertas por Telegram», «Activar →» | No existe el bot | Alto: es el CTA principal | Hacer el bot (planeado al final) o, mientras tanto, llevar el CTA a «Próximamente» con fecha |
| **Formulario «Activar alertas gratis»** (nombre, celular, zona, consentimiento) | Sin `QASA_URL_HOJA` **no envía nada, pero muestra éxito** | **Muy alto**: engaña al usuario y pide un dato personal (celular) sin destino ni política | Para Telegram no hace falta el celular: el criador abre el bot y pulsa *Start*. Reemplazar el formulario por un botón o QR a `t.me/<bot>` |
| «Avisarme por WhatsApp · Activar» (recuadro del mapa) | Contradice a Telegram, que es el canal elegido | Medio | Cambiar a Telegram o quitarlo |
| «Ajustamos el modelo con las estaciones de Pachacoto, Recuay y Chiquián» / «Comprobado con el SENAMHI» / pie de `/ganadero` | **La web app no aplica la corrección del SENAMHI**: solo la aplicaba la versión anterior en Streamlit | **Muy alto**: es la afirmación técnica central | Conectar `app/qasa/senamhi.py` (reajustado con el W70T) o cambiar el texto a «en validación» |
| Escala «Bajo/Moderado/Alto/Extremo» con 30/60/85 % | La regla real es Atención/Helada/Helada fuerte con otros umbrales | Medio | Una sola escala (§2) |
| «Paso 4: Qasa · Cátac · −6 °C · 2–6 a. m.» | Está marcado como «Mensaje de ejemplo» ✅. En el código de `/main` también hay datos de demostración de zonas (Cátac −6.2 °C y 88 %, Huaraz…) | Bajo si no se muestran | Revisar que ningún dato inventado llegue a pantalla |

---

## 7. Responsive

| Vista | 375 px | 768 px | 1440 px |
|---|---|---|---|
| `/ganadero` | ✅ Muy bien | ✅ | ⚠️ Hueco en la columna izquierda |
| `/main` | ⚠️ Menú de 3 filas, píldoras cortadas, página de ~9,000 px | ✅ Correcto | ✅ |
| `/ventana-horaria`, `/estres-termico` | ✅ Sin desborde; la tabla se apila | ✅ | ✅ |
| `/metodologia` | ❌ **Desborde horizontal (630 px)** | ✅ | ✅ |
| `/portal` | ✅ | ✅ | ✅ |

Las áreas táctiles cumplen (≥ 44 px) en los botones principales. Las píldoras del recuadro de la portada miden 36 px, un poco por debajo.

---

## 8. Rendimiento (clave en la puna: 3G o 4G débil y celulares de gama baja)

| Recurso | Peso | Comentario |
|---|---|---|
| `qasa_estres_termico.jpg` | **3.4 MB** | Pasarla a WebP de 1600 px (~200 KB) |
| `qasa_ventana_horaria.jpg` | **2.7 MB** | Igual |
| `/main` (HTML con imágenes, fuentes y JS en base64) | **1.5 MB** | Un solo archivo: no aprovecha la caché y es difícil de editar |
| `Qasa_..._v2_12.html` | 1.2 MB | Duplicado; quitarlo del repo |
| `qasa_ganadero.webp` | 195 KB | ✅ Bien |
| Mapa base (teselas de Esri) | Por red | Necesita internet; el mapa de avisos sí funciona sin él ✅ |

`/ganadero`, la vista del criador, es la más liviana (42 KB + 195 KB). Hay que mantenerla así.

---

## 9. Accesibilidad

**Lo bueno**
- `lang="es"`, textos alternativos en todas las imágenes, foco visible en `/main`, `prefers-reduced-motion` y `aria-label` en el mapa.
- Audio del aviso.

**A mejorar**
1. Contraste del botón de Telegram y de los grises claros (§4).
2. Etiquetas mono de 9–11 px: subirlas a ≥ 12 px y quitarles algo de espaciado.
3. `/ventana-horaria`, `/estres-termico` y `/metodologia` no tienen estilos de foco propios (`:focus-visible`).
4. El quechua está marcado como borrador. Hay que validarlo con hablantes de Áncash antes de afirmarlo en el pitch.
5. El color nunca debe ser lo único que diga el nivel: el mapa sí trae leyenda con nombre, pero las tarjetas de nivel necesitan además ícono y texto.

---

## 10. Buenas prácticas técnicas

| Punto | Estado |
|---|---|
| Favicon | ❌ No hay (404 en todas las vistas) |
| `meta description` / Open Graph | Solo en `/ganadero`. Sin ellos, el enlace compartido por WhatsApp o Telegram sale sin título ni imagen |
| `<title>` por vista | ✅ |
| Errores de consola | ✅ Ninguno, después de arreglar el del recuadro del mapa (1233) |
| Mantenibilidad | ⚠️ `/main` es un export de herramienta de diseño, con base64, ~500 colores sueltos y lógica de demo adentro. Para la entrega sirve; después conviene pasarlo a HTML, CSS y JS normales con tokens |
| Fuentes | Incrustadas en el HTML. Funciona sin internet ✅, pero suma peso |
| Datos personales | El formulario pide celular sin política de datos ni destino (ver §6) |

---

## 11. Plan priorizado

**P0: antes del video y de la entrega (lunes 8)**

| # | Qué | Quién | Esfuerzo |
|---|---|---|---|
| 1 | Alinear promesa y realidad: conectar el SENAMHI o cambiar los textos a «en validación»; Telegram en «Próximamente» hasta que exista el bot | Jorge (SENAMHI), Jamir (textos) | 1–3 h |
| 2 | Quitar el formulario que finge éxito; poner botón o QR al bot de Telegram (o «Próximamente») | Jamir | 1 h |
| 3 | Una sola escala de aviso (nombres, umbrales y colores) en `/ganadero`, `/main` y Telegram | Jamir | 1–2 h |
| 4 | `/` → portada con dos puertas (criador y técnico); en celular, criador primero | Jamir | 2 h |
| 5 | Arreglar el desborde de `/metodologia` en celular y actualizar sus cifras al W70T | Jamir con los datos de Jorge | 2 h |
| 6 | Formato de números único (4,650 m · 1.5 °C) | Jamir | 1 h |
| 7 | Comprimir las 2 fotos grandes a WebP; quitar `Qasa_..._v2_12.html` y `/portal` | Cualquiera | 30 min |

**P1: si hay tiempo**
- Menú compacto en celular.
- Píldoras de zona sin cortar.
- Hora de actualización visible.
- Favicon, `meta description` y Open Graph.
- Contraste del botón de Telegram y etiquetas de ≥ 12 px.
- Estados vacíos positivos.
- No repetir la tabla horaria.
- Arreglar el eje Y del gráfico.

**P2: después del hackathon**
- *Design tokens* y migrar `/main` a código propio.
- Validar el quechua con hablantes.
- Pruebas con criadores reales (5 usuarios bastan para encontrar lo grueso).

---

## 12. Estado: cambios aplicados (6 dic, rama `version-merino`)

| Punto | Qué se hizo |
|---|---|
| Promesa frente a realidad | El SENAMHI aparece como «en validación» en todas las vistas, el README y el reporte. Telegram aparece como «Próximamente» y se activa solo cuando el servidor tiene `QASA_TELEGRAM_URL`. Se quitó «Avisarme por WhatsApp» |
| Formulario | Eliminado: pedía nombre y celular y fingía la inscripción. En su lugar hay una tarjeta «Qasa en Telegram» con los 3 pasos y sin pedir datos |
| Escala única | Sin aviso · Atención · Helada · Helada fuerte, con los umbrales reales en «Qué hacer», el mapa, Ventana y Estrés (tarjeta con el color del nivel) y la app del criador («Nivel de aviso: …») |
| Portada `/` | Nueva (`app/qasa_inicio.html`): la promesa, dos puertas (criador y técnico), el nivel en vivo de las 8 zonas esta noche y «por qué Qasa» con cifras validadas. `/portal` y `/portada-original` redirigen a `/` |
| Números | Punto decimal y coma de miles en todas las vistas (1.5 °C · 4,650 m · «< 1 %») |
| Metodología | Ya no desborda en celular. Contenido nuevo: 5 pasos, «Qué tan bien acierta» (0.527 en el público, ≈ 1 °C, Brier +54 %, confiabilidad) y la comparación con el SENAMHI marcada como preliminar |
| `/main` | Menú de 2 filas en celular; zonas sin cortar; botón principal hacia la app del criador (contraste AA); hora de actualización y nombre del modelo en vez de «Motor w70t»; las imágenes de «Cómo funciona» marcadas como ejemplo (antes decían que eran el pronóstico de esta noche) |
| Ventana y Estrés | Eje Y con pasos redondos; horas del modelo marcadas en el gráfico y en la tabla; estados vacíos en positivo; tabla plegable; textos de usted; campos de 16 px en celular |
| App del criador | Saludo con la hora de Lima; hora de actualización; nivel de aviso visible; «Así será la noche» sin repetir «No hiela»; próximas noches como «Noche del domingo 6»; leyenda por temperatura; Telegram como aviso de estado |
| Rendimiento | Fotos de 3.4 y 2.7 MB → WebP de 332 y 201 KB; se borraron el HTML duplicado de 1.2 MB y `/portal`; caché para imágenes y fuentes |
| Buenas prácticas | Favicon, `meta description` y Open Graph (con imagen de 1200 × 630) en todas las vistas; etiquetas mono de ≥ 11 px; foco visible |

**Pendiente:**
- conectar la corrección del SENAMHI cuando Jorge la reajuste;
- el bot de Telegram;
- validar el quechua y los umbrales con criadores;
- *design tokens* y migrar `/main` a código propio (después del hackathon).
