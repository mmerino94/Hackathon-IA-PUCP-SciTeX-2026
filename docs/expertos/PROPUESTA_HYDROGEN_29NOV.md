# Propuesta Técnica y Plan de Cierre: De `A'''` ($0.5199\text{ CV}$) hacia el Techo Práctico

**De:** Hydrogen  
**Para:** Equipo SciTeX $\cdot$ Hackathon IA PUCP 2026  
**Fecha:** 28 de noviembre de 2026  
**Base actual:** `A'''` ($\text{CV } 0.5199$, $\text{IC}_{90\%} = [+0.0011, +0.0028]$ sobre `A'`, Público $0.52254$, $1.\text{º}$ lugar con $+0.0075$ de ventaja)

---

## 1. Respuesta Directa a la Sección 7.2

1. **Sobre $q$ frente a $e$ y VPD:** Su decisión de usar presión de vapor $e$ y déficit de presión de vapor ($\text{VPD} = e_s(T) - e$) en lugar de humedad específica $q$ es completamente acertada dado que el DEM oficial cubre únicamente el dominio WRF ($70 \times 35$) y no las $17 \times 13$ celdas del GFS. Además, la ablación de la sección 3.6 demostró de forma concluyente que el grupo de humedad aporta solo $-0.0002$ al quitarlo, mientras que el grupo **cinemático** aporta $-0.0017$ en los $3$ cortes. No tiene sentido invertir más ciclos en termodinámica de humedad.
2. **Sobre la penalización de dispersión:** Coincido con su argumento estadístico. Bajo una métrica basada exclusivamente en RMSE global, la esperanza condicional $\mathbb{E}[Y \mid X]$ es el estimador puntual óptimo de Bayes; forzar artificialmente mayor varianza espacial cuando existe incertidumbre de fase introduce *double penalty* y degrada el RMSE. Dado que los canales cinemáticos ya recuperaron gran parte de la señal vespertina sin necesidad de inflar varianza, retiramos esa propuesta.

---

## 2. Lectura del Hallazgo (`A''` y `A'''`)

Sus mediciones de las secciones 3, 4 y 5 explican con precisión matemática por qué funcionó este bloque y por qué fallaron los anteriores:

1. **Validación de la relación señal-ruido de gradientes (`diag_gradientes.py`):** En la grilla del GFS ($0.25^\circ$), la variabilidad dinámica temporal de las diferencias entre celdas vecinas es apenas $0.14\text{--}0.18$ en $T$ y $0.34\text{--}0.35$ en $V$ (en unidades estandarizadas). El ruido i.i.d. de $\sigma = 0.2$ por celda inyectaba ruido de $0.2\sqrt{2} = 0.28$ en las diferencias finitas, destruyendo el gradiente dinámico de temperatura y degradando el de viento. Calcular los operadores diferenciales sobre el GFS limpio y regularizar los $48$ canales crudos con **ruido espacialmente suave ($\sigma = 3\text{ celdas}$)** resolvió ambas cosas a la vez: preservó intactos los gradientes físicos y simuló errores sinópticos espacialmente coherentes del GFS, rescatando precisamente el **Corte 2** ($+0.0038$ en Etapa 1).
2. **Por qué ganan los operadores cinemáticos en el tronco $17 \times 13$ y fallan en B1 o en las cabezas:**
   * Los operadores de primer orden del viento (divergencia $\nabla \cdot \mathbf{V}$, vorticidad $\zeta$, deformación por estiramiento $\partial_x U - \partial_y V$ y por cizalla $\partial_y U + \partial_x V$) caracterizan la **topología del flujo sinóptico incidente** (confluencia, rotación ciclónica/anticiclónica, ejes de dilatación) sobre toda la caja regional de $470\text{ km} \times 360\text{ km}$ antes de interactuar con los Andes.
   * En las cabezas ($14 \times 7$ y $10 \times 5$) la resolución espacial ya está colapsada, y en las U-Net de B1 (`ancho 32`) añadir $42$ canales interpolados saturó la capacidad de una red cuyo único trabajo es mapear bloques gruesos hacia el relieve fijo de $3\text{ km}$.
3. **Por qué la tasa de transferencia subió de $\approx 41\%$ a $\approx 65\%$:** En `A'`, las U-Net de B1 ya extraían localmente del GFS crudo ($t-3, t, t+3$) parte de la señal de nivel medio. En cambio, las combinaciones no lineales de derivadas espaciales sobre el entorno amplio $17 \times 13$ no estaban al alcance de B1, por lo que casi toda la ganancia de Etapa 1 pasó limpia hasta la mezcla final.
4. **El punto ciego restante de `RedF` (las $00\text{ UTC}$ y el transporte multi-celda):** Como reportan en la sección 3.4, `RedF` **empeora la Etapa 1 a las $00\text{ UTC}$** ($+0.0110$ en $T$ y $+0.0054$ en $V$ en $\text{RMSE}/c$). Esto ocurre porque a las $00\text{ UTC}$ el WRF acaba de reiniciarse desde el GFS (deriva nula), mientras que entre las $03$ y $21\text{ UTC}$ la cinemática del viento impulsa una deriva mesoescalar fuerte; entrenar los mismos pesos compartidos en ambos regímenes genera conflictos de gradiente.

---

## 3. Tres Propuestas Nuevas (No Incluidas en la Sección 6)

Partiendo de que **el grupo cinemático del viento en el tronco $17 \times 13$** es la fuente real de señal, las siguientes tres propuestas atacan limitaciones estructurales distintas a todo lo listado en su sección 6.

---

### Propuesta 1 (Principal): `Lagrangian-Streamline Stage 1` — Retro-Trayectorias Semi-Lagrangianas y Coordenadas Naturales de Línea de Corriente

#### Mecanismo e hipótesis
Todos los canales físicos probados hasta ahora (y los de la sección 6: Okubo-Weiss, Laplaciano, frontogénesis, tendencia local $\Delta_{3\text{h}}$) son **operadores eulerianos puntuales**: solo combinan celdas adyacentes ($27\text{ km}$ de distancia). Sin embargo, en la atmósfera real sobre el dominio $17 \times 13$, un viento típico de $6\text{--}12\text{ m/s}$ ($22\text{--}43\text{ km/h}$) desplaza una parcela de aire **$65\text{--}130\text{ km}$ en $3\text{ horas}$ ($2.5\text{ a }5\text{ celdas GFS}$)** y **$130\text{--}260\text{ km}$ en $6\text{ horas}$ ($5\text{ a }10\text{ celdas GFS}$)**.

Al violarse el número de Courant ($\text{CFL} > 1$) para pasos de $3\text{ h}$, las diferencias finitas locales no capturan qué masa de aire (aire marino húmedo del Pacífico al oeste vs. aire seco subsidente de altura) está llegando realmente a la Cordillera Blanca en el instante $t$. Adicionalmente, en flujos sobre barreras montañosas, la deflexión orográfica no depende solo de la vorticidad euleriana, sino de la **curvatura de las líneas de corriente ($\kappa$)** y de la **cortante transversal al flujo ($-\partial_n \|\mathbf{V}\|$)** en coordenadas intrínsecas alineadas con el viento.

#### Implementación concreta (entra en el tronco $17 \times 13$ de `etapa1_fisica.py`, sin ruido de entrada)
1. **Retro-trayectorias Semi-Lagrangianas a $\tau \in \{3\text{ h}, 6\text{ h}\}$ (sin parámetros entrenables):**
   * En la grilla GFS ($17 \times 13$, con fila $0 = \text{Norte}$ y columna $0 = \text{Oeste}$), calcular la posición aguas arriba de cada celda $(y, x)$ retrocediendo a lo largo del vector viento $\mathbf{V}_{\text{GFS}}(y, x, t)$:
     $$x_{\text{up}}(\tau) = x - \frac{U_{\text{GFS}}(y, x, t) \cdot \tau}{\Delta x(y)}, \qquad y_{\text{up}}(\tau) = y + \frac{V_{\text{GFS}}(y, x, t) \cdot \tau}{\Delta y}$$
     (el signo $+$ en $y_{\text{up}}$ refleja que $V > 0$ apunta hacia el Norte, es decir, hacia índices de fila menores).
   * Muestrear mediante interpolación bilineal (`F.grid_sample(..., padding_mode='border')`) los campos de $T$, $e$, $\zeta$ (vorticidad) y $\nabla \cdot \mathbf{V}$ en $(y_{\text{up}}(\tau), x_{\text{up}}(\tau))$ en el instante pasado $t - \tau$, y calcular las **tendencias materiales lagrangianas**:
     $$\frac{D\phi}{Dt}\Big|_{\tau} = \phi(y, x, t) - \phi(y_{\text{up}}(\tau), x_{\text{up}}(\tau), t - \tau), \quad \phi \in \{T, e, \zeta, \nabla \cdot \mathbf{V}\}$$
2. **Invariantes en Coordenadas Intrínsecas (Naturales) de Línea de Corriente en $t \in \{-3, 0, +3\}$:**
   * Definir el versor tangente al flujo $\hat{\mathbf{s}} = (U, V) / (\|\mathbf{V}\| + \epsilon)$ y el normal a la izquierda $\hat{\mathbf{n}} = (-V, U) / (\|\mathbf{V}\| + \epsilon)$.
   * Calcular:
     * **Aceleración a lo largo de la corriente:** $\partial_s \|\mathbf{V}\| = \hat{s}_x \partial_x \|\mathbf{V}\| + \hat{s}_y \partial_y \|\mathbf{V}\|$.
     * **Cortante transversal a la corriente:** $\partial_n \|\mathbf{V}\| = \hat{n}_x \partial_x \|\mathbf{V}\| + \hat{n}_y \partial_y \|\mathbf{V}\|$.
     * **Curvatura de la línea de corriente:** $\kappa = \frac{U^2 \partial_x V - V^2 \partial_y U + U V (\partial_y V - \partial_x U)}{(\|\mathbf{V}\|^2 + \epsilon)^{3/2}}$ (separa vorticidad por curvatura de vorticidad por cizalla, clave en ondas orográficas).
3. **Integración y entrenamiento:** Añadir estos $8 + 9 = 17$ canales limpios (estandarizados en el *train*, sin ruido) junto a los canales cinemáticos actuales de `A'''` (descartando los de humedad redundantes si se desea mantener compacto el ancho), entrenando con el mismo ruido suave ($\sigma = 3$, amplitud $0.2$) sobre los $48$ canales crudos y `dropout 0.25`.

```python
# Pseudocódigo vectorizado para canales Semi-Lagrangian + Streamline en 17x13 (fila 0 = Norte)
def canales_lagrangianos_y_naturales(RH, T, U, V, dx_m, dy_m):
    # RH, T, U, V: tensores (N_horas, 17, 13)
    spd = torch.sqrt(U**2 + V**2 + 1e-6)
    sx, sy = U / spd, V / spd
    nx, ny = -V / spd, U / spd

    dspd_dx, dspd_dy = grad_fisico_2d(spd, dx_m, dy_m)
    dU_dx, dU_dy = grad_fisico_2d(U, dx_m, dy_m)
    dV_dx, dV_dy = grad_fisico_2d(V, dx_m, dy_m)

    # Coordenadas intrínsecas (en t-3, t, t+3)
    ds_spd = sx * dspd_dx + sy * dspd_dy
    dn_spd = nx * dspd_dx + ny * dspd_dy
    curv = (U**2 * dV_dx - V**2 * dU_dy + U * V * (dV_dy - dU_dx)) / (spd**3)

    # Retro-trayectoria semi-lagrangiana a tau = 3h (10800 s) y 6h (21600 s)
    vort = dV_dx - dU_dy
    div = dU_dx + dV_dy
    es = 6.112 * torch.exp(17.67 * (T - 273.15) / (T - 29.65))
    vap = (RH / 100.0) * es
    campos = torch.stack([T, vap, vort, div], dim=1)  # (N, 4, 17, 13)

    lag_feats = []
    for tau_steps, dt_sec in [(3, 10800.0), (6, 21600.0)]:
        # Desplazamiento en índices de grilla (fila 0 = Norte => d_row = -V*dt/dy)
        grid_x = base_x - (U * dt_sec / dx_m) / 6.0   # normalizado a [-1, 1] para W=13
        grid_y = base_y - (V * dt_sec / dy_m) / 8.0   # normalizado a [-1, 1] para H=17
        grid = torch.stack([grid_x, grid_y], dim=-1)
        campos_past = shift_time(campos, -tau_steps)
        sampled = F.grid_sample(campos_past, grid, mode='bilinear', padding_mode='border', align_corners=True)
        lag_feats.append(campos - sampled)  # Tendencia material D(phi)/Dt
    return ds_spd, dn_spd, curv, torch.cat(lag_feats, dim=1)
```

* **Ganancia esperada y probabilidad:** $+0.0015\text{ a }+0.0028$ en gran escala $\implies$ **$+0.0009\text{ a }+0.0018$ sobre `A'''`** (llevando el total sobre `A'` a **$+0.0028\text{--}+0.0037$**). Probabilidad honesta de cruzar el umbral de $+0.0030$ sobre `A'`: **$35\text{--}45\%$**.
* **Costo y compuerta barata:** $3\text{ cortes} \times 3\text{ semillas}$ en Modal A10 $\approx 4\text{ min}$ ($\approx \text{US\$ }0.08$). **Compuerta:** debe superar el score de gran escala de `A'''` (`0.6389` sola / `0.6423` combinada) en al menos $+0.0012$ con mejora consistente en viento vespertino ($12\text{--}21\text{ UTC}$) antes de reentrenar B1.
* **Riesgo para el privado (temporada seca):** Bajo. Las retro-trayectorias y la curvatura de líneas de corriente dependen de la cinemática del viento, que no sufre el desplazamiento de media que afecta a la humedad relativa.

---

### Propuesta 2: `Drift-Only Stage 1` — Desacoplamiento del Reinicio $00\text{ UTC}$, Predicción de Deriva Mesoescalar y Huella Geométrica del Dominio WRF

#### Mecanismo e hipótesis
Dos hallazgos de su propio documento señalan una ineficiencia directa en cómo se entrena `RedF`:
1. A las $00\text{ UTC}$, `RedF` **empeora** la Etapa 1 ($+0.0110$ en $T$, $+0.0054$ en $V$). Físicamente, a las $00\text{ UTC}$ el WRF se reinicializa desde el GFS, por lo que la deriva mesoescalar es prácticamente cero. Obligar a la misma red convolucional a predecir deriva cero a las $00\text{ UTC}$ y deriva máxima a las $15\text{--}21\text{ UTC}$ contamina los filtros compartidos del tronco.
2. En el tronco $17 \times 13$, la red no sabe **qué celdas del GFS caen realmente dentro del dominio WRF ($70 \times 35$)** ni cómo varía la elevación del propio modelo GFS a lo largo de la caja $17 \times 13$, teniendo que aprender esa geometría desde cero con un *embedding* posicional de $8 \times 17 \times 13$ sometido a `dropout 0.25`.

#### Implementación concreta (modifica el objetivo y canales estáticos de `RedF`)
1. **Entrenamiento exclusivo de deriva post-reinicio ($t \notin \{00\text{ UTC}\}$):**
   * Excluir las horas $00\text{ UTC}$ de la función de pérdida de `RedF` (en inferencia a las $00\text{ UTC}$ se conserva directamente `A'`, que ya tiene $\text{RMSE}/c = 0.1068$).
   * Reformular el objetivo de `RedF` como la **evolución respecto al estado inicial de las $00\text{ UTC}$ del mismo día**:
     $$\hat{C}_b(t) = \hat{C}_{b, \text{A'}}(00\text{ UTC}) + \text{GFS}_b(t) - \text{GFS}_b(00\text{ UTC}) + \text{RedF}_b(\dots)$$
     De este modo, la red aprende exclusivamente cómo los operadores cinemáticos del viento modifican la trayectoria del WRF *después* del reinicio diario, sin desperdiciar capacidad en el ajuste estático de las $00\text{ UTC}$.
2. **Canales geométricos estáticos derivados de los propios datos oficiales ($3$ canales en $17 \times 13$):**
   * **Huella de proyección exacta del dominio WRF ($2$ canales):** Sumar las columnas de las matrices fijas $M_{14 \times 7}$ y $M_{10 \times 5}$ ($\sum_i M_{b, ij}$), obteniendo dos mapas en $17 \times 13$ que indican exactamente el peso con que cada celda GFS contribuye al dominio WRF objetivo.
   * **Proxy de topografía del propio GFS ($1$ canal):** La media temporal de $T_{\text{GFS}}$ a las $12\text{ UTC}$ (madrugada, antes del calentamiento solar) calculada estrictamente sobre el pasado del *train*, que refleja de forma limpia la cordillera suavizada del modelo GFS en todo el dominio $17 \times 13$ sin usar datos externos.

* **Ganancia esperada y probabilidad:** $+0.0010\text{ a }+0.0022$ en gran escala ($03\text{--}21\text{ UTC}$) $\implies$ **$+0.0006\text{ a }+0.0014$ sobre `A'''`** (particularmente en el **Corte 2**, donde $T$ y $U$ retrocedieron en `A''`). Probabilidad de alcanzar $+0.0030$ sobre `A'` (combinada con `A'''` o Propuesta 1): **$30\text{--}35\%$**.
* **Costo y compuerta barata:** $\approx 4\text{ min}$ en A10 ($\approx \text{US\$ }0.08$) para $3\text{ cortes} \times 3\text{ semillas}$. **Compuerta:** evaluar el score de gran escala exclusivamente en las horas $03\text{--}21\text{ UTC}$ y verificar si corrige la caída de $T$ y $U$ en el Corte 2.
* **Riesgo para el privado:** Muy bajo; al anclarse al incremento respecto a las $00\text{ UTC}$ de cada día ($\text{GFS}_b(t) - \text{GFS}_b(00\text{ UTC})$), elimina automáticamente cualquier deriva estacional de nivel medio entre mayo–junio y julio–agosto.

---

### Propuesta 3: `End-to-End B1-Linear Coupling + Synoptic FiLM en B1` — Acoplamiento Diferenciable Etapa 1 $\to$ 3 km

#### Mecanismo e hipótesis
En `A'''`, `B1 lineal` tiene pesos de **`0.60 / 0.48 / 0.38 / 0.46`** (Tabla A.2), representando casi la mitad de la predicción final de $3\text{ km}$. Sin embargo, `RedF` se entrena minimizando el RMSE isotrópico sobre los bloques $14 \times 7$ y $10 \times 5$, ignorando cómo `B1 lineal` amplifica ciertos modos espaciales de error grueso al proyectarlos sobre la topografía de $3\text{ km}$. Por otro lado, cuando intentaron inyectar los $42$ canales físicos en las U-Net de B1 (sección 3.5), el resultado empeoró (`-0.0008`) porque $42$ mapas espaciales saturaron una U-Net ligera de ancho $32$.

#### Implementación concreta (entra en la fase final de entrenamiento de `RedF` y en el condicionamiento FiLM de B1)
1. **Ajuste fino diferenciable de `RedF` a través de `B1 lineal` congelado:**
   * Una vez entrenada `RedF` durante $32$ épocas con la pérdida estándar de gran escala, ejecutar $8$ épocas adicionales de *fine-tuning* (`lr = 2e-4`) pasando su predicción de gran escala $\hat{C}_{15\text{ km}}$ a través de la matriz ridge preajustada de `B1 lineal` ($W_{\text{B1\_lin}} \in \mathbb{R}^{9800 \times 416}$, congelada dentro de PyTorch) y sumando a la pérdida el **error directo en la grilla de $3\text{ km}$** ($\lambda_{3\text{km}} \mathcal{L}_{3\text{km}}(W_{\text{B1\_lin}} \hat{C}_{15\text{ km}}, Y_{3\text{km}})$, con $\lambda_{3\text{km}} = 0.5$). Esto alinea la estructura espacial de los errores de Etapa 1 con el reconstructor lineal de $3\text{ km}$.
2. **Modulación FiLM Cinemática Escalar en U-Net B1 (en lugar de $42$ canales espaciales):**
   * En las U-Net de B1 (`run_b1.py`), los bloques `FiLMRes` actualmente solo reciben `sin/cos` de la hora ($4$ escalares). Añadir a ese vector global de FiLM únicamente **$6$ escalares sinópticos promediados sobre el dominio** (divergencia media, vorticidad media, deformación total media, rapidez media del viento y gradiente zonal de temperatura $\overline{\partial_x T}$), modulando las escalas y sesgos de cada capa sin añadir un solo canal espacial.

* **Ganancia esperada y probabilidad:** $+0.0005\text{ a }+0.0012$ adicionales en la mezcla final. Probabilidad de alcanzar $+0.0030$ sobre `A'` por sí sola: **$20\text{--}25\%$** (más útil como complemento de la Propuesta 1 o 2).
* **Costo y compuerta barata:** Fine-tuning de `RedF` cuesta $\approx \text{US\$ }0.10$; evaluar primero el efecto de los $8$ epochs de *fine-tuning* con el proxy de `B1 lineal` antes de tocar las U-Net de B1 ($\approx \text{US\$ }0.60$).
* **Riesgo para el privado:** Moderado-bajo; mantener congelado $W_{\text{B1\_lin}}$ y usar `lr` bajo ($2 \times 10^{-4}$) evita sobreajustar los coeficientes de reconstrucción de $3\text{ km}$.

---

## 4. Qué NO Haríamos (Con la Evidencia Nueva)

1. **No tocar más los canales de humedad ni añadir derivadas de RH/e:** La ablación (sección 3.6) confirmó que son redundantes ($-0.0002$ al quitarlos). Todo el presupuesto de canales debe ir a la **cinemática del viento**.
2. **No hacer más búsquedas de hiperparámetros ni aumentar semillas de `RedF`:** Con $33$ configuraciones previas, $7$ variantes de regularización en sección 3.5 y $16$ semillas dando el mismo resultado que $8$ ($0.6416$ vs $0.6414$), la optimización de hiperparámetros está completamente saturada.
3. **No inyectar canales físicos interpolados en las U-Net de B1 ni añadir cabezas auxiliares de bloques desplazados:** Ambas degradaron el desempeño (`-0.0008` y `-0.0009` respectivamente).
4. **No usar modelos fundacionales meteorológicos (Aurora, Prithvi WxC, ClimaX):** Además de requerir consulta previa y romper la ejecución ligera en CPU del producto, están preentrenados a resolución gruesa ($0.25^\circ\text{--}1.4^\circ$) y exigen decenas de niveles de presión inexistentes en la data oficial.
5. **No perseguir ajustes post-proceso sobre la mezcla final:** El lote completo en CPU (Wiener por modo, truncamiento SVD, pesos por zona de DEM y hora) demostró que las pendientes por modo son inestables entre cortes y que la mezcla convexa actual ya está en su óptimo.

---

## 5. Opinión sobre las Decisiones Abiertas de la Sección 8

1. **Elección de las dos finales (`A''' + A'`):**
   * **Totalmente de acuerdo en mantener `A''' + A'`.** `A'''` tiene la mejor CV honesta (`0.5199`), mejora los $3$ cortes con $\text{IC}_{90\%} = [+0.0011, +0.0028]$ y lidera el tablero público (`0.52254`). Mantener `A'` (`0.51938`) como segunda final funciona como un seguro limpio sin canales derivados en caso de que algún evento sinóptico atípico en julio–agosto genere valores extremos en las derivadas finitas del GFS. (Si alguna de las propuestas nuevas supera a `A'''` con IC90 positivo en los $3$ cortes, la pareja pasa a ser `Nueva + A'''`).
2. **Modelo del producto (`A'''` vs `A'`):**
   * **Promover `A'''` al modelo del producto sin dudarlo.** La regla de $+0.003$ fue diseñada para protegerse contra la maldición del ganador al elegir entre decenas de combinaciones de ensamble o ajustes de hiperparámetros (como ocurrió con `D`). En `A'''`, en cambio:
     1. Existe una explicación física y matemática verificada por ablación (`diag_gradientes.py` + ablación cinemática).
     2. El intervalo de confianza al $90\%$ por bootstrap de días es estrictamente positivo (`[+0.0011, +0.0028]`) y mejora los $3$ cortes, con su mayor ganancia ($+0.0031$) en el Corte 3 seco.
     3. Se transfirió de forma monótona al tablero público (`0.51938` $\to$ `0.52147` $\to$ `0.52254`).
     4. Su costo en CPU es mínimo: calcular $14$ derivadas/productos en arrays de $17 \times 13$ toma milisegundos en NumPy, y $8$ redes ligeras adicionales añaden apenas $\approx 2\text{--}4\text{ segundos}$ a los $14\text{ s}$ actuales.
3. **¿Seguir rascando o cerrar la métrica?**
   * **Ejecutar un último sprint quirúrgico de $48\text{ horas}$ (28–30 de noviembre, presupuesto $< \text{US\$ }2.50$) y congelar definitivamente el 30 de noviembre o 1 de diciembre.**
   * Están a solo **$+0.0011$** de cruzar el umbral simbólico de $+0.0030$ sobre `A'`, y las compuertas de Etapa 1 cuestan $\text{US\$ }0.08$ y $4\text{ minutos}$. Corran en paralelo las compuertas de Etapa 1 de las **Propuestas 1 y 2** (junto con los términos cinemáticos de su sección 6):
     * Si la combinación en gran escala sube de `0.6423` a $\ge 0.6440$, reentrenen B1 una última vez, actualicen `A'''` e integren en la app antes del $3$ de diciembre.
     * Si ninguna compuerta supera `0.6435`, **congelen `A''' + A'` el 30 de noviembre** y dediquen el $100\%$ de los días restantes ($1$ al $8$ de diciembre) a pulir los **$65\text{ puntos}$ del producto Qasa** (validación con estaciones SENAMHI, calibración probabilística de heladas, UX móvil/baja conectividad, reproducibilidad del repo y video de $5\text{ minutos}$), donde hoy se define realmente el primer puesto de la competencia.