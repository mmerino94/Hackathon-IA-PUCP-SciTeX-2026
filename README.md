# Qasa · alerta de heladas para la puna de Áncash

**Equipo SciTeX · Hackathon IA PUCP 2026** (DSC PUCP × IA-PUCP)

*Qasa* significa «helada» en quechua. Antes de las 5 p. m., Qasa avisa a los criadores de ovinos y vacunos de la puna de la Cordillera Blanca y la Cordillera Negra si esa noche helará en su zona de pastoreo, a qué hora será lo más frío y con qué seguridad, para que resguarden a tiempo las crías y las hembras gestantes. Usa el pronóstico global GFS de hoy y lo baja a 3 km con nuestro modelo (el de la competencia). En el punto de cada estación del SENAMHI (Pachacoto y Recuay), la mínima se corrige con sus mediciones.

| | |
|---|---|
| **Integrantes** | Manuel Antonio Merino Huaman · Jorge Armando Laban Hijar · Alondra Rosangela Villavicencio Acosta · José Jamir Sánchez Hinostroza |
| **Producto en línea** | **https://qasa.scitex.com.pe** (portada, mapa y «Cómo funciona») |
| **Bot de Telegram** | [@qasa_heladas_bot](https://t.me/qasa_heladas_bot): el aviso cada tarde a las 5 p. m., gratis |
| **Video pitch** | [Ver en YouTube](https://youtu.be/iufTmtViDt4) (4:11) |
| **Reporte del producto** | [`REPORTE_PRODUCTO.md`](REPORTE_PRODUCTO.md) |
| **Modelo del producto** | **W70T sin B' + 0.6 %RH**: es la submission final **`ens_W70T_sinBp_RH060.csv`** (público 0.52739). El producto carga sus pesos. |
| **Pesos** | [carpeta de pesos en Google Drive](https://drive.google.com/drive/folders/1PJUgeERCs_PT0gNYR8sXweeIC9qgerrI?usp=sharing) (1.0 GB; no caben en GitHub) |

## Qué hace y para quién

- **Usuario:** criadores de la puna de Áncash (Cátac, Conococha, Recuay, Chiquián, Pastoruri), sobre todo de ovinos (680,686 cabezas, el 5.º rebaño del país) y vacunos (275,292), según el IV CENAGRO 2012; y los técnicos de agencias agrarias y municipalidades que les reenvían el aviso.
- **Decisión:** antes de que anochezca, encerrar a las crías y a las madres preñadas en el cobertizo, dejar heno y agua o no hacer nada.
- **Qué entrega Qasa:**
  - mapa de 3 km con la probabilidad calibrada de helada (bajo 0 °C y bajo −3 °C) para las próximas 3 noches;
  - la hora más fría;
  - por zona, un aviso en español simple, con audio y frases en quechua (borrador); por Telegram cada tarde a las 5 p. m. ([@qasa_heladas_bot](https://t.me/qasa_heladas_bot)).
- **Cómo funciona:** GFS actual de Open-Meteo (cada 6 h, en caché) → nuestro modelo a 3 km → mínima nocturna → probabilidad calibrada por banda de altura → nivel de aviso y mensaje. En las estaciones del SENAMHI, la mínima se corrige con sus mediciones (en Pachacoto avisa el 81 % de las heladas, fuera de muestra).

## Instalación y ejecución

Requiere Python 3.11 o superior. No necesita GPU.

```bash
git clone https://github.com/mmerino94/Hackathon-IA-PUCP-SciTeX-2026.git && cd Hackathon-IA-PUCP-SciTeX-2026
pip install -r requirements.txt
python app/qasa_web.py
```

Antes del tercer comando hay dos descargas:

1. **La data oficial de Kaggle**, en `data/`. El modelo usa el train oficial para sus normalizaciones.
   ```bash
   kaggle competitions download -c hackathon-ia-pucp-2026 && unzip hackathon-ia-pucp-2026.zip -d data/
   ```
2. **Los pesos**, desde el [enlace de Google Drive](https://drive.google.com/drive/folders/1PJUgeERCs_PT0gNYR8sXweeIC9qgerrI?usp=sharing):
   - la carpeta `modelo_w70t/` va en `artifacts/producto_w70t/modelo_w70t/`;
   - la carpeta `motor_redes/` va en `motor/redes/`.

Luego abre http://127.0.0.1:8765. La interfaz es HTML, CSS y JavaScript; Python sirve las páginas y entrega el pronóstico del modelo mediante una API local. No requiere Streamlit.

| Dirección | Qué es |
|---|---|
| `/` | **Su noche**: el criador elige su zona y ve si hiela, la hora más fría y qué hacer (con audio). Debajo, **la lupa**: el GFS de 27 km que entra al modelo frente a la salida de Qasa a 3 km, la misma noche |
| `/mapa` | **Mapa**: toda la puna cada 3 km (aviso, mínima de Qasa o GFS de 27 km), el detalle de cada zona y la noche hora a hora (ventana de acción) |
| `/metodologia` | **Cómo funciona**: el modelo, para quién es, qué tan bien acierta y qué falta comprobar |

**Demostración:** en diciembre (temporada de lluvias) casi no hiela. Agregue `?fecha=2024-07-20` a cualquier pantalla (o use el enlace de la franja superior) para ver una noche de helada real: el 20–21 de julio de 2024, dentro del periodo de prueba de Kaggle. La app baja el GFS histórico de ese día de Open-Meteo y corre el mismo modelo.

La app baja el GFS de Open-Meteo, que es gratis y no necesita clave, y lo guarda en caché seis horas.

- **Tiempo:** cada pronóstico tarda ~8–9 min con 8 CPU (3.7 GB de RAM como máximo). El servidor lo calcula al arrancar y lo guarda en `app/salidas/`. Cada 6 h lo renueva en segundo plano y, mientras tanto, sigue mostrando el anterior: el usuario nunca espera al modelo.
- **Horas intermedias:** el modelo predice cada 3 h, como el WRF con el que se entrenó. Para la curva horaria de la noche, la app interpola en el tiempo guiándose por el GFS horario. Es un posproceso sin pesos nuevos. La probabilidad de helada y el nivel de aviso usan solo las horas del modelo.
- **Foto:** Laguna Conococha (Cátac, Recuay, Áncash), de Txolo en Wikimedia Commons, CC BY-SA 4.0.
- **Demostración con fechas pasadas:** desde julio de 2024. Las fechas del train oficial (18 feb – 30 jun 2024) no se aceptan.

Uso del modelo desde Python:

```python
from hackathon.w70t import ModeloW70T                     # src/ en el PYTHONPATH
modelo = ModeloW70T("artifacts/producto_w70t/modelo_w70t")
r = modelo.predecir(X, tiempos)   # X: GFS (horas, 17, 13, 4) con ≥ 24 h de historia; r["Y"]: (horas, 2450, 4) a 3 km, cada 3 h
```

## El modelo

**Submissions finales:**
- **`ens_W70T_sinBp_RH060.csv`**: el modelo del producto, público **0.52739** y CV honesto 0.52583.
- `ens_W70T_RH280.csv`: el mismo modelo con su variante completa y otro nivel de humedad, público 0.52745.

El producto usa los pesos de la primera.

**En cuatro pasos:**

1. **Base liviano (3 km):** ensamble convexo de MOS por píxel, una regresión de rango reducido y 4 U-Net residuales, con un modelo de arranque aparte para las 00 UTC.
2. **Etapa 1, la gran escala (bloques de 15 y 21 km):**
   - redes que leen el GFS de 17×13 en 11 horas (t − 12 … t + 6) con canales físicos: gradientes, divergencia, vorticidad, advección y déficit de presión de vapor;
   - predicen la gran escala, las bandas de altura y el contraste valle–ladera de cada bloque;
   - hay dos familias, con estandarización global y por celda y hora.
3. **B1, la bajada a 3 km:** sobre cada gran escala corren ridges (global, por hora, temporal, de bandas y secuencial) y U-Net con el GFS.
4. **Mezcla:**
   - cada mitad es una mezcla convexa por variable de 11 piezas, con 00 UTC aparte;
   - `W70 = 0.7·A''' + 0.3·A5`, menos el sesgo de T de cada hora, y RH + 0.6.

**Validación:** tres cortes temporales con origen móvil (16–31 may, 1–15 jun y 16–30 jun 2024). Cada corte entrena solo con lo anterior; todo lo que se ajusta tiene su versión honesta.

**Detalles:**
- `docs/MODELO_PRODUCTO_W70T.md`: el paquete del producto y su verificación.
- `docs/CIERRE_MODELO_1DIC.md`: el cierre del modelado.
- `docs/BITACORA_MODELADO.md`: más de 100 pruebas.

### Reproducir el entrenamiento

`train/submission_notebook.ipynb` entrena todo desde cero, solo con la data oficial, y escribe el `submission.csv` de la submission final.

- **Tiempo:** ~10 h en una GPU A10; las salidas guardadas en el notebook vienen de esa corrida.
- **Dónde corre:** en local, en Colab o en Kaggle (GPU T4 o P100), con la data en `data/` o como entrada de Kaggle.
- **Si se corta:** guarda el log de cada paso y, al relanzarlo, salta los pasos terminados.
- **Semillas:** están fijadas. En otra GPU las redes varían en el cuarto decimal.
- **Resultado de la corrida guardada:** CV honesto 0.52570 (la original da 0.52583). Frente a `ens_W70T_sinBp_RH060.csv`, la diferencia RMS es de 0.20 %RH en RH, 0.02 K en T y 0.03–0.04 m/s en U y V, con correlación ≥ 0.9999.

## Estructura

```text
├── app/
│   ├── qasa_web.py          ← la app: servidor web y API local
│   ├── qasa.html, qasa_mapa.html, qasa_metodologia.html ← las tres pantallas (una sola marca: qasa_marca.css, qasa_comun.js)
│   ├── qasa/                ← pronóstico (modelo de la final), probabilidad de helada, avisos y corrección del SENAMHI
│   └── gfs_forecast.py      ← descarga del GFS de Open-Meteo (solo para el producto)
├── src/hackathon/           ← datos, métrica, modelos; w70t.py = el modelo del producto (inferencia)
├── scripts/                 ← entrenamiento y evaluación (los llama el notebook)
├── train/submission_notebook.ipynb   ← entrenamiento reproducible → submission.csv
├── motor/                   ← coeficientes de la base liviano (los pesos de sus redes van aparte)
├── models/README.md         ← dónde están los pesos
├── docs/                    ← modelo, producto y decisiones
└── requirements.txt
```

## Reglas y datos

- **Entrenamiento y Kaggle:** solo la data oficial de la competencia.
- **Solo en el producto:**
  - el GFS de Open-Meteo;
  - las estaciones del SENAMHI, permitidas por los organizadores para corregir la salida. En el repo solo hay coeficientes y la validación, no los datos originales.
- **Claves:** no hay claves de API en el código.

## Referencia

Carhuancho, C., Villanueva, E., Yarlequé, C., Principe, R. E., & Castromonte, M. (2025). *Generating high-resolution climate data in the Andes using artificial intelligence: A lightweight alternative to the WRF model.* Artificial Intelligence in Geosciences, 6, 100143. https://doi.org/10.1016/j.aiig.2025.100143
