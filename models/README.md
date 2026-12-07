# models/

Pesos del modelo del producto: **W70T sin B' + 0.6 %RH**. Son los mismos que generaron la submission final `ens_W70T_sinBp_RH060.csv` (público 0.52739) y los que carga la app.

Pesan 1.0 GB en 122 redes, más de lo que acepta GitHub, así que están en Google Drive, con acceso para cualquiera con el link:

**Link a los pesos:** https://drive.google.com/drive/folders/1PJUgeERCs_PT0gNYR8sXweeIC9qgerrI?usp=sharing

| Carpeta del Drive | Dónde va en el repo | Contenido |
|---|---|---|
| `modelo_w70t/` | `artifacts/producto_w70t/modelo_w70t/` | Etapa 1: 5 + 48 redes. B1: 48 U-Net. Además, `w70t_parametros.json` (pesos de las mezclas) y `calibracion_tmin_w70t.json` (helada) |
| `motor_redes/` | `motor/redes/` | Las 4 U-Net de la base liviano (21 semillas) |

- **Sin pesos:** los coeficientes lineales de la base están en el repo, en `motor/base.npz`. Las piezas lineales de la bajada a 3 km se rehacen con el train oficial al cargar el modelo.
- **Contenido de cada archivo:** solo el `state_dict` y la configuración, sin el estado del optimizador.
- **Cómo se generaron:** `train/submission_notebook.ipynb` reentrena todo desde cero.
- **Paquete y verificación:** `docs/MODELO_PRODUCTO_W70T.md`.
