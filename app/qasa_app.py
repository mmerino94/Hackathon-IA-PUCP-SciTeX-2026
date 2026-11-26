"""Qasa · alerta de heladas para la puna de Áncash (equipo SciTeX, Hackathon IA PUCP 2026).

Ejecutar:  streamlit run app/qasa_app.py
"""
from __future__ import annotations

import sys
import urllib.parse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qasa.heladas import ZONAS, aviso, cargar_calibracion, nivel, noches, pixel  # noqa: E402
from qasa.pronostico import pronosticar  # noqa: E402
from qasa import senamhi  # noqa: E402

CACHE = str(Path(__file__).resolve().parent / "salidas" / "gfs_cache.npz")
st.set_page_config(page_title="Qasa · heladas en la puna", page_icon="Q", layout="wide")
st.markdown("""
<style>
:root {
  --qasa-bg: #111314;
  --qasa-panel: #191b1c;
  --qasa-raised: #232627;
  --qasa-line: #343839;
  --qasa-text: #eef0ed;
  --qasa-secondary: #bec4c0;
  --qasa-muted: #a0a8a4;
  --qasa-teal: #8ac8b5;
  --qasa-gold: #e8c47e;
  --qasa-red: #e9897c;
}
.stApp { background: var(--qasa-bg); color: var(--qasa-text); font-family: ui-sans-serif, system-ui, sans-serif; font-size: 15px; }
[data-testid="stHeader"] { background: var(--qasa-bg); }
[data-testid="stSidebar"] { background: #141617; border-right: 1px solid var(--qasa-line); }
[data-testid="stSidebar"] > div:first-child { padding-top: 1.25rem; }
h1, h2, h3, [data-testid="stMetricValue"] { font-family: ui-sans-serif, system-ui, sans-serif !important; color: var(--qasa-text); font-weight: 500 !important; }
h1 { letter-spacing: -.02em; }
h2 { letter-spacing: 0; }
[data-testid="stMarkdownContainer"] p, label { color: var(--qasa-secondary); }
[data-testid="stCaptionContainer"] p { color: var(--qasa-muted); font-size: .82rem; line-height: 1.4; }
[data-testid="stMetric"] {
  background: var(--qasa-raised); border: 1px solid var(--qasa-line);
  border-radius: 12px; padding: 12px 16px; min-height: 96px;
}
[data-testid="stMetricLabel"] p { color: var(--qasa-muted) !important; font-size: .82rem; }
[data-testid="stMetricValue"] { font-size: 1.55rem; font-variant-numeric: tabular-nums; }
[data-testid="stDataFrame"], [data-testid="stTable"] { border: 1px solid var(--qasa-line); border-radius: 12px; overflow: hidden; }
div[data-testid="stAlert"] { border-radius: 10px; }
div[data-testid="stExpander"] { background: var(--qasa-panel); border: 1px solid var(--qasa-line); border-radius: 12px; }
button:focus-visible, a:focus-visible, input:focus-visible, textarea:focus-visible, [role="radio"]:focus-visible {
  outline: 2px solid var(--qasa-teal) !important; outline-offset: 2px;
}
.qasa-brand { color: var(--qasa-teal); font-weight: 600; font-size: .9rem; }
.qasa-hero { padding: 8px 0 24px; }
.qasa-hero h1 { margin: 8px 0; font-size: clamp(2rem, 3vw, 2.5rem); line-height: 1.15; }
.qasa-hero p { color: var(--qasa-secondary); margin: 0; max-width: 560px; line-height: 1.5; }
.qasa-status { color: var(--qasa-muted); font-size: .82rem; margin-top: 12px; }
.qasa-card { background: var(--qasa-panel); border: 1px solid var(--qasa-line); border-radius: 12px; padding: 16px 20px; margin: 4px 0 16px; }
.qasa-card-label { color: var(--qasa-muted); font-size: .8rem; }
.qasa-alert { border-left: 3px solid var(--qasa-teal); }
.qasa-alert.attention { border-left-color: var(--qasa-gold); }
.qasa-alert.danger { border-left-color: var(--qasa-red); }
.qasa-alert h2 { margin: 8px 0 4px; font-size: 1.25rem; line-height: 1.3; }
.qasa-alert p { margin: 0; color: var(--qasa-secondary); line-height: 1.5; }
.qasa-map-label { color: var(--qasa-secondary); font-size: .9rem; margin: 0 0 8px; }
.qasa-section-title { color: var(--qasa-text); font-size: 1rem; font-weight: 500; margin: 20px 0 8px; }
.qasa-note { background: var(--qasa-panel); border: 1px solid var(--qasa-line); border-radius: 8px; color: var(--qasa-secondary); font-size: .86rem; padding: 12px 16px; }
@media (max-width: 700px) {
  .qasa-hero { padding: 0 0 16px; }
  [data-testid="stMetric"] { padding: 12px; min-height: 88px; }
}
</style>
""", unsafe_allow_html=True)


@st.cache_data(ttl=6 * 3600, show_spinner="Bajando el GFS y corriendo el modelo de 3 km…")
def correr(desde: str | None):
    Path(CACHE).parent.mkdir(exist_ok=True)
    r = pronosticar(desde=desde, hasta=desde and str((pd.Timestamp(desde) + pd.Timedelta(days=3)).date()), cache=CACHE)
    return r["Y"], r["times"], r["modo"], r["static"]


@st.cache_data(max_entries=4)
def cargar_senamhi(firma: tuple):
    """Corrección con estaciones del SENAMHI y si corresponde al modelo que está corriendo.
    `firma` (senamhi.firma_motor()) es la clave: si cambia un archivo de motor/, se vuelve a verificar."""
    cfg = senamhi.cargar()
    return cfg, cfg is not None and senamhi.vigente(cfg)


def validacion_estacion(v: dict) -> str:
    c = v["corregido"]
    if not v["heladas"]:
        return f"sin heladas; error {c['error_medio']:.1f} °C"
    far = "—" if c["falsas_alarmas"] is None else f"{c['falsas_alarmas']:.0%}"
    return f"{c['aciertos']:.0%} de {v['heladas']} heladas; {far} falsas"


# ---------------- barra lateral ----------------
st.sidebar.title("Qasa")
st.sidebar.caption("Alerta de heladas para el ganado")
fuente = st.sidebar.radio("Datos", ["Pronóstico actual", "Fecha pasada (demostración)"])
desde = None
if fuente.startswith("Fecha"):
    desde = str(st.sidebar.date_input("Desde", value=pd.Timestamp("2025-07-15")).isoformat())
zona = st.sidebar.selectbox("Zona de pastoreo", list(ZONAS))
umbral = st.sidebar.radio("Umbral de riesgo", ["0 °C (helada)", "−3 °C (helada fuerte)"])
st.sidebar.caption("Puntos de referencia aproximados.")

Y, times, modo, static = correr(desde)
cal = cargar_calibracion()
ahora = None if desde else pd.Timestamp.now("UTC").tz_localize(None)
ns = noches(Y, times, static, cal, ahora=ahora)

st.markdown(
    '<div class="qasa-hero"><div class="qasa-brand">Qasa · Áncash</div>'
    '<h1>Heladas en la puna</h1>'
    '<p>Consulta el riesgo por zona y planifica el cuidado del ganado esta noche.</p></div>',
    unsafe_allow_html=True,
)
if desde:
    actualizado = f"Demostración histórica · {pd.Timestamp(desde).strftime('%d/%m/%Y')}"
else:
    momento = pd.Timestamp.fromtimestamp(Path(CACHE).stat().st_mtime, tz="UTC").tz_convert("America/Lima") \
        if Path(CACHE).exists() else pd.Timestamp.now("America/Lima")
    actualizado = f"Datos guardados {momento:%d/%m %H:%M} · hora local"
st.markdown(f'<div class="qasa-status">{actualizado} · {len(times)} horas disponibles</div>',
            unsafe_allow_html=True)
if modo == "base":
    st.markdown('<div class="qasa-note">Modo base activo: predicción sin las redes del ensamble final.</div>',
                unsafe_allow_html=True)
elif modo == "ensamble":
    st.markdown('<div class="qasa-note">Modo sin B1 activo: predicción sin la segunda etapa del modelo final.</div>',
                unsafe_allow_html=True)

if not ns:
    st.error("No hay noches completas en el periodo descargado.")
    st.stop()

cfg_est, est_ok = cargar_senamhi(senamhi.firma_motor())
est, est_motivo = None, ""
if cfg_est is None:
    est_motivo = "Falta motor/senamhi.json: se genera con scripts/ajustar_senamhi.py."
elif not est_ok:
    est_motivo = ("La corrección se ajustó con otra versión del modelo; se oculta hasta volver a correr "
                  "scripts/ajustar_senamhi.py.")
else:
    est = senamhi.por_estacion(Y, times, static, cfg_est, ahora=ahora)
    if est.fecha.nunique() != len(ns):   # mismas noches que heladas.noches(); si no, no se muestran mezcladas
        est, est_motivo = None, "Las noches de las estaciones no coinciden con las del pronóstico."

idx_noche = st.radio("Noche", range(len(ns)), format_func=lambda i: ns[i].etiqueta, horizontal=True)
n = ns[idx_noche]
est_n = est[est.fecha == sorted(est.fecha.unique())[idx_noche]] if est is not None else None
p = pixel(static, *ZONAS[zona])
z = static["dem"].reshape(-1)
prob = n.p0 if umbral.startswith("0") else n.p3

st.markdown('<div class="qasa-section-title">Pronóstico por zona</div>', unsafe_allow_html=True)
col_mapa, col_zona = st.columns([1.35, 1], gap="large")
with col_mapa:
    st.markdown(f'<div class="qasa-map-label">Mapa de riesgo · {n.etiqueta}</div>', unsafe_allow_html=True)
    lat, lon = static["wlat"], static["wlon"]
    ext = [lon.min(), lon.max(), lat.min(), lat.max()]
    fig, ax = plt.subplots(figsize=(5.2, 7.6), facecolor="#121c26")
    ax.set_facecolor("#121c26")
    riesgo_cmap = LinearSegmentedColormap.from_list(
        "qasa_riesgo", ["#172936", "#247f7d", "#8dbd83", "#f2c66d", "#e8756b"]
    )
    im = ax.imshow(prob.reshape(70, 35), origin="lower", extent=ext, cmap=riesgo_cmap,
                   vmin=0, vmax=1, aspect="auto")
    ax.contour(lon, lat, static["dem"], levels=[3500, 4500],
               colors=["#b6c4c7", "#f2f6f7"], linewidths=[0.55, 0.75], alpha=.65)
    for nombre, (la, lo) in ZONAS.items():
        ax.plot(lo, la, "o", ms=5 if nombre != zona else 9,
                color="#ff887d" if nombre == zona else "#d7e3e3",
                markeredgecolor="#121c26", markeredgewidth=1)
        if nombre == zona:
            ax.annotate(nombre, (lo, la), xytext=(6, 6), textcoords="offset points",
                        fontsize=9, weight="bold", color="#f2f6f7")
    if est_n is not None:   # estaciones del SENAMHI: triángulos huecos, para no confundirlas con las zonas
        for clave in est_n.estacion:
            e = cfg_est["estaciones"][clave]
            ax.plot(e["lon"], e["lat"], "^", ms=8, markerfacecolor="none",
                    markeredgecolor="#f2f6f7", markeredgewidth=1.3)
    ax.set_xlabel("Longitud", color="#bec4c0"); ax.set_ylabel("Latitud", color="#bec4c0")
    ax.tick_params(colors="#a0a8a4", labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#343839")
    ax.set_title(f"Probabilidad de mínima bajo {umbral.split()[0]} °C", fontsize=10, color="#eef0ed", pad=10)
    cb = fig.colorbar(im, ax=ax, shrink=0.68, pad=.03)
    cb.set_label("Probabilidad estimada", color="#bec4c0", fontsize=8)
    cb.ax.tick_params(colors="#a0a8a4", labelsize=8)
    cb.outline.set_edgecolor("#343839")
    st.pyplot(fig, width="stretch")
    plt.close(fig)
    st.caption("Colores más cálidos indican mayor probabilidad. Líneas: 3,500 m y 4,500 m."
               + (" Triángulos: estaciones del SENAMHI." if est_n is not None else ""))

with col_zona:
    niv, accion = nivel(float(n.p0[p]), float(n.p3[p]))
    st.markdown(
        f'<div class="qasa-card"><div class="qasa-card-label">Zona de pastoreo</div>'
        f'<h2>{zona}</h2><p>Punto de referencia · {z[p]:,.0f} m de altura</p></div>',
        unsafe_allow_html=True,
    )
    tono = "danger" if niv.startswith("Helada") else "attention" if niv == "Atención" else ""
    st.markdown(
        f'<div class="qasa-card qasa-alert {tono}"><div class="qasa-card-label">Qué hacer esta noche</div>'
        f'<h2>{niv}</h2><p>{accion}</p></div>',
        unsafe_allow_html=True,
    )
    c1, c2 = st.columns(2)
    c1.metric("Prob. bajo 0 °C", f"{n.p0[p]:.0%}")
    c2.metric("Mínima", f"{n.tmin[p]:.1f} °C")
    c3, c4 = st.columns(2)
    c3.metric("Hora más fría*", f"{n.hora_min[p]}:00")
    c4.metric("Prob. bajo −3 °C", f"{n.p3[p]:.0%}")
    st.caption("*Hora aproximada según las horas disponibles del pronóstico.")
    st.markdown("**Próximas noches**")
    st.dataframe(pd.DataFrame({"Noche": [x.etiqueta for x in ns],
                               "P(< 0 °C)": [f"{x.p0[p]:.0%}" for x in ns],
                               "P(< −3 °C)": [f"{x.p3[p]:.0%}" for x in ns],
                               "Mínima (°C)": [round(float(x.tmin[p]), 1) for x in ns]}), hide_index=True)
    msg = aviso(zona, ns[idx_noche:], p)
    st.markdown("**Aviso para compartir**")
    st.text_area("Mensaje", msg, height=120, label_visibility="collapsed", key="mensaje_whatsapp")
    st.link_button("Abrir en WhatsApp", "https://wa.me/?text=" + urllib.parse.quote(msg))

st.markdown('<div class="qasa-section-title">Estaciones del SENAMHI (fondo de valle)</div>', unsafe_allow_html=True)
if est_n is None:
    st.markdown(f'<div class="qasa-note">{est_motivo}</div>', unsafe_allow_html=True)
else:
    st.caption("Mínima corregida con lo que midió cada estación en 2024–2026. Vale en el punto de la estación, "
               "no en la puna alta: ninguna estación con datos está sobre los 3,750 m.")
    st.dataframe(pd.DataFrame([{
        "Estación": e.nombre, "Altura (m)": e.altitud_m,
        "Mínima corregida (°C)": round(e.tmin, 1), "Modelo sin corregir (°C)": round(e.tmin_motor, 1),
        "P(< 0 °C)": f"{e.p0:.0%}", "P(< −3 °C)": f"{e.p3:.0%}", "Nivel": nivel(e.p0, e.p3)[0],
        "Validación (fuera de muestra)": validacion_estacion(cfg_est["estaciones"][e.estacion]["validacion"]),
    } for e in est_n.itertuples()]), hide_index=True, column_config={
        "Mínima corregida (°C)": st.column_config.NumberColumn(format="%.1f"),
        "Modelo sin corregir (°C)": st.column_config.NumberColumn(format="%.1f")})

with st.expander("¿Qué tan confiable es? (validación fuera de muestra)"):
    st.caption("Las probabilidades de las zonas se calibraron contra el WRF; las de las estaciones, contra lo que "
               "midió el SENAMHI. La validación histórica no garantiza el mismo desempeño en otra época del año "
               "o a mayor plazo.")
    st.markdown("**Contra el WRF** (may–jun 2024)")
    v = cal["validacion"]["0.0"]
    st.dataframe(pd.DataFrame({"Altura": list(v),
                               "Noches con helada": [f"{x['frecuencia']:.1%}" for x in v.values()],
                               "Brier skill score": [x["bss"] for x in v.values()]}), hide_index=True)
    st.caption("Brier skill score > 0: mejor que usar la frecuencia histórica de heladas. En > 4,500 m, "
               "cuando el modelo estimó 50–70 %, heló 62 % de las veces; entre 70–90 %, 75 %; y sobre 90 %, 94 %. "
               f"Error de la mínima nocturna: ~{cal['rmse_min_nocturna']['> 4,500 m']:.1f} °C sobre 4,500 m.")
    t = cfg_est["todas"] if est_ok else None
    if t and t["heladas"] and t["corregido"]["falsas_alarmas"] is not None:
        st.markdown(f"**Contra estaciones del SENAMHI** ({len(cfg_est['estaciones'])} estaciones, 2024–2026; "
                    "cada periodo se predice con la corrección ajustada en los demás)")
        st.caption(f"De {t['heladas']} noches con helada medidas, el modelo sin corregir detectó "
                   f"{t['motor']['aciertos']:.0%}; con la corrección detecta {t['corregido']['aciertos']:.0%}, con "
                   f"{t['corregido']['falsas_alarmas']:.0%} de falsas alarmas. Error de la mínima: "
                   f"{t['motor']['error_medio']:.1f} °C sin corregir y {t['corregido']['error_medio']:.1f} °C corregida.")

with st.expander("Limitaciones"):
    st.markdown("- El modelo aprende a imitar al WRF a 3 km; un píxel promedia el relieve (la altura real del lugar puede diferir).\n"
                "- Validado con datos de feb–jun; en otras estaciones la confiabilidad puede cambiar.\n"
                "- Bajo 3,500 m el WRF casi no muestra heladas (no resuelve los pozos de aire frío del fondo de valle).\n"
                "- La corrección del SENAMHI vale en las estaciones (fondo de valle, 3,100–3,750 m); en la puna alta "
                "no hay estaciones para validarla.")
