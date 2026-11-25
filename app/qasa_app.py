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
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qasa.heladas import ZONAS, aviso, cargar_calibracion, nivel, noches, pixel  # noqa: E402
from qasa.pronostico import pronosticar  # noqa: E402

CACHE = str(Path(__file__).resolve().parent / "salidas" / "gfs_cache.npz")
st.set_page_config(page_title="Qasa · heladas en la puna", page_icon="❄️", layout="wide")


@st.cache_data(ttl=6 * 3600, show_spinner="Bajando el GFS y corriendo el modelo de 3 km…")
def correr(desde: str | None):
    Path(CACHE).parent.mkdir(exist_ok=True)
    r = pronosticar(desde=desde, hasta=desde and str((pd.Timestamp(desde) + pd.Timedelta(days=3)).date()), cache=CACHE)
    return r["Y"], r["times"], r["modo"], r["static"]


# ---------------- barra lateral ----------------
st.sidebar.title("❄️ Qasa")
st.sidebar.caption("*Qasa* = helada en quechua")
fuente = st.sidebar.radio("Datos", ["Pronóstico actual", "Fecha pasada (demostración)"])
desde = None
if fuente.startswith("Fecha"):
    desde = str(st.sidebar.date_input("Desde", value=pd.Timestamp("2025-07-15")).isoformat())
zona = st.sidebar.selectbox("Zona", list(ZONAS))
umbral = st.sidebar.radio("Umbral", ["0 °C (helada)", "−3 °C (helada fuerte)"])
st.sidebar.caption("Zonas preliminares; coordenadas aproximadas.")

Y, times, modo, static = correr(desde)
cal = cargar_calibracion()
ahora = None if desde else pd.Timestamp.now("UTC").tz_localize(None)
ns = noches(Y, times, static, cal, ahora=ahora)

st.title("Qasa · ¿Helará esta noche en la puna?")
st.caption(f"Pronóstico GFS de Open‑Meteo → modelo SciTeX a 3 km · {len(times)} horas, "
           f"{times[0]:%d/%m %H}h a {times[-1]:%d/%m %H}h UTC")
if modo == "base":
    st.warning("Modo base: MOS + rango reducido (sin las redes). El ensamble completo se activa al copiar sus pesos en motor/redes/.")
if not ns:
    st.error("No hay noches completas en el periodo descargado.")
    st.stop()

idx_noche = st.radio("Noche", range(len(ns)), format_func=lambda i: ns[i].etiqueta, horizontal=True)
n = ns[idx_noche]
p = pixel(static, *ZONAS[zona])
z = static["dem"].reshape(-1)
prob = n.p0 if umbral.startswith("0") else n.p3

col_mapa, col_zona = st.columns([3, 2])
with col_mapa:
    lat, lon = static["wlat"], static["wlon"]
    ext = [lon.min(), lon.max(), lat.min(), lat.max()]
    fig, ax = plt.subplots(figsize=(5.2, 8.5))
    im = ax.imshow(prob.reshape(70, 35), origin="lower", extent=ext, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.contour(lon, lat, static["dem"], levels=[3500, 4500], colors=["#999999", "#444444"], linewidths=[0.5, 0.8])
    for nombre, (la, lo) in ZONAS.items():
        ax.plot(lo, la, "o", ms=5 if nombre != zona else 9, color="#d62728" if nombre == zona else "#222222")
        if nombre == zona:
            ax.annotate(nombre, (lo, la), xytext=(6, 6), textcoords="offset points", fontsize=9, weight="bold")
    ax.set_xlabel("Longitud"); ax.set_ylabel("Latitud")
    ax.set_title(f"Probabilidad de mínima < {umbral.split()[0]} · {n.etiqueta}", fontsize=10)
    fig.colorbar(im, ax=ax, shrink=0.6, label="probabilidad")
    st.pyplot(fig, width="stretch")
    st.caption("Curvas: 3,500 m (gris claro) y 4,500 m (gris oscuro).")

with col_zona:
    st.subheader(zona)
    st.caption(f"Píxel de 3 km a {z[p]:,.0f} m de altura media")
    niv, accion = nivel(float(n.p0[p]), float(n.p3[p]))
    c1, c2, c3 = st.columns(3)
    c1.metric("Prob. helada", f"{n.p0[p]:.0%}")
    c2.metric("Mínima", f"{n.tmin[p]:.1f} °C")
    c3.metric("Hora más fría", f"{n.hora_min[p]}:00")
    (st.error if niv.startswith("Helada") else st.warning if niv == "Atención" else st.success)(f"**{niv}.** {accion}")
    st.markdown("**Próximas noches**")
    st.dataframe(pd.DataFrame({"Noche": [x.etiqueta for x in ns],
                               "P(< 0 °C)": [f"{x.p0[p]:.0%}" for x in ns],
                               "P(< −3 °C)": [f"{x.p3[p]:.0%}" for x in ns],
                               "Mínima (°C)": [round(float(x.tmin[p]), 1) for x in ns]}), hide_index=True)
    msg = aviso(zona, ns[idx_noche:], p)
    st.markdown("**Aviso para WhatsApp**")
    st.text_area("Mensaje", msg, height=120, label_visibility="collapsed")
    st.link_button("Abrir en WhatsApp", "https://wa.me/?text=" + urllib.parse.quote(msg))

with st.expander("¿Qué tan confiable es? (validación fuera de muestra, may–jun)"):
    v = cal["validacion"]["0.0"]
    st.dataframe(pd.DataFrame({"Altura": list(v),
                               "Noches con helada": [f"{x['frecuencia']:.1%}" for x in v.values()],
                               "Brier skill score": [x["bss"] for x in v.values()]}), hide_index=True)
    st.caption("Brier skill score > 0: mejor que usar la frecuencia histórica de heladas. Curva de confiabilidad "
               "(> 4,500 m): cuando decimos 50–70 %, heló 62 %; 70–90 % → 75 %; > 90 % → 94 %. "
               f"Error de la mínima nocturna: ~{cal['rmse_min_nocturna']['> 4,500 m']:.1f} °C sobre 4,500 m.")

with st.expander("Limitaciones"):
    st.markdown("- El modelo aprende a imitar al WRF a 3 km; un píxel promedia el relieve (la altura real del lugar puede diferir).\n"
                "- Validado con datos de feb–jun; en otras estaciones la confiabilidad puede cambiar.\n"
                "- Bajo 3,500 m el WRF casi no muestra heladas (no resuelve los pozos de aire frío del fondo de valle).\n"
                "- Pendiente: corrección con estaciones del SENAMHI.")
