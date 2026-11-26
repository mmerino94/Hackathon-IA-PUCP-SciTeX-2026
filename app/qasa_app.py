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
from qasa import senamhi  # noqa: E402

CACHE = str(Path(__file__).resolve().parent / "salidas" / "gfs_cache.npz")
st.set_page_config(page_title="Qasa · heladas en la puna", page_icon="❄️", layout="wide")


@st.cache_data(ttl=6 * 3600, show_spinner="Bajando el GFS y corriendo el modelo de 3 km…")
def correr(desde: str | None):
    Path(CACHE).parent.mkdir(exist_ok=True)
    r = pronosticar(desde=desde, hasta=desde and str((pd.Timestamp(desde) + pd.Timedelta(days=3)).date()), cache=CACHE)
    return r["Y"], r["times"], r["modo"], r["static"]


@st.cache_data(ttl=600)
def cargar_senamhi():
    """Corrección con estaciones del SENAMHI y si corresponde al modelo que está corriendo."""
    cfg = senamhi.cargar()
    return cfg, cfg is not None and senamhi.vigente(cfg)


def validacion_estacion(v: dict) -> str:
    c = v["corregido"]
    if not v["heladas"]:
        return f"sin heladas; error {c['error_medio']:.1f} °C"
    far = "—" if c["falsas_alarmas"] is None else f"{c['falsas_alarmas']:.0%}"
    return f"{c['aciertos']:.0%} de {v['heladas']} heladas; {far} falsas"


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

cfg_est, est_ok = cargar_senamhi()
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
    if est_n is not None:
        for clave in est_n.estacion:
            e = cfg_est["estaciones"][clave]
            ax.plot(e["lon"], e["lat"], "^", ms=7, color="#ff7f0e", markeredgecolor="#222222", markeredgewidth=0.6)
    ax.set_xlabel("Longitud"); ax.set_ylabel("Latitud")
    ax.set_title(f"Probabilidad de mínima < {umbral.split()[0]} · {n.etiqueta}", fontsize=10)
    fig.colorbar(im, ax=ax, shrink=0.6, label="probabilidad")
    st.pyplot(fig, width="stretch")
    st.caption("Curvas: 3,500 m (gris claro) y 4,500 m (gris oscuro)."
               + (" Triángulos naranjas: estaciones del SENAMHI." if est_n is not None else ""))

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

st.subheader("Estaciones del SENAMHI (fondo de valle)")
if est_n is None:
    st.info(est_motivo)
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
    st.markdown("**Contra el WRF** (may–jun 2024)")
    v = cal["validacion"]["0.0"]
    st.dataframe(pd.DataFrame({"Altura": list(v),
                               "Noches con helada": [f"{x['frecuencia']:.1%}" for x in v.values()],
                               "Brier skill score": [x["bss"] for x in v.values()]}), hide_index=True)
    st.caption("Brier skill score > 0: mejor que usar la frecuencia histórica de heladas. Curva de confiabilidad "
               "(> 4,500 m): cuando decimos 50–70 %, heló 62 %; 70–90 % → 75 %; > 90 % → 94 %. "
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
