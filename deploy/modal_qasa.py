"""Qasa en Modal: el aviso diario de las 5 p. m. por Telegram y el bot (@qasa_heladas_bot) siempre encendido.

Dos piezas:
  · aviso_diario   — todos los días a las 4:40 p. m. de Lima baja el GFS más reciente (la corrida de las 7 a. m.,
                     publicada hacia la 1 p. m.), corre Qasa AI, guarda el aviso de las 8 zonas y a las 5:00 p. m.
                     lo manda a cada suscrito (nota de voz de Elena + texto).
  · telegram       — webhook del bot: /start, /zona, /hoy, /parar. /hoy responde con el último aviso guardado.

Datos en Modal (cuenta mmerino94):
  · Dict qasa-suscripciones  {str(chat_id): [zonas]}  — solo id de chat y zonas, nada más.
  · Dict qasa-avisos         {"ultimo": {...}} y las marcas de envío del día.
  · Volume qasa-salidas      caché del GFS y de la corrida, historial/AAAA-MM-DD.json (lo que se pronosticó cada día)
                             y el respaldo diario de las suscripciones (las entradas de un Dict vencen tras 7 días quietas).
  · Secret qasa-telegram     TELEGRAM_TOKEN y WEBHOOK_SECRET (nunca en el repo).

Uso (desde la raíz del repo, con el entorno que tiene modal):
    python -m modal deploy deploy/modal_qasa.py
    python -m modal run deploy/modal_qasa.py::configurar          # webhook, comandos y suscripciones locales
    python -m modal run deploy/modal_qasa.py::correr_ahora        # calcula el aviso ya (sin enviar)
    python -m modal run deploy/modal_qasa.py::correr_ahora --enviar
"""

import pathlib

import modal

RAIZ = pathlib.Path(__file__).resolve().parents[1]
REMOTO = "/root/qasa"
LIMA = "America/Lima"

imagen = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg")
    .pip_install("torch==2.15.0", extra_index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("numpy==2.4.6", "pandas==3.1.1", "scipy==1.17.1", "scikit-learn==1.9.1", "lightgbm==4.7.0",
                 "requests==2.34.2", "pillow", "fastapi[standard]")
    .env({"PYTHONPATH": f"{REMOTO}/app:{REMOTO}/src", "TZ": LIMA})
    .add_local_dir(RAIZ / "src", f"{REMOTO}/src", ignore=["**/__pycache__/**"])
    .add_local_dir(RAIZ / "scripts", f"{REMOTO}/scripts", ignore=["**/__pycache__/**"])
    .add_local_dir(RAIZ / "motor", f"{REMOTO}/motor")
    .add_local_dir((RAIZ / "artifacts/producto_w70t/modelo_w70t").resolve(), f"{REMOTO}/artifacts/producto_w70t/modelo_w70t")
    # Qasa AI normaliza con el train oficial del reto (datos de la competencia: solo en esta cuenta privada de Modal)
    .add_local_file((RAIZ / "data/static.npz").resolve(), f"{REMOTO}/data/static.npz")
    .add_local_file((RAIZ / "data/train.npz").resolve(), f"{REMOTO}/data/train.npz")
    .add_local_file((RAIZ / "data/test.npz").resolve(), f"{REMOTO}/data/test.npz")
    .add_local_dir(RAIZ / "app", f"{REMOTO}/app", ignore=["salidas/**", "**/__pycache__/**", "*.log"])
)

# Imagen liviana del sitio: sin torch ni el modelo; solo lee la «instantánea» que deja la tarea diaria
imagen_web = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("numpy==2.4.6", "pandas==3.1.1", "scipy==1.17.1", "pillow", "fastapi[standard]")
    .env({"PYTHONPATH": f"{REMOTO}/app", "TZ": LIMA})
    .add_local_dir(RAIZ / "app" / "qasa", f"{REMOTO}/app/qasa", ignore=["**/__pycache__/**"])
    .add_local_file(RAIZ / "app" / "assets" / "qasa_terreno.png", f"{REMOTO}/app/assets/qasa_terreno.png")
    .add_local_file(RAIZ / "app" / "assets" / "qasa_terreno.json", f"{REMOTO}/app/assets/qasa_terreno.json")
    .add_local_file(RAIZ / "app" / "assets" / "qasa_hoyas.png", f"{REMOTO}/app/assets/qasa_hoyas.png")
    .add_local_file(RAIZ / "app" / "assets" / "qasa_caserios.json", f"{REMOTO}/app/assets/qasa_caserios.json")
    .add_local_dir((RAIZ / "artifacts/producto_w70t/modelo_w70t").resolve(), f"{REMOTO}/artifacts/producto_w70t/modelo_w70t",
                   ignore=lambda p: p.suffix not in (".json",))           # solo la calibración (json), no los pesos
    .add_local_file(RAIZ / "motor" / "calibracion_tmin.json", f"{REMOTO}/motor/calibracion_tmin.json")
)

app = modal.App("qasa-heladas", image=imagen)
suscripciones = modal.Dict.from_name("qasa-suscripciones", create_if_missing=True)
avisos = modal.Dict.from_name("qasa-avisos", create_if_missing=True)
salidas = modal.Volume.from_name("qasa-salidas", create_if_missing=True)
secreto = modal.Secret.from_name("qasa-telegram")


class SinAviso(Exception):
    """Todavía no se calculó ningún aviso (antes de la primera corrida)."""


def _ultimo(zona: str) -> dict:
    ult = avisos.get("ultimo")
    if not ult or zona not in ult["zonas"]:
        raise SinAviso(zona)
    return ult["zonas"][zona]


DIR_SALIDAS = f"{REMOTO}/app/salidas"


def _respaldar_suscripciones() -> dict:
    """Las entradas de un modal.Dict vencen tras 7 días sin lecturas ni escrituras: cada día se reescriben (así no
    vencen) y se copian a un archivo del volumen. Si el Dict quedara vacío, se restaura desde esa copia."""
    import json

    ruta = pathlib.Path(DIR_SALIDAS) / "suscripciones_respaldo.json"
    actuales = dict(suscripciones.items())
    if not actuales and ruta.exists():
        actuales = json.loads(ruta.read_text())
        print("suscripciones restauradas desde el respaldo:", len(actuales))
    if actuales:
        suscripciones.update(actuales)
        ruta.write_text(json.dumps(actuales, ensure_ascii=False))
    return actuales


@app.function(cpu=8, memory=8192, timeout=90 * 60, secrets=[secreto], volumes={DIR_SALIDAS: salidas},
              schedule=modal.Cron("40 16 * * *", timezone=LIMA), retries=1)
def aviso_diario(enviar: bool = True) -> dict:
    import json
    import time
    from datetime import datetime
    from zoneinfo import ZoneInfo

    import qasa_web
    from qasa import telegram_bot as qb

    t0 = time.time()
    zonas = {z: qasa_web.build_payload(z, 0) for z in qb.ZONAS}   # la primera zona corre Qasa AI; las demás reusan la corrida
    ahora = datetime.now(ZoneInfo(LIMA))
    fecha = ahora.date().isoformat()
    registro = {"calculado": ahora.isoformat(timespec="minutes"), "zonas": zonas}
    avisos["ultimo"] = registro                     # se reescribe cada día: no vence
    historial = pathlib.Path(DIR_SALIDAS) / "historial"     # lo que se pronosticó cada día (para /semana y verificar)
    historial.mkdir(exist_ok=True)
    (historial / f"{fecha}.json").write_text(json.dumps(registro, ensure_ascii=False))
    subs = _respaldar_suscripciones()
    try:
        construir_instantanea(None)                 # lo que lee el sitio (qasa.scitex.com.pe) hasta mañana
    except Exception as e:                          # el aviso por Telegram no depende de esto
        print("no se pudo armar la instantánea del sitio:", type(e).__name__, e)
    salidas.commit()
    print(f"aviso calculado en {time.time() - t0:.0f} s:", {z: f.get("risk") for z, f in zonas.items()})
    if not enviar:
        return {"suscritos": len(subs)}
    cinco = ahora.replace(hour=17, minute=0, second=0, microsecond=0)
    if ahora < cinco:
        time.sleep((cinco - ahora).total_seconds())
    marca = lambda chat: f"enviado:{fecha}:{chat}"       # si la función se reintenta, no repite a quien ya recibió
    res = qb.enviar_a_todos(suscripciones, qb.Telegram(qb.token()), lambda z: zonas[z],
                            ya_enviado=lambda chat: avisos.contains(marca(chat)),
                            marcar=lambda chat: avisos.put(marca(chat), True))
    print("tanda de las 5 p. m.:", res, "en", f"{time.time() - t0:.0f} s")
    return res


@app.function(secrets=[secreto], timeout=120)
@modal.concurrent(max_inputs=20)   # varias personas a la vez en el mismo contenedor (el trabajo es esperar a Telegram)
@modal.asgi_app()
def telegram():
    """Webhook del bot. Responde siempre 200 (si no, Telegram reintenta el mismo mensaje)."""
    import asyncio
    import os

    from fastapi import FastAPI, Request, Response

    from qasa import telegram_bot as qb

    web = FastAPI()

    def atender(update: dict) -> None:
        tg = qb.Telegram(qb.token())
        try:
            qb.manejar(update, suscripciones, tg, _ultimo)
        except SinAviso:
            chat = ((update.get("message") or {}).get("chat") or {}).get("id")
            if chat:
                tg.llamar("sendMessage", chat_id=chat, text="El aviso de hoy todavía no está listo: sale a las 5 p. m.")
        except Exception as e:
            print("error atendiendo un mensaje:", type(e).__name__, e)

    @web.post("/")
    async def recibir(request: Request):
        if request.headers.get("x-telegram-bot-api-secret-token") != os.environ["WEBHOOK_SECRET"]:
            return Response(status_code=403)
        await asyncio.to_thread(atender, await request.json())
        return {"ok": True}

    return web


INSTANTANEA = f"{DIR_SALIDAS}/instantanea"


def construir_instantanea(desde: str | None) -> str:
    """Guarda en el volumen todas las respuestas de /api/... para una corrida (desde=None: la de hoy).
    Se escribe en una carpeta temporal y se cambia de golpe, para que el sitio nunca lea una a medias."""
    import json
    import shutil

    import numpy as np

    import qasa_web
    from qasa import fino
    from qasa.heladas import ZONAS

    nombre = desde or "vivo"
    base = pathlib.Path(INSTANTANEA)
    tmp, final, vieja = base / f".{nombre}.tmp", base / nombre, base / f".{nombre}.vieja"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)

    def guardar(nom, obj):
        (tmp / nom).write_text(json.dumps(obj, ensure_ascii=False))

    guardar("config.json", qasa_web.build_config_payload())
    guardar("zones.json", qasa_web.build_zones_payload())
    noches = qasa_web.build_nights_payload(desde)
    guardar("nights.json", noches)
    for n in range(len(noches["nights"])):
        guardar(f"map_{n}.json", qasa_web.build_map_payload(n, desde))
        try:
            guardar(f"lupa_{n}.json", qasa_web.build_lupa_payload(n, desde))
        except Exception as e:
            print("lupa", n, type(e).__name__, e)
        guardar(f"fino_{n}.json", qasa_web.build_fino_payload(n, desde))
        m = qasa_web._mapa_fino(n, desde)
        (tmp / f"fino_{n}.png").write_bytes(fino.png_niveles(m["nivel"]))
        (tmp / f"cuadros_{n}.png").write_bytes(fino.png_cuadros(m["nivel3"]))
        np.savez_compressed(tmp / f"punto_{n}.npz", t=m["t"].astype(np.float16), p0=m["p0"].astype(np.float16),
                            p3=m["p3"].astype(np.float16), t3=m["t3"], z3=m["z3"], wl=m["wl"], wo=m["wo"],
                            noche=np.array(m["noche"]))
        for i, z in enumerate(ZONAS):
            for u in (0.0, -3.0):
                guardar(f"forecast_{i}_{n}_{int(u)}.json", qasa_web.build_payload(z, n, u, desde))
    shutil.rmtree(vieja, ignore_errors=True)
    if final.exists():
        final.rename(vieja)
    tmp.rename(final)
    shutil.rmtree(vieja, ignore_errors=True)
    print("instantánea lista:", final, len(list(final.iterdir())), "archivos")
    return str(final)


@app.function(cpu=8, memory=8192, timeout=40 * 60, volumes={DIR_SALIDAS: salidas})
def instantanea(desde: str | None = None) -> str:
    """Arma la instantánea a mano: la de hoy (sin fecha) o la de la noche de demostración (desde="2024-07-20")."""
    ruta = construir_instantanea(desde)
    salidas.commit()
    return ruta


@app.function(image=imagen_web, volumes={DIR_SALIDAS: salidas}, cpu=1, memory=2048, timeout=60, scaledown_window=600)
@modal.concurrent(max_inputs=20)
@modal.asgi_app()
def web():
    """El /api/... del sitio: lee la instantánea del volumen; /api/punto calcula la ficha de cualquier lugar."""
    import json
    import re
    import time

    import numpy as np
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import FileResponse, JSONResponse, Response

    from qasa import fino
    from qasa.heladas import ZONAS

    api = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    estado = {"recarga": 0.0}
    puntos: dict = {}
    zonas = list(ZONAS)
    sin_cache = {"Cache-Control": "public, max-age=300"}

    def carpeta(request: Request) -> pathlib.Path:
        if time.time() - estado["recarga"] > 120:          # ver la instantánea nueva de la tarde
            try:
                salidas.reload()
            except Exception:
                pass
            estado["recarga"] = time.time()
        nombre = request.query_params.get("date") or "vivo"
        if not re.fullmatch(r"vivo|\d{4}-\d{2}-\d{2}", nombre):
            raise HTTPException(400, "Fecha inválida.")
        c = pathlib.Path(INSTANTANEA) / nombre
        if not c.is_dir():
            raise HTTPException(404, "No hay pronóstico guardado para esa fecha.")
        return c

    def noche(request: Request) -> int:
        try:
            return int(request.query_params.get("night", "0"))
        except ValueError:
            raise HTTPException(400, "Noche inválida.")

    def leer(c: pathlib.Path, nom: str):
        f = c / nom
        if not f.is_file():
            raise HTTPException(400, "La noche seleccionada no está disponible.")
        return JSONResponse(json.loads(f.read_text()), headers=sin_cache)

    @api.exception_handler(HTTPException)
    async def error(_, exc: HTTPException):
        return JSONResponse({"error": exc.detail}, status_code=exc.status_code)

    @api.get("/api/config")
    def config(request: Request):
        return leer(carpeta(request), "config.json")

    @api.get("/api/zones")
    def zones(request: Request):
        return leer(carpeta(request), "zones.json")

    @api.get("/api/nights")
    def nights(request: Request):
        return leer(carpeta(request), "nights.json")

    @api.get("/api/map")
    def mapa(request: Request):
        return leer(carpeta(request), f"map_{noche(request)}.json")

    @api.get("/api/lupa")
    def lupa(request: Request):
        return leer(carpeta(request), f"lupa_{noche(request)}.json")

    @api.get("/api/fino")
    def fino_meta(request: Request):
        return leer(carpeta(request), f"fino_{noche(request)}.json")

    @api.get("/api/fino.png")
    def fino_png(request: Request):
        f = carpeta(request) / f"fino_{noche(request)}.png"
        return FileResponse(f, media_type="image/png", headers=sin_cache) if f.is_file() else Response(status_code=404)

    @api.get("/api/cuadros.png")
    def cuadros_png(request: Request):
        f = carpeta(request) / f"cuadros_{noche(request)}.png"
        return FileResponse(f, media_type="image/png", headers=sin_cache) if f.is_file() else Response(status_code=404)

    @api.get("/api/forecast")
    def forecast(request: Request):
        z = request.query_params.get("zone", "Conococha")
        if z not in zonas:
            raise HTTPException(400, f"Zona desconocida: {z}")
        u = request.query_params.get("threshold", "0")
        u = "-3" if u.strip() in ("-3", "-3.0") else "0"
        return leer(carpeta(request), f"forecast_{zonas.index(z)}_{noche(request)}_{u}.json")

    @api.get("/api/caserios")
    def caserios():
        return FileResponse(f"{REMOTO}/app/assets/qasa_caserios.json", media_type="application/json",
                            headers={"Cache-Control": "public, max-age=86400"})

    @api.get("/api/punto")
    def punto(request: Request):
        c, n = carpeta(request), noche(request)
        f = c / f"punto_{n}.npz"
        if not f.is_file():
            raise HTTPException(400, "La noche seleccionada no está disponible.")
        clave = (str(f), f.stat().st_mtime)
        if clave not in puntos:
            d = np.load(f)
            puntos.clear()
            puntos[clave] = {"t": d["t"].astype(np.float32), "p0": d["p0"].astype(np.float32), "p3": d["p3"].astype(np.float32),
                             "t3": d["t3"], "z3": d["z3"], "wl": d["wl"], "wo": d["wo"], "noche": str(d["noche"])}
        m = puntos[clave]
        try:
            lat, lon = float(request.query_params["lat"]), float(request.query_params["lon"])
            return JSONResponse({"night": m["noche"], **fino.punto(m, lat, lon)})
        except (KeyError, ValueError) as e:
            raise HTTPException(400, str(e))

    return api


def _env_local(clave: str) -> str:
    env = RAIZ / ".env"
    for linea in env.read_text().splitlines() if env.exists() else []:
        if linea.startswith(clave + "="):
            return linea.split("=", 1)[1].strip()
    return ""


@app.local_entrypoint()
def configurar():
    """Apunta el bot al webhook de Modal, registra los comandos y sube las suscripciones de la prueba local."""
    import json
    import sys

    sys.path.insert(0, str(RAIZ / "app"))
    from qasa import telegram_bot as qb

    clave = _env_local("WEBHOOK_SECRET")
    if not clave:
        sys.exit("Falta WEBHOOK_SECRET en el .env (el mismo que tiene el secret qasa-telegram).")
    url = modal.Function.from_name("qasa-heladas", "telegram").get_web_url()
    tg = qb.Telegram(qb.token())
    tg.llamar("setWebhook", url=url, secret_token=clave, allowed_updates=["message", "callback_query"])
    tg.llamar("setMyCommands", commands=[{"command": "hoy", "description": "El aviso de esta noche, ahora"},
                                         {"command": "zona", "description": "Elegir o cambiar sus zonas"},
                                         {"command": "parar", "description": "Dejar de recibir avisos"}])
    local = RAIZ / "app" / "salidas" / "telegram_suscripciones.json"
    if local.exists():
        for chat, zonas in json.loads(local.read_text()).items():
            if zonas and not suscripciones.get(chat):
                suscripciones[chat] = zonas
    print("webhook:", url)
    print("suscritos:", sum(1 for _ in suscripciones.keys()))


@app.local_entrypoint()
def correr_ahora(enviar: bool = False):
    print(aviso_diario.remote(enviar=enviar))
