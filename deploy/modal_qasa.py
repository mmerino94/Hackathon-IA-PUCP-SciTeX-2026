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
