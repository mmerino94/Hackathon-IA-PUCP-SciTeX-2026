"""Prueba del bot de Telegram desde la laptop (antes de pasarlo a Modal).

Necesita el servidor de Qasa encendido (python app/qasa_web.py) y TELEGRAM_TOKEN en el .env.

    python scripts/bot_local.py                      # escucha mensajes (Ctrl+C para parar)
    python scripts/bot_local.py --fecha 2024-07-20   # igual, con la noche de demostración (helada real)
    python scripts/bot_local.py --enviar             # manda ya la tanda de las 5 p. m. a todos los suscritos

Las suscripciones se guardan en app/salidas/telegram_suscripciones.json (fuera de Git).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
import urllib.parse
import urllib.request

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "app"))
from qasa import telegram_bot as qb  # noqa: E402

ARCHIVO = RAIZ / "app" / "salidas" / "telegram_suscripciones.json"


class Almacen(dict):
    """Un dict que se guarda en disco en cada cambio."""
    def __init__(self):
        super().__init__(json.loads(ARCHIVO.read_text()) if ARCHIVO.exists() else {})

    def __setitem__(self, k, v):
        super().__setitem__(k, v)
        ARCHIVO.parent.mkdir(parents=True, exist_ok=True)
        ARCHIVO.write_text(json.dumps(self, ensure_ascii=False, indent=1))


def pronostico_local(fecha: str | None):
    def f(zona: str) -> dict:
        q = {"zone": zona, "night": 0}
        if fecha:
            q["date"] = fecha
        with urllib.request.urlopen("http://127.0.0.1:8765/api/forecast?" + urllib.parse.urlencode(q), timeout=600) as r:
            return json.load(r)
    return f


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fecha", help="usar el GFS de esa fecha (demostración), p. ej. 2024-07-20")
    ap.add_argument("--enviar", action="store_true", help="mandar ya la tanda de las 5 p. m.")
    a = ap.parse_args()
    # candado: una sola copia escuchando (dos copias se reparten los mensajes y algunos se pierden)
    import fcntl
    ARCHIVO.parent.mkdir(parents=True, exist_ok=True)
    candado = open(ARCHIVO.parent / "telegram_bot.lock", "w")
    try:
        fcntl.flock(candado, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("Ya hay otra copia del bot corriendo. Ciérrela antes de abrir esta.")
    tg, almacen, pron = qb.Telegram(qb.token()), Almacen(), pronostico_local(a.fecha)
    tg.llamar("setMyCommands", commands=[{"command": "hoy", "description": "El aviso de esta noche, ahora"},
                                         {"command": "zona", "description": "Elegir o cambiar sus zonas"},
                                         {"command": "parar", "description": "Dejar de recibir avisos"}])
    tg.llamar("setMyDescription", description="Qasa le avisa cada tarde, a las 5 p. m., si esta noche hiela en su zona de la puna de "
                                             "Áncash, a qué hora hará más frío y qué hacer con el rebaño. Pronóstico de Qasa AI a 3 km.")
    if a.enviar:
        print("avisos enviados:", qb.enviar_a_todos(almacen, tg, pron))
        return
    print("Bot escuchando… escríbale a @qasa_heladas_bot desde Telegram. Ctrl+C para parar.")
    offset = 0
    while True:
        try:
            r = tg.llamar("getUpdates", offset=offset, timeout=50, allowed_updates=["message", "callback_query"])
            for u in r.get("result", []):
                offset = u["update_id"] + 1
                try:
                    qb.manejar(u, almacen, tg, pron)
                    tipo = "botón" if "callback_query" in u else (u.get("message", {}).get("text") or "")[:20]
                    print(time.strftime("%H:%M:%S"), "atendido:", tipo)
                except Exception as e:  # un mensaje raro no tumba el bot
                    print("error atendiendo un mensaje:", type(e).__name__, e)
        except KeyboardInterrupt:
            break
        except Exception as e:
            print("sin conexión con Telegram, reintento en 5 s:", type(e).__name__)
            time.sleep(5)


if __name__ == "__main__":
    main()
