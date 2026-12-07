"""Bot de Telegram de Qasa (@qasa_heladas_bot): cada criador elige sus zonas y recibe, cada tarde, el aviso de cada una
como nota de voz de Elena con el texto debajo.

Este módulo no sabe dónde corre: recibe un «almacén» de suscripciones (dict-like) y una función que da el pronóstico
de una zona. Lo usan scripts/bot_local.py (prueba desde la laptop, con polling) y, después, la app de Modal (webhook y
tarea programada de las 5 p. m.).

Privacidad: por cada persona solo se guarda el id de chat de Telegram y las zonas elegidas. Ni teléfono ni nombre.
La clave (TELEGRAM_TOKEN) se lee del entorno o del .env; nunca se imprime.
"""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import tempfile
import time
import unicodedata
import urllib.error
import urllib.request
import uuid

RAIZ = pathlib.Path(__file__).resolve().parents[2]
AUDIO = RAIZ / "app" / "audio" / "elena"

# las 8 zonas, en el orden de la app
ZONAS = ["Conococha", "Pastoruri", "Puna de Cátac (Pachacoto)", "Querococha", "Punta Olímpica", "Llanganuco",
         "Laguna Parón", "Cordillera Negra (Punta Callán)"]
CORTO = {"Puna de Cátac (Pachacoto)": "Puna de Cátac", "Cordillera Negra (Punta Callán)": "Punta Callán"}
HABLADO = {"Puna de Cátac (Pachacoto)": "la puna de Cátac", "Cordillera Negra (Punta Callán)": "Punta Callán", "Laguna Parón": "la laguna Parón"}
FRASE = {"Sin aviso": "No hiela", "Atención": "Puede helar", "Helada": "Hiela", "Helada fuerte": "Hiela fuerte"}
ICONO = {"Sin aviso": "🟢", "Atención": "🟡", "Helada": "🔵", "Helada fuerte": "🔴"}
QUE = {"Sin aviso": "no va a helar", "Atención": "puede helar", "Helada": "sí va a helar", "Helada fuerte": "va a helar fuerte"}
UNI = ["cero", "un", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve", "diez", "once", "doce", "trece", "catorce", "quince"]
HOR = ["doce", "una", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve", "diez", "once"]


def corto(z: str) -> str:
    return CORTO.get(z, z)


def slug(z: str) -> str:
    s = unicodedata.normalize("NFKD", corto(z)).encode("ascii", "ignore").decode().lower()
    return "-".join("".join(c if c.isalnum() else " " for c in s).split())


def zona_de_slug(s: str) -> str | None:
    return next((z for z in ZONAS if slug(z) == s), None)


# ---------------------------------------------------------------- textos del aviso
def hora_corta(h: int) -> str:
    return f"{(h % 12) or 12} {'a. m.' if h < 12 else 'p. m.'}"


def grados_c(v: float) -> str:
    return ("−" if v < -0.05 else "") + f"{abs(v):.1f} °C"


def accion(f: dict) -> str:
    r = f["risk"]
    if r == "Sin aviso":
        return "No necesita guardar al rebaño."
    if r == "Atención":
        return "Antes de las 6 p. m., tenga listo el cobertizo."
    if r == "Helada fuerte":
        return "Antes de las 6 p. m., encierre a todo el rebaño y abrigue a las crías. Tape el agua para que no se congele."
    return "Antes de las 6 p. m., guarde a las crías y a las hembras preñadas en el cobertizo. Deje heno y agua cerca."


def texto_aviso(f: dict) -> str:
    """El aviso escrito de una zona (va como texto de la nota de voz; máx. 1024 caracteres)."""
    r = f["risk"]
    noche = f["night"].replace("noche del ", "")
    lineas = [f"{ICONO[r]} <b>{corto(f['zone'])}</b> · noche del {noche}",
              f"<b>{FRASE[r]}</b> · lo más frío {grados_c(f['minimumC'])} a las {hora_corta(f['minimumHour'])} · {round(f['probability0'] * 100)} % de helada",
              "", accion(f)]
    if r != "Sin aviso":
        sal = (f.get("window") or {}).get("safeExit")
        hs = int(sal[:2]) if sal else None
        lineas.append(f"Saque al rebaño desde las {hora_corta(max(hs, 6))}." if hs is not None else "Saque al rebaño cuando el sol caliente.")
    lineas += ["", "<i>Qasa · pronóstico de Qasa AI a 3 km</i>"]
    return "\n".join(lineas)


# ---------------------------------------------------------------- la voz de Elena (mismas piezas que la página)
def _grados_dichos(v: float) -> str:
    n = round(v)
    a = abs(n)
    if n == 0:
        return "cero grados"
    return ("un grado" if a == 1 else f"{UNI[a] if a < len(UNI) else a} grados") + (" bajo cero" if n < 0 else "")


def _hora_hablada(h: int, con_a: bool = True) -> str:
    uno = h % 12 == 1
    art = ("a la" if uno else "a las") if con_a else ("la" if uno else "las")
    p = "de la noche" if h == 0 else "de la madrugada" if h < 6 else "de la mañana" if h < 12 else "del día" if h == 12 else "de la tarde" if h < 19 else "de la noche"
    return f"{art} {HOR[h % 12]} {p}"


def piezas_voz(f: dict) -> list[tuple[str, int]]:
    """El guion en piezas con la pausa (ms) que va después; idéntico a piezasGuion() de app/qasa.html."""
    r, zona = f["risk"], HABLADO.get(f["zone"], f["zone"])
    p = [("Buenas tardes.", 300), (f"Esta noche en {zona} {QUE[r]}.", 340), (f"Lo más frío, {_hora_hablada(f['minimumHour'])}:", 70),
         (f"{_grados_dichos(f['minimumC'])}.", 340)]
    if r == "Sin aviso":
        p.append(("No necesita guardar al rebaño.", 340))
    else:
        p.append(("Antes de las seis, tenga listo el cobertizo." if r == "Atención" else
                  "Antes de las seis, encierre a todo el rebaño y abrigue a las crías." if r == "Helada fuerte" else
                  "Antes de las seis, guarde a las crías y a las hembras preñadas.", 300))
        p.append(("Deje heno y agua cerca.", 300))
        sal = (f.get("window") or {}).get("safeExit")
        hs = int(sal[:2]) if sal else None
        p.append(("Saque al rebaño cuando amanezca." if hs is not None and hs < 6 else
                  f"Saque al rebaño desde {_hora_hablada(hs, False)}." if hs is not None else "Saque al rebaño cuando el sol caliente.", 340))
    p.append(("Cuídese, vecino.", 0))
    return p


def nota_de_voz(f: dict) -> bytes | None:
    """Encadena las piezas de Elena en una nota de voz OGG/Opus (el formato de Telegram). None si falta una pieza."""
    indice = json.loads((AUDIO / "indice.json").read_text(encoding="utf-8"))["piezas"]
    lista = piezas_voz(f)
    if any(t not in indice for t, _ in lista):
        return None
    with tempfile.TemporaryDirectory() as tmp:
        entradas, filtros = [], []
        for i, (t, ms) in enumerate(lista):
            entradas += ["-i", str(AUDIO / indice[t])]
            filtros.append(f"[{i}:a]apad=pad_dur={ms}ms[a{i}]")
        filtros.append("".join(f"[a{i}]" for i in range(len(lista))) + f"concat=n={len(lista)}:v=0:a=1[s]")
        out = pathlib.Path(tmp) / "aviso.ogg"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *entradas, "-filter_complex", ";".join(filtros), "-map", "[s]",
                        "-ac", "1", "-ar", "48000", "-c:a", "libopus", "-b:a", "32k", str(out)], check=True)
        return out.read_bytes()


# ---------------------------------------------------------------- la API de Telegram (solo librería estándar)
def token() -> str:
    t = os.environ.get("TELEGRAM_TOKEN", "")
    env = RAIZ / ".env"
    if not t and env.exists():
        t = next((l.split("=", 1)[1].strip() for l in env.read_text().splitlines() if l.startswith("TELEGRAM_TOKEN=")), "")
    if not t:
        raise SystemExit("Falta TELEGRAM_TOKEN (en .env o en el entorno).")
    return t


class ErrorTelegram(Exception):
    def __init__(self, metodo: str, codigo: int, motivo: str, espera: float = 0):
        super().__init__(f"{metodo}: {codigo} {motivo}")
        self.codigo, self.motivo, self.espera = codigo, motivo, espera   # espera: segundos que pide Telegram (429)


def _error(metodo: str, e: urllib.error.HTTPError) -> ErrorTelegram:
    """Telegram explica el motivo en el cuerpo: lo conservamos (sin la URL, que lleva el token)."""
    try:
        cuerpo = json.loads(e.read() or b"{}")
    except ValueError:
        cuerpo = {}
    return ErrorTelegram(metodo, e.code, cuerpo.get("description", ""), (cuerpo.get("parameters") or {}).get("retry_after", 0))


class Telegram:
    def __init__(self, tok: str):
        self._base = f"https://api.telegram.org/bot{tok}/"

    def llamar(self, metodo: str, **datos) -> dict:
        req = urllib.request.Request(self._base + metodo, data=json.dumps(datos).encode(), headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            raise _error(metodo, e) from None

    def voz(self, chat: int, ogg: bytes | str, texto: str) -> dict:
        """Nota de voz. `ogg` son los bytes del audio o el file_id de una nota ya subida (no se vuelve a subir)."""
        if isinstance(ogg, str):
            return self.llamar("sendVoice", chat_id=chat, voice=ogg, caption=texto, parse_mode="HTML")
        frontera = uuid.uuid4().hex
        partes = []
        for k, v in (("chat_id", str(chat)), ("caption", texto), ("parse_mode", "HTML")):
            partes.append(f'--{frontera}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
        partes.append(f'--{frontera}\r\nContent-Disposition: form-data; name="voice"; filename="aviso.ogg"\r\nContent-Type: audio/ogg\r\n\r\n'.encode()
                      + ogg + f"\r\n--{frontera}--\r\n".encode())
        req = urllib.request.Request(self._base + "sendVoice", data=b"".join(partes),
                                     headers={"Content-Type": f"multipart/form-data; boundary={frontera}"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            raise _error("sendVoice", e) from None


# ---------------------------------------------------------------- la conversación
BIENVENIDA = ("<b>Allinllachu.</b> Soy Qasa: le aviso cada tarde, a las 5 p. m., si esta noche hiela en su zona, a qué hora "
              "hará más frío y qué hacer con el rebaño.\n\n¿Dónde están sus estancias? <b>Puede elegir varias.</b> Toque «Listo» al terminar.")
AYUDA = ("Comandos:\n/hoy · el aviso de esta noche, ahora\n/zona · cambiar sus zonas\n/parar · dejar de recibir avisos\n\n"
         "Solo guardo el número de este chat y sus zonas. Nunca su teléfono ni su nombre.")


def teclado(elegidas: list[str]) -> dict:
    filas, fila = [], []
    for i, z in enumerate(ZONAS):
        fila.append({"text": ("✅ " if z in elegidas else "") + corto(z), "callback_data": f"z:{i}"})
        if len(fila) == 2:
            filas.append(fila)
            fila = []
    filas.append([{"text": "Listo", "callback_data": "ok"}])
    return {"inline_keyboard": filas}


def manejar(update: dict, almacen, tg: Telegram, pronostico) -> None:
    """Responde a un mensaje o a un toque de botón. almacen: dict-like {str(chat_id): [zonas]}; pronostico(zona) -> dict."""
    if "callback_query" in update:
        q = update["callback_query"]
        chat, dato = q["message"]["chat"]["id"], q.get("data", "")
        elegidas = list(almacen.get(str(chat), []))
        if dato.startswith("z:"):
            z = ZONAS[int(dato[2:])]
            elegidas = [x for x in elegidas if x != z] if z in elegidas else elegidas + [z]
            almacen[str(chat)] = elegidas
            # primero se confirma el toque (si no, Telegram deja el botón «cargando»), luego se redibujan las marcas
            try:
                tg.llamar("answerCallbackQuery", callback_query_id=q["id"], text=("✅ " if z in elegidas else "Quitado: ") + corto(z))
            except ErrorTelegram:
                pass
            try:
                tg.llamar("editMessageReplyMarkup", chat_id=chat, message_id=q["message"]["message_id"], reply_markup=teclado(elegidas))
            except ErrorTelegram as e:
                if "not modified" not in e.motivo:   # mensaje viejo o no editable: se manda el teclado de nuevo
                    print("aviso: no se pudo actualizar el teclado:", e)
                    tg.llamar("sendMessage", chat_id=chat, text="Sus zonas:", reply_markup=teclado(elegidas))
        elif dato == "ok":
            try:
                tg.llamar("answerCallbackQuery", callback_query_id=q["id"])
            except ErrorTelegram:
                pass
            if elegidas:
                nombres = ", ".join(corto(z) for z in ZONAS if z in elegidas)
                tg.llamar("sendMessage", chat_id=chat, parse_mode="HTML",
                          text=f"Listo. Desde hoy le aviso cada tarde a las 5 p. m. para: <b>{nombres}</b>.\n\nPara ver el aviso de esta noche ahora: /hoy")
            else:
                tg.llamar("sendMessage", chat_id=chat, text="No eligió ninguna zona. Toque una o más y luego «Listo».")
        return
    msg = update.get("message") or {}
    texto, chat = (msg.get("text") or "").strip(), (msg.get("chat") or {}).get("id")
    if not chat or (msg.get("chat") or {}).get("type") != "private":
        return
    cmd, _, arg = texto.partition(" ")
    cmd = cmd.split("@")[0].lower()
    if cmd == "/start":
        z = zona_de_slug(arg.strip()) if arg else None       # enlace desde la página: t.me/qasa_heladas_bot?start=laguna-paron
        elegidas = list(almacen.get(str(chat), []))
        if z and z not in elegidas:
            elegidas.append(z)
            almacen[str(chat)] = elegidas
        tg.llamar("sendMessage", chat_id=chat, parse_mode="HTML", text=BIENVENIDA, reply_markup=teclado(elegidas))
    elif cmd == "/zona":
        tg.llamar("sendMessage", chat_id=chat, text="¿Qué zonas quiere recibir? Toque para marcar o quitar, y luego «Listo».",
                  reply_markup=teclado(list(almacen.get(str(chat), []))))
    elif cmd == "/hoy":
        elegidas = list(almacen.get(str(chat), []))
        if not elegidas:
            tg.llamar("sendMessage", chat_id=chat, text="Primero elija su zona con /zona.")
        for z in ZONAS:
            if z in elegidas:
                enviar_aviso(tg, chat, pronostico(z))
    elif cmd == "/parar":
        almacen[str(chat)] = []
        tg.llamar("sendMessage", chat_id=chat, text="Listo, ya no le enviaré avisos. Para volver: /zona")
    else:
        tg.llamar("sendMessage", chat_id=chat, text=AYUDA)


def enviar_aviso(tg: Telegram, chat: int, f: dict) -> None:
    ogg = nota_de_voz(f)
    if ogg:
        tg.voz(chat, ogg, texto_aviso(f))
    else:
        tg.llamar("sendMessage", chat_id=chat, parse_mode="HTML", text=texto_aviso(f))


def _mandar(tg: Telegram, chat: int, zona: str, f: dict, notas: dict) -> str:
    """Un aviso a un chat, con reintentos. La nota de voz de cada zona se arma una sola vez y, tras la primera subida,
    se reenvía por su file_id. Devuelve «ok», «bloqueado» (la persona bloqueó al bot o borró su cuenta) o «fallo»."""
    for intento in range(4):
        try:
            if zona not in notas:
                notas[zona] = nota_de_voz(f) or ""
            nota = notas[zona]
            if nota:
                r = tg.voz(chat, nota, texto_aviso(f))
                if isinstance(nota, bytes):
                    notas[zona] = r["result"]["voice"]["file_id"]
            else:
                tg.llamar("sendMessage", chat_id=chat, parse_mode="HTML", text=texto_aviso(f))
            return "ok"
        except ErrorTelegram as e:
            if e.codigo == 429:                       # demasiados mensajes seguidos: Telegram dice cuánto esperar
                time.sleep((e.espera or 3) + 1)
            elif e.codigo == 403:
                return "bloqueado"
            elif e.codigo == 400:
                return "fallo"
            else:
                time.sleep(2 * (intento + 1))
        except Exception:                             # red, ffmpeg: se reintenta
            time.sleep(2 * (intento + 1))
    return "fallo"


def enviar_a_todos(almacen, tg: Telegram, pronostico, ya_enviado=None, marcar=None, pausa: float = 0.05) -> dict:
    """La tanda de las 5 p. m.: a cada suscrito, el aviso de cada una de sus zonas.

    El pronóstico y la nota de voz se calculan una vez por zona. Respeta el límite de Telegram (~30 mensajes/s) con una
    pausa corta y esperando lo que pida si responde 429. Quien bloqueó al bot sale de la lista. `ya_enviado(chat)` y
    `marcar(chat)` permiten reanudar una tanda cortada sin repetir avisos."""
    cache, notas, res = {}, {}, {"enviados": 0, "fallidos": 0, "bloqueados": 0, "saltados": 0}
    for chat, zonas in list(almacen.items()):
        if not zonas:
            continue
        if ya_enviado and ya_enviado(chat):
            res["saltados"] += 1
            continue
        for z in ZONAS:
            if z not in zonas:
                continue
            if z not in cache:
                cache[z] = pronostico(z)
            estado = _mandar(tg, int(chat), z, cache[z], notas)
            if estado == "bloqueado":
                almacen.pop(chat, None)
                res["bloqueados"] += 1
                break
            res["enviados" if estado == "ok" else "fallidos"] += 1
            time.sleep(pausa)
        if marcar:
            marcar(chat)
    return res
