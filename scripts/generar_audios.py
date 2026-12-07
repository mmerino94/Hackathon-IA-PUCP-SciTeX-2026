"""Genera las piezas de voz del aviso de Qasa con ElevenLabs (voz Elena) y su índice.

El aviso hablado siempre tiene la misma forma (ver guion() en app/qasa.html):

    Buenas tardes. | Esta noche en <zona> <veredicto>. | Lo más frío, <hora>: | <temperatura>. |
    <acción> | Deje heno y agua cerca. | <salida> | Cuídese, vecino.

En vez de grabar los ~55,000 avisos posibles, se graban una vez las ~92 piezas que los componen y la
página las encadena con Web Audio. Reproducir no gasta créditos ni necesita la clave en la página.

Uso:
    python scripts/generar_audios.py --estimar     # solo cuenta piezas y créditos, no llama a la API
    python scripts/generar_audios.py               # genera las piezas que falten y reescribe el índice

La clave se lee de ~/.config/elevenlabs/api_key.txt (o ELEVENLABS_API_KEY) y nunca se imprime ni se copia.
Voz generada con IA (ElevenLabs, plan con licencia comercial).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request

RAIZ = pathlib.Path(__file__).resolve().parents[1]
SALIDA = RAIZ / "app" / "audio" / "elena"
VOZ = "dyTONAae6PhdRb3hMKPM"  # Elena (peruana), elegida por el equipo el 2026-12-06
AJUSTES = {"model_id": "eleven_v4", "voice_settings": {"stability": 0.45, "similarity_boost": 0.8}, "language_code": "es"}

# ---------- las mismas reglas de texto que guion() en app/qasa.html
UNI = ["cero", "un", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve", "diez", "once", "doce", "trece", "catorce", "quince"]
HOR = ["doce", "una", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve", "diez", "once"]
ZONAS = {"Conococha": "Conococha", "Pastoruri": "Pastoruri", "Puna de Cátac (Pachacoto)": "la puna de Cátac", "Querococha": "Querococha",
         "Punta Olímpica": "Punta Olímpica", "Llanganuco": "Llanganuco", "Laguna Parón": "la laguna Parón",
         "Cordillera Negra (Punta Callán)": "Punta Callán"}
QUE = {"Sin aviso": "no va a helar", "Atención": "puede helar", "Helada": "sí va a helar", "Helada fuerte": "va a helar fuerte"}


def grados_dichos(n: int) -> str:
    a = abs(n)
    if n == 0:
        return "cero grados"
    return ("un grado" if a == 1 else f"{UNI[a]} grados") + (" bajo cero" if n < 0 else "")


def hora_hablada(h: int, con_a: bool = True) -> str:
    uno = h % 12 == 1
    art = ("a la" if uno else "a las") if con_a else ("la" if uno else "las")
    p = "de la noche" if h == 0 else "de la madrugada" if h < 6 else "de la mañana" if h < 12 else "del día" if h == 12 else "de la tarde" if h < 19 else "de la noche"
    return f"{art} {HOR[h % 12]} {p}"


def piezas() -> list[dict]:
    """Todas las piezas posibles, con el contexto (lo que va antes y después) para que se entonen como parte del aviso."""
    ej_zona = "Esta noche en la laguna Parón sí va a helar."
    ej_hora = "Lo más frío, a las seis de la mañana:"
    ej_temp = "dos grados bajo cero."
    ej_acc = "Antes de las seis, guarde a las crías y a las hembras preñadas."
    out = [{"texto": "Buenas tardes.", "antes": "", "despues": ej_zona}]
    for z in ZONAS.values():
        for r, q in QUE.items():
            sig = "Lo más frío, a las cinco de la madrugada: tres grados." if r == "Sin aviso" else f"{ej_hora} {ej_temp}"
            out.append({"texto": f"Esta noche en {z} {q}.", "antes": "Buenas tardes.", "despues": sig})
    for h in list(range(19, 24)) + list(range(0, 9)):   # la hora más fría cae entre las 7 p. m. y las 8 a. m.
        out.append({"texto": f"Lo más frío, {hora_hablada(h)}:", "antes": ej_zona, "despues": ej_temp})
    for n in range(-15, 16):
        out.append({"texto": f"{grados_dichos(n)}.", "antes": f"{ej_zona} {ej_hora}", "despues": ej_acc})
    out.append({"texto": "No necesita guardar al rebaño.", "antes": f"{ej_hora} tres grados.", "despues": "Cuídese, vecino."})
    for t in ["Antes de las seis, tenga listo el cobertizo.", "Antes de las seis, encierre a todo el rebaño y abrigue a las crías.", ej_acc]:
        out.append({"texto": t, "antes": f"{ej_hora} {ej_temp}", "despues": "Deje heno y agua cerca."})
    out.append({"texto": "Deje heno y agua cerca.", "antes": ej_acc, "despues": "Saque al rebaño cuando el sol caliente."})
    salidas = ["Saque al rebaño cuando amanezca.", "Saque al rebaño cuando el sol caliente."] + [f"Saque al rebaño desde {hora_hablada(h, False)}." for h in range(6, 12)]
    for t in salidas:
        out.append({"texto": t, "antes": "Deje heno y agua cerca.", "despues": "Cuídese, vecino."})
    out.append({"texto": "Cuídese, vecino.", "antes": "Saque al rebaño cuando el sol caliente.", "despues": ""})
    vistos, unicas = set(), []
    for p in out:
        if p["texto"] not in vistos:
            vistos.add(p["texto"])
            unicas.append(p)
    return unicas


def archivo(texto: str) -> str:
    return hashlib.sha1(texto.encode("utf-8")).hexdigest()[:12] + ".mp3"


def clave_api() -> str:
    k = os.environ.get("ELEVENLABS_API_KEY") or pathlib.Path("~/.config/elevenlabs/api_key.txt").expanduser().read_text().strip()
    if not k:
        sys.exit("Falta la clave de ElevenLabs.")
    return k


def generar(p: dict, destino: pathlib.Path, clave: str) -> None:
    body = {"text": p["texto"], **AJUSTES}
    if p["antes"]:
        body["previous_text"] = p["antes"]
    if p["despues"]:
        body["next_text"] = p["despues"]
    req = urllib.request.Request(f"https://api.elevenlabs.io/v1/text-to-speech/{VOZ}?output_format=mp3_44100_128",
                                 data=json.dumps(body).encode(), method="POST",
                                 headers={"xi-api-key": clave, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as r, tempfile.NamedTemporaryFile(suffix=".mp3") as crudo:
        crudo.write(r.read())
        crudo.flush()
        # recorta el silencio de los bordes y deja todas las piezas al mismo volumen; mono, 96 kbps
        af = ("silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.02,areverse,"
              "silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.03,areverse,"
              "loudnorm=I=-18:TP=-1.5:LRA=7")
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", crudo.name, "-af", af, "-ar", "44100", "-ac", "1", "-b:a", "96k",
                        str(destino)], check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--estimar", action="store_true", help="solo cuenta piezas y créditos")
    a = ap.parse_args()
    lista = piezas()
    SALIDA.mkdir(parents=True, exist_ok=True)
    faltan = [p for p in lista if not (SALIDA / archivo(p["texto"])).exists()]
    print(f"{len(lista)} piezas · {sum(len(p['texto']) for p in lista):,} caracteres en total · "
          f"faltan {len(faltan)} ({sum(len(p['texto']) for p in faltan):,} créditos aprox.)")
    if a.estimar:
        return
    clave = clave_api()
    for i, p in enumerate(faltan, 1):
        try:
            generar(p, SALIDA / archivo(p["texto"]), clave)
            print(f"  {i}/{len(faltan)} {p['texto']}")
        except urllib.error.HTTPError as e:
            sys.exit(f"ElevenLabs respondió {e.code}: {e.read().decode()[:200]}")
    indice = {"voz": "Elena (ElevenLabs, eleven_v4)", "generado_con_ia": True, "piezas": {p["texto"]: archivo(p["texto"]) for p in lista}}
    (SALIDA / "indice.json").write_text(json.dumps(indice, ensure_ascii=False, indent=1), encoding="utf-8")
    print("índice:", SALIDA / "indice.json")


if __name__ == "__main__":
    main()
