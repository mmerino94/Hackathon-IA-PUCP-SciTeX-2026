"""Arma la carpeta que se publica en Vercel (qasa.scitex.com.pe): las páginas y sus archivos, tal como los sirve
app/qasa_web.py en local, y un vercel.json que manda todo /api/... al servidor web de Qasa en Modal.

    python scripts/preparar_vercel.py                  # deja la carpeta en sitio_vercel/
    cd sitio_vercel && vercel deploy --prod

Vercel solo sirve archivos: Qasa AI (torch, pesos de 660 MB, ~6 min de cálculo) corre en Modal
(deploy/modal_qasa.py), que cada tarde deja listas las respuestas de /api/... que lee el sitio.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import shutil

RAIZ = pathlib.Path(__file__).resolve().parents[1]
APP = RAIZ / "app"
MODAL_WEB = "https://mmerino94--qasa-heladas-web.us-east.modal.run"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", default=str(RAIZ / "sitio_vercel"))
    ap.add_argument("--api", default=MODAL_WEB, help="URL del servidor web de Qasa en Modal")
    a = ap.parse_args()
    dest = pathlib.Path(a.salida)
    enlace = dest / ".vercel"                      # el enlace con el proyecto de Vercel se conserva
    guardado = pathlib.Path(str(dest) + ".vercel-enlace")
    if enlace.is_dir():
        shutil.rmtree(guardado, ignore_errors=True)
        shutil.move(str(enlace), str(guardado))
    shutil.rmtree(dest, ignore_errors=True)
    (dest / "images").mkdir(parents=True)
    (dest / "assets").mkdir()
    (dest / "audio" / "elena").mkdir(parents=True)

    # las tres pantallas (con cleanUrls, /mapa sirve mapa.html)
    for origen, nombre in (("qasa.html", "index.html"), ("qasa_mapa.html", "mapa.html"), ("qasa_metodologia.html", "metodologia.html")):
        shutil.copy2(APP / origen, dest / nombre)
    shutil.copy2(APP / "qasa_marca.css", dest / "qasa_marca.css")
    shutil.copy2(APP / "qasa_comun.js", dest / "qasa_comun.js")
    shutil.copy2(APP / "assets" / "favicon.svg", dest / "favicon.svg")

    # /images/<nombre>: las mismas que publica qasa_web.py (IMAGE_ASSETS), leídas del código sin importarlo
    web = (APP / "qasa_web.py").read_text(encoding="utf-8")
    bloque = web[web.index("IMAGE_ASSETS = {"):web.index("}", web.index("IMAGE_ASSETS = {"))]
    imagenes = re.findall(r'"([\w.-]+\.(?:webp|jpg|png|svg))":\s*ROOT / "app" / "assets" / "([\w.-]+)"', bloque)
    for nombre, archivo in imagenes:
        shutil.copy2(APP / "assets" / archivo, dest / "images" / nombre)
    for f in (APP / "assets" / "fonts").glob("*.woff2"):
        shutil.copy2(f, dest / "assets" / f.name)
    for f in (APP / "audio" / "elena").iterdir():
        if f.suffix in (".mp3", ".json"):
            shutil.copy2(f, dest / "audio" / "elena" / f.name)

    viejas = {"/ganadero": "/", "/inicio": "/", "/portal": "/", "/portada-original": "/", "/main": "/mapa",
              "/pronostico": "/mapa", "/ventana-horaria": "/mapa", "/estres-termico": "/mapa", "/metodologia.html": "/metodologia"}
    largo = "public, max-age=86400"
    conf = {
        "$schema": "https://openapi.vercel.sh/vercel.json",
        "cleanUrls": True,
        "trailingSlash": False,
        "rewrites": [{"source": "/api/:path*", "destination": f"{a.api.rstrip('/')}/api/:path*"}],
        "redirects": [{"source": k, "destination": v, "permanent": True} for k, v in viejas.items()],
        "headers": [
            {"source": "/images/(.*)", "headers": [{"key": "Cache-Control", "value": largo}]},
            {"source": "/assets/(.*)", "headers": [{"key": "Cache-Control", "value": largo}]},
            {"source": "/audio/(.*)", "headers": [{"key": "Cache-Control", "value": largo}]},
            {"source": "/(.*)", "headers": [{"key": "X-Content-Type-Options", "value": "nosniff"},
                                            {"key": "Referrer-Policy", "value": "strict-origin-when-cross-origin"}]},
        ],
    }
    if guardado.is_dir():
        shutil.move(str(guardado), str(enlace))
    (dest / "vercel.json").write_text(json.dumps(conf, ensure_ascii=False, indent=1))
    n = sum(1 for _ in dest.rglob("*") if _.is_file())
    tam = sum(f.stat().st_size for f in dest.rglob("*") if f.is_file()) / 1e6
    print(f"{dest}: {n} archivos, {tam:.1f} MB · {len(imagenes)} imágenes · /api → {a.api}")


if __name__ == "__main__":
    main()
