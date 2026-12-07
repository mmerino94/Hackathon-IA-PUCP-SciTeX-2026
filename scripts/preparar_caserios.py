"""Prepara la lista de caseríos y pueblos del buscador del mapa (app/assets/qasa_caserios.json).

Entrada: la respuesta JSON de Overpass (OpenStreetMap) con los nodos place=city|town|village|hamlet|isolated_dwelling|locality
dentro de la zona del reto, por ejemplo:

    [out:json];node["place"~"city|town|village|hamlet|isolated_dwelling|locality"](-10.27,-78.04,-8.40,-77.10);out body;

Uso:  python scripts/preparar_caserios.py --osm lugares.json

Datos © colaboradores de OpenStreetMap, licencia ODbL (la página lo cita junto al mapa).
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib

RAIZ = pathlib.Path(__file__).resolve().parents[1]
TIPO = {"city": "ciudad", "town": "ciudad", "village": "pueblo", "hamlet": "caserío", "isolated_dwelling": "caserío", "locality": "paraje"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--osm", required=True)
    a = ap.parse_args()
    els = [e for e in json.loads(pathlib.Path(a.osm).read_text())["elements"] if e.get("tags", {}).get("name")]
    ciudades = [e for e in els if e["tags"]["place"] in ("city", "town")]
    out = []
    for e in els:
        lat, lon = e["lat"], e["lon"]
        cerca = min(ciudades, key=lambda c: (c["lat"] - lat) ** 2 + ((c["lon"] - lon) * math.cos(math.radians(lat))) ** 2)
        km = math.hypot((cerca["lat"] - lat) * 111.0, (cerca["lon"] - lon) * 111.0 * math.cos(math.radians(lat)))
        out.append({"n": e["tags"]["name"].replace("\xa0", " ").strip(), "t": TIPO.get(e["tags"]["place"], "lugar"),
                    "lat": round(lat, 5), "lon": round(lon, 5),
                    "cerca": None if e is cerca else f"a {km:.0f} km de {cerca['tags']['name']}"})
    out.sort(key=lambda x: x["n"])
    dest = RAIZ / "app" / "assets" / "qasa_caserios.json"
    dest.write_text(json.dumps({"fuente": "© colaboradores de OpenStreetMap (ODbL)", "lugares": out}, ensure_ascii=False,
                               separators=(",", ":")))
    print(len(out), "lugares →", dest, f"{dest.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
