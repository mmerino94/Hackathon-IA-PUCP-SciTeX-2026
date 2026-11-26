"""Versión "sin honestidad" (pedido del usuario, 26 nov): maximizar el puntaje EN MUESTRA (pesos ajustados y medidos con
los mismos 3 cortes). Todas las piezas con pesos convexos libres por variable; 00 UTC aparte (2 grupos) o por hora (8).
Reporta también el CV honesto de cada opción y arma las submissions."""
import os
exec(open(os.path.join(os.path.dirname(__file__), "mega_total.py")).read().split("resultados = {}")[0])
import json as _json
TODAS = list(range(M))


def en_muestra_g(sub, grupos):
    sse = np.zeros(4)
    for horas in grupos:
        for k in range(4):
            Gs = np.zeros((len(sub), len(sub)))
            for h in horas:   # Gram por hora: se recalcula desde GF solo si son 2 grupos; para 8 se usa el Gram por hora
                Gs += GH[h][k][np.ix_(sub, sub)]
            w = qp(Gs); sse[k] += w @ Gs @ w
    return 1 - (np.sqrt(sse / NF.sum()) / C).mean()


# Gram por hora (en muestra): suma de los 3 cortes
GH = {}
for h in range(0, 24, 3):
    r = np.where(hr == h)[0]; GH[h] = []
    for k in range(4):
        E = np.stack([(np.asarray(OO[n][r][..., k], np.float64) - Y[r][..., k]).ravel() for n in names]); GH[h].append(E @ E.T)
print(f"Gram por hora listo ({time.time() - t0:.0f}s)", flush=True)
G2 = [[0], [3, 6, 9, 12, 15, 18, 21]]; G8 = [[h] for h in range(0, 24, 3)]
opciones = {}
for nom, sub, grupos in (("todas las piezas, 00 UTC aparte", TODAS, G2), ("todas las piezas, pesos por hora", TODAS, G8)):
    im = en_muestra_g(sub, grupos)
    hon = cv(sub)[0] if grupos == G2 else float("nan")
    print(f"  {nom:40s} en muestra {im:.4f} · honesto {hon:.4f}", flush=True)
    opciones[nom] = (im, sub, grupos)
for base in ("liviano_enc", "23_libre"):
    js = _json.load(open(os.path.join(MD, "_mega", f"ens_mega_{base}.json")))
    sub = [ix[n] for n in js["piezas"]]
    print(f"  mega honesta {base:12s} ({len(sub)} piezas)  en muestra {en_muestra_g(sub, G2):.4f} · honesto {js['cv_honesto']:.4f}", flush=True)
# submission de la mejor en muestra
nom, (im, sub, grupos) = max(opciones.items(), key=lambda x: x[1][0])
te = np.zeros((len(TEST), P, 4))
for horas in grupos:
    mt = np.isin(hr_te, horas)
    for k in range(4):
        Gs = sum(GH[h][k][np.ix_(sub, sub)] for h in horas); w = qp(Gs)
        for wi, j in zip(w, sub):
            if wi > 1e-6:
                te[mt, :, k] += wi * np.asarray(TT[names[j]][mt][..., k], np.float64)
te[..., 0] = np.clip(te[..., 0], 0, 100)
ss = pd.read_csv(os.path.join(os.path.dirname(ARTIFACTS), "data", "sample_submission.csv"), usecols=["id"])
parts = ss["id"].str.split("_", expand=True)
tkey = pd.Series(np.arange(len(TEST)), index=d.times[TEST].strftime("%Y%m%d%H"))
ti = tkey.reindex(parts[0]).values.astype(int); px = parts[1].astype(int).values * 35 + parts[2].astype(int).values
out = pd.DataFrame({"id": ss["id"]})
for k, v in enumerate(VARS):
    out[v] = te[ti, px, k].round(3)
assert out[VARS].notna().all().all()
dest = os.path.join(MD, "_mega", "ens_mega_muestra.csv"); out.to_csv(dest, index=False)
print(f"  submission en muestra ({nom}, {im:.4f}): {dest}", flush=True)
print(f"listo en {(time.time() - t0) / 60:.1f} min", flush=True)
