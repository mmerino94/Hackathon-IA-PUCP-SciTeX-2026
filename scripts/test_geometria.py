"""Auditoría de geometría (Terra 6.1, 29 nov): signos y unidades de canales_gfs, transporte semi-lagrangiano y Helmholtz
con campos sintéticos sobre la grilla real del GFS. Instantáneo, sin datos de entrenamiento."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np

from etapa1_fisica import canales_fat, canales_gfs, canales_helmholtz

st = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "motor", "static.npz"))
glat, glon = st["glat"].astype(np.float64), st["glon"].astype(np.float64)
print(f"glat {glat[0]:.2f} → {glat[-1]:.2f} (fila 0 = {'norte' if glat[0] > glat[-1] else 'sur'}) · glon {glon[0]:.2f} → {glon[-1]:.2f}")
LA, LO = np.meshgrid(glat, glon, indexing="ij")
ym = (LA - glat.mean()) * 111e3; xm = (LO - glon.mean()) * 111e3 * np.cos(np.deg2rad(LA))   # coordenadas locales
def campo(rh, T, U, V):
    X = np.zeros((2, 17, 13, 4)); X[..., 0], X[..., 1], X[..., 2], X[..., 3] = rh, T, U, V; return X
ok = True
def chk(nombre, val, esperado, tol):
    global ok
    bien = abs(val - esperado) <= tol; ok &= bien
    print(f"  {'OK ' if bien else 'MAL'} {nombre}: {val:.4g} (esperado {esperado:.4g})")
# 1. T crece hacia el norte 1 K / 100 km → ∂T/∂y = +1e-5, ∂T/∂x = 0
k = canales_gfs(campo(50, 280 + ym / 1e5, 0, 0), glat, glon)
chk("∂T/∂y con T creciente al norte", k[0, 1, 8, 6], 1e-5, 1e-7); chk("∂T/∂x", k[0, 0, 8, 6], 0, 1e-7)
# 2. T crece hacia el este
k = canales_gfs(campo(50, 280 + xm / 1e5, 0, 0), glat, glon)
chk("∂T/∂x con T creciente al este", k[0, 0, 8, 6], 1e-5, 2e-7)
# 3. rotación rígida antihoraria (vista desde arriba): U = −Ω y, V = Ω x → vort = 2Ω, div = 0
Om = 1e-5; y0, x0 = ym.mean(), xm.mean()
k = canales_gfs(campo(50, 280, -Om * (ym - y0), Om * (xm - x0)), glat, glon)
chk("vorticidad de rotación rígida", k[0, 3, 8, 6], 2 * Om, 2e-7); chk("divergencia de rotación rígida", k[0, 2, 8, 6], 0, 2e-7)
# 4. deformación pura U = a x, V = −a y → def1 = 2a, div = 0, vort = 0
k = canales_gfs(campo(50, 280, Om * (xm - x0), -Om * (ym - y0)), glat, glon)
chk("deformación de estiramiento", k[0, 4, 8, 6], 2 * Om, 2e-7); chk("divergencia", k[0, 2, 8, 6], 0, 2e-7)
# 5. advección: viento del oeste (U > 0) sobre T creciente al este → advección fría (−U ∂T/∂x < 0)
k = canales_gfs(campo(50, 280 + xm / 1e5, 5, 0), glat, glon)
chk("advección de T con U = 5 y ∂T/∂x = 1e-5", k[0, 7, 8, 6], -5e-5, 2e-6)
# 6. transporte: campo de T lineal hacia el este, trasladado con U constante → innovación ≈ 0
U0 = 5.0; tau = 3 * 3600
T1 = 280 + xm / 1e5; T0 = 280 + (xm + U0 * tau) / 1e5           # el campo se traslada al este: T(t, x) = T(t−3, x − Uτ)
X = np.zeros((2, 17, 13, 4)); X[..., 0] = 50; X[..., 2] = U0
X[0, ..., 1] = T0; X[1, ..., 1] = T1
f = canales_fat(X, np.array([0, 0]), glat, glon)
chk("innovación de T, transporte puro (celda interior)", f[1, 0, 8, 6], 0, 0.02)
fe = canales_fat(X, np.array([0, 0]), glat, glon, euler=True)
chk("tendencia euleriana del mismo caso (no cero)", fe[1, 0, 8, 6], -U0 * tau / 1e5, 0.02)
chk("desplazamiento en columnas con U > 0 (origen al oeste)", f[1, 7, 8, 6], -U0 * tau / (xm[8, 1] - xm[8, 0]), 0.05)
X2 = X.copy(); X2[..., 2] = 0; X2[..., 3] = 5.0                    # viento del sur → el aire viene del sur
f2 = canales_fat(X2, np.array([0, 0]), glat, glon)
chk("desplazamiento en filas con V > 0 (origen al sur: fila mayor, fila 0 = norte)", f2[1, 6, 8, 6], U0 * tau / (ym[8, 6] - ym[9, 6]), 0.05)
# 7. Helmholtz: rotación rígida → parte rotacional ≈ total y divergente ≈ 0 en el interior
U, V = -Om * (ym - y0), Om * (xm - x0)
h = canales_helmholtz(campo(50, 280, U, V), glat, glon)
r = np.abs(h[0, 2:4, 3:-3, 3:-3]).max() / np.abs(np.stack([U, V])[:, 3:-3, 3:-3]).max()
chk("Helmholtz: |viento divergente| / |viento| en rotación rígida (interior)", r, 0, 0.15)
print("TODO OK" if ok else "HAY FALLAS")
