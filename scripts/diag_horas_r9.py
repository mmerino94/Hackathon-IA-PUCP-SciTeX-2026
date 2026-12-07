"""Comprobación de Fable (ronda 9): horas de WRF del archivo oficial frente a las que entran al entrenamiento."""
import sys

import numpy as np
import pandas as pd

z = np.load(sys.argv[1])
t = pd.to_datetime(pd.Series(z["times"].astype(str)), format="%Y%m%d%H")
print("claves:", list(z.keys()), "· X", z["X"].shape, "· Y", z["Y"].shape)
print(f"horas en el archivo: {len(t)} · desde {t.min()} hasta {t.max()} · duplicadas: {int(t.duplicated().sum())}")
full = pd.date_range(t.min().normalize(), t.max().normalize() + pd.Timedelta(hours=23), freq="h")
falt = full.difference(pd.DatetimeIndex(t))
print(f"esperadas: {len(full)} ({len(full) // 24} días) · faltan: {len(falt)}")
por_dia = t.dt.normalize().value_counts().sort_index()
dias = pd.date_range(t.min().normalize(), t.max().normalize(), freq="D")
cnt = por_dia.reindex(dias, fill_value=0)
print(f"días con 24 h: {(cnt == 24).sum()} · días parciales: {((cnt > 0) & (cnt < 24)).sum()} · días sin ninguna hora: {(cnt == 0).sum()}")
print("días sin ninguna hora:", [d.strftime("%d-%b") for d in cnt.index[cnt == 0]])
print("días parciales (horas presentes):", {d.strftime("%d-%b"): int(c) for d, c in cnt[(cnt > 0) & (cnt < 24)].items()})
Y = z["Y"]
nan_h = int(np.isnan(Y).reshape(len(Y), -1).any(1).sum())
print(f"horas con algún NaN en Y: {nan_h} · en X: {int(np.isnan(z['X']).reshape(len(Y), -1).any(1).sum())}")
h = t.dt.hour.values
print(f"horas evaluadas por Kaggle (múltiplos de 3): {(h % 3 == 0).sum()} · otras: {(h % 3 != 0).sum()} · filas 00 UTC: {(h == 0).sum()}")
# contexto incompleto (t−12 … t+6): se conservan, con la hora disponible más cercana (data.shift_idx)
s = set(t)
inc = sum(any((x + pd.Timedelta(hours=L)) not in s for L in range(-12, 7)) for x in t)
print(f"horas con contexto t−12…t+6 incompleto (se conservan con la hora más cercana): {inc}")
for nombre, ini in (("corte 0", "2024-05-16"), ("corte 1", "2024-06-01"), ("corte 2", "2024-06-16"), ("ajuste final", "2024-07-01")):
    print(f"  {nombre}: horas con t < {ini}: {(t < pd.Timestamp(ini)).sum()}")
