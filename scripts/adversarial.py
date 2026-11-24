"""Validación adversarial: ¿qué tan distinto es el GFS del test (jul–ago) del de train (feb–jun)?

Un clasificador intenta distinguir horas de train y de test con descriptores sinópticos por hora.
AUC ≈ 0.5 → misma distribución; AUC ≈ 1 → cambio fuerte. Con p/(1−p) se obtienen pesos de
importancia para reponderar las horas de train más parecidas al test.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

from hackathon.data import ARTIFACTS, REPO, load
from hackathon.features import build_context

d = load()
ctx = build_context(d)
F = np.concatenate([ctx.dmeans, ctx.I.std(1), ctx.pcs, ctx.gamma[:, None] * 1000], 1)
names = [f"media_{v}" for v in "RH T U V".split()] + [f"desv_{v}" for v in "RH T U V".split()] + \
        [f"eof{i + 1}" for i in range(ctx.pcs.shape[1])] + ["gamma"]
y = d.is_test.astype(int)
oof = np.zeros(d.n)
imp = np.zeros(F.shape[1])
for trn, val in StratifiedKFold(5, shuffle=True, random_state=0).split(F, y):
    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=40,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=2)
    m.fit(F[trn], y[trn])
    oof[val] = m.predict_proba(F[val])[:, 1]
    imp += m.booster_.feature_importance("gain")
auc = roc_auc_score(y, oof)
p = np.clip(oof[: d.n_tr], 1e-3, 1 - 1e-3)
w = np.clip(p / (1 - p) * (d.n_tr / (d.n - d.n_tr)), 0.05, 20)
w = w / w.mean()
W = np.ones(d.n, np.float32)
W[: d.n_tr] = w
np.save(os.path.join(ARTIFACTS, "adversarial_weights.npy"), W)
mes = pd.Series(w, index=d.times[: d.n_tr]).groupby(lambda t: t.strftime("%Y-%m")).mean().round(3)
ess = w.sum() ** 2 / (w ** 2).sum()
top = dict(sorted(zip(names, (imp / imp.sum()).round(3).tolist()), key=lambda x: -x[1])[:6])
res = {"auc": round(float(auc), 4), "peso_medio_por_mes": mes.to_dict(), "tamano_efectivo_muestra": round(float(ess)),
       "n_train": int(d.n_tr), "variables_que_mas_distinguen": top}
print(json.dumps(res, indent=1, ensure_ascii=False))
os.makedirs(os.path.join(REPO, "experiments"), exist_ok=True)
with open(os.path.join(REPO, "experiments", "adversarial.json"), "w") as f:
    json.dump(res, f, indent=1, ensure_ascii=False)
