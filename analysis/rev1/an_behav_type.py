"""Error-versus-clean AUC of the behavioral margin C by error type (Table 5), on the same 600 pairs and with the same pair bootstrap as the probes."""
import json
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

R = 'results/rev1/probe_ctrl/inst'
meta = pd.read_parquet(f'{R}/meta.parquet')
x = meta[(meta.tpl == 'orig') & (meta.pos == 'main') & meta['var'].isin(['error', 'clean'])]


def boot_auc(e, c, n=3000, seed=0):
    e, c = np.asarray(e, float), np.asarray(c, float); r = np.random.default_rng(seed)
    y = np.r_[np.ones(len(e)), np.zeros(len(c))]; a = roc_auc_score(y, np.r_[e, c]); bs = []
    for _ in range(n):
        i = r.integers(0, len(e), len(e)); bs.append(roc_auc_score(y, np.r_[e[i], c[i]]))
    return [round(float(a), 3), round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]


out = {}
for nm, g in [('all', x)] + [(t, x[x.error_type == t]) for t in ('offset', 'sign', 'carry')]:
    e = g[g['var'] == 'error'].sort_values('pair'); c = g[g['var'] == 'clean'].sort_values('pair')
    assert (e.pair.values == c.pair.values).all()
    out[nm] = {'n_pairs': int(len(e)), 'auc': boot_auc(e.C.values, c.C.values)}
json.dump(out, open('results/rev1/summary/behavior_C_bytype.json', 'w'), indent=1)
print(out)
