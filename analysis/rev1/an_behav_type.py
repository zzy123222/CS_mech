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
# Same-sample comparison on the predefined in-range value-matched pairs (Table 5): the same error trajectories E are compared
# with their original correct trajectories O and with their value-matched correct trajectories V; pairs are resampled jointly.
info = json.load(open(f'{R}/meta.json'))
df = pd.read_parquet('data/generated/p2_errors.parquet').iloc[info['start']:info['start'] + info['n']].reset_index(drop=True)
def inrange(p):
    r = df.iloc[int(p)]; ev = json.loads(r.error_values_json); j = int(r.error_step) - 1
    return 2 <= abs(ev[j + 1] - ev[j]) <= 9
main = meta[(meta.tpl == 'orig') & (meta.pos == 'main')]
vm = main[main['var'] == 'vmatch']
ids = sorted(p for p in vm.pair.unique() if inrange(p))
g = lambda v: main[main['var'] == v].set_index('pair').loc[ids]
E, O, V = g('error'), g('clean'), vm.set_index('pair').loc[ids]
assert len(ids) == 168 and (E.error_type.values == V.error_type.values).all()
def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float(((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()))
e, o, v = E.C.values, O.C.values, V.C.values
r = np.random.default_rng(0); bs = []
for _ in range(5000):
    i = r.integers(0, len(ids), len(ids)); a1, a2 = auc(e[i], o[i]), auc(e[i], v[i]); bs.append((a1, a2, a1 - a2))
bs = np.array(bs); ci = lambda k: [round(float(np.percentile(bs[:, k], 2.5)), 3), round(float(np.percentile(bs[:, k], 97.5)), 3)]
a_eo, a_ev = auc(e, o), auc(e, v)
out['inrange_same_sample'] = {'n_pairs': len(ids), 'n_by_type': E.error_type.value_counts().to_dict(),
                              'auc_error_vs_original_clean': [round(a_eo, 3)] + ci(0), 'auc_error_vs_value_matched': [round(a_ev, 3)] + ci(1),
                              'difference': [round(a_eo - a_ev, 3)] + ci(2), 'bootstrap': '5,000 joint resamples of the 168 pair IDs (same indices for both AUCs); ties count 0.5'}
json.dump(out, open('results/rev1/summary/behavior_C_bytype.json', 'w'), indent=1)
print(out)
