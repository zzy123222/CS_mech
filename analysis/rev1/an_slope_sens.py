"""Sensitivity analyses for the run-slope contrasts of the L22 effect (Table 7) and CHECK rates of the re-scanned checkpoints.

Uses the same checkpoint table as an_long.py (bfloat16, original + revision pipeline, shared base-model point at step 0).
Variants: reference (steps 0-1,000), post-training steps only, revision seeds 4-12 only, leave-one-seed-out, endpoint at step 1,000,
error-side and clean-side components of the condition-specific effect, and Holm adjustment over all ten contrasts.
"""
import itertools, json, sys
import numpy as np, pandas as pd
sys.path.insert(0, 'analysis/rev1')
from an_long import load, tidy, expand_base

S = 'results/rev1/summary'
o = tidy(load('results/p0/p0_3_rescan_v2.csv', 'bf16')); n = tidy(load('results/rev1/rescan/bf16_new.csv', 'bf16'))
n = n[n.model != 'instruct_ref']
D = expand_base(pd.concat([o[o.step > 0], n[n.step > 0], o[o.step == 0]], ignore_index=True))
D['seed'] = D.seed.astype(int)
KEYS = ['B-C', 'B-D', 'D-C', 'B-A', 'C-A', 'D-A', 'B-D2', 'D2-C', 'B-D3', 'D3-C']
SEC = KEYS[1:]


def slopes(metric, steps=None, seeds=None):
    out = {}
    for (a, s), g in D.groupby(['arm', 'seed']):
        g = g.sort_values('step')
        if steps is not None: g = g[g.step.isin(steps)]
        if seeds is not None and s not in seeds: continue
        out[(a, s)] = float(np.polyfit(np.log1p(g.step.values), g[metric].values, 1)[0])
    return out


def signflip(d):
    d = np.asarray(d, float); s = np.array(list(itertools.product([1, -1], repeat=len(d))), float)
    return float(np.mean(np.abs(s @ d) / len(d) >= abs(d.mean()) - 1e-12))


def pairs(sl, k):
    a, b = k.split('-'); sa = {s: v for (x, s), v in sl.items() if x == a}; sb = {s: v for (x, s), v in sl.items() if x == b}
    c = sorted(set(sa) & set(sb)); return c, np.array([sa[s] - sb[s] for s in c])


def holm(ps):
    order = sorted(ps, key=ps.get); m, run, out = len(order), 0.0, {}
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * ps[k])); out[k] = run
    return out


L = json.load(open(f'{S}/long_summary.json'))['bf16_all']['run_slopes']['ctl_disc']
ref = slopes('ctl_disc')
maxdiff = max(abs(ref[(k.split('_')[0], int(k.split('_')[1]))] - v) for k, v in L.items())
assert maxdiff < 1e-4, maxdiff
out = {'check_reference_slopes_max_abs_diff': maxdiff, 'n_runs': len(ref), 'contrasts': {}}
post = sorted(D.step[D.step > 0].unique()); late = [s for s in range(4, 13)]
var = {'reference': slopes('ctl_disc'), 'post_training_steps_only': slopes('ctl_disc', steps=post), 'seeds_4_12': slopes('ctl_disc', seeds=late),
       'error_side_ctl_err': slopes('ctl_err'), 'clean_side_ctl_clean': slopes('ctl_clean')}
end = {(a, s): float(g[g.step == 1000].ctl_disc.iloc[0]) for (a, s), g in D.groupby(['arm', 'seed']) if (g.step == 1000).any()}
for k in KEYS:
    r = {}
    for nm, sl in var.items():
        c, d = pairs(sl, k)
        if len(c) >= 3: r[nm] = {'n_pairs': len(c), 'mean_diff': round(float(d.mean()), 5), 'n_negative': int((d < 0).sum()), 'signflip_p': signflip(d)}
    c, d = pairs(var['reference'], k)
    r['leave_one_seed_out_p_range'] = [min(signflip(np.delete(d, i)) for i in range(len(d))), max(signflip(np.delete(d, i)) for i in range(len(d)))]
    c, d = pairs(end, k); r['endpoint_1000'] = {'n_pairs': len(c), 'mean_diff_nats': round(float(d.mean()), 5), 'signflip_p': signflip(d)}
    out['contrasts'][k] = r
pref = {k: out['contrasts'][k]['reference']['signflip_p'] for k in KEYS}
out['holm_nine_secondary'] = holm({k: pref[k] for k in SEC})
out['holm_all_ten_sensitivity'] = holm(pref)
# CHECK rates of the bfloat16 checkpoints
X = D[(D.step > 0) & D.arm.isin(['B', 'C', 'D'])].assign(chk_err=lambda x: x.P_check_err, chk_clean=lambda x: 1 - x.P_cont_clean)
allc = (X.chk_err >= 1 - 1e-9) & (X.chk_clean >= 1 - 1e-9)
oth = X[~allc]
A = D[(D.arm == 'A') & (D.step == 1000)]
base = o[o.step == 0].iloc[0]
out['check_rates'] = {'n_checkpoints_BCD': int(len(X)), 'n_all_check': int(allc.sum()),
                      'others': [{'arm': r.arm, 'seed': int(r.seed), 'step': int(r.step), 'check_err': round(float(r.chk_err), 4), 'check_clean': round(float(r.chk_clean), 4), 'balanced_acc': round(float(r.balanced_acc), 4)} for _, r in oth.iterrows()],
                      'others_check_err_range': [round(float(oth.chk_err.min()), 4), round(float(oth.chk_err.max()), 4)], 'others_check_clean_range': [round(float(oth.chk_clean.min()), 4), round(float(oth.chk_clean.max()), 4)],
                      'others_balanced_acc_max': round(float(oth.balanced_acc.max()), 4),
                      'base_check_err': float(base.P_check_err), 'base_check_clean': float(1 - base.P_cont_clean),
                      'A_step1000_check_err_mean': round(float(A.P_check_err.mean()), 4), 'A_step1000_check_clean_mean': round(float((1 - A.P_cont_clean).mean()), 4)}
json.dump(out, open(f'{S}/slope_sensitivity.json', 'w'), indent=1)
print(json.dumps(out, indent=1)[:6000])
