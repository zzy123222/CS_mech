import json, os, sys
import numpy as np, pandas as pd
R = 'results/rev1/arb'; OUT = 'results/rev1/summary'
LET = list('ABCD')


def load(tag):
    d = pd.read_parquet(f'{R}/{tag}/cond.parquet'); d = d[d.iv != 'dla'].copy()
    d['M'] = [r[f'lp{r.rule}'] - r[f'lp{r.short}'] for _, r in d.iterrows()]
    d['pred'] = [LET[int(np.argmax([r.lpA, r.lpB, r.lpC, r.lpD]))] for _, r in d.iterrows()]
    d['acc'] = (d.pred == d.correct).astype(float)
    return d


def bci(x, n=3000, seed=0):
    x = np.asarray(x, float); r = np.random.default_rng(seed); b = x[r.integers(0, len(x), (n, len(x)))].mean(1)
    return [round(float(x.mean()), 4), round(float(np.percentile(b, 2.5)), 4), round(float(np.percentile(b, 97.5)), 4)]


def ratio_ci(num, den, n=3000, seed=0):
    num, den = np.asarray(num, float), np.asarray(den, float); r = np.random.default_rng(seed); i = r.integers(0, len(num), (n, len(num)))
    b = num[i].mean(1) / den[i].mean(1)
    return [round(float(num.mean() / den.mean()), 4), round(float(np.percentile(b, 2.5)), 4), round(float(np.percentile(b, 97.5)), 4)]


def metrics(d, groups, iv):
    out = {}
    P = d.pivot_table(index='g', columns=['cond', 'iv'], values=['M', 'acc']).loc[groups]
    ro0, cf0 = P[('M', 'R-only', 'none')], P[('M', 'R+S-conflict', 'none')]
    ro1, cf1 = P[('M', 'R-only', iv)], P[('M', 'R+S-conflict', iv)]
    out['N_conflict_ratio_of_means'] = ratio_ci(cf0 - cf1, ro0)
    out['N_Ronly_ratio_of_means'] = ratio_ci(ro0 - ro1, ro0)
    out['Ronly_margin_retained_median_ratio'] = round(float(np.median(ro1 / ro0)), 4)
    out['acc_Ronly'] = [bci(P[('acc', 'R-only', 'none')]), bci(P[('acc', 'R-only', iv)])]
    out['acc_conflict'] = [bci(P[('acc', 'R+S-conflict', 'none')]), bci(P[('acc', 'R+S-conflict', iv)])]
    okc = P[('acc', 'R+S-conflict', 'none')] == 1
    out['conflict_flip_rate_among_correct'] = bci(1 - P[('acc', 'R+S-conflict', iv)][okc]) if okc.sum() else None
    okr = P[('acc', 'R-only', 'none')] == 1
    out['Ronly_flip_rate_among_correct'] = bci(1 - P[('acc', 'R-only', iv)][okr]) if okr.sum() else None
    out['n'] = int(len(groups)); out['n_conflict_correct'] = int(okc.sum())
    return out


A, B = sys.argv[1:3] if len(sys.argv) > 2 else ('inst_chat_s1', 'base_raw_s1')
da, db = load(A), load(B)
acc = lambda d, c: d[(d.iv == 'none') & (d.cond == c)].set_index('g').acc
common = sorted(set(acc(da, 'R-only').index) & set(acc(db, 'R-only').index))
both_ro = [g for g in common if acc(da, 'R-only')[g] == 1 and acc(db, 'R-only')[g] == 1]
both_ro_cf = [g for g in both_ro if acc(da, 'R+S-conflict')[g] == 1 and acc(db, 'R+S-conflict')[g] == 1]
res = {'models': [A, B], 'n_common': len(common), 'n_both_Ronly_correct': len(both_ro), 'n_both_Ronly_and_conflict_correct': len(both_ro_cf)}
for name, gs in (('all', common), ('both_Ronly_correct', both_ro), ('both_Ronly_conflict_correct', both_ro_cf)):
    res[name] = {}
    for iv in ('grp_ko', 'block_ko', 'k_grp_ko'):
        res[name][iv] = {A: metrics(da, gs, iv), B: metrics(db, gs, iv)}
json.dump(res, open(f'{OUT}/match_{A}_vs_{B}.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in res.items() if k.startswith('n')}, indent=0))
for name in ('all', 'both_Ronly_correct', 'both_Ronly_conflict_correct'):
    for m in (A, B):
        x = res[name]['grp_ko'][m]
        print(name, m, 'N_cf', x['N_conflict_ratio_of_means'], 'N_ro', x['N_Ronly_ratio_of_means'], 'flip_cf', x['conflict_flip_rate_among_correct'], 'flip_ro', x['Ronly_flip_rate_among_correct'], 'acc_cf', x['acc_conflict'])
