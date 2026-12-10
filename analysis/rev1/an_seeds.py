import json, os
import numpy as np, pandas as pd
S = 'results/rev1/summary'
A = json.load(open(f'{S}/arb_summary.json'))


def bci(x, n=3000, seed=0):
    x = np.asarray(x, float); r = np.random.default_rng(seed); b = x[r.integers(0, len(x), (n, len(x)))].mean(1)
    return [round(float(x.mean()), 4), round(float(np.percentile(b, 2.5)), 4), round(float(np.percentile(b, 97.5)), 4)]


def ratio_ci(num, den, n=3000, seed=0):
    num, den = np.asarray(num, float), np.asarray(den, float); r = np.random.default_rng(seed); i = r.integers(0, len(num), (n, len(num)))
    b = num[i].mean(1) / den[i].mean(1)
    return [round(float(num.mean() / den.mean()), 4), round(float(np.percentile(b, 2.5)), 4), round(float(np.percentile(b, 97.5)), 4)]


def from_p0_2(tag):
    d = pd.read_parquet(f'results/p0/p0_2/{tag}/graph_main.parquet')
    P = d.pivot_table(index='g', columns=['kind', 'key'], values='v')
    cf, ro = P[('base', 'conflict')], P[('base', 'ronly')]; mro = ro.mean()
    o = {'n': int(len(P)), 'block_N': bci((cf - P[('block_ko', 'L24')]) / mro), 'grp7_N': bci((cf - P[('set_ko', 'qgroup7')]) / mro),
         'others_N': bci((cf - P[('set_ko', 'all_but_grp7')]) / mro), 'k7_ko_N': bci((cf - P[('k_ko', '7')]) / mro)}
    hd = {h: float(((cf - P[('head_ko', str(h))]) / mro).mean()) for h in range(32)}
    pos = {h: v for h, v in hd.items() if v > 0}; o['grp7_share'] = round(sum(v for h, v in pos.items() if h // 4 == 7) / sum(pos.values()), 3)
    o['head_order'] = sorted([28, 29, 30, 31], key=lambda h: -hd[h])
    bp = P[('block_patch_ronly', 'matched')]
    o['grp7_patch_frac_block'] = ratio_ci(P[('set_patch_ronly', 'qgroup7')] - cf, bp - cf)
    o['grp7_patch_frac_gap'] = ratio_ci(P[('set_patch_ronly', 'qgroup7')] - cf, ro - cf)
    ba = P[('block_patch_allpos', 'matched')]; cs = P[('base', 'consistent')]
    o['k7_patch_frac_block_allpos'] = ratio_ci(P[('k_patch', '7')] - cf, ba - cf)
    o['k7_patch_frac_gap'] = ratio_ci(P[('k_patch', '7')] - cf, cs - cf)
    o['v7_patch_frac_block_allpos'] = ratio_ci(P[('v_patch', '7')] - cf, ba - cf)
    o['top_group'] = 7
    return o, P


def from_core(tag):
    c = A[tag]['core']; g = lambda d, k='7': d.get(k, d.get(int(k)))
    sh = c['group_share_of_positive_head_damage']
    return {'n': c['n'], 'block_N': c['block_N'], 'grp7_N': g(c['grp_N']), 'others_N': c['others_N'], 'k7_ko_N': g(c['k_ko_N']), 'grp7_share': g(sh),
            'head_order': [h for h in c['group_head_order']], 'grp7_patch_frac_block': g(c['grp_patch_frac_block_gain']), 'grp7_patch_frac_gap': g(c['grp_patch_frac_donor_gap']),
            'k7_patch_frac_block_allpos': g(c.get('k_patch_frac_block_allpos_gain', {}), '7'), 'k7_patch_frac_gap': g(c.get('k_patch_frac_donor_gap', {}), '7'),
            'v7_patch_frac_block_allpos': g(c.get('v_patch_frac_block_allpos_gain', {}), '7'), 'top_group': int(max(sh, key=lambda k: sh[k])),
            'Ronly_rel_damage_grp': c.get('Ronly_rel_damage_grp'), 'behavior': c['behavior']}


out = {}
for model, (t1, pre) in {'Qwen3-4B chat': ('inst_chat', 'inst_chat_s'), 'Qwen3-4B-Base raw': ('base_raw', 'base_raw_s')}.items():
    out[model] = {'seed1': from_p0_2(t1)[0]}
    for s in (2, 3):
        if f'{pre}{s}' in A and 'core' in A[f'{pre}{s}']: out[model][f'seed{s}'] = from_core(f'{pre}{s}')
    ret = {}
    for s in (1, 2, 3):
        tg = f'{pre}{s}'
        if tg in A and 'subsets' in A[tg]:
            sb = A[tg]['subsets']
            ret[f'seed{s}'] = {k: {'full_group': sb[k]['full_group_ci'], 'singles': sb[k]['singles'], 'shapley': sb[k]['shapley']} for k in sb}
    out[model]['subsets_by_seed'] = ret
    for s in (1, 2, 3):
        tg = f'{pre}{s}'
        if tg in A and 'cond' in A[tg]:
            out[model].setdefault('cond_by_seed', {})[f'seed{s}'] = {k: {'grp_dM': A[tg]['cond']['by_cond'][k]['grp_ko']['dM'], 'acc': A[tg]['cond']['by_cond'][k]['none']['acc'], 'acc_grp': A[tg]['cond']['by_cond'][k]['grp_ko']['acc']} for k in A[tg]['cond']['by_cond']}
            out[model]['cond_by_seed'][f'seed{s}']['comparison'] = A[tg]['cond']['damage_comparison']['grp_ko']
    keys = ['block_N', 'grp7_N', 'grp7_patch_frac_block', 'k7_patch_frac_block_allpos', 'k7_ko_N']
    pooled = {}
    for k in keys:
        vals = [out[model][s][k][0] for s in ('seed1', 'seed2', 'seed3') if s in out[model] and out[model][s].get(k)]
        if vals: pooled[k] = {'mean_across_seeds': round(float(np.mean(vals)), 4), 'min': round(float(min(vals)), 4), 'max': round(float(max(vals)), 4), 'n_seeds': len(vals)}
    out[model]['across_seeds'] = pooled
json.dump(out, open(f'{S}/seeds_summary.json', 'w'), indent=1)
for m in out:
    print('==', m)
    for s in ('seed1', 'seed2', 'seed3'):
        if s in out[m]: x = out[m][s]; print(s, {k: (x[k][0] if isinstance(x[k], list) and x[k] and isinstance(x[k][0], float) else x[k]) for k in ('block_N', 'grp7_N', 'others_N', 'grp7_share', 'head_order', 'grp7_patch_frac_block', 'k7_patch_frac_block_allpos', 'k7_ko_N', 'top_group')})
    print(out[m]['across_seeds'])
