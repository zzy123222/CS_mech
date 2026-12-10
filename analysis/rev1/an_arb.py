import sys, os, json, itertools, glob, math
import numpy as np, pandas as pd
R = 'results/rev1/arb'
OUT = 'results/rev1/summary'; os.makedirs(OUT, exist_ok=True)
LET = list('ABCD')
rng0 = np.random.default_rng(0)
CN = {'R-only': 'R-only', 'S-only': 'S-only', 'R+S-consistent': 'consistent', 'R+S-conflict': 'conflict', 'S-matched': 'S-matched'}


def bci(x, n=3000, seed=0):
    x = np.asarray(x, float); x = x[~np.isnan(x)]; r = np.random.default_rng(seed)
    b = x[r.integers(0, len(x), (n, len(x)))].mean(1)
    return [round(float(x.mean()), 4), round(float(np.percentile(b, 2.5)), 4), round(float(np.percentile(b, 97.5)), 4)]


def ratio_ci(num, den, n=3000, seed=0):
    num, den = np.asarray(num, float), np.asarray(den, float); r = np.random.default_rng(seed)
    idx = r.integers(0, len(num), (n, len(num)))
    b = num[idx].mean(1) / den[idx].mean(1)
    return [round(float(num.mean() / den.mean()), 4), round(float(np.percentile(b, 2.5)), 4), round(float(np.percentile(b, 97.5)), 4)]


def cond_analysis(tag):
    d = pd.read_parquet(f'{R}/{tag}/cond.parquet')
    lp = d[d.iv != 'dla'].copy()
    lp['M'] = [r[f'lp{r.rule}'] - r[f'lp{r.short}'] for _, r in lp.iterrows()]
    lp['acc'] = [float(LET[int(np.argmax([r.lpA, r.lpB, r.lpC, r.lpD]))] == r.correct) for _, r in lp.iterrows()]
    lp['rule_choice'] = [float(LET[int(np.argmax([r.lpA, r.lpB, r.lpC, r.lpD]))] == r.rule) for _, r in lp.iterrows()]
    lp['short_choice'] = [float(LET[int(np.argmax([r.lpA, r.lpB, r.lpC, r.lpD]))] == r.short) for _, r in lp.iterrows()]
    P = lp.pivot_table(index='g', columns=['cond', 'iv'], values=['M', 'acc', 'rule_choice', 'short_choice'])
    mro = P[('M', 'R-only', 'none')].mean()
    res = {'n_groups': int(len(P)), 'mean_Ronly_margin': float(mro), 'by_cond': {}}
    for c in CN:
        if ('M', c, 'none') not in P: continue
        e = {}
        base = P[('M', c, 'none')]
        for iv in ['none', 'block_ko', 'grp_ko', 'others_ko', 'k_grp_ko']:
            m = P[('M', c, iv)]
            e[iv] = {'M': bci(m), 'acc': bci(P[('acc', c, iv)]), 'p_rule': bci(P[('rule_choice', c, iv)]), 'p_short': bci(P[('short_choice', c, iv)])}
            if iv != 'none':
                e[iv]['dM'] = bci(m - base)
                e[iv]['dM_over_Ronly'] = bci((base - m) / mro)
                e[iv]['dacc'] = bci(P[('acc', c, iv)] - P[('acc', c, 'none')])
        res['by_cond'][CN[c]] = e
    comp = {}
    for iv in ['block_ko', 'grp_ko', 'k_grp_ko']:
        dmg = {CN[c]: (P[('M', c, 'none')] - P[('M', c, iv)]) for c in CN if ('M', c, 'none') in P}
        comp[iv] = {'conflict_minus_Ronly': bci(dmg['conflict'] - dmg['R-only']), 'conflict_minus_consistent': bci(dmg['conflict'] - dmg['consistent']),
                    'consistent_minus_Ronly': bci(dmg['consistent'] - dmg['R-only'])}
        for c in ('R-only', 'consistent', 'conflict'):
            own = P[('M', [k for k, v in CN.items() if v == c][0], 'none')]
            comp[iv][f'rel_damage_{c}'] = ratio_ci(dmg[c], own)
    res['damage_comparison'] = comp
    dl = d[d.iv == 'dla']
    hcols = [c for c in dl.columns if c.startswith('h') and c[1:].isdigit()]
    res['dla'] = {}
    for c in CN:
        x = dl[dl.cond == c]
        if not len(x): continue
        res['dla'][CN[c]] = {'group7_sum': bci(x[['h28', 'h29', 'h30', 'h31']].sum(1)), 'all_heads_sum': bci(x[hcols].sum(1)),
                            **{h: round(float(x[h].mean()), 3) for h in ('h28', 'h29', 'h30', 'h31')}}
    return res, P


def lens_analysis(tag):
    d = pd.read_parquet(f'{R}/{tag}/lens.parquet')
    out = {}
    for c in CN:
        x = d[d.cond == c]
        if not len(x): continue
        out[CN[c]] = {int(l): bci(v.lens_margin.values, n=1000) for l, v in x.groupby('layer')}
    return out


def attn_analysis(tag, P=None):
    a = pd.read_parquet(f'{R}/{tag}/attn.parquet')
    hcols = [c for c in a.columns if c.startswith('h') and c[1:].isdigit()]
    G7 = ['h28', 'h29', 'h30', 'h31']; OTH = [h for h in hcols if h not in G7]
    res = {'share': {}}
    for c in CN:
        x = a[a.cond == c]
        if not len(x): continue
        tab = {}
        for cat, v in x.groupby('cat'):
            tab[cat] = {'g7_mean': bci(v[G7].mean(1), n=1000), 'H29': round(float(v.h29.mean()), 4), 'H31': round(float(v.h31.mean()), 4), 'H28': round(float(v.h28.mean()), 4),
                        'H30': round(float(v.h30.mean()), 4), 'others_mean': round(float(v[OTH].mean(1).mean()), 4), 'ntok': round(float(v.ntok.mean()), 1)}
        res['share'][CN[c]] = tab
    x = a[a.cond == 'R+S-conflict'].pivot_table(index='g', columns='cat', values=G7)
    if P is not None:
        m = P[('M', 'R+S-conflict', 'none')]
        g7 = {cat: x.xs(cat, axis=1, level=1).mean(1) for cat in ('opt_rule', 'opt_short', 'cue_letter') if cat in x.columns.get_level_values(1)}
        diff = g7['opt_rule'] - g7['opt_short']
        from scipy.stats import spearmanr
        ok = m.index.intersection(diff.index)
        r1 = spearmanr(diff[ok], m[ok]); res['conflict_corr_rule_minus_short_attn_vs_margin'] = [round(float(r1.correlation), 3), float(r1.pvalue)]
        if 'cue_letter' in g7:
            r2 = spearmanr(g7['cue_letter'][ok], m[ok]); res['conflict_corr_cue_letter_attn_vs_margin'] = [round(float(r2.correlation), 3), float(r2.pvalue)]
        acc = P[('acc', 'R+S-conflict', 'none')][ok]
        res['conflict_attn_by_outcome'] = {'correct': {k: round(float(v[ok][acc == 1].mean()), 4) for k, v in g7.items()},
                                           'error': {k: round(float(v[ok][acc == 0].mean()), 4) for k, v in g7.items()}, 'n_err': int((acc == 0).sum())}
    def cat_share(cond, cat):
        z = a[(a.cond == cond) & (a.cat == cat)].set_index('g')[G7].mean(1); return z
    if (a.cond == 'R+S-consistent').any():
        for cat in ('opt_rule', 'opt_short', 'cue_letter'):
            cf, cs = cat_share('R+S-conflict', cat), cat_share('R+S-consistent', cat)
            ok = cf.index.intersection(cs.index)
            res[f'conflict_minus_consistent_{cat}'] = bci(cf[ok] - cs[ok], n=1000)
        for cat in ('opt_rule', 'opt_short'):
            cf, ro = cat_share('R+S-conflict', cat), cat_share('R-only', cat)
            ok = cf.index.intersection(ro.index)
            res[f'conflict_minus_Ronly_{cat}'] = bci(cf[ok] - ro[ok], n=1000)
    return res


def keypos_analysis(tag):
    k = pd.read_parquet(f'{R}/{tag}/keypos.parquet')
    out = {}
    ro_mean = k[(k.cond == 'R-only') & (k.kind == 'base') & (k.key == 'none')].v.mean()
    for c in ('R-only', 'R+S-consistent', 'R+S-conflict'):
        x = k[k.cond == c]
        if not len(x): continue
        base = x[(x.kind == 'base') & (x.key == 'none')].set_index('g').v
        e = {}
        for (kind, key), v in x[x.kind.isin(['k_ko_pos', 'k_ko_allbut'])].groupby(['kind', 'key']):
            v = v.set_index('g').v
            e[f'{kind}:{key}'] = bci((base[v.index] - v) / ro_mean, n=1000)
        out[CN[c]] = e
    x = k[(k.cond == 'R+S-conflict')]
    if (x.kind == 'k_patch_pos').any():
        base = x[(x.kind == 'base') & (x.key == 'none')].set_index('g').v
        don = x[(x.kind == 'base') & (x.key == 'consistent')].set_index('g').v
        allp = x[(x.kind == 'k_patch_pos') & (x.key == 'all')].set_index('g').v
        e = {}
        for key, v in x[x.kind == 'k_patch_pos'].groupby('key'):
            v = v.set_index('g').v; ok = v.index
            e[key] = {'frac_of_allpos_key_patch': ratio_ci(v[ok] - base[ok], allp[ok] - base[ok]), 'frac_of_donor_gap': ratio_ci(v[ok] - base[ok], don[ok] - base[ok])}
        out['key_patch_conflict_from_consistent'] = e
    return out


def subsets_analysis(tag):
    s = pd.read_parquet(f'{R}/{tag}/subsets.parquet')
    out = {}
    for (task, cond), x in s.groupby(['task', 'cond']):
        P = x.pivot_table(index='g', columns='subset', values='v')
        ro = s[(s.task == task) & (s.cond == 'R-only') & (s.subset == 'none')].set_index('g').v
        mro = ro.mean()
        D = {k: (P['none'] - P[k]) / mro for k in P.columns if k != 'none'}
        heads = sorted({int(h) for k in D for h in k.split('_')})
        val = lambda S: 0.0 if not S else float(D['_'.join(map(str, sorted(S)))].mean())
        sh = {}
        for h in heads:
            others = [o for o in heads if o != h]; tot = 0.0
            for k in range(len(others) + 1):
                for S in itertools.combinations(others, k):
                    w = math.factorial(k) * math.factorial(len(heads) - k - 1) / math.factorial(len(heads))
                    tot += w * (val(set(S) | {h}) - val(set(S)))
            sh[h] = round(tot, 4)
        single = {h: round(val({h}), 4) for h in heads}
        full = round(val(set(heads)), 4)
        pair = {f'{a}_{b}': round(val({a, b}) - val({a}) - val({b}), 4) for a, b in itertools.combinations(heads, 2)}
        out[f'{task}|{cond}'] = {'n': int(len(P)), 'mean_Ronly_margin': float(mro), 'singles': single, 'sum_singles': round(sum(single.values()), 4), 'full_group': full,
                                 'full_group_ci': bci(D['_'.join(map(str, heads))]), 'interaction_full_minus_sum': round(full - sum(single.values()), 4),
                                 'shapley': sh, 'pairwise_interaction': pair, 'all_subsets': {k: round(float(v.mean()), 4) for k, v in D.items()}}
    return out


def reverse_analysis(tag):
    d = pd.read_parquet(f'{R}/{tag}/reverse.parquet')
    P = d.pivot_table(index='g', columns=['kind', 'key'], values='v')
    cf, ro = P[('base', 'conflict')], P[('base', 'ronly')]
    out = {'mean_conflict': float(cf.mean()), 'mean_ronly': float(ro.mean())}
    for k in ('rev_block', 'rev_grp', 'rev_others'):
        out[f'{k}_induced_fraction_of_gap'] = ratio_ci(ro - P[(k, 'cf_into_ro')], ro - cf)
    for k in ('fwd_block', 'fwd_grp'):
        out[f'{k}_recovered_fraction_of_gap'] = ratio_ci(P[(k, 'ro_into_cf')] - cf, ro - cf)
    if ('base', 'sonly') in P:
        so = P[('base', 'sonly')]
        out['mean_sonly'] = float(so.mean())
        out['sonly_grp_into_ro_fraction_toward_sonly'] = ratio_ci(ro - P[('sonly_grp_into_ro', 'x')], ro - so)
        out['ro_grp_into_sonly_fraction_toward_ro'] = ratio_ci(P[('ro_grp_into_sonly', 'x')] - so, ro - so)
    return out


def core_analysis(tag, G=7):
    d = pd.read_parquet(f'{R}/{tag}/core.parquet')
    P = d.pivot_table(index='g', columns=['kind', 'key'], values='v')
    cf, ro = P[('base', 'conflict')], P[('base', 'ronly')]; mro = ro.mean()
    out = {'n': int(len(P)), 'mean_conflict': float(cf.mean()), 'mean_ronly': float(mro)}
    out['block_N'] = bci((cf - P[('block_ko', 'L')]) / mro)
    NKV = len([k for k in P.columns if k[0] == 'grp_ko'])
    out['grp_N'] = {int(k): bci((cf - P[('grp_ko', str(k))]) / mro) for k in range(NKV)}
    out['k_ko_N'] = {int(k): bci((cf - P[('k_ko', str(k))]) / mro) for k in range(NKV)}
    out['others_N'] = bci((cf - P[('others_ko', str(G))]) / mro)
    if ('grp_ko_ro', str(G)) in P:
        out['Ronly_rel_damage_grp'] = ratio_ci(ro - P[('grp_ko_ro', str(G))], ro)
        out['Ronly_rel_damage_block'] = ratio_ci(ro - P[('block_ko_ro', 'L')], ro)
        out['Ronly_rel_damage_others'] = ratio_ci(ro - P[('others_ko_ro', str(G))], ro)
    hk = [k for k in P.columns if k[0] == 'head_ko']
    hd = {int(k[1]): float(((cf - P[k]) / mro).mean()) for k in hk}
    out['head_N'] = hd
    pos = {h: v for h, v in hd.items() if v > 0}; GS = len(hd) // NKV
    out['group_share_of_positive_head_damage'] = {k: round(sum(v for h, v in pos.items() if h // GS == k) / max(sum(pos.values()), 1e-9), 3) for k in range(NKV)}
    gh = sorted([h for h in hd if h // GS == G], key=lambda h: -hd[h]); out['group_head_order'] = gh
    bp = P[('block_patch_ro', 'L')]
    out['block_patch_frac_donor_gap'] = ratio_ci(bp - cf, ro - cf)
    out['grp_patch_frac_block_gain'] = {int(k): ratio_ci(P[('grp_patch_ro', str(k))] - cf, bp - cf) for k in range(NKV)}
    out['grp_patch_frac_donor_gap'] = {int(k): ratio_ci(P[('grp_patch_ro', str(k))] - cf, ro - cf) for k in range(NKV)}
    out['others_patch_frac_block_gain'] = ratio_ci(P[('others_patch_ro', str(G))] - cf, bp - cf)
    if ('block_patch_allpos', 'L') in P:
        ba = P[('block_patch_allpos', 'L')]; cs = P[('base', 'consistent')]
        out['k_patch_frac_block_allpos_gain'] = {int(k): ratio_ci(P[('k_patch', str(k))] - cf, ba - cf) for k in range(NKV)}
        out['v_patch_frac_block_allpos_gain'] = {int(k): ratio_ci(P[('v_patch', str(k))] - cf, ba - cf) for k in range(NKV)}
        out['k_patch_frac_donor_gap'] = {int(k): ratio_ci(P[('k_patch', str(k))] - cf, cs - cf) for k in range(NKV)}
    b = pd.read_parquet(f'{R}/{tag}/behavior.parquet')
    out['behavior'] = {CN.get(c, c): {'acc': round(float(v.acc.mean()), 3), 'margin': round(float(v.margin.mean()), 3), 'n': int(len(v))} for c, v in b.groupby('cond')}
    return out


if __name__ == '__main__':
    tags = sys.argv[1:] or sorted(os.listdir(R))
    allres = json.load(open(f'{OUT}/arb_summary.json')) if os.path.exists(f'{OUT}/arb_summary.json') else {}
    for tag in tags:
        res = {}; P = None
        f = lambda n: os.path.exists(f'{R}/{tag}/{n}.parquet')
        try:
            if f('cond'): res['cond'], P = cond_analysis(tag)
            if f('lens'): res['lens'] = lens_analysis(tag)
            if f('attn'): res['attn'] = attn_analysis(tag, P)
            if f('keypos'): res['keypos'] = keypos_analysis(tag)
            if f('subsets'): res['subsets'] = subsets_analysis(tag)
            if f('reverse'): res['reverse'] = reverse_analysis(tag)
            if f('core'):
                meta = [json.load(open(m)) for m in glob.glob(f'{R}/{tag}/meta_*.json')]
                G = meta[0]['group'] if meta else 7
                res['core'] = core_analysis(tag, G)
        except Exception as e:
            import traceback; traceback.print_exc(); res['error'] = str(e)
        allres[tag] = res
        print('==', tag, list(res))
    json.dump(allres, open(f'{OUT}/arb_summary.json', 'w'), indent=1, default=float)
