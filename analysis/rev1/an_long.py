import os, json, itertools, sys
import numpy as np, pandas as pd
from scipy import stats
OUT = 'results/rev1/summary'; os.makedirs(OUT, exist_ok=True)
ARM = {'general_sft': 'A', 'correction_sft': 'B', 'sham_correction': 'C', 'wrong_repair': 'D', 'wrong_repair_sd': 'D2', 'wrong_repair_fm': 'D3', 'grad25': 'G25', 'grad50': 'G50', 'grad75': 'G75'}
METRICS = ['ctl_disc', 'monE_disc', 'monE_disc_norm', 'monE_frac_gap', 'AUC', 'probe_auc_L22mlp', 'probe_auc_L24attn', 'probe_auc_L20', 'probe_auc_L25attn', 'balanced_acc', 'op_slope_error', 'op_slope_clean', 'mon_disc', 'ctlE_disc']


def load(csv, proto):
    if os.path.isdir(csv.replace('.csv', '')):
        import glob
        fs = sorted(glob.glob(csv.replace('.csv', '') + '/*.csv')) + ([csv] if os.path.exists(csv) else [])
        fs = [f for f in fs if os.path.getsize(f) > 0]
        if not fs: return None
        d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True).drop_duplicates('model')
    else:
        d = pd.read_csv(csv)
    if 'probe_lr_auc_L22mlp' in d.columns and 'probe_auc_L22mlp' not in d.columns:
        for k in ('L20', 'L22mlp', 'L24attn', 'L25attn'): d[f'probe_auc_{k}'] = d[f'probe_lr_auc_{k}']
    d['proto'] = proto
    if 'E_err' in d and 'monE_disc' in d:
        d['monE_frac_gap'] = -d['monE_disc'] / (d['E_err'] - d['E_clean'])
    return d


def tidy(d):
    d = d.copy()
    d['step'] = d.model.str.extract(r'@(\d+)')[0].astype(float)
    d['arm'] = d.model.str.extract(r'^(general_sft|correction_sft|sham_correction|wrong_repair_sd|wrong_repair_fm|wrong_repair|grad25|grad50|grad75)')[0].map(ARM)
    d['seed'] = d.model.str.extract(r'seed(\d+)')[0].astype(float)
    return d


def expand_base(d):
    base = d[(d.step == 0)]
    runs = d[d.step > 0][['arm', 'seed']].drop_duplicates()
    rows = []
    if len(base):
        b = base.iloc[0]
        for _, r in runs.iterrows():
            x = b.copy(); x['arm'], x['seed'], x['step'] = r.arm, r.seed, 0; rows.append(x)
    return pd.concat([d[d.step > 0], pd.DataFrame(rows)], ignore_index=True)


def slopes(D, k, steps=None):
    out = {}
    for (arm, s), g in D.groupby(['arm', 'seed']):
        g = g.sort_values('step')
        if steps is not None: g = g[g.step.isin(steps)]
        if g[k].isna().any() or len(g) < 3: continue
        out[(arm, int(s))] = float(np.polyfit(np.log1p(g.step.values), g[k].values, 1)[0])
    return out


def contrast(sl, a, b, n=4000, seed=0):
    xa = {s: v for (arm, s), v in sl.items() if arm == a}; xb = {s: v for (arm, s), v in sl.items() if arm == b}
    if not xa or not xb: return None
    va, vb = np.array(list(xa.values())), np.array(list(xb.values()))
    r = np.random.default_rng(seed)
    bs = [r.choice(va, len(va)).mean() - r.choice(vb, len(vb)).mean() for _ in range(n)]
    pool = np.r_[va, vb]; obs = va.mean() - vb.mean(); na = len(va)
    from math import comb as _comb
    if _comb(len(pool), na) <= 20000:
        idx = np.array(list(itertools.combinations(range(len(pool)), na))); method = 'exact'
    else:
        idx = np.argsort(r.random((200000, len(pool))), axis=1)[:, :na]; method = 'monte_carlo'
    m = np.zeros((len(idx), len(pool)), bool); np.put_along_axis(m, idx, True, axis=1)
    ma = (m * pool).sum(1) / na; mb = ((~m) * pool).sum(1) / (len(pool) - na)
    tot = len(idx); cnt = int((np.abs(ma - mb) >= abs(obs) - 1e-12).sum())
    pval = cnt / tot if method == 'exact' else (cnt + 1) / (tot + 1)
    res = {'diff': round(float(obs), 4), 'boot_ci': [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)],
           'perm_p_two_sided': (round(pval, 4) if pval >= 1e-4 else float(f'{pval:.3g}')), 'n_perm': tot, 'perm_count': cnt, 'perm_method': method, 'welch_p': round(float(stats.ttest_ind(va, vb, equal_var=False).pvalue), 4), 'n': [len(va), len(vb)]}
    common = sorted(set(xa) & set(xb))
    if len(common) >= 3:
        dd = np.array([xa[s] - xb[s] for s in common])
        flips = [np.mean(dd * np.array(sg)) for sg in itertools.product([1, -1], repeat=len(dd))]
        pb = [dd[r.integers(0, len(dd), len(dd))].mean() for _ in range(n)]
        res['paired'] = {'seeds': common, 'mean_diff': round(float(dd.mean()), 4), 'signflip_p': round(float(np.mean(np.abs(flips) >= abs(dd.mean()) - 1e-12)), 4),
                         'paired_boot_ci': [round(float(np.percentile(pb, 2.5)), 4), round(float(np.percentile(pb, 97.5)), 4)], 'n_sign_assignments': 2 ** len(dd),
                         'paired_t_p': round(float(stats.ttest_1samp(dd, 0).pvalue), 4), 'n_positive': int((dd > 0).sum()), 'n_negative': int((dd < 0).sum())}
    return res


def summarize(D, label, arms, steps=None):
    res = {'n_checkpoints': int((D.step > 0).sum())}
    res['run_slopes'] = {}; res['contrasts'] = {}
    for k in METRICS:
        if k not in D.columns: continue
        sl = slopes(D, k, steps)
        res['run_slopes'][k] = {f'{a}_{s}': round(v, 5) for (a, s), v in sorted(sl.items())}
        res['contrasts'][k] = {f'{a}-{b}': contrast(sl, a, b) for a, b in itertools.permutations(arms, 2) if a < b or (a, b) in (('B', 'A'), ('C', 'A'), ('D', 'A'), ('B', 'C'), ('B', 'D'), ('D', 'C'), ('D2', 'C'), ('D2', 'A'), ('D3', 'C'), ('D3', 'A'))}
    res['endpoint_1000'] = {}
    for k in METRICS:
        if k not in D.columns: continue
        res['endpoint_1000'][k] = {a: [round(float(x), 4) for x in g.sort_values('seed')[k].values] for a, g in D[D.step == 1000].groupby('arm')}
    res['arm_step_mean'] = {}
    for k in METRICS:
        if k not in D.columns: continue
        g = D.groupby(['arm', 'step'])[k].agg(['mean', 'min', 'max', 'count']).reset_index()
        res['arm_step_mean'][k] = {f'{r.arm}@{int(r.step)}': [round(r['mean'], 4), round(r['min'], 4), round(r['max'], 4), int(r['count'])] for _, r in g.iterrows()}
    return res


if __name__ == '__main__':
    R = 'results/rev1/rescan'
    out = {}
    srcs = {'bf16_orig': ('results/p0/p0_3_rescan_v2.csv', 'bf16'), 'bf16_new': (f'{R}/bf16_new.csv', 'bf16'), 'fp32_orig': (f'{R}/fp32_orig.csv', 'fp32'),
            'fp32_new': (f'{R}/fp32_new.csv', 'fp32'), 'bf16_grad': (f'{R}/bf16_grad.csv', 'bf16')}
    T = {k: load(*v) for k, v in srcs.items() if os.path.exists(v[0]) or os.path.isdir(v[0].replace('.csv', ''))}
    T = {k: tidy(v) for k, v in T.items() if v is not None}
    refs = {k: v[v.model == 'instruct_ref'].iloc[0][[m for m in METRICS if m in v.columns]].to_dict() for k, v in T.items() if (v.model == 'instruct_ref').any()}
    out['instruct_ref'] = refs
    if 'bf16_orig' in T:
        D0 = T['bf16_orig'].copy(); D0 = D0[D0.model != 'instruct_ref']
        base_tag = D0[D0.step == 0]
        D0.loc[D0.step == 0, ['arm', 'seed']] = np.nan
        out['bf16_orig'] = summarize(expand_base(D0), 'bf16_orig', ['A', 'B', 'C'])
    if 'bf16_orig' in T and 'bf16_new' in T:
        Dn = T['bf16_new'][T['bf16_new'].model != 'instruct_ref']
        b0 = T['bf16_orig'][T['bf16_orig'].step == 0]
        Dall = pd.concat([T['bf16_orig'][(T['bf16_orig'].step > 0)], Dn[Dn.step > 0], b0], ignore_index=True)
        out['bf16_all'] = summarize(expand_base(Dall), 'bf16_all', ['A', 'B', 'C', 'D', 'D2', 'D3'])
        E = Dn[Dn.step.isin([50, 200, 1000])].copy()
        E['E_gap'] = E['E_err'] - E['E_clean']; E['E_gap_sd'] = E['E_gap'] / E['E_sd_probe']
        b0n = Dn[Dn.step == 0]
        esc = {}
        for k in ('E_gap', 'E_sd_probe', 'E_gap_sd', 'resid_norm_L35', 'resid_norm_L20', 'monE_disc', 'monE_disc_norm', 'monE_frac_gap'):
            g = E.groupby(['arm', 'step'])[k].agg(['mean', 'min', 'max', 'count']).reset_index()
            esc[k] = {f'{r.arm}@{int(r.step)}': [round(r['mean'], 4), round(r['min'], 4), round(r['max'], 4), int(r['count'])] for _, r in g.iterrows()}
            if len(b0n):
                bb = b0n.iloc[0].copy(); bb['E_gap'] = bb['E_err'] - bb['E_clean']; bb['E_gap_sd'] = bb['E_gap'] / bb['E_sd_probe']
                esc[k]['base@0'] = round(float(bb[k]), 4)
        esc['runs_per_arm'] = {a: int(g.seed.nunique()) for a, g in E.groupby('arm')}
        out['escale_bf16_new'] = esc
    if 'fp32_orig' in T:
        F = pd.concat([T[k] for k in ('fp32_orig', 'fp32_new') if k in T], ignore_index=True)
        F = F[F.model != 'instruct_ref'].drop_duplicates('model')
        out['fp32_all'] = summarize(expand_base(F), 'fp32_all', ['A', 'B', 'C', 'D'])
        if 'bf16_orig' in T:
            m = T['bf16_orig'].merge(T['fp32_orig'], on='model', suffixes=('_bf', '_fp'))
            m = m[(m.model != 'instruct_ref') & (m.step_bf > 0)]
            agr = {}
            for k in ('ctl_disc', 'monE_disc', 'AUC', 'ctl_err', 'probe_auc_L22mlp', 'probe_auc_L24attn'):
                if f'{k}_bf' in m and f'{k}_fp' in m:
                    a, b = m[f'{k}_bf'].astype(float), m[f'{k}_fp'].astype(float)
                    agr[k] = {'pearson_r': round(float(np.corrcoef(a, b)[0, 1]), 4), 'mean_abs_diff': round(float((a - b).abs().mean()), 4), 'mean_bf': round(float(a.mean()), 4), 'mean_fp': round(float(b.mean()), 4), 'n': int(len(m))}
            out['bf16_vs_fp32_agreement'] = agr
    if 'bf16_grad' in T and 'bf16_orig' in T:
        G = pd.concat([T['bf16_grad'][T['bf16_grad'].step > 0], T['bf16_orig'][T['bf16_orig'].arm.isin(['B', 'C']) & (T['bf16_orig'].step > 0)], T['bf16_orig'][T['bf16_orig'].step == 0]], ignore_index=True)
        if 'bf16_new' in T: G = pd.concat([G, T['bf16_new'][T['bf16_new'].arm.isin(['B', 'C']) & (T['bf16_new'].step > 0)]], ignore_index=True)
        G = expand_base(G)
        steps = [0, 100, 200, 500, 1000]
        frac = {'C': 0.0, 'G25': 0.25, 'G50': 0.5, 'G75': 0.75, 'B': 1.0}
        dr = {}
        for k in ('ctl_disc', 'AUC', 'probe_auc_L22mlp', 'monE_disc'):
            sl = slopes(G[G.arm.isin(frac)], k, steps)
            x = np.array([frac[a] for (a, s) in sl]); y = np.array(list(sl.values()))
            seeds = np.array([s for (a, s) in sl])
            lr = stats.linregress(x, y); rho = stats.spearmanr(x, y)
            r = np.random.default_rng(0); bs = []
            for _ in range(4000):
                ii = r.integers(0, len(x), len(x)); bs.append(np.polyfit(x[ii], y[ii], 1)[0] if len(set(x[ii])) > 1 else np.nan)
            dr[k] = {'slope_vs_fraction': round(float(lr.slope), 5), 'boot_ci': [round(float(np.nanpercentile(bs, 2.5)), 5), round(float(np.nanpercentile(bs, 97.5)), 5)],
                     'p_linregress': round(float(lr.pvalue), 5), 'spearman': [round(float(rho.correlation), 3), round(float(rho.pvalue), 5)],
                     'per_run': {f'{a}_{s}': round(v, 5) for (a, s), v in sorted(sl.items())}, 'arm_mean': {a: round(float(np.mean([v for (aa, s), v in sl.items() if aa == a])), 5) for a in frac}}
            end = G[(G.step == 1000) & G.arm.isin(frac)]
            dr[k]['endpoint_1000_mean'] = {a: round(float(end[end.arm == a][k].mean()), 4) for a in frac}
        out['dose_response'] = dr
    json.dump(out, open(f'{OUT}/long_summary.json', 'w'), indent=1, default=float)
    print({k: list(v) if isinstance(v, dict) else v for k, v in out.items()})
