"""Sensitivity of the competence-reliance association in the LoRA tracking (Section 4.6) to shared samples and to the shared denominator.

(i) Disjoint groups: R-only accuracy is recomputed only on held-out test groups that were NOT used for the group-7 ablation,
    so accuracy and relative damage come from non-overlapping groups.
(ii) Absolute damage: the group-7 ablation damage on R-only prompts in nats (not divided by the R-only margin).
Both use the same cluster-aware statistics as an_lora_arb.py (run bootstrap, repeated-measures correlation, mixed model).
"""
import json, os, re
import numpy as np, pandas as pd
from scipy import stats
import statsmodels.formula.api as smf

R, S = 'results/rev1/arb', 'results/rev1/summary'
ARM = {'general_sft': 'A', 'correction_sft': 'B', 'sham_correction': 'C', 'wrong_repair': 'D'}
CACHE = {}
rows = []
for tag in sorted(os.listdir(R)):
    m = re.match(r'lora_(general_sft|correction_sft|sham_correction|wrong_repair)_seed(\d+)_at(\d+)_chat$', tag)
    if not m or not os.path.exists(f'{R}/{tag}/core.parquet'): continue
    meta = json.load(open(f'{R}/{tag}/meta_core.json'))
    if meta['data'] not in CACHE: CACHE[meta['data']] = pd.read_parquet(meta['data'])
    g_df = CACHE[meta['data']]
    b = pd.read_parquet(f'{R}/{tag}/behavior.parquet'); bro = b[b.cond == 'R-only'].reset_index(drop=True)
    gid = g_df[(g_df.split == 'test_ood') & (g_df.condition == 'R-only')].head(len(bro)).group_id.values
    assert len(gid) == len(bro)
    P = pd.read_parquet(f'{R}/{tag}/core.parquet').pivot_table(index='g', columns=['kind', 'key'], values='v')
    ro, ko = P[('base', 'ronly')], P[('grp_ko_ro', '7')]
    core_ids = set(P.index)
    dis = ~pd.Series(gid).isin(core_ids).values
    rows.append({'tag': tag, 'arm': ARM[m.group(1)], 'seed': int(m.group(2)), 'step': int(m.group(3)), 'n_core_groups': len(core_ids),
                 'n_beh': len(bro), 'n_beh_disjoint': int(dis.sum()), 'n_beh_overlap': int((~dis).sum()),
                 'acc_Ronly_all': float(bro.acc.mean()), 'acc_Ronly_disjoint': float(bro.acc[dis].mean()),
                 'rel_damage_grp7': float((ro - ko).mean() / ro.mean()), 'abs_damage_grp7_nats': float((ro - ko).mean())})
D = pd.DataFrame(rows)
D['run'] = D.arm + D.seed.astype(str)


def cluster(x, a, y, n=4000):
    x = x[[a, y, 'run', 'arm', 'step']].dropna().copy(); runs = x.run.unique(); rng = np.random.default_rng(0)
    obs = stats.spearmanr(x[a], x[y]).correlation; bs = []
    for _ in range(n):
        xb = pd.concat([x[x.run == r] for r in rng.choice(runs, len(runs))]); bs.append(stats.spearmanr(xb[a], xb[y]).correlation)
    xc = x.copy()
    for k in (a, y): xc[k] = xc[k] - xc.groupby('run')[k].transform('mean')
    rm = stats.pearsonr(xc[a], xc[y]); dof = len(xc) - len(runs) - 1
    t = rm.statistic * np.sqrt(dof / (1 - rm.statistic ** 2)); p = float(2 * stats.t.sf(abs(t), dof))
    md = smf.mixedlm(f'{y} ~ {a} + C(step) + C(arm)', x, groups=x['run']).fit(reml=True)
    return {'n_checkpoints': int(len(x)), 'n_runs': int(len(runs)), 'spearman': round(float(obs), 3),
            'run_bootstrap_ci': [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)],
            'rmcorr_r': round(float(rm.statistic), 3), 'rmcorr_p': p, 'mixed_coef': round(float(md.params[a]), 3),
            'mixed_ci': [round(float(c), 3) for c in md.conf_int().loc[a].tolist()], 'mixed_p': float(md.pvalues[a])}


T = pd.read_csv(f'{S}/lora_arb_table.csv')
T = T[(T.fmt == 'chat') & (T.step > 0) & T.arm.isin(list('ABCD'))]
chk = D.merge(T[['tag', 'acc_Ronly', 'Ronly_rel_damage_grp7']], on='tag')
out = {'n_checkpoints': int(len(D)), 'n_beh_per_checkpoint': sorted(D.n_beh.unique().tolist()), 'n_core_groups': sorted(D.n_core_groups.unique().tolist()),
       'n_beh_disjoint': sorted(D.n_beh_disjoint.unique().tolist()),
       'check_matches_tracking_table': bool(np.allclose(chk.acc_Ronly_all, chk.acc_Ronly, atol=1e-3) and np.allclose(chk.rel_damage_grp7, chk.Ronly_rel_damage_grp7, atol=1e-3)) and len(chk) == len(D),
       'reference_same_groups': cluster(D, 'acc_Ronly_all', 'rel_damage_grp7'),
       'disjoint_groups': cluster(D, 'acc_Ronly_disjoint', 'rel_damage_grp7'),
       'absolute_damage': cluster(D, 'acc_Ronly_all', 'abs_damage_grp7_nats')}
D.to_csv(f'{S}/lora_split_sensitivity.csv', index=False)
json.dump(out, open(f'{S}/lora_split_sensitivity.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
