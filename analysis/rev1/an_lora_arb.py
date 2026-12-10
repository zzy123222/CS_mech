import json, re, os
import numpy as np, pandas as pd
S = 'results/rev1/summary'
A = json.load(open(f'{S}/arb_summary.json'))
ARM = {'general_sft': 'A', 'correction_sft': 'B', 'sham_correction': 'C', 'wrong_repair': 'D'}
rows = []
for tag, v in A.items():
    if not tag.startswith('lora_') or 'core' not in v: continue
    c = v['core']
    m = re.match(r'lora_(base|inst)_(?:at0_)?(chat|raw)$', tag)
    if m:
        arm, seed, step, fmt = ('base' if m.group(1) == 'base' else 'Qwen3-4B'), 0, 0, m.group(2)
    else:
        m = re.match(r'lora_(general_sft|correction_sft|sham_correction|wrong_repair)_seed(\d+)_at(\d+)_(chat|raw)', tag)
        if not m: continue
        arm, seed, step, fmt = ARM[m.group(1)], int(m.group(2)), int(m.group(3)), m.group(4)
    b = c['behavior']
    r = {'tag': tag, 'arm': arm, 'seed': seed, 'step': step, 'fmt': fmt,
         'acc_Ronly': b.get('R-only', {}).get('acc'), 'acc_conflict': b.get('conflict', {}).get('acc'), 'acc_consistent': b.get('consistent', {}).get('acc'),
         'acc_Sonly': b.get('S-only', {}).get('acc'), 'mean_Ronly_margin': c['mean_ronly'], 'mean_conflict_margin': c['mean_conflict'],
         'block_N': c['block_N'][0], 'grp7_N': c['grp_N']['7'][0] if isinstance(list(c['grp_N'].keys())[0], str) else c['grp_N'][7][0],
         'others_N': c['others_N'][0], 'grp7_share': c['group_share_of_positive_head_damage'].get('7', c['group_share_of_positive_head_damage'].get(7)),
         'grp7_patch_frac_block': (c['grp_patch_frac_block_gain'].get('7') or c['grp_patch_frac_block_gain'].get(7))[0],
         'block_patch_frac_gap': c['block_patch_frac_donor_gap'][0],
         'k7_patch_frac_block_allpos': (c.get('k_patch_frac_block_allpos_gain', {}).get('7') or [np.nan])[0],
         'Ronly_rel_damage_grp7': c.get('Ronly_rel_damage_grp', [np.nan])[0], 'Ronly_rel_damage_block': c.get('Ronly_rel_damage_block', [np.nan])[0],
         'top_group': max(c['group_share_of_positive_head_damage'], key=lambda k: c['group_share_of_positive_head_damage'][k]),
         'head_order': c['group_head_order']}
    hn = c['head_N']; r.update({f'H{h}': hn.get(str(h), hn.get(h)) for h in (28, 29, 30, 31)})
    rows.append(r)
D = pd.DataFrame(rows).sort_values(['fmt', 'arm', 'seed', 'step'])
D.to_csv(f'{S}/lora_arb_table.csv', index=False)
num = ['acc_Ronly', 'acc_conflict', 'acc_consistent', 'mean_Ronly_margin', 'block_N', 'grp7_N', 'others_N', 'grp7_share', 'grp7_patch_frac_block', 'k7_patch_frac_block_allpos', 'Ronly_rel_damage_grp7', 'Ronly_rel_damage_block']
agg = D.groupby(['fmt', 'arm', 'step'])[num].agg(['mean', 'min', 'max']).round(3)
agg.to_csv(f'{S}/lora_arb_agg.csv')
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
print(D.groupby(['fmt', 'arm', 'step'])[num].mean().round(3))
from scipy import stats
ch = D[(D.fmt == 'chat') & (D.step > 0)]
out = {'n_checkpoints_chat': int(len(ch))}
for k in ('grp7_N', 'block_N', 'Ronly_rel_damage_grp7', 'grp7_share', 'grp7_patch_frac_block'):
    x = ch[['acc_Ronly', k]].dropna()
    if len(x) > 4:
        rho = stats.spearmanr(x.acc_Ronly, x[k]); out[f'spearman_accRonly_vs_{k}'] = [round(float(rho.correlation), 3), float(rho.pvalue)]
comp = ch[(ch.acc_Ronly >= 0.6)]
out['competent_checkpoints'] = {'n': int(len(comp)), 'grp7_N_mean': float(comp.grp7_N.mean()) if len(comp) else None,
                                'Ronly_rel_damage_grp7_mean': float(comp.Ronly_rel_damage_grp7.mean()) if len(comp) else None,
                                'grp7_share_mean': float(comp.grp7_share.mean()) if len(comp) else None}
json.dump(out, open(f'{S}/lora_arb_summary.json', 'w'), indent=1)
print(out)
