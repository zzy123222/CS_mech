import sys, json, os
import numpy as np, pandas as pd
R = 'results/rev1/arb'; OUT = 'results/rev1/summary'
res = json.load(open(f'{OUT}/scan_summary.json')) if os.path.exists(f'{OUT}/scan_summary.json') else {}
for tag in sys.argv[1:]:
    d = pd.read_parquet(f'{R}/{tag}/scan.parquet')
    b = d[d.layer == -1].pivot_table(index='g', columns='key', values='v')
    cf, ro = b['conflict'], b['ronly']
    out = {'n': int(len(b)), 'mean_conflict': float(cf.mean()), 'mean_ronly': float(ro.mean()), 'layers': {}}
    for l, x in d[d.layer >= 0].groupby('layer'):
        p = x.pivot_table(index='g', columns='kind', values='v')
        out['layers'][int(l)] = {'attn_ko_N': round(float((cf - p['attn_ko']).mean() / ro.mean()), 4),
                                 'attn_patch_rec': round(float((p['attn_patch_ro'] - cf).mean() / (ro - cf).mean()), 4),
                                 'resid_patch_rec': round(float((p['resid_patch_ro'] - cf).mean() / (ro - cf).mean()), 4)}
    L = out['layers']
    out['top_attn_ko'] = sorted(L, key=lambda l: -L[l]['attn_ko_N'])[:5]
    out['top_attn_patch'] = sorted(L, key=lambda l: -L[l]['attn_patch_rec'])[:5]
    res[tag] = out
    print('==', tag, 'n', out['n'], 'cf', round(out['mean_conflict'], 2), 'ro', round(out['mean_ronly'], 2))
    for l, v in L.items(): print(l, v)
    print('top ko', [(l, L[l]['attn_ko_N']) for l in out['top_attn_ko']], 'top patch', [(l, L[l]['attn_patch_rec']) for l in out['top_attn_patch']])
json.dump(res, open(f'{OUT}/scan_summary.json', 'w'), indent=1)
