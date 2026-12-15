"""95% intervals obtained by inverting the exact seed-paired sign-flip test for the run-slope contrasts of the L22 effect.

The interval contains every shift delta for which the exact two-sided sign-flip test of the paired differences minus delta
gives p > 0.05, so that it is the interval dual to the primary test (the paired bootstrap intervals are not).
"""
import itertools, json
import numpy as np

S = 'results/rev1/summary'
L = json.load(open(f'{S}/long_summary.json'))
SL = L['bf16_all']['run_slopes']['ctl_disc']
KEYS = ['B-C', 'B-D', 'D-C', 'B-A', 'C-A', 'D-A', 'B-D2', 'D2-C', 'B-D3', 'D3-C']


def slopes(arm):
    return {int(k.split('_')[1]): v for k, v in SL.items() if k.split('_')[0] == arm}


def pval(d, signs, delta):
    x = d - delta
    return float(np.mean(np.abs(signs @ x) / len(x) >= abs(x.mean()) - 1e-12))


def invert(d, alpha=0.05):
    signs = np.array(list(itertools.product([1, -1], repeat=len(d))), float)
    lo_edge, hi_edge = d.min(), d.max()
    grid = np.linspace(lo_edge, hi_edge, 4001)
    ok = np.array([pval(d, signs, g) > alpha for g in grid])
    inside = grid[ok]

    def refine(a, b, accept_at_b):
        for _ in range(40):
            m = (a + b) / 2
            if (pval(d, signs, m) > alpha) == accept_at_b: b = m
            else: a = m
        return b
    i0, i1 = np.where(ok)[0][[0, -1]]
    lo = refine(grid[i0 - 1], grid[i0], True) if i0 > 0 else grid[i0]
    hi = refine(grid[i1 + 1], grid[i1], True) if i1 < len(grid) - 1 else grid[i1]
    return float(lo), float(hi), float(pval(d, signs, 0.0)), bool(ok.all() or (inside.min() <= 0 <= inside.max()))


out = {'method': 'inversion of the exact two-sided seed-paired sign-flip test (all 2^n sign assignments); interval = {delta : p(delta) > 0.05}', 'contrasts': {}}
for k in KEYS:
    a, b = k.split('-')
    xa, xb = slopes(a), slopes(b)
    common = sorted(set(xa) & set(xb))
    if len(common) < 3: continue
    d = np.array([xa[s] - xb[s] for s in common])
    lo, hi, p0, contains0 = invert(d)
    out['contrasts'][k] = {'n_pairs': len(common), 'mean_diff': round(float(d.mean()), 4), 'signflip_ci': [round(lo, 4), round(hi, 4)], 'signflip_p': round(p0, 4), 'ci_contains_zero': lo <= 0 <= hi}
json.dump(out, open(f'{S}/signflip_ci.json', 'w'), indent=1)
for k, v in out['contrasts'].items(): print(k, v)
