import json, re, collections, os
import numpy as np
from transformers import AutoTokenizer
os.environ.setdefault('HF_HUB_OFFLINE', '1')
tok = AutoTokenizer.from_pretrained('Qwen/Qwen3-4B-Base')
D = 'posttraining/data/sft'
RX = re.compile(r'The error is in statement \((\d+)\)\. As written, "(.*)" The corrected statement should read: "(.*)"$', re.S)
SEP = re.compile(r'\s*(?:—|:)\s*')
def parse(r):
    u, a = r['messages'][0]['content'], r['messages'][1]['content']
    m = RX.match(a)
    if not m: return None
    n = len(re.findall(r'\(\d+\) ', u))
    k, quote, fix = int(m.group(1)), m.group(2), m.group(3)
    ent = SEP.split(quote, 1)[0]; attr = SEP.split(fix, 1)[1] if len(SEP.split(fix, 1)) > 1 else fix
    return dict(k=k, n=n, quote=quote, fix=fix, ent=ent, attr=attr.rstrip('.'), domain=r.get('domain'))
seeds = sorted({int(m.group(1)) for f in os.listdir(D) for m in [re.match(r'wrong_repair_seed(\d+)\.jsonl', f)] if m})
true_attr_domain = {}
rows = collections.defaultdict(list)
for s in seeds:
    for arm in ('correction_sft', 'sham_correction', 'wrong_repair', 'wrong_repair_sd', 'wrong_repair_fm'):
        if not os.path.exists(f'{D}/{arm}_seed{s}.jsonl'): continue
        for l in open(f'{D}/{arm}_seed{s}.jsonl'):
            r = json.loads(l)
            if r.get('task_family') != 'correction': continue
            p = parse(r)
            if p is None: continue
            p['seed'] = s; rows[arm].append(p)
            if arm == 'correction_sft':
                qa = SEP.split(p['quote'], 1); true_attr_domain[(qa[1] if len(qa) > 1 else p['quote']).rstrip('.')] = p['domain']
out = {'seeds': seeds}
for arm, L in rows.items():
    ks = collections.Counter((p['k'], p['n']) for p in L)
    rel = np.array([(p['k'] - 1) / max(1, p['n'] - 1) for p in L])
    fl = np.array([len(tok(p['fix'])['input_ids']) for p in L]); ql = np.array([len(tok(p['quote'])['input_ids']) for p in L])
    tgt = np.array([len(tok('The error is in statement (%d). As written, "%s" The corrected statement should read: "%s"' % (p['k'], p['quote'], p['fix']))['input_ids']) for p in L])
    same_dom = np.mean([true_attr_domain.get(p['attr']) == p['domain'] for p in L if p['attr'] in true_attr_domain])
    known = np.mean([p['attr'] in true_attr_domain for p in L])
    out[arm] = {'n': len(L), 'position_counts': {f'{k}/{n}': c for (k, n), c in sorted(ks.items())}, 'relative_position_mean': round(float(rel.mean()), 3),
                'first_statement_frac': round(float(np.mean([p['k'] == 1 for p in L])), 3), 'last_statement_frac': round(float(np.mean([p['k'] == p['n'] for p in L])), 3),
                'quote_tokens_mean_sd': [round(float(ql.mean()), 2), round(float(ql.std()), 2)], 'fix_tokens_mean_sd': [round(float(fl.mean()), 2), round(float(fl.std()), 2)],
                'target_tokens_mean_sd': [round(float(tgt.mean()), 2), round(float(tgt.std()), 2)], 'unique_targets_frac': round(len({p['fix'] for p in L}) / len(L), 3),
                'replacement_attr_in_corruption_pool_frac': round(float(known), 3), 'replacement_attr_same_domain_frac': round(float(same_dom), 3)}
    div = []
    for s_ in sorted({p['seed'] for p in L}):
        Ls = [p for p in L if p['seed'] == s_]
        full = collections.Counter((p['k'], p['quote'], p['fix']) for p in Ls); fixes = collections.Counter(p['fix'] for p in Ls)
        pr = np.array(list(full.values()), float) / len(Ls)
        div.append((len(fixes), len(full), float(-(pr * np.log2(pr)).sum()), len(Ls) / len(full)))
    dv = np.array(div)
    out[arm]['per_seed_diversity'] = {'n_seeds': len(div), 'samples_per_seed': len(L) // len(div), 'unique_repairs_mean': round(float(dv[:, 0].mean()), 1),
                                      'unique_full_targets_mean': round(float(dv[:, 1].mean()), 1), 'target_entropy_bits_mean': round(float(dv[:, 2].mean()), 2),
                                      'mean_repeats_per_target': round(float(dv[:, 3].mean()), 2)}
B, Dw = rows['correction_sft'], rows['wrong_repair']
out['B_D_same_flagged_statement_frac'] = round(float(np.mean([b['k'] == d['k'] and b['quote'] == d['quote'] for b, d in zip(B, Dw)])), 4)
out['C_flags_different_statement_frac'] = round(float(np.mean([b['k'] != c['k'] for b, c in zip(B, rows['sham_correction'])])), 4)
out['C_D_same_replacement_attr_frac'] = round(float(np.mean([c['attr'] == d['attr'] for c, d in zip(rows['sham_correction'], Dw)])), 4)
Bs = [b for b in B if b['seed'] <= 6]; D2 = rows.get('wrong_repair_sd', [])
if D2: out['B_D2_same_flagged_statement_frac'] = round(float(np.mean([b['k'] == d['k'] and b['quote'] == d['quote'] for b, d in zip(Bs, D2)])), 4)
D3 = rows.get('wrong_repair_fm', [])
if D3: out['B_D3_same_flagged_statement_frac'] = round(float(np.mean([b['k'] == d['k'] and b['quote'] == d['quote'] for b, d in zip(B, D3)])), 4)


def rank_freq(L, s_):
    return np.array(sorted(collections.Counter((p['k'], p['quote'], p['fix']) for p in L if p['seed'] == s_).values(), reverse=True), float)


def js_bits(p, q):
    n = max(len(p), len(q)); p = np.pad(p, (0, n - len(p))) / p.sum(); q = np.pad(q, (0, n - len(q))) / q.sum(); m = (p + q) / 2
    kl = lambda a: float(np.sum(a[a > 0] * np.log2(a[a > 0] / m[a > 0])))
    return (kl(p) + kl(q)) / 2


out['rank_frequency_vs_B'] = {}
for arm in ('sham_correction', 'wrong_repair', 'wrong_repair_sd', 'wrong_repair_fm'):
    L = rows.get(arm, [])
    sh = sorted({p['seed'] for p in L} & {p['seed'] for p in B})
    if not sh: continue
    res = []
    for s_ in sh:
        fb, fa = rank_freq(B, s_), rank_freq(L, s_); n = max(len(fb), len(fa))
        res.append((js_bits(fb, fa), float(np.max(np.abs(np.pad(fb, (0, n - len(fb))) - np.pad(fa, (0, n - len(fa)))))), float(np.corrcoef(np.pad(fb, (0, n - len(fb))), np.pad(fa, (0, n - len(fa))))[0, 1])))
    r = np.array(res)
    out['rank_frequency_vs_B'][arm] = {'n_seeds': len(sh), 'js_divergence_bits_mean': round(float(r[:, 0].mean()), 4), 'js_divergence_bits_max': round(float(r[:, 0].max()), 4),
                                       'max_abs_count_diff_max': round(float(r[:, 1].max()), 1), 'rank_frequency_pearson_min': round(float(r[:, 2].min()), 4)}
if D3: out['D3_assignment_unit'] = 'one fixed same-domain wrong attribute per flagged subject (domain, subject); identical across seeds'
json.dump(out, open('results/rev1/sft_audit/target_matching.json', 'w'), indent=1)
print(json.dumps(out, indent=1)[:3000])
