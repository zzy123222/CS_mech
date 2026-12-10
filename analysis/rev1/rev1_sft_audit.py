import json, re, sys, os
sys.path.insert(0, '.')
import numpy as np, pandas as pd
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('Qwen/Qwen3-4B-Base')
ARMS = {'A': 'general_sft', 'B': 'correction_sft', 'C': 'sham_correction', 'D': 'wrong_repair'}
os.makedirs('results/rev1/sft_audit', exist_ok=True)
rows, ex = [], {}
pat = re.compile(r'The error is in statement \((\d+)\)\. As written, "(.+?) — (.+?)\." The corrected statement should read: "(.+?) — (.+?)\."')
for seed in range(1, 7):
    data = {a: [json.loads(l) for l in open(f'posttraining/data/sft/{f}_seed{seed}.jsonl')] for a, f in ARMS.items()}
    corr = {a: [it for it in data[a] if it['source'] != 'general_sft'] for a in 'BCD'}
    gen = {a: [it for it in data[a] if it['source'] == 'general_sft'] for a in 'ABCD'}
    same_gen = gen['B'] == gen['C'] == gen['D']
    same_user = all([x['messages'][0]['content'] for x in corr['B']] == [x['messages'][0]['content'] for x in corr[a]] for a in 'CD')
    for a in 'ABCD':
        at = [len(tok(it['messages'][1]['content'], add_special_tokens=False)['input_ids']) for it in data[a]]
        ut = [len(tok(it['messages'][0]['content'], add_special_tokens=False)['input_ids']) for it in data[a]]
        rec = {'seed': seed, 'arm': a, 'n': len(data[a]), 'n_correction': len(corr.get(a, [])), 'assistant_tokens_mean': float(np.mean(at)), 'user_tokens_mean': float(np.mean(ut)),
               'total_tokens': int(np.sum(at) + np.sum(ut)), 'general_half_identical_BCD': same_gen, 'correction_user_prompts_identical_BCD': same_user}
        if a in 'BCD':
            loc_ok, rep_ok, quote_ok, ct = 0, 0, 0, []
            for it, ib in zip(corr[a], corr['B']):
                m = pat.search(it['messages'][1]['content']); mb = pat.search(ib['messages'][1]['content'])
                ct.append(len(tok(it['messages'][1]['content'], add_special_tokens=False)['input_ids']))
                if m and mb:
                    loc_ok += m.group(1) == mb.group(1)
                    quote_ok += m.group(3) == mb.group(3)
                    rep_ok += m.group(5) == mb.group(5)
            rec.update({'corr_assistant_tokens_mean': float(np.mean(ct)), 'corr_assistant_tokens_sd': float(np.std(ct)),
                        'same_flagged_statement_as_B': loc_ok / len(corr[a]), 'same_quoted_attr_as_B': quote_ok / len(corr[a]), 'same_repair_as_B': rep_ok / len(corr[a])})
        rows.append(rec)
    if seed == 1:
        u = corr['B'][0]['messages'][0]['content']
        ex = {'user_correction': u, **{a: corr[a][0]['messages'][1]['content'] for a in 'BCD'},
              'A_example_user': gen['A'][0]['messages'][0]['content'], 'A_example_assistant': gen['A'][0]['messages'][1]['content'],
              'B_general_user': gen['B'][0]['messages'][0]['content'], 'B_general_assistant': gen['B'][0]['messages'][1]['content']}
        u2 = corr['B'][1]['messages'][0]['content']
        ex.update({'user_correction_2': u2, **{a + '_2': corr[a][1]['messages'][1]['content'] for a in 'BCD'}})
pd.DataFrame(rows).to_csv('results/rev1/sft_audit/sft_audit.csv', index=False)
json.dump(ex, open('results/rev1/sft_audit/examples_seed1.json', 'w'), ensure_ascii=False, indent=1)
print(pd.DataFrame(rows).groupby('arm').mean(numeric_only=True).round(3).T)
print(json.dumps(ex, ensure_ascii=False, indent=1)[:4000])
