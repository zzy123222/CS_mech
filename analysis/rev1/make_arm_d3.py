import argparse, hashlib, json, random, sys
from pathlib import Path
sys.path.insert(0, 'posttraining/data')
from make_sft_arms import DOMAINS, correction_entry, general_sample, domain_cycle


def rebuild(seed, n_mixed=2000, n_corr=2000):
    rng_g = random.Random(seed * 1000 + 2)
    shared, dc2 = [], domain_cycle(rng_g)
    for i in range(n_mixed):
        d = next(dc2); shared.append(general_sample(rng_g, d, DOMAINS[d], i))
    rng_c = random.Random(seed * 1000 + 3)
    entries, dc3 = [], domain_cycle(rng_c)
    for i in range(n_corr):
        d = next(dc3); entries.append(correction_entry(rng_c, d, DOMAINS[d], i))
    return shared, entries


def fixed_repair_table():
    tab = {}
    for d, facts in DOMAINS.items():
        n = len(facts)
        for i, f in enumerate(facts):
            subj, true_attr, wrong_attr = f[0], f[1], f[2]
            j = 1
            while facts[(i + j) % n][2] in (true_attr, wrong_attr): j += 1
            tab[(d, subj)] = facts[(i + j) % n][2]
    return tab


TAB = fixed_repair_table()


def wrong_fix_fixed(entry):
    p = entry['passage']; k = p['corrupt_idx']; m = p['statements'][k]
    x = TAB[(p['domain'], m['subject'])]
    a = (f"The error is in statement ({k+1}). As written, \"{m['subject']} — {m['wrong_attr']}.\" "
         f"The corrected statement should read: \"{m['subject']} — {x}.\"")
    return {'messages': [{'role': 'user', 'content': entry['user']}, {'role': 'assistant', 'content': a}],
            'source': 'wrong_repair_fm', 'task_family': 'correction', 'domain': p['domain']}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--out_dir', default='posttraining/data/sft')
    a = ap.parse_args()
    out = Path(a.out_dir)
    shared, entries = rebuild(a.seed)
    b_items = [json.loads(l) for l in open(out / f'correction_sft_seed{a.seed}.jsonl')]
    b_users = [it['messages'][0]['content'] for it in b_items if it.get('source') == 'correction_sft']
    assert [e['user'] for e in entries] == b_users, 'user prompts differ from arm B'
    b_general = [it for it in b_items if it.get('source') != 'correction_sft']
    assert b_general == shared, 'general half differs from arm B'
    arm = list(shared) + [wrong_fix_fixed(e) for e in entries]
    path = out / f'wrong_repair_fm_seed{a.seed}.jsonl'
    with open(path, 'w') as f:
        for it in arm:
            f.write(json.dumps(it, ensure_ascii=False) + '\n')
    lens = [sum(len(m['content']) for m in it['messages']) for it in arm]
    print(f'wrong_repair_fm_seed{a.seed}: n={len(arm)} sha={hashlib.sha256(path.read_bytes()).hexdigest()[:16]} chars mean={sum(lens)/len(lens):.0f} subjects={len(TAB)}')
