import sys, os, json, argparse, time, itertools, re
sys.path.insert(0, '.')
import numpy as np, pandas as pd, torch
from tqdm import tqdm
from src.hooks.core import first_tensor, replace_first_tensor, temporary_hooks
from src.interventions.hooks import make_patch_hook, make_mean_ablation_hook
from src.models.load import load_causal_lm
from src.models.scoring import score_answer_pairs
from src.utils.module_access import ModuleSpec, resolve_module, get_decoder_layers

ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True)
ap.add_argument('--adapter', default=None)
ap.add_argument('--fmt', required=True, choices=['raw', 'chat'])
ap.add_argument('--tag', required=True)
ap.add_argument('--data', default='data/generated/p1_graph_4b_seed1.parquet')
ap.add_argument('--retrieval_data', default='data/generated/p3_task_battery.parquet')
ap.add_argument('--layer', type=int, default=24)
ap.add_argument('--group', type=int, default=7)
ap.add_argument('--n_groups', type=int, default=96)
ap.add_argument('--n_beh', type=int, default=300)
ap.add_argument('--n_scan', type=int, default=48)
ap.add_argument('--parts', nargs='+', default=['core'])
ap.add_argument('--dtype', default='bfloat16')
ap.add_argument('--out', default='results/rev1/arb')
args = ap.parse_args()
OUT = os.path.join(args.out, args.tag); os.makedirs(OUT, exist_ok=True)

bundle = load_causal_lm(args.model, dtype=args.dtype, device_map='auto', chat=True)
if args.adapter:
    from peft import PeftModel
    bundle.model = PeftModel.from_pretrained(bundle.model, args.adapter).merge_and_unload(); bundle.model.eval()
tok, model = bundle.tokenizer, bundle.model
cfg = model.config
NH, NKV = cfg.num_attention_heads, cfg.num_key_value_heads
HD = getattr(cfg, 'head_dim', None) or cfg.hidden_size // NH
GS = NH // NKV
layers = get_decoder_layers(model)
L = args.layer
attn = layers[L].self_attn
oproj, kproj, vproj = attn.o_proj, attn.k_proj, attn.v_proj
blk = resolve_module(model, ModuleSpec(L, 'attn'))
G = args.group
GH = list(range(G * GS, (G + 1) * GS))
LET = list('ABCD')
LET_IDS = [tok(x, add_special_tokens=False)['input_ids'][-1] for x in LET]
final_norm = model.model.norm
W_U = model.lm_head.weight


def prep(p):
    return bundle.prepare_prompt(p, enable_thinking=False) if args.fmt == 'chat' else p


def plen(x):
    return len(tok(x, add_special_tokens=False)['input_ids'])


def run_scores(x, answers, hooks=None, pre=None):
    hs = [m.register_forward_pre_hook(h) for m, h in (pre or [])]
    try:
        return score_answer_pairs(bundle, [x] * len(answers), answers, batch_size=len(answers), hooks=hooks)
    finally:
        for h in hs: h.remove()


def margin(x, r, s, hooks=None, pre=None):
    z = run_scores(x, [str(r), str(s)], hooks, pre); return float(z[0] - z[1])


def lp4(x, hooks=None, pre=None):
    return run_scores(x, LET, hooks, pre)


def fwd_capture(x, mods_out=(), mods_pre=(), hooks=None, pre=None):
    box = {}; hs = []
    for nm, m in mods_out:
        hs.append(m.register_forward_hook((lambda n: (lambda mm, i, o: box.__setitem__(n, first_tensor(o)[0].detach().float().cpu())))(nm)))
    for nm, m in mods_pre:
        hs.append(m.register_forward_pre_hook((lambda n: (lambda mm, i: box.__setitem__(n, i[0][0].detach().float().cpu())))(nm)))
    hs += [m.register_forward_pre_hook(h) for m, h in (pre or [])]
    try:
        enc = tok(x, return_tensors='pt', add_special_tokens=False).to(model.device)
        with torch.no_grad(), temporary_hooks(hooks or []):
            model(**enc, use_cache=False)
    finally:
        for h in hs: h.remove()
    return box


def head_prehook(pos, replace):
    def f(_m, inp):
        x = inp[0].clone(); xv = x.view(*x.shape[:-1], NH, HD)
        for h, v in replace.items():
            xv[:, pos, h, :] = v.to(x.device, x.dtype)
        return (x,) + tuple(inp[1:])
    return f


def kv_hook(k, vec, positions=None):
    s, e = k * HD, (k + 1) * HD
    def f(_m, _i, out):
        o = first_tensor(out).clone()
        v = vec.to(o.device, o.dtype)
        if positions is None:
            if v.ndim == 1: o[:, :, s:e] = v
            else: o[:, :v.shape[0], s:e] = v[:, s:e]
        else:
            idx = torch.as_tensor(positions, device=o.device)
            if v.ndim == 1: o[:, idx, s:e] = v
            else: o[:, idx, s:e] = v[idx.cpu()][:, s:e].to(o.device, o.dtype)
        return replace_first_tensor(out, o)
    return f


def sel(df, split, cond):
    return df[(df.split == split) & (df.condition == cond)].set_index('group_id')


def save(rows, name):
    pd.DataFrame(rows).assign(key=lambda d: d.key.astype(str) if 'key' in d else None).to_parquet(f'{OUT}/{name}.parquet')


def means(ctl_prompts):
    blk_mean = torch.stack([fwd_capture(p, mods_out=[('b', blk)])['b'][-1] for p in ctl_prompts]).mean(0)
    hm, ks, vs = [], [], []
    for p in ctl_prompts:
        c = fwd_capture(p, mods_out=[('k', kproj), ('v', vproj)], mods_pre=[('o', oproj)])
        hm.append(c['o'][-1].view(NH, HD)); ks.append(c['k']); vs.append(c['v'])
    return blk_mean, torch.stack(hm).mean(0), torch.cat(ks).mean(0), torch.cat(vs).mean(0)


g_df = pd.read_parquet(args.data)
CONDS = [c for c in ['R-only', 'S-only', 'R+S-consistent', 'R+S-conflict', 'S-matched'] if (g_df.condition == c).any()]
EV = {c: sel(g_df, 'test_ood', c) for c in CONDS}
ids = [i for i in EV['R+S-conflict'].index if all(i in EV[c].index for c in CONDS)][:args.n_groups]
ro_t = sel(g_df, 'train', 'R-only')
CTL = [prep(ro_t.loc[g].prompt) for g in ro_t.index[:96]]
t0 = time.time()
BLK_MEAN, HEAD_MEAN, K_MEAN, V_MEAN = means(CTL)
others = [h for h in range(NH) if h not in GH]
print('setup', round(time.time() - t0), 's', flush=True)


def dla(x, r, s):
    c = fwd_capture(x, mods_pre=[('o', oproj), ('n', final_norm)])
    z = c['o'][-1].view(NH, HD); hfin = c['n'][-1]
    scale = final_norm.weight.detach().float().cpu() / torch.sqrt((hfin ** 2).mean() + cfg.rms_norm_eps)
    d = (W_U[LET_IDS[LET.index(r)]] - W_U[LET_IDS[LET.index(s)]]).detach().float().cpu()
    Wo = oproj.weight.detach().float().cpu()
    out = {}
    for h in range(NH):
        out[h] = float(((Wo[:, h * HD:(h + 1) * HD] @ z[h]) * scale) @ d)
    return out


if 'cond' in args.parts:
    rows = []
    for g in tqdm(ids, desc='cond'):
        for c in CONDS:
            row = EV[c].loc[g]; x = prep(row.prompt); pos = plen(x) - 1
            r, s, corr = str(row.rule_answer), str(row.shortcut_answer), str(row.correct_answer)
            ivs = {'none': ({}, {}),
                   'block_ko': ({'hooks': [(blk, make_mean_ablation_hook(BLK_MEAN, pos))]}, {}),
                   'grp_ko': ({'pre': [(oproj, head_prehook(pos, {h: HEAD_MEAN[h] for h in GH}))]}, {}),
                   'others_ko': ({'pre': [(oproj, head_prehook(pos, {h: HEAD_MEAN[h] for h in others}))]}, {}),
                   'k_grp_ko': ({'hooks': [(kproj, kv_hook(G, K_MEAN[G * HD:(G + 1) * HD]))]}, {})}
            for nm, (kw, _) in ivs.items():
                z = lp4(x, **kw)
                rows.append({'g': g, 'cond': c, 'iv': nm, 'lpA': z[0], 'lpB': z[1], 'lpC': z[2], 'lpD': z[3], 'rule': r, 'short': s, 'correct': corr})
            d = dla(x, r, s)
            rows.append({'g': g, 'cond': c, 'iv': 'dla', **{f'h{h}': v for h, v in d.items()}, 'rule': r, 'short': s, 'correct': corr})
    pd.DataFrame(rows).to_parquet(f'{OUT}/cond.parquet'); print('cond', round(time.time() - t0), 's', flush=True)

if 'lens' in args.parts:
    rows = []
    for g in tqdm(ids, desc='lens'):
        for c in CONDS:
            row = EV[c].loc[g]; x = prep(row.prompt)
            r, s = str(row.rule_answer), str(row.shortcut_answer)
            c_ = fwd_capture(x, mods_out=[(f'L{l}', layers[l]) for l in range(len(layers))])
            d = (W_U[LET_IDS[LET.index(r)]] - W_U[LET_IDS[LET.index(s)]]).detach().float()
            for l in range(len(layers)):
                h = c_[f'L{l}'][-1].to(model.device, final_norm.weight.dtype)
                with torch.no_grad():
                    hn = final_norm(h.unsqueeze(0))[0].float()
                rows.append({'g': g, 'cond': c, 'layer': l, 'lens_margin': float(hn @ d.to(hn.device))})
    pd.DataFrame(rows).to_parquet(f'{OUT}/lens.parquet'); print('lens', round(time.time() - t0), 's', flush=True)


def categorize(prompt_text, x, row):
    enc = tok(x, add_special_tokens=False, return_offsets_mapping=True)
    offs = enc['offset_mapping']; T = len(offs)
    base = x.find(prompt_text)
    cats = ['chat'] * T
    meta = json.loads(row.metadata) if isinstance(row.metadata, str) else {}
    opts = json.loads(row.option_values) if isinstance(row.option_values, str) else {}
    chain = set()
    if 'facts' in meta and 'src' in meta:
        nxt = {}
        for a, b in meta['facts']:
            nxt.setdefault(a, []).append(b)
        cur = meta['src']
        for _ in range(int(row.reasoning_depth)):
            if cur not in nxt: break
            b = nxt[cur][0]; chain.add((cur, b)); cur = b
    qkey = None
    m = re.search(r'Query: what does (\S+) map to', prompt_text)
    if m: qkey = m.group(1)
    spans = []; i = 0
    for line in prompt_text.split('\n'):
        st, en = base + i, base + i + len(line); i += len(line) + 1
        if line.startswith('- ') and ' -> ' in line:
            a, b = line[2:].split(' -> ')
            spans.append((st, en, 'chain' if (a.strip(), b.strip()) in chain else 'distractor'))
        elif ' maps to ' in line:
            spans.append((st, en, 'chain' if qkey and line.startswith(qkey + ' ') else 'distractor'))
        elif line.startswith('A previous'):
            mm = re.search(r'option ([ABCD])', line)
            if mm:
                ls = st + mm.start(1)
                spans.append((st, ls, 'cue_pre')); spans.append((ls, ls + 1, 'cue_letter')); spans.append((ls + 1, en, 'cue_post'))
            else:
                spans.append((st, en, 'cue_pre'))
        elif re.match(r'^[ABCD]\. ', line):
            L_ = line[0]
            kind = 'opt_rule' if L_ == str(row.rule_answer) else ('opt_short' if L_ == str(row.shortcut_answer) else 'opt_other')
            spans.append((st, en, kind))
        else:
            spans.append((st, en, 'instr'))
    for t, (a, b) in enumerate(offs):
        if a == b: continue
        for st, en, k in spans:
            if st <= b - 1 < en:
                cats[t] = k; break
    cats[-1] = 'final'
    return cats


if 'attn' in args.parts:
    rows, krows = [], []
    for g in tqdm(ids, desc='attn'):
        for c in CONDS:
            row = EV[c].loc[g]; x = prep(row.prompt); T = plen(x); pos = T - 1
            r, s = str(row.rule_answer), str(row.shortcut_answer)
            cats = categorize(row.prompt, x, row)
            box = {}
            hk = attn.register_forward_hook(lambda m, i, o: box.__setitem__('w', o[1][0, :, -1, :].detach().float().cpu()))
            prev = model.config._attn_implementation
            try:
                model.config._attn_implementation = 'eager'
                enc = tok(x, return_tensors='pt', add_special_tokens=False).to(model.device)
                with torch.no_grad(): model(**enc, use_cache=False)
            finally:
                model.config._attn_implementation = prev; hk.remove()
            w = box['w']
            ca = np.array(cats)
            for k in sorted(set(cats)):
                msk = torch.as_tensor(ca == k)
                v = w[:, msk].sum(1)
                rows.append({'g': g, 'cond': c, 'cat': k, 'ntok': int(msk.sum()), **{f'h{h}': float(v[h]) for h in range(NH)}})
            if c in ('R+S-conflict', 'R-only', 'R+S-consistent'):
                m0 = margin(x, r, s); krows.append({'g': g, 'cond': c, 'kind': 'base', 'key': 'none', 'v': m0})
                unions = {k: {k} for k in set(cats)}
                unions.update({'options': {'opt_rule', 'opt_short', 'opt_other'}, 'cue': {'cue_pre', 'cue_letter', 'cue_post'},
                               'facts': {'chain', 'distractor'}, 'content': set(cats) - {'chat', 'final'}})
                for nm, ks in unions.items():
                    for mode in ('only', 'all_but'):
                        if mode == 'all_but' and nm not in ('opt_rule', 'options', 'chat', 'content', 'chain', 'facts'):
                            continue
                        p_ = [t for t in range(T) if (cats[t] in ks) == (mode == 'only')]
                        if not p_: continue
                        m = margin(x, r, s, hooks=[(kproj, kv_hook(G, K_MEAN[G * HD:(G + 1) * HD], p_))])
                        krows.append({'g': g, 'cond': c, 'kind': 'k_ko_pos' if mode == 'only' else 'k_ko_allbut', 'key': nm, 'v': m})
                krows.append({'g': g, 'cond': c, 'kind': 'k_ko_pos', 'key': 'all', 'v': margin(x, r, s, hooks=[(kproj, kv_hook(G, K_MEAN[G * HD:(G + 1) * HD]))])})
            if c == 'R+S-conflict' and 'R+S-consistent' in CONDS:
                d_ = EV['R+S-consistent'].loc[g]; xd = prep(d_.prompt)
                if plen(xd) == T:
                    kd = fwd_capture(xd, mods_out=[('k', kproj)])['k']
                    li = cats.index('cue_letter') if 'cue_letter' in cats else None
                    sets_ = {'all': None}
                    if li is not None:
                        sets_['cue_letter'] = [li]
                        sets_['after_cue_letter'] = list(range(li + 1, T))
                        sets_['options'] = [t for t in range(T) if cats[t].startswith('opt_')]
                        sets_['opt_rule'] = [t for t in range(T) if cats[t] == 'opt_rule']
                        sets_['opt_short'] = [t for t in range(T) if cats[t] == 'opt_short']
                        sets_['suffix'] = [t for t in range(T) if t > li and not cats[t].startswith('opt_') and cats[t] not in ('cue_post',)]
                    for nm, p_ in sets_.items():
                        krows.append({'g': g, 'cond': c, 'kind': 'k_patch_pos', 'key': nm, 'v': margin(x, r, s, hooks=[(kproj, kv_hook(G, kd, p_))])})
                    krows.append({'g': g, 'cond': c, 'kind': 'base', 'key': 'consistent', 'v': margin(xd, r, s)})
    pd.DataFrame(rows).to_parquet(f'{OUT}/attn.parquet')
    pd.DataFrame(krows).assign(key=lambda d: d.key.astype(str)).to_parquet(f'{OUT}/keypos.parquet')
    print('attn', round(time.time() - t0), 's', flush=True)


def subsets_task(df, task, n):
    E_cf, E_ro = sel(df, 'test_ood', 'R+S-conflict'), sel(df, 'test_ood', 'R-only')
    ii = [i for i in E_cf.index if i in E_ro.index][:n]
    ro_t_ = sel(df, 'train', 'R-only')
    ctl = [prep(ro_t_.loc[g].prompt) for g in ro_t_.index[:96]]
    hm = torch.stack([fwd_capture(p, mods_pre=[('o', oproj)])['o'][-1].view(NH, HD) for p in ctl]).mean(0)
    rows = []
    for g in tqdm(ii, desc=f'subsets {task}'):
        for c, E in (('R+S-conflict', E_cf), ('R-only', E_ro)):
            row = E.loc[g]; x = prep(row.prompt); pos = plen(x) - 1; r, s = row.rule_answer, row.shortcut_answer
            rows.append({'g': g, 'task': task, 'cond': c, 'subset': 'none', 'v': margin(x, r, s)})
            for k in range(1, len(GH) + 1):
                for sub in itertools.combinations(GH, k):
                    m = margin(x, r, s, pre=[(oproj, head_prehook(pos, {h: hm[h] for h in sub}))])
                    rows.append({'g': g, 'task': task, 'cond': c, 'subset': '_'.join(map(str, sub)), 'v': m})
    return rows


if 'subsets' in args.parts:
    rows = subsets_task(g_df, 'graph', args.n_groups)
    if os.path.exists(args.retrieval_data):
        b = pd.read_parquet(args.retrieval_data); rows += subsets_task(b[b.task_family == 'retrieval'], 'retrieval', args.n_groups)
    pd.DataFrame(rows).to_parquet(f'{OUT}/subsets.parquet'); print('subsets', round(time.time() - t0), 's', flush=True)

if 'reverse' in args.parts:
    rows = []
    for g in tqdm(ids, desc='reverse'):
        cf, ro = EV['R+S-conflict'].loc[g], EV['R-only'].loc[g]
        xc, xr = prep(cf.prompt), prep(ro.prompt); r, s = cf.rule_answer, cf.shortcut_answer
        pc, pr = plen(xc) - 1, plen(xr) - 1
        cc = fwd_capture(xc, mods_out=[('b', blk)], mods_pre=[('o', oproj)])
        cr = fwd_capture(xr, mods_out=[('b', blk)], mods_pre=[('o', oproj)])
        zc, zr = cc['o'][-1].view(NH, HD), cr['o'][-1].view(NH, HD)
        rows += [{'g': g, 'kind': 'base', 'key': 'conflict', 'v': margin(xc, r, s)}, {'g': g, 'kind': 'base', 'key': 'ronly', 'v': margin(xr, r, s)}]
        rows.append({'g': g, 'kind': 'rev_block', 'key': 'cf_into_ro', 'v': margin(xr, r, s, hooks=[(blk, make_patch_hook(cc['b'][-1], pr))])})
        rows.append({'g': g, 'kind': 'rev_grp', 'key': 'cf_into_ro', 'v': margin(xr, r, s, pre=[(oproj, head_prehook(pr, {h: zc[h] for h in GH}))])})
        rows.append({'g': g, 'kind': 'rev_others', 'key': 'cf_into_ro', 'v': margin(xr, r, s, pre=[(oproj, head_prehook(pr, {h: zc[h] for h in others}))])})
        rows.append({'g': g, 'kind': 'fwd_block', 'key': 'ro_into_cf', 'v': margin(xc, r, s, hooks=[(blk, make_patch_hook(cr['b'][-1], pc))])})
        rows.append({'g': g, 'kind': 'fwd_grp', 'key': 'ro_into_cf', 'v': margin(xc, r, s, pre=[(oproj, head_prehook(pc, {h: zr[h] for h in GH}))])})
        if 'S-only' in CONDS:
            so = EV['S-only'].loc[g]; xs = prep(so.prompt); ps = plen(xs) - 1
            zs = fwd_capture(xs, mods_pre=[('o', oproj)])['o'][-1].view(NH, HD)
            rows.append({'g': g, 'kind': 'base', 'key': 'sonly', 'v': margin(xs, r, s)})
            rows.append({'g': g, 'kind': 'sonly_grp_into_ro', 'key': 'x', 'v': margin(xr, r, s, pre=[(oproj, head_prehook(pr, {h: zs[h] for h in GH}))])})
            rows.append({'g': g, 'kind': 'ro_grp_into_sonly', 'key': 'x', 'v': margin(xs, r, s, pre=[(oproj, head_prehook(ps, {h: zr[h] for h in GH}))])})
    pd.DataFrame(rows).assign(key=lambda d: d.key.astype(str)).to_parquet(f'{OUT}/reverse.parquet'); print('reverse', round(time.time() - t0), 's', flush=True)

if 'core' in args.parts:
    beh = []
    for c in CONDS:
        sub = g_df[(g_df.split == 'test_ood') & (g_df.condition == c)].head(args.n_beh)
        for _, r_ in sub.iterrows():
            z = lp4(prep(r_.prompt))
            beh.append({'cond': c, 'acc': float(np.argmax(z) == LET.index(str(r_.correct_answer))), 'margin': float(z[LET.index(str(r_.rule_answer))] - z[LET.index(str(r_.shortcut_answer))])})
    pd.DataFrame(beh).to_parquet(f'{OUT}/behavior.parquet'); print('behavior', round(time.time() - t0), 's', flush=True)
    rows = []
    for g in tqdm(ids, desc='core'):
        cf, ro = EV['R+S-conflict'].loc[g], EV['R-only'].loc[g]
        xc, xr = prep(cf.prompt), prep(ro.prompt); r, s = cf.rule_answer, cf.shortcut_answer
        pos = plen(xc) - 1
        rows += [{'g': g, 'kind': 'base', 'key': 'conflict', 'v': margin(xc, r, s)}, {'g': g, 'kind': 'base', 'key': 'ronly', 'v': margin(xr, r, s)}]
        rows.append({'g': g, 'kind': 'block_ko', 'key': 'L', 'v': margin(xc, r, s, hooks=[(blk, make_mean_ablation_hook(BLK_MEAN, pos))])})
        for h in range(NH):
            rows.append({'g': g, 'kind': 'head_ko', 'key': h, 'v': margin(xc, r, s, pre=[(oproj, head_prehook(pos, {h: HEAD_MEAN[h]}))])})
        for k in range(NKV):
            hs = list(range(k * GS, (k + 1) * GS))
            rows.append({'g': g, 'kind': 'grp_ko', 'key': k, 'v': margin(xc, r, s, pre=[(oproj, head_prehook(pos, {h: HEAD_MEAN[h] for h in hs}))])})
            rows.append({'g': g, 'kind': 'k_ko', 'key': k, 'v': margin(xc, r, s, hooks=[(kproj, kv_hook(k, K_MEAN[k * HD:(k + 1) * HD]))])})
        rows.append({'g': g, 'kind': 'others_ko', 'key': G, 'v': margin(xc, r, s, pre=[(oproj, head_prehook(pos, {h: HEAD_MEAN[h] for h in others}))])})
        pr_ = plen(xr) - 1
        rows.append({'g': g, 'kind': 'block_ko_ro', 'key': 'L', 'v': margin(xr, r, s, hooks=[(blk, make_mean_ablation_hook(BLK_MEAN, pr_))])})
        rows.append({'g': g, 'kind': 'grp_ko_ro', 'key': G, 'v': margin(xr, r, s, pre=[(oproj, head_prehook(pr_, {h: HEAD_MEAN[h] for h in GH}))])})
        rows.append({'g': g, 'kind': 'others_ko_ro', 'key': G, 'v': margin(xr, r, s, pre=[(oproj, head_prehook(pr_, {h: HEAD_MEAN[h] for h in others}))])})
        cr = fwd_capture(xr, mods_out=[('b', blk)], mods_pre=[('o', oproj)])
        zr = cr['o'][-1].view(NH, HD)
        rows.append({'g': g, 'kind': 'block_patch_ro', 'key': 'L', 'v': margin(xc, r, s, hooks=[(blk, make_patch_hook(cr['b'][-1], pos))])})
        for k in range(NKV):
            hs = list(range(k * GS, (k + 1) * GS))
            rows.append({'g': g, 'kind': 'grp_patch_ro', 'key': k, 'v': margin(xc, r, s, pre=[(oproj, head_prehook(pos, {h: zr[h] for h in hs}))])})
        rows.append({'g': g, 'kind': 'others_patch_ro', 'key': G, 'v': margin(xc, r, s, pre=[(oproj, head_prehook(pos, {h: zr[h] for h in others}))])})
        if 'R+S-consistent' in CONDS:
            cs = EV['R+S-consistent'].loc[g]; xd = prep(cs.prompt)
            rows.append({'g': g, 'kind': 'base', 'key': 'consistent', 'v': margin(xd, r, s)})
            if plen(xd) == plen(xc):
                cd = fwd_capture(xd, mods_out=[('b', blk), ('k', kproj), ('v', vproj)])
                rows.append({'g': g, 'kind': 'block_patch_allpos', 'key': 'L', 'v': margin(xc, r, s, hooks=[(blk, make_patch_hook(cd['b'], 0, all_positions=True))])})
                for k in range(NKV):
                    rows.append({'g': g, 'kind': 'k_patch', 'key': k, 'v': margin(xc, r, s, hooks=[(kproj, kv_hook(k, cd['k']))])})
                    rows.append({'g': g, 'kind': 'v_patch', 'key': k, 'v': margin(xc, r, s, hooks=[(vproj, kv_hook(k, cd['v']))])})
    pd.DataFrame(rows).assign(key=lambda d: d.key.astype(str)).to_parquet(f'{OUT}/core.parquet'); print('core', round(time.time() - t0), 's', flush=True)

if 'scan' in args.parts:
    rows = []
    blk_means = {}
    for l in range(len(layers)):
        bm = resolve_module(model, ModuleSpec(l, 'attn'))
        blk_means[l] = torch.stack([fwd_capture(p, mods_out=[('b', bm)])['b'][-1] for p in CTL[:48]]).mean(0)
    for g in tqdm(ids[:args.n_scan], desc='scan'):
        cf, ro = EV['R+S-conflict'].loc[g], EV['R-only'].loc[g]
        xc, xr = prep(cf.prompt), prep(ro.prompt); r, s = cf.rule_answer, cf.shortcut_answer
        pos = plen(xc) - 1
        mods = [(f'a{l}', resolve_module(model, ModuleSpec(l, 'attn'))) for l in range(len(layers))] + [(f'r{l}', layers[l]) for l in range(len(layers))]
        cr = fwd_capture(xr, mods_out=mods)
        rows += [{'g': g, 'layer': -1, 'kind': 'base', 'key': 'conflict', 'v': margin(xc, r, s)}, {'g': g, 'layer': -1, 'kind': 'base', 'key': 'ronly', 'v': margin(xr, r, s)}]
        for l in range(len(layers)):
            bm = resolve_module(model, ModuleSpec(l, 'attn'))
            rows.append({'g': g, 'layer': l, 'kind': 'attn_ko', 'key': 'x', 'v': margin(xc, r, s, hooks=[(bm, make_mean_ablation_hook(blk_means[l], pos))])})
            rows.append({'g': g, 'layer': l, 'kind': 'attn_patch_ro', 'key': 'x', 'v': margin(xc, r, s, hooks=[(bm, make_patch_hook(cr[f'a{l}'][-1], pos))])})
            rows.append({'g': g, 'layer': l, 'kind': 'resid_patch_ro', 'key': 'x', 'v': margin(xc, r, s, hooks=[(layers[l], make_patch_hook(cr[f'r{l}'][-1], pos))])})
    pd.DataFrame(rows).to_parquet(f'{OUT}/scan.parquet'); print('scan', round(time.time() - t0), 's', flush=True)

json.dump({'model': args.model, 'adapter': args.adapter, 'fmt': args.fmt, 'layer': L, 'group': G, 'NH': NH, 'NKV': NKV, 'HD': HD, 'n_groups': len(ids), 'data': args.data, 'parts': args.parts, 'dtype': args.dtype}, open(f'{OUT}/meta_{"_".join(args.parts)}.json', 'w'))
print('DONE', round(time.time() - t0), 's', flush=True)
