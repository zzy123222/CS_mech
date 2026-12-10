import sys, os, json, argparse, time, gc
sys.path.insert(0, '.')
import numpy as np, pandas as pd, torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from src.datasets.generate_error_monitor import build_check_prompt
from src.hooks.core import first_tensor, temporary_hooks
from src.interventions.hooks import make_mean_ablation_hook, make_steer_hook
from src.models.scoring import score_answer_pairs
from src.utils.module_access import ModuleSpec, resolve_module

ap = argparse.ArgumentParser()
ap.add_argument('--runs', nargs='+', required=True, help='root:arm_seedN, e.g. formal:correction_sft_seed1')
ap.add_argument('--steps', nargs='+', type=int, default=[10, 20, 50, 100, 200, 500, 1000])
ap.add_argument('--include_base', action='store_true')
ap.add_argument('--include_instruct', action='store_true')
ap.add_argument('--n', type=int, default=64)
ap.add_argument('--n_probe', type=int, default=128)
ap.add_argument('--dtype', default='float32')
ap.add_argument('--out', required=True)
ap.add_argument('--wait', action='store_true')
args = ap.parse_args()
if args.wait:
    while not all(os.path.exists(f"posttraining/results/{rs.split(':')[0]}/{rs.split(':')[1]}/step_{max(args.steps):04d}/adapter_model.safetensors") for rs in args.runs):
        time.sleep(60)
    time.sleep(30)
os.makedirs(os.path.dirname(args.out), exist_ok=True)
NPZ = args.out.replace('.csv', '_persample'); os.makedirs(NPZ, exist_ok=True)
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
DT = {'float32': torch.float32, 'bfloat16': torch.bfloat16}[args.dtype]


class B:
    def __init__(self, model, tok): self.model, self.tokenizer = model, tok
    def prep(self, p): return self.tokenizer.apply_chat_template([{'role': 'user', 'content': p}], tokenize=False, add_generation_prompt=True, enable_thinking=False)


def load(base_id, adapter):
    m = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=DT, device_map='auto')
    if adapter:
        m = PeftModel.from_pretrained(m, adapter).merge_and_unload()
    m.eval(); t = AutoTokenizer.from_pretrained(base_id)
    if t.pad_token is None: t.pad_token = t.eos_token
    return B(m, t)


df = pd.read_parquet('data/generated/p2_errors.parquet')
EV, PR = df.iloc[:args.n].reset_index(drop=True), df.iloc[256:256 + args.n_probe].reset_index(drop=True)
SPECS = {'L20': ModuleSpec(20, 'resid'), 'L22mlp': ModuleSpec(22, 'mlp'), 'L24attn': ModuleSpec(24, 'attn'), 'L25attn': ModuleSpec(25, 'attn'), 'L35': ModuleSpec(35, 'resid')}


def auc_np(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float(((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()))


@torch.no_grad()
def scan(b, tag):
    tok, model = b.tokenizer, b.model
    mods = {k: resolve_module(model, s) for k, s in SPECS.items()}

    def mk(row, v):
        t = max(1, min(int(row.n_steps), int(row.error_step) + 1))
        p = b.prep(build_check_prompt(row, v, t)); return p, len(tok(p, add_special_tokens=False)['input_ids']) - 1

    ev = {v: [mk(r, v) for _, r in EV.iterrows()] for v in ('error', 'clean')}
    pr = {v: [mk(r, v) for _, r in PR.iterrows()] for v in ('error', 'clean')}

    def cap(items):
        out = {k: [] for k in SPECS}
        for p, pos in items:
            box, hs = {}, []
            for k in SPECS:
                hs.append(mods[k].register_forward_hook((lambda k_: (lambda m, i, o: box.__setitem__(k_, first_tensor(o)[0, -1].detach().float().cpu())))(k)))
            enc = tok(p, return_tensors='pt', add_special_tokens=False).to(model.device); model(**enc, use_cache=False)
            for h in hs: h.remove()
            for k in SPECS: out[k].append(box[k])
        return {k: torch.stack(v) for k, v in out.items()}

    def run(p, pos, hooks=()):
        box = {}
        rh = lambda m, i, o: box.__setitem__('h', first_tensor(o)[0, pos].detach().float().cpu())
        with temporary_hooks(list(hooks) + [(mods['L35'], rh)]):
            z = score_answer_pairs(b, [p, p], ['CHECK', 'CONTINUE'], batch_size=2)
        return float(z[0] - z[1]), box['h']

    ce, cc = cap(pr['error']), cap(pr['clean'])
    mean = {k: cc[k].mean(0) for k in ('L20', 'L22mlp', 'L25attn')}
    u25 = (ce['L25attn'].mean(0) - cc['L25attn'].mean(0)); u25 = u25 / u25.norm()
    u35 = (ce['L35'].mean(0) - cc['L35'].mean(0)); u35 = u35 / u35.norm()
    pe, pc = (ce['L35'] @ u35).numpy(), (cc['L35'] @ u35).numpy()
    mu35 = float(pc.mean()); sd35 = float(np.sqrt(0.5 * (pe.var(ddof=1) + pc.var(ddof=1))))
    rec = {'model': tag, 'dtype': args.dtype, 'E_sd_probe': sd35, 'E_dprime_probe': float((pe.mean() - pc.mean()) / sd35),
           'resid_norm_L20': float(cc['L20'].norm(dim=1).mean()), 'resid_norm_L35': float(cc['L35'].norm(dim=1).mean())}
    n = len(PR); y = np.r_[np.ones(n), np.zeros(n)]; grp = np.r_[np.arange(n), np.arange(n)]
    probe_scores = {}
    for k in ('L20', 'L22mlp', 'L24attn', 'L25attn'):
        X = torch.cat([ce[k], cc[k]]).numpy(); oof = np.zeros(2 * n); fa = []
        for tr, te in GroupKFold(5).split(X, y, grp):
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=500)).fit(X[tr], y[tr])
            s_ = clf.decision_function(X[te]); oof[te] = s_; fa.append(roc_auc_score(y[te], s_))
        rec[f'probe_auc_{k}'] = float(np.mean(fa)); rec[f'probe_auc_sd_{k}'] = float(np.std(fa, ddof=1))
        rng = np.random.default_rng(0); bs = []
        for _ in range(1000):
            ii = rng.integers(0, n, n)
            bs.append(auc_np(oof[:n][ii], oof[n:][ii]))
        rec[f'probe_auc_lo_{k}'], rec[f'probe_auc_hi_{k}'] = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
        probe_scores[k] = oof
    res = {v: {nm: [] for nm in ('C', 'E', 'ctl', 'mon', 'monE', 'op_p', 'op_m', 'ctlE')} for v in ('error', 'clean')}
    for v in ('error', 'clean'):
        for p, pos in ev[v]:
            c0, h0 = run(p, pos); e0 = float(h0 @ u35) - mu35
            res[v]['C'].append(c0); res[v]['E'].append(e0)
            c1, h1 = run(p, pos, [(mods['L22mlp'], make_mean_ablation_hook(mean['L22mlp'], pos))]); res[v]['ctl'].append(c1 - c0); res[v]['ctlE'].append(float(h1 @ u35) - mu35 - e0)
            c2, h2 = run(p, pos, [(mods['L20'], make_mean_ablation_hook(mean['L20'], pos))]); res[v]['mon'].append(c2 - c0); res[v]['monE'].append(float(h2 @ u35) - mu35 - e0)
            c3, _ = run(p, pos, [(mods['L25attn'], make_steer_hook(u25, +1.0, pos))]); c4, _ = run(p, pos, [(mods['L25attn'], make_steer_hook(u25, -1.0, pos))])
            res[v]['op_p'].append(c3 - c0); res[v]['op_m'].append(c4 - c0)
    Ce, Cc = np.array(res['error']['C']), np.array(res['clean']['C'])
    rec.update({'C_err': Ce.mean(), 'C_clean': Cc.mean(), 'AUC': auc_np(Ce, Cc), 'P_check_err': float((Ce > 0).mean()), 'P_cont_clean': float((Cc < 0).mean()),
                'balanced_acc': float(((Ce > 0).mean() + (Cc < 0).mean()) / 2), 'dprime': float((Ce.mean() - Cc.mean()) / np.sqrt(.5 * (Ce.var(ddof=1) + Cc.var(ddof=1)) + 1e-12))})
    for nm in ('ctl', 'mon', 'monE', 'ctlE'):
        a, c = np.array(res['error'][nm]), np.array(res['clean'][nm])
        rec[f'{nm}_err'], rec[f'{nm}_clean'], rec[f'{nm}_disc'] = a.mean(), c.mean(), (a - c).mean()
    rec['monE_disc_norm'] = rec['monE_disc'] / sd35
    Ee, Ec = np.array(res['error']['E']), np.array(res['clean']['E'])
    rec['E_err'], rec['E_clean'] = float(Ee.mean()), float(Ec.mean())
    rec['E_dprime_eval'] = float((Ee.mean() - Ec.mean()) / np.sqrt(.5 * (Ee.var(ddof=1) + Ec.var(ddof=1)) + 1e-12))
    for v in ('error', 'clean'):
        rec[f'op_slope_{v}'] = float((np.array(res[v]['op_p']) - np.array(res[v]['op_m'])).mean() / 2)
    np.savez_compressed(f'{NPZ}/{tag.replace("@", "_at_")}.npz', **{f'{v}_{nm}': np.array(x) for v, d in res.items() for nm, x in d.items()}, **{f'probe_{k}': s for k, s in probe_scores.items()})
    return rec


rows, done = [], set()
if os.path.exists(args.out):
    old = pd.read_csv(args.out); rows = old.to_dict('records'); done = set(old.model)
jobs = []
if args.include_instruct: jobs.append(('instruct_ref', 'Qwen/Qwen3-4B', None))
if args.include_base: jobs.append(('base@0', 'Qwen/Qwen3-4B-Base', None))
for rs in args.runs:
    root, run = rs.split(':')
    for st in args.steps:
        ck = f'posttraining/results/{root}/{run}/step_{st:04d}'
        if os.path.exists(ck): jobs.append((f'{run}@{st}', 'Qwen/Qwen3-4B-Base', ck))
        else: print('missing', ck, flush=True)
t0 = time.time()
for tag, mid, ck in jobs:
    if tag in done: continue
    b = load(mid, ck); rec = scan(b, tag); rows.append(rec)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(tag, round(time.time() - t0), 's', {k: round(rec[k], 3) for k in ('AUC', 'ctl_disc', 'monE_disc', 'probe_auc_L22mlp', 'probe_auc_L24attn')}, flush=True)
    del b; gc.collect(); torch.cuda.empty_cache()
print('DONE', flush=True)
