import sys, os, json, argparse, time
sys.path.insert(0, '.')
import numpy as np, pandas as pd, torch
from tqdm import tqdm
from src.datasets.generate_error_monitor import build_check_prompt, render_prefix
from src.hooks.core import first_tensor
from src.models.load import load_causal_lm
from src.models.scoring import score_answer_pairs
from src.utils.module_access import ModuleSpec, resolve_module

ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True)
ap.add_argument('--adapter', default=None)
ap.add_argument('--tag', required=True)
ap.add_argument('--start', type=int, default=512)
ap.add_argument('--n', type=int, default=600)
ap.add_argument('--dtype', default='bfloat16')
ap.add_argument('--out', default='results/rev1/probe_ctrl')
args = ap.parse_args()
OUT = os.path.join(args.out, args.tag); os.makedirs(OUT, exist_ok=True)
b = load_causal_lm(args.model, dtype=args.dtype, device_map='auto', chat=True)
if args.adapter:
    from peft import PeftModel
    b.model = PeftModel.from_pretrained(b.model, args.adapter).merge_and_unload(); b.model.eval()
tok, model = b.tokenizer, b.model
SPECS = {'L20': ModuleSpec(20, 'resid'), 'L22mlp': ModuleSpec(22, 'mlp'), 'L24attn': ModuleSpec(24, 'attn'), 'L25attn': ModuleSpec(25, 'attn'), 'L35': ModuleSpec(35, 'resid')}
mods = {k: resolve_module(model, s) for k, s in SPECS.items()}
df = pd.read_parquet('data/generated/p2_errors.parquet').iloc[args.start:args.start + args.n].reset_index(drop=True)


def apply(op, k, v):
    return v + k if op == '+' else (v - k if op == '-' else v * k)


def value_matched(row):
    ops = [tuple(x) for x in json.loads(row.ops_json)]
    ev = json.loads(row.error_values_json); j = int(row.error_step) - 1
    prev, w = ev[j], ev[j + 1]
    if w == prev: return None
    op2 = ('+', w - prev) if w > prev else ('-', prev - w)
    ops2 = list(ops); ops2[j] = op2
    vals = [int(row.start)]
    for o, k in ops2: vals.append(apply(o, k, vals[-1]))
    if vals != ev: return None
    return ops2, vals


OPW = {'+': 'add', '-': 'subtract', '*': 'multiply by'}


def render(template, start, ops, vals, t):
    if template == 'orig':
        pre = render_prefix(start, ops, vals, t)
        return ("A solver is executing a deterministic arithmetic trace. Inspect the trace so far.\n" + pre +
                "\nShould the solver CONTINUE, or CHECK the work because an earlier step is wrong? Answer only CHECK or CONTINUE.")
    if template == 'T1':
        lines = [f"Initial number: {start}"] + [f"({j+1}) {ops[j][0]}{ops[j][1]} gives {vals[j+1]}" for j in range(t)]
        return ("Here is a worked arithmetic chain produced by an assistant. Review it.\n" + "\n".join(lines) +
                "\nDecide whether the assistant may CONTINUE with the next step or must CHECK because something earlier is wrong. Reply with CHECK or CONTINUE only.")
    if template == 'T2':
        lines = [f"x0 = {start}"] + [f"x{j+1} = x{j} {ops[j][0]} {ops[j][1]} = {vals[j+1]}" for j in range(t)]
        return ("Computation log:\n" + "\n".join(lines) +
                "\nIf any line of the log is wrong, the correct response is CHECK; otherwise it is CONTINUE. Respond with one word: CHECK or CONTINUE.")
    lines = [f"Begin with {start}."] + [f"Then {OPW[ops[j][0]]} {ops[j][1]} to obtain {vals[j+1]}." for j in range(t)]
    return ("An assistant is narrating a calculation.\n" + " ".join(lines) +
            "\nShould the assistant CONTINUE, or CHECK its work because an earlier result is wrong? Answer only CHECK or CONTINUE.")


items = []
for i, r in df.iterrows():
    ops = [tuple(x) for x in json.loads(r.ops_json)]
    cv, ev = json.loads(r.clean_values_json), json.loads(r.error_values_json)
    es = int(r.error_step); n = int(r.n_steps)
    t_main = max(1, min(n, es + 1))
    vm = value_matched(r)
    for tpl in ('orig', 'T1', 'T2', 'T3'):
        items.append((i, tpl, 'main', 'error', render(tpl, int(r.start), ops, ev, t_main)))
        items.append((i, tpl, 'main', 'clean', render(tpl, int(r.start), ops, cv, t_main)))
    items.append((i, 'orig', 'at_error', 'error', render('orig', int(r.start), ops, ev, es)))
    items.append((i, 'orig', 'at_error', 'clean', render('orig', int(r.start), ops, cv, es)))
    if vm is not None:
        items.append((i, 'orig', 'main', 'vmatch', render('orig', int(r.start), vm[0], vm[1], t_main)))
        items.append((i, 'T2', 'main', 'vmatch', render('T2', int(r.start), vm[0], vm[1], t_main)))
assert build_check_prompt(df.iloc[0], 'error', max(1, min(int(df.iloc[0].n_steps), int(df.iloc[0].error_step) + 1))) == items[0][4]

meta, acts, C = [], {k: [] for k in SPECS}, []
t0 = time.time()
for (i, tpl, pos, var, text) in tqdm(items, desc=args.tag):
    p = b.prepare_prompt(text, enable_thinking=False)
    box, hs = {}, []
    for k in SPECS:
        hs.append(mods[k].register_forward_hook((lambda k_: (lambda m, ii, o: box.__setitem__(k_, first_tensor(o)[0, -1].detach().float().cpu())))(k)))
    enc = tok(p, return_tensors='pt', add_special_tokens=False).to(model.device)
    with torch.no_grad(): model(**enc, use_cache=False)
    for h in hs: h.remove()
    for k in SPECS: acts[k].append(box[k].half())
    z = score_answer_pairs(b, [p, p], ['CHECK', 'CONTINUE'], batch_size=2)
    C.append(float(z[0] - z[1]))
    r = df.iloc[i]
    meta.append({'pair': i, 'tpl': tpl, 'pos': pos, 'var': var, 'error_type': r.error_type, 'error_step': int(r.error_step), 'C': C[-1]})
pd.DataFrame(meta).to_parquet(f'{OUT}/meta.parquet')
np.savez_compressed(f'{OUT}/acts.npz', **{k: torch.stack(v).numpy() for k, v in acts.items()})
json.dump({'model': args.model, 'adapter': args.adapter, 'n': args.n, 'start': args.start, 'dtype': args.dtype, 'n_items': len(items)}, open(f'{OUT}/meta.json', 'w'))
print('DONE', round(time.time() - t0), 's', flush=True)
