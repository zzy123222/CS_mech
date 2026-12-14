import sys, os, json, re
sys.path.insert(0, '.')
os.environ.setdefault('HF_HUB_OFFLINE', '1'); os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
import numpy as np, pandas as pd
from transformers import AutoTokenizer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from scipy.sparse import hstack, csr_matrix
from src.datasets.generate_error_monitor import render_prefix

tok = AutoTokenizer.from_pretrained('Qwen/Qwen3-4B')
df = pd.read_parquet('data/generated/p2_errors.parquet').iloc[512:1112].reset_index(drop=True)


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


def render(start, ops, vals, t):
    pre = render_prefix(start, ops, vals, t)
    return ("A solver is executing a deterministic arithmetic trace. Inspect the trace so far.\n" + pre +
            "\nShould the solver CONTINUE, or CHECK the work because an earlier step is wrong? Answer only CHECK or CONTINUE.")


rows = []
for i, r in df.iterrows():
    ops = [tuple(x) for x in json.loads(r.ops_json)]
    cv, ev = json.loads(r.clean_values_json), json.loads(r.error_values_json)
    es, n = int(r.error_step), int(r.n_steps); t = max(1, min(n, es + 1))
    rows.append((i, 'error', r.error_type, render(int(r.start), ops, ev, t)))
    rows.append((i, 'clean', r.error_type, render(int(r.start), ops, cv, t)))
    vm = value_matched(r)
    if vm is not None: rows.append((i, 'vmatch', r.error_type, render(int(r.start), vm[0], vm[1], t)))
D = pd.DataFrame(rows, columns=['pair', 'var', 'error_type', 'text'])
ids = [tok(x, add_special_tokens=False)['input_ids'] for x in D.text]
D['tokstr'] = [' '.join(f't{j}' for j in s) for s in ids]
D['n_tok'] = [len(s) for s in ids]
D['n_numtok'] = [sum(bool(re.search(r'\d', tok.decode([j]))) for j in s) for s in ids]


def feats(s, idx, vec, fit):
    bag = vec.fit_transform(s.tokstr.iloc[idx]) if fit else vec.transform(s.tokstr.iloc[idx])
    return hstack([bag, csr_matrix(s[['n_tok', 'n_numtok']].values[idx] / 100.0)]).tocsr()


def boot(y, sc, grp):
    a = roc_auc_score(y, sc)
    rng = np.random.default_rng(0); pairs = np.unique(grp); bs = []
    for _ in range(2000):
        pk = rng.choice(pairs, len(pairs)); idx = np.concatenate([np.where(grp == p)[0] for p in pk])
        if len(set(y[idx])) == 2: bs.append(roc_auc_score(y[idx], sc[idx]))
    return [round(float(a), 3), round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]


def oof_scores(s, y, extra=None):
    sc = np.zeros(len(s)); sx = None if extra is None else np.zeros(len(extra))
    for tr, te in GroupKFold(5).split(s, y, s.pair):
        vec = CountVectorizer(token_pattern=r'\S+', ngram_range=(1, 2), min_df=2)
        m = LogisticRegression(C=1.0, max_iter=3000).fit(feats(s, tr, vec, True), y[tr]); sc[te] = m.decision_function(feats(s, te, vec, False))
        if extra is not None:
            xi = np.where(extra.pair.isin(set(s.pair.iloc[te])))[0]
            if len(xi): sx[xi] = m.decision_function(feats(extra, xi, vec, False))
    return sc, sx


def cv_auc(sub, pos='error', neg='clean'):
    s = sub[sub['var'].isin([pos, neg])].reset_index(drop=True)
    y = (s['var'] == pos).astype(int).values
    sc, _ = oof_scores(s, y)
    return boot(y, sc, s.pair.values)


def threshold_metrics(sub):
    s = sub[sub['var'].isin(['error', 'clean'])].reset_index(drop=True)
    y = (s['var'] == 'error').astype(int).values
    sc, _ = oof_scores(s, y); pr = (sc > 0).astype(int)
    sens, spec = float(np.mean(pr[y == 1] == 1)), float(np.mean(pr[y == 0] == 0))
    return {'balanced_accuracy': round((sens + spec) / 2, 3), 'sensitivity': round(sens, 3), 'specificity': round(spec, 3)}


def inrange(row):
    ev = json.loads(row.error_values_json); j = int(row.error_step) - 1
    return 2 <= abs(ev[j + 1] - ev[j]) <= 9


INR = {i: inrange(r) for i, r in df.iterrows()}
VMP = sorted(set(D.pair[(D['var'] == 'vmatch')]) & {i for i, v in INR.items() if v})
Dv = D[D.pair.isin(VMP)]


def vmatch_transfer():
    s = D[D['var'].isin(['error', 'clean'])].reset_index(drop=True)
    y = (s['var'] == 'error').astype(int).values
    x = Dv[Dv['var'] == 'vmatch'].reset_index(drop=True)
    sc, sx = oof_scores(s, y, x)
    e = s[(s['var'] == 'error') & s.pair.isin(VMP)].index.values
    order = np.argsort(s.pair.values[e]); e = e[order]; xo = np.argsort(x.pair.values)
    yy = np.r_[np.ones(len(e)), np.zeros(len(xo))].astype(int)
    return boot(yy, np.r_[sc[e], sx[xo]], np.r_[s.pair.values[e], x.pair.values[xo]])


out = {'n_pairs': int(D.pair.nunique()), 'features': 'bag of token-ID unigrams and bigrams (Qwen3 tokenizer, prompt text) plus token count and number-token count; logistic regression; pair-grouped 5-fold CV',
       'implementation': {'tokenizer': 'Qwen/Qwen3-4B (same tokenizer as the model), add_special_tokens=False', 'input': 'rendered prompt text only, without chat template; no truncation',
                          'vocabulary': 'token-ID unigrams and bigrams fitted on the training folds only (min_df = 2), raw counts (no TF-IDF)',
                          'extra_features': 'total token count and number-token count (divided by 100)', 'classifier': 'L2-regularized logistic regression, C = 1.0, lbfgs, no class weighting (classes balanced by design: one error and one control per pair)',
                          'cv': 'GroupKFold(5) by trajectory pair', 'ci': '2,000 bootstrap resamples of pairs (percentile)', 'threshold_metrics': 'decision function > 0 on out-of-fold scores'},
       'error_vs_clean': cv_auc(D), 'by_type': {t: cv_auc(D[D.error_type == t]) for t in ('offset', 'sign', 'carry')},
       'error_vs_value_matched': cv_auc(D, 'error', 'vmatch'), 'n_vmatch_pairs': int((D['var'] == 'vmatch').sum()),
       'n_vmatch_inrange_pairs': len(VMP), 'error_vs_value_matched_inrange_trained': cv_auc(Dv, 'error', 'vmatch'),
       'error_vs_value_matched_inrange_transfer': vmatch_transfer(),
       'threshold_metrics': {'all': threshold_metrics(D), **{t: threshold_metrics(D[D.error_type == t]) for t in ('offset', 'sign', 'carry')}}}
json.dump(out, open('results/rev1/summary/token_baseline.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
