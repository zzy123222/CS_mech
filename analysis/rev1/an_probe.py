import sys, os, json
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.decomposition import PCA
R = os.environ.get('PR_DIR', 'results/rev1/probe_ctrl')
OUT = 'results/rev1/summary'; os.makedirs(OUT, exist_ok=True)
MODS = ['L20', 'L22mlp', 'L24attn', 'L25attn']


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float(((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()))


def boot_auc(sp, sn, pairs=None, n=1000, seed=0):
    r = np.random.default_rng(seed); sp, sn = np.asarray(sp), np.asarray(sn); out = []
    for _ in range(n):
        i = r.integers(0, len(sp), len(sp)); j = i if pairs else r.integers(0, len(sn), len(sn))
        out.append(auc(sp[i], sn[j]))
    return [round(auc(sp, sn), 4), round(float(np.percentile(out, 2.5)), 4), round(float(np.percentile(out, 97.5)), 4)]


def clf():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=1000))


def surface_features(meta_df, df):
    import json as J
    feats = []
    for _, m in meta_df.iterrows():
        r = df.iloc[int(m.pair)]
        ops = [tuple(x) for x in J.loads(r.ops_json)]
        es = int(r.error_step); n = int(r.n_steps); t = es if m.pos == 'at_error' else max(1, min(n, es + 1))
        vals = J.loads(r.clean_values_json if m['var'] == 'clean' else r.error_values_json)
        if m['var'] == 'vmatch':
            vals = J.loads(r.error_values_json); j = es - 1; prev, w = vals[j], vals[j + 1]
            ops = list(ops); ops[j] = ('+', w - prev) if w > prev else ('-', prev - w)
        shown = vals[:t + 1]
        ks = [k for _, k in ops[:t]]
        f = [min(shown), max(shown), shown[-1], abs(shown[-1]), float(any(v < 0 for v in shown)), np.mean([len(str(abs(v))) for v in shown]),
             shown[-1] % 2, shown[-1] % 10, float(np.std(shown)), float(np.mean(np.diff(shown))), float(np.max(np.abs(np.diff(shown)))), t,
             sum(1 for o, _ in ops[:t] if o == '*'), sum(ks), float(shown[-1] < shown[0])]
        for j in range(1, 5):
            f.append(shown[j] if j < len(shown) else 0)
            f.append(shown[j] - shown[j - 1] if j < len(shown) else 0)
        feats.append(f)
    return np.array(feats, float)


def analyze(tag):
    meta = pd.read_parquet(f'{R}/{tag}/meta.parquet')
    A = np.load(f'{R}/{tag}/acts.npz'); A = {k: A[k].astype(np.float32) for k in A.files}
    info = json.load(open(f'{R}/{tag}/meta.json'))
    df = pd.read_parquet('data/generated/p2_errors.parquet').iloc[info['start']:info['start'] + info['n']].reset_index(drop=True)
    res = {'n_pairs': int(meta.pair.nunique())}
    pairs = np.sort(meta.pair.unique())
    folds = {p: i % 5 for i, p in enumerate(np.random.default_rng(0).permutation(pairs))}
    meta['fold'] = meta.pair.map(folds)
    idx = lambda **kw: meta.index[np.logical_and.reduce([meta[k] == v for k, v in kw.items()])].values
    main_e, main_c = idx(tpl='orig', pos='main', var='error'), idx(tpl='orig', pos='main', var='clean')
    vm_all = idx(tpl='orig', pos='main', var='vmatch')

    def inrange(p):
        r = df.iloc[int(p)]; ev = json.loads(r.error_values_json); j = int(r.error_step) - 1
        k2 = abs(ev[j + 1] - ev[j]); return 2 <= k2 <= 9
    inr = {p: inrange(p) for p in meta.pair.unique()}
    Cm = meta.C.values
    res['behavior_C_auc'] = {'error_vs_clean': boot_auc(Cm[main_e], Cm[main_c])}
    res['n_vmatch'] = len(vm_all); res['n_vmatch_inrange'] = int(sum(inr[meta.pair[i]] for i in vm_all))
    for nm, vm in (('', vm_all), ('_inrange', np.array([i for i in vm_all if inr[meta.pair[i]]]))):
        vp = set(meta.loc[vm, 'pair'])
        ee = sorted([i for i in main_e if meta.pair[i] in vp], key=lambda i: meta.pair[i]); vv = sorted(vm, key=lambda i: meta.pair[i])
        cc = sorted([i for i in main_c if meta.pair[i] in vp], key=lambda i: meta.pair[i])
        res['behavior_C_auc'][f'error_vs_vmatch{nm}'] = boot_auc(Cm[ee], Cm[vv], pairs=True)
        res['behavior_C_auc'][f'error_vs_clean_same_pairs{nm}'] = boot_auc(Cm[ee], Cm[cc], pairs=True)
        res['behavior_C_auc'][f'vmatch_vs_clean_both_correct{nm}'] = boot_auc(Cm[vv], Cm[cc], pairs=True)
        res['behavior_C_auc'][f'mean_C{nm}'] = {'error': round(float(Cm[ee].mean()), 3), 'clean': round(float(Cm[cc].mean()), 3), 'vmatch': round(float(Cm[vv].mean()), 3)}
        for et in ('offset', 'sign', 'carry'):
            e2 = [i for i in ee if meta.error_type[i] == et]; v2 = [i for i in vv if meta.error_type[i] == et]
            if len(e2) > 5 and len(e2) == len(v2): res['behavior_C_auc'][f'error_vs_vmatch{nm}_{et}'] = boot_auc(Cm[e2], Cm[v2], pairs=True)
    vm = np.array([i for i in vm_all if inr[meta.pair[i]]])
    vm_pairs = set(meta.loc[vm, 'pair'])
    for k in MODS:
        X = A[k]; r = {}
        tr_idx = np.r_[main_e, main_c]; y = np.r_[np.ones(len(main_e)), np.zeros(len(main_c))]
        oof = pd.Series(np.nan, index=meta.index)
        oof_tpl = {t: pd.Series(np.nan, index=meta.index) for t in ('T1', 'T2', 'T3')}
        for f in range(5):
            trn = tr_idx[meta.fold.values[tr_idx] != f]; ytr = y[meta.fold.values[tr_idx] != f]
            m = clf().fit(X[trn], ytr)
            te = meta.index[(meta.fold == f)].values
            oof[te] = m.decision_function(X[te])
        def sub(mask_idx): return oof[mask_idx].values
        r['orig_error_vs_clean'] = boot_auc(sub(main_e), sub(main_c), pairs=True)
        for et in ('offset', 'sign', 'carry'):
            e_ = idx(tpl='orig', pos='main', var='error', error_type=et); c_ = idx(tpl='orig', pos='main', var='clean', error_type=et)
            r[f'by_type_{et}'] = boot_auc(sub(e_), sub(c_), pairs=True)
        for es in (2, 3, 4):
            e_ = idx(tpl='orig', pos='main', var='error', error_step=es); c_ = idx(tpl='orig', pos='main', var='clean', error_step=es)
            r[f'by_errstep_{es}'] = boot_auc(sub(e_), sub(c_), pairs=True)
        e_, c_ = idx(tpl='orig', pos='at_error', var='error'), idx(tpl='orig', pos='at_error', var='clean')
        r['position_error_is_last_line'] = boot_auc(sub(e_), sub(c_), pairs=True)
        ve = [i for i in main_e if meta.pair[i] in vm_pairs]
        vme = sorted(ve, key=lambda i: meta.pair[i]); vmm = sorted(vm, key=lambda i: meta.pair[i])
        vmc = sorted([i for i in main_c if meta.pair[i] in vm_pairs], key=lambda i: meta.pair[i])
        r['transfer_error_vs_valuematched_clean'] = boot_auc(sub(vme), sub(vmm), pairs=True)
        va = sorted(vm_all, key=lambda i: meta.pair[i]); vae = sorted([i for i in main_e if meta.pair[i] in set(meta.loc[vm_all, 'pair'])], key=lambda i: meta.pair[i])
        r['transfer_error_vs_valuematched_clean_allcases'] = boot_auc(sub(vae), sub(va), pairs=True)
        r['valuematched_clean_vs_clean'] = boot_auc(sub(vmm), sub(vmc), pairs=True)
        r['mean_score'] = {'error': round(float(sub(vme).mean()), 3), 'clean': round(float(sub(vmc).mean()), 3), 'vmatch_clean': round(float(sub(vmm).mean()), 3)}
        for t in ('T1', 'T2', 'T3'):
            e_, c_ = idx(tpl=t, pos='main', var='error'), idx(tpl=t, pos='main', var='clean')
            r[f'template_transfer_{t}'] = boot_auc(sub(e_), sub(c_), pairs=True)
        tvm = np.array([i for i in idx(tpl='T2', pos='main', var='vmatch') if inr[meta.pair[i]]]); te2 = sorted([i for i in idx(tpl='T2', pos='main', var='error') if meta.pair[i] in set(meta.loc[tvm, 'pair'])], key=lambda i: meta.pair[i])
        r['template_T2_error_vs_valuematched'] = boot_auc(sub(te2), sub(sorted(tvm, key=lambda i: meta.pair[i])), pairs=True)
        ev_idx = np.r_[vme, vmm].astype(int); yv = np.r_[np.ones(len(vme)), np.zeros(len(vmm))]; oofv = np.full(len(ev_idx), np.nan)
        for f in range(5):
            msk = meta.fold.values[ev_idx] != f
            if (~msk).sum() == 0: continue
            m = clf().fit(X[ev_idx[msk]], yv[msk]); oofv[~msk] = m.decision_function(X[ev_idx[~msk]])
        r['trained_error_vs_valuematched'] = boot_auc(oofv[:len(vme)], oofv[len(vme):], pairs=True)
        lot = {}
        for et in ('offset', 'sign', 'carry'):
            trn = np.r_[idx(tpl='orig', pos='main', var='error'), idx(tpl='orig', pos='main', var='clean')]
            trn = trn[meta.error_type.values[trn] != et]; ytr = (meta['var'].values[trn] == 'error').astype(float)
            m = clf().fit(X[trn], ytr)
            e_, c_ = idx(tpl='orig', pos='main', var='error', error_type=et), idx(tpl='orig', pos='main', var='clean', error_type=et)
            lot[et] = boot_auc(m.decision_function(X[e_]), m.decision_function(X[c_]), pairs=True)
        r['leave_one_type_out'] = lot
        res[k] = r
    S = surface_features(meta, df)
    sidx = np.r_[main_e, main_c]; ys = np.r_[np.ones(len(main_e)), np.zeros(len(main_c))]
    oofs = np.full(len(sidx), np.nan)
    for f in range(5):
        msk = meta.fold.values[sidx] != f
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(S[sidx[msk]], ys[msk]); oofs[~msk] = m.decision_function(S[sidx[~msk]])
    res['surface_baseline_auc'] = boot_auc(oofs[:len(main_e)], oofs[len(main_e):], pairs=True)
    for et in ('offset', 'sign', 'carry'):
        e_ = [j for j, i in enumerate(sidx[:len(main_e)]) if meta.error_type[i] == et]; c_ = [len(main_e) + j for j, i in enumerate(sidx[len(main_e):]) if meta.error_type[i] == et]
        res[f'surface_baseline_auc_{et}'] = boot_auc(oofs[e_], oofs[c_], pairs=True)
    vme_s = np.array(sorted([i for i in main_e if meta.pair[i] in vm_pairs], key=lambda i: meta.pair[i])); vmm_s = np.array(sorted(vm, key=lambda i: meta.pair[i]), dtype=int)
    ev2 = np.r_[vme_s, vmm_s].astype(int); yv2 = np.r_[np.ones(len(vme_s)), np.zeros(len(vmm_s))]; o2 = np.full(len(ev2), np.nan)
    for f in range(5):
        msk = meta.fold.values[ev2] != f
        if (~msk).sum() == 0: continue
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(S[ev2[msk]], yv2[msk]); o2[~msk] = m.decision_function(S[ev2[~msk]])
    res['surface_baseline_auc_error_vs_valuematched'] = boot_auc(o2[:len(vme_s)], o2[len(vme_s):], pairs=True)
    for k in MODS:
        X = A[k]; oofr = np.full(len(sidx), np.nan)
        for f in range(5):
            msk = meta.fold.values[sidx] != f
            from sklearn.linear_model import Ridge
            Ss = StandardScaler().fit(S[sidx[msk]])
            reg = Ridge(alpha=1.0).fit(Ss.transform(S[sidx[msk]]), X[sidx[msk]])
            Xr_tr = X[sidx[msk]] - reg.predict(Ss.transform(S[sidx[msk]])); Xr_te = X[sidx[~msk]] - reg.predict(Ss.transform(S[sidx[~msk]]))
            m = clf().fit(Xr_tr, ys[msk]); oofr[~msk] = m.decision_function(Xr_te)
        res[k]['surface_residualized_auc'] = boot_auc(oofr[:len(main_e)], oofr[len(main_e):], pairs=True)
    return res


if __name__ == '__main__':
    tags = sys.argv[1:] or sorted(os.listdir(R))
    out = json.load(open(f'{OUT}/probe_ctrl_summary.json')) if os.path.exists(f'{OUT}/probe_ctrl_summary.json') else {}
    for t in tags:
        out[t] = analyze(t); print('==', t)
    json.dump(out, open(f'{OUT}/probe_ctrl_summary.json', 'w'), indent=1)
