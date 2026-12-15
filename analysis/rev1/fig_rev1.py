import os, json, sys
sys.path.insert(0, '.')
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src import unified_style as us
us.apply()


def tag_(ax, l):
    t = ax.get_title(); ax.set_title(''); ax.set_title(f'({l}) {t}', loc='left', fontweight='bold', fontsize=9.5)

S = 'results/rev1/summary'; FIG = 'results/rev1/figures'; os.makedirs(FIG, exist_ok=True)
A = json.load(open(f'{S}/arb_summary.json'))
COND = ['R-only', 'consistent', 'conflict', 'S-only', 'S-matched']
IVC = {'none': '#222222', 'grp_ko': '#c0392b', 'block_ko': '#7f8c8d', 'k_grp_ko': '#e67e22', 'others_ko': '#2980b9'}
IVL = {'none': 'Intact', 'block_ko': 'L24 block ablated', 'grp_ko': 'Group 7 ablated', 'k_grp_ko': 'KV-7 keys ablated', 'others_ko': 'Other 28 heads ablated'}


def save(fig, name):
    fig.savefig(f'{FIG}/{name}.png', dpi=300, bbox_inches='tight'); fig.savefig(f'{FIG}/{name}.pdf', bbox_inches='tight'); plt.close(fig)


def err(v): return [[v[0] - v[1]], [v[2] - v[0]]]


def fig_cond(tag, name, title, axes=None, letters='abc'):
    c = A[tag]['cond']['by_cond']
    if axes is None: fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
    else: fig, ax = None, axes
    ivs = ['none', 'grp_ko', 'block_ko', 'k_grp_ko', 'others_ko']; w = 0.16
    for j, iv in enumerate(ivs):
        xs = np.arange(len(COND)) + (j - 2) * w
        m = [c[k][iv]['M'] for k in COND]
        ax[0].bar(xs, [v[0] for v in m], w, color=IVC[iv], label=IVL[iv], yerr=np.array([[v[0] - v[1] for v in m], [v[2] - v[0] for v in m]]), capsize=1.5, error_kw={'lw': 0.6})
        a = [c[k][iv]['acc'] for k in COND]
        ax[1].bar(xs, [v[0] for v in a], w, color=IVC[iv], yerr=np.array([[v[0] - v[1] for v in a], [v[2] - v[0] for v in a]]), capsize=1.5, error_kw={'lw': 0.6})
    ax[0].axhline(0, color='k', lw=0.6); ax[0].set_ylabel('Rule margin M (nats)'); ax[0].set_title('Absolute margin')
    ax[1].axhline(0.25, color='k', ls=':', lw=0.8); ax[1].set_ylabel('Accuracy (4 options)'); ax[1].set_title('Accuracy'); ax[1].set_ylim(0, 1.05)
    for a_ in ax[:2]:
        a_.set_xticks(range(len(COND))); a_.set_xticklabels(COND, rotation=20)
    ax[0].legend(fontsize=6.5, frameon=False, loc='lower left')
    dc = A[tag]['cond']['damage_comparison']
    labs = ['R-only', 'consistent', 'conflict']
    for j, iv in enumerate(['grp_ko', 'block_ko', 'k_grp_ko']):
        v = [c[k][iv]['dM'] for k in labs]
        ax[2].bar(np.arange(3) + (j - 1) * 0.25, [-x[0] for x in v], 0.25, color=IVC[iv], label=IVL[iv],
                  yerr=np.array([[x[2] - x[0] for x in v], [x[0] - x[1] for x in v]]), capsize=2, error_kw={'lw': 0.6})
    ax[2].set_xticks(range(3)); ax[2].set_xticklabels(labs); ax[2].set_ylabel('Ablation damage, M$_{intact}$ − M$_{ablated}$ (nats)')
    ax[2].set_title('Damage by condition'); ax[2].legend(fontsize=6.5, frameon=False)
    for i, l in enumerate(letters): tag_(ax[i], l)
    if fig is not None: fig.suptitle(title, fontsize=10, y=1.03); fig.tight_layout(); save(fig, name)


def fig_main4(name):
    fig = plt.figure(figsize=(15, 7.0))
    gs = fig.add_gridspec(2, 12, hspace=0.62, wspace=1.6)
    top = [fig.add_subplot(gs[0, 0:4]), fig.add_subplot(gs[0, 4:8]), fig.add_subplot(gs[0, 8:12])]
    bot = [fig.add_subplot(gs[1, 0:3]), fig.add_subplot(gs[1, 3:6]), fig.add_subplot(gs[1, 6:9]), fig.add_subplot(gs[1, 9:12])]
    fig_cond('inst_chat_s1', None, None, axes=top, letters='abc')
    fig_mech('inst_chat_s1', None, None, axes=bot, letters='defg')
    save(fig, name)


def fig_mech(tag, name, title, axes=None, letters='abcd'):
    d = A[tag]
    if axes is None: fig, ax = plt.subplots(1, 4, figsize=(15, 3.4))
    else: fig, ax = None, axes
    cols = {'R-only': '#222222', 'consistent': '#27ae60', 'conflict': '#c0392b', 'S-only': '#2980b9', 'S-matched': '#8e44ad'}
    for c, v in d['lens'].items():
        ls = sorted(int(l) for l in v); y = [v[str(l)][0] for l in ls]
        ax[0].plot(ls, y, color=cols[c], label=c, lw=1.3)
    ax[0].axvline(24, color='grey', ls='--', lw=0.7); ax[0].axhline(0, color='k', lw=0.5)
    ax[0].set_xlabel('Layer (residual stream output)'); ax[0].set_ylabel('Logit-lens rule − shortcut (letter logits)'); ax[0].set_title('Logit lens'); ax[0].legend(fontsize=6.5, frameon=False)
    sh = d['attn']['share']; cats = ['opt_rule', 'opt_short', 'opt_other', 'cue_letter', 'chain']
    cl = {'opt_rule': 'Rule option', 'opt_short': 'Shortcut option', 'opt_other': 'Other options', 'cue_letter': 'Cue letter', 'chain': 'Rule-chain facts'}
    w = 0.16; cs = ['R-only', 'consistent', 'conflict', 'S-only']
    for j, c in enumerate(cs):
        ys = [sh[c].get(k, {'g7_mean': [0, 0, 0]})['g7_mean'] for k in cats]
        ax[1].bar(np.arange(len(cats)) + (j - 1.5) * w, [y[0] for y in ys], w, color=cols[c], label=c, yerr=np.array([[y[0] - y[1] for y in ys], [y[2] - y[0] for y in ys]]), capsize=1.5, error_kw={'lw': 0.6})
    ax[1].set_xticks(range(len(cats))); ax[1].set_xticklabels([cl[k] for k in cats], rotation=25); ax[1].set_ylabel('Attention from final token (mean of H28–H31)')
    ax[1].set_title('Group-7 attention'); ax[1].legend(fontsize=6.5, frameon=False)
    a = pd.read_parquet(f'results/rev1/arb/{tag}/attn.parquet'); cnd = pd.read_parquet(f'results/rev1/arb/{tag}/cond.parquet')
    x = a[a.cond == 'R+S-conflict'].pivot_table(index='g', columns='cat', values=['h28', 'h29', 'h30', 'h31'])
    g7 = lambda cat: x.xs(cat, axis=1, level=1).mean(1)
    diff = g7('opt_rule') - g7('opt_short')
    cc = cnd[(cnd.cond == 'R+S-conflict') & (cnd.iv == 'none')].set_index('g')
    M = pd.Series([r[f'lp{r.rule}'] - r[f'lp{r.short}'] for _, r in cc.iterrows()], index=cc.index)
    ok = diff.index.intersection(M.index)
    ax[2].scatter(diff[ok], M[ok], s=9, color='#c0392b', alpha=0.7)
    r = d['attn']['conflict_corr_rule_minus_short_attn_vs_margin']
    ax[2].set_xlabel('Group-7 attention: rule − shortcut option'); ax[2].set_ylabel('Conflict margin M (nats)'); ax[2].axhline(0, color='k', lw=0.5); ax[2].axvline(0, color='k', lw=0.5)
    ax[2].set_title(f'Conflict trials (Spearman ρ = {r[0]:.2f})')
    kp = d['keypos'].get('key_patch_conflict_from_consistent', {})
    order = ['all', 'cue_letter', 'after_cue_letter', 'options', 'opt_rule', 'opt_short', 'suffix']
    lab = {'all': 'All', 'cue_letter': 'Cue letter', 'after_cue_letter': 'After cue', 'options': 'All options', 'opt_rule': 'Rule option', 'opt_short': 'Cued option', 'suffix': 'Suffix'}
    vals = [kp[k]['frac_of_allpos_key_patch'] for k in order if k in kp]
    ax[3].bar(range(len(vals)), [v[0] for v in vals], color='#e67e22', yerr=np.array([[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]]), capsize=2, error_kw={'lw': 0.6})
    ax[3].set_xticks(range(len(vals))); ax[3].set_xticklabels([lab[k] for k in order if k in kp], rotation=35, ha='right'); ax[3].axhline(0, color='k', lw=0.5)
    ax[3].set_ylabel('Fraction of all-position\nKV-7 key-patch effect'); ax[3].set_title('Position-specific key patching')
    for i, l in enumerate(letters): tag_(ax[i], l)
    if fig is not None: fig.suptitle(title, fontsize=10, y=1.03); fig.tight_layout(); save(fig, name)


def fig_subsets(name):
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.3))
    for i, (tag, ttl) in enumerate((('inst_chat_s1', 'Qwen3-4B (chat)'), ('base_raw_s1', 'Qwen3-4B-Base (raw)'))):
        sub = A[tag]['subsets']; keys = ['graph|R+S-conflict', 'graph|R-only', 'retrieval|R+S-conflict', 'retrieval|R-only']
        lab = ['Graph conflict', 'Graph R-only', 'Retrieval conflict', 'Retrieval R-only']
        x = np.arange(len(keys)); w = 0.27
        ax[i].bar(x - w, [sub[k]['sum_singles'] for k in keys], w, color='#bdc3c7', label='Sum of single-head damages')
        ax[i].bar(x, [sub[k]['full_group'] for k in keys], w, color='#34495e', label='Joint ablation of H28–H31',
                  yerr=np.array([[sub[k]['full_group'] - sub[k]['full_group_ci'][1] for k in keys], [sub[k]['full_group_ci'][2] - sub[k]['full_group'] for k in keys]]), capsize=2, error_kw={'lw': 0.6})
        pos_b, neg_b, net = np.zeros(len(keys)), np.zeros(len(keys)), np.zeros(len(keys))
        hc = {'29': '#7b241c', '31': '#cb4335', '28': '#f1948a', '30': '#fadbd8'}
        for h in ('29', '31', '28', '30'):
            v = np.array([sub[k]['shapley'][h] for k in keys]); vp, vn = np.clip(v, 0, None), np.clip(v, None, 0)
            ax[i].bar(x + w, vp, w, bottom=pos_b, color=hc[h], edgecolor='white', linewidth=0.3, label=f'Shapley H{h}' if i == 0 else None)
            ax[i].bar(x + w, vn, w, bottom=neg_b, color=hc[h], edgecolor='white', linewidth=0.3)
            pos_b += vp; neg_b += vn; net += v
        ax[i].scatter(x + w, net, marker='_', s=90, linewidths=1.6, color='k', zorder=5, label='Net Shapley sum (= joint)' if i == 0 else None)
        ax[i].axhline(0, color='k', lw=0.6)
        ax[i].set_xticks(x); ax[i].set_xticklabels(lab, rotation=15); ax[i].set_ylabel('Damage / mean R-only margin'); ax[i].set_title(ttl)
    _h, _l = ax[0].get_legend_handles_labels(); fig.legend(_h, _l, fontsize=6.5, frameon=False, loc='upper center', ncol=7, bbox_to_anchor=(0.5, 1.0))
    for i, l in enumerate('ab'): tag_(ax[i], l)
    fig.tight_layout(rect=[0, 0, 1, 0.9]); save(fig, name)


def fig_crossmodel(name):
    sc = json.load(open(f'{S}/scan_summary.json'))
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.4))
    for i, (tag, ttl) in enumerate((('q8b_chat_s1', 'Qwen3-8B (chat)'), ('mistral_chat_s1', 'Mistral-7B-Instruct (chat)'))):
        L = sc[tag]['layers']; ls = sorted(int(l) for l in L)
        ax[i].plot(ls, [L[str(l)]['attn_ko_N'] for l in ls], color='#c0392b', label='Attention-block ablation, N')
        ax[i].plot(ls, [L[str(l)]['attn_patch_rec'] for l in ls], color='#2980b9', label='Attention-block patch recovery')
        ax[i].plot(ls, [L[str(l)]['resid_patch_rec'] for l in ls], color='#7f8c8d', ls='--', label='Residual patch recovery')
        ax[i].axhline(0, color='k', lw=0.5); ax[i].set_xlabel('Layer'); ax[i].set_ylabel('Fraction'); ax[i].set_title(ttl)
    ax[0].legend(fontsize=6.5, frameon=False)
    rows = [('Qwen3-4B L24', 'inst_chat_s1', None), ('Qwen3-8B L24', 'q8b_chat_s1', None), ('Mistral L16', 'mistral_chat_s1_L16', None), ('Mistral L19', 'mistral_chat_s1_L19', None)]
    shares = []
    for lab, tag, _ in rows:
        if tag == 'inst_chat_s1':
            sd = json.load(open(f'{S}/seeds_summary.json'))['Qwen3-4B chat']['seed1']
            d = pd.read_parquet('results/p0/p0_2/inst_chat/graph_main.parquet'); P = d.pivot_table(index='g', columns=['kind', 'key'], values='v')
            cf, ro = P[('base', 'conflict')], P[('base', 'ronly')]
            hd = {h: float(((cf - P[('head_ko', str(h))]) / ro.mean()).mean()) for h in range(32)}
            pos = {h: v for h, v in hd.items() if v > 0}; sh = [sum(v for h, v in pos.items() if h // 4 == k) / sum(pos.values()) for k in range(8)]
        else:
            s_ = A[tag]['core']['group_share_of_positive_head_damage']; sh = [s_.get(str(k), s_.get(k)) for k in range(8)]
        shares.append(sh)
    im = ax[2].imshow(np.array(shares), cmap='Reds', vmin=0, vmax=1, aspect='auto')
    ax[2].set_yticks(range(len(rows))); ax[2].set_yticklabels([r[0] for r in rows]); ax[2].set_xticks(range(8)); ax[2].set_xlabel('Key-value group')
    for i_ in range(len(rows)):
        for k in range(8): ax[2].text(k, i_, f'{shares[i_][k]:.2f}', ha='center', va='center', fontsize=6.5, color='white' if shares[i_][k] > 0.5 else 'black')
    ax[2].set_title('Share of positive head-level damage'); plt.colorbar(im, ax=ax[2], fraction=0.04)
    for i, l in enumerate('abc'): tag_(ax[i], l)
    fig.tight_layout(); save(fig, name)


def fig_seeds(name):
    sd = json.load(open(f'{S}/seeds_summary.json'))
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.3))
    keys = [('block_N', 'Block ablation N'), ('grp7_N', 'Group-7 ablation N'), ('grp7_patch_frac_block', 'Group-7 patch / block gain'), ('k7_patch_frac_block_allpos', 'KV-7 key patch / block gain'), ('k7_ko_N', 'KV-7 key ablation N')]
    for i, m in enumerate(('Qwen3-4B chat', 'Qwen3-4B-Base raw')):
        for j, s in enumerate(('seed1', 'seed2', 'seed3')):
            if s not in sd[m]: continue
            v = [sd[m][s].get(k) for k, _ in keys]
            x = np.arange(len(keys)) + (j - 1) * 0.25
            y = [vv[0] if vv else np.nan for vv in v]; lo = [vv[0] - vv[1] if vv else 0 for vv in v]; hi = [vv[2] - vv[0] if vv else 0 for vv in v]
            ax[i].bar(x, y, 0.25, yerr=[lo, hi], capsize=1.5, error_kw={'lw': 0.6}, label=f'Dataset {s[-1]}', color=['#34495e', '#7f8c8d', '#bdc3c7'][j])
        ax[i].set_xticks(range(len(keys))); ax[i].set_xticklabels([k[1] for k in keys], rotation=20, ha='right'); ax[i].set_title(m); ax[i].axhline(0, color='k', lw=0.5)
    ax[0].legend(fontsize=7, frameon=False)
    for i, l in enumerate('ab'): tag_(ax[i], l)
    fig.tight_layout(); save(fig, name)


ARMC = {'A': '#7f8c8d', 'B': '#c0392b', 'C': '#2980b9', 'D': '#8e44ad'}
ARML = {'A': 'A general', 'B': 'B true repair', 'C': 'C sham repair', 'D': 'D wrong repair'}


def fig_lora_arb(name):
    D = pd.read_csv(f'{S}/lora_arb_table.csv')
    ch = D[D.fmt == 'chat']; base = ch[ch.arm == 'base']; inst = ch[ch.arm == 'Qwen3-4B']
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.3))
    for arm in ('A', 'B', 'C', 'D'):
        x = ch[ch.arm == arm]
        if not len(x): continue
        gm = x.select_dtypes('number').drop(columns=['step']).groupby(x.step).agg(['mean', 'min', 'max'])
        for i, k in enumerate(('acc_Ronly', 'Ronly_rel_damage_grp7', 'grp7_share')):
            st = [0] + list(gm.index); y0 = float(base[k].iloc[0]) if len(base) else np.nan
            m = [y0] + list(gm[(k, 'mean')]); lo = [y0] + list(gm[(k, 'min')]); hi = [y0] + list(gm[(k, 'max')])
            ax[i].plot(range(len(st)), m, '-o', ms=3, color=ARMC[arm], label=ARML[arm]); ax[i].fill_between(range(len(st)), lo, hi, color=ARMC[arm], alpha=0.12)
            ax[i].set_xticks(range(len(st))); ax[i].set_xticklabels(st)
    for i, (k, lab) in enumerate((('acc_Ronly', 'R-only accuracy (chat)'), ('Ronly_rel_damage_grp7', 'Group-7 damage / R-only margin'), ('grp7_share', 'Group-7 share of head damage'))):
        if len(inst): ax[i].axhline(float(inst[k].iloc[0]), color='k', ls='--', lw=0.8, label='Qwen3-4B')
        ax[i].set_xlabel('Fine-tuning step'); ax[i].set_ylabel(lab)
    ax[0].axhline(0.25, color='grey', ls=':', lw=0.8); ax[0].legend(fontsize=6.5, frameon=False)
    x = ch[ch.step > 0]
    for arm in ('A', 'B', 'C', 'D'):
        xx = x[x.arm == arm]; ax[3].scatter(xx.acc_Ronly, xx.Ronly_rel_damage_grp7, s=14, color=ARMC[arm], label=ARML[arm])
    if len(base): ax[3].scatter(base.acc_Ronly, base.Ronly_rel_damage_grp7, marker='s', color='k', s=20, label='Base (chat)')
    if len(inst): ax[3].scatter(inst.acc_Ronly, inst.Ronly_rel_damage_grp7, marker='*', color='k', s=60, label='Qwen3-4B')
    ax[3].set_xlabel('R-only accuracy (chat)'); ax[3].set_ylabel('Group-7 damage / own R-only margin'); ax[3].set_title('Competence vs. reliance')
    ax[0].set_title('Task competence'); ax[1].set_title('Necessity'); ax[2].set_title('Localization')
    for i, l in enumerate('abcd'): tag_(ax[i], l)
    fig.tight_layout(); save(fig, name)


def _long_df(src):
    import glob
    fs = sorted(glob.glob(f'results/rev1/rescan/{src}/*.csv')) if os.path.isdir(f'results/rev1/rescan/{src}') else [f'results/rev1/rescan/{src}.csv']
    fs = [f for f in fs if os.path.exists(f) and os.path.getsize(f) > 0]
    if not fs: return None
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    d['step'] = d.model.str.extract(r'@(\d+)')[0].astype(float)
    d['arm'] = d.model.str.extract(r'^(general_sft|correction_sft|sham_correction|wrong_repair_sd|wrong_repair_fm|wrong_repair)')[0].map({'general_sft': 'A', 'correction_sft': 'B', 'sham_correction': 'C', 'wrong_repair': 'D', 'wrong_repair_sd': 'D2', 'wrong_repair_fm': 'D3'})
    d['seed'] = d.model.str.extract(r'seed(\d+)')[0].astype(float)
    d['monE_frac_gap'] = -d['monE_disc'] / (d['E_err'] - d['E_clean'])
    return d


def fig_long(name):
    L = json.load(open(f'{S}/long_summary.json'))
    orig = pd.read_csv('results/p0/p0_3_rescan_v2.csv'); orig['step'] = orig.model.str.extract(r'@(\d+)')[0].astype(float)
    orig['arm'] = orig.model.str.extract(r'^(general_sft|correction_sft|sham_correction)')[0].map({'general_sft': 'A', 'correction_sft': 'B', 'sham_correction': 'C'})
    orig['seed'] = orig.model.str.extract(r'seed(\d+)')[0].astype(float)
    new = _long_df('bf16_new')
    D = pd.concat([orig, new], ignore_index=True) if new is not None else orig
    b0 = D[D.step == 0].iloc[0]
    fig, ax = plt.subplots(2, 3, figsize=(14, 7))
    a = ax[0, 0]
    for arm in ('A', 'B', 'C', 'D'):
        x = D[(D.arm == arm) & (D.step > 0)]
        if not len(x): continue
        gm = x.groupby('step').ctl_disc.agg(['mean', 'min', 'max']); st = [0] + list(gm.index)
        xs = np.log1p(st); a.plot(xs, [b0.ctl_disc] + list(gm['mean']), '-o', ms=3, color=ARMC[arm], label=f"{ARML[arm]} (n = {x.seed.nunique()})")
        a.fill_between(xs, [b0.ctl_disc] + list(gm['min']), [b0.ctl_disc] + list(gm['max']), color=ARMC[arm], alpha=0.1)
    ref = L.get('instruct_ref', {}).get('bf16_orig', {}).get('ctl_disc')
    if ref is not None: a.axhline(ref, color='k', ls='--', lw=0.8, label='Qwen3-4B')
    a.set_xticks(np.log1p([0, 10, 50, 200, 1000])); a.set_xticklabels([0, 10, 50, 200, 1000]); a.set_xlabel('Step'); a.set_ylabel('L22 MLP ablation, error − clean (nats)'); a.set_title('L22 recruitment (bf16)'); a.legend(fontsize=6, frameon=False)
    a = ax[0, 1]; key = 'bf16_all' if 'bf16_all' in L else 'bf16_orig'; sl = L[key]['run_slopes']['ctl_disc']
    for j, arm in enumerate(('A', 'B', 'C', 'D')):
        v = [x for k, x in sl.items() if k.split('_')[0] == arm]
        if not v: continue
        a.scatter(np.full(len(v), j) + np.random.default_rng(j).uniform(-0.08, 0.08, len(v)), v, color=ARMC[arm], s=18); a.plot([j - 0.2, j + 0.2], [np.mean(v)] * 2, color='k', lw=1.5)
    a.axhline(0, color='k', lw=0.5); a.set_xticks(range(4)); a.set_xticklabels([ARML[k] for k in 'ABCD'], rotation=15); a.set_ylabel('Run slope vs log(1 + step)'); a.set_title('Per-run slopes')
    a = ax[0, 2]; dr = L.get('dose_response', {}).get('ctl_disc')
    if dr:
        fr = {'C': 0, 'G25': .25, 'G50': .5, 'G75': .75, 'B': 1}
        for k, v in dr['per_run'].items():
            arm = k.split('_')[0]; a.scatter(fr[arm], v, color='#555', s=14)
        a.plot(list(fr.values()), [dr['arm_mean'][k] for k in fr], '-o', color='#c0392b')
        a.set_xlabel('Fraction of true-repair targets'); a.set_ylabel('Run slope (L22 effect)'); a.set_title(f"Dose response (slope {dr['slope_vs_fraction']:.3f})".replace('-', '−')); a.axhline(0, color='k', lw=0.5)
    a = ax[1, 0]
    if 'bf16_vs_fp32_agreement' in L:
        fp = pd.read_csv('results/rev1/rescan/fp32_orig.csv'); m = orig.merge(fp, on='model', suffixes=('_bf', '_fp')); m = m[m.model.str.extract(r'@(\d+)')[0].astype(float).fillna(0) > 0]
        a.scatter(m.ctl_disc_bf, m.ctl_disc_fp, s=12, color='#34495e'); lim = [min(m.ctl_disc_bf.min(), m.ctl_disc_fp.min()), max(m.ctl_disc_bf.max(), m.ctl_disc_fp.max())]
        a.plot(lim, lim, 'k--', lw=0.7); a.set_xlabel('bfloat16'); a.set_ylabel('float32'); a.set_title(f"L22 effect, {len(m)} checkpoints, r = {L['bf16_vs_fp32_agreement']['ctl_disc']['pearson_r']:.2f}")
    a = ax[1, 1]; fpD = _long_df('fp32_orig')
    if fpD is not None:
        bb = fpD[fpD.model == 'base@0']
        for arm in ('A', 'B', 'C'):
            x = fpD[(fpD.arm == arm) & (fpD.step > 0)]; gm = x.select_dtypes('number').drop(columns=['step']).groupby(x.step).agg(['mean', 'min', 'max']); st = [0] + list(gm.index); xs = np.log1p(st)
            y0 = float(bb.probe_auc_L22mlp.iloc[0]) if len(bb) else np.nan
            a.plot(xs, [y0] + list(gm[('probe_auc_L22mlp', 'mean')]), '-o', ms=3, color=ARMC[arm], label=ARML[arm])
            a.fill_between(xs, [y0] + list(gm[('probe_auc_lo_L22mlp', 'mean')]), [y0] + list(gm[('probe_auc_hi_L22mlp', 'mean')]), color=ARMC[arm], alpha=0.1)
        a2 = a.twinx()
        for arm in ('A', 'B', 'C'):
            x = fpD[(fpD.arm == arm) & (fpD.step > 0)]; gm = x.groupby('step').ctl_disc.mean(); st = [0] + list(gm.index)
            a2.plot(np.log1p(st), [float(bb.ctl_disc.iloc[0]) if len(bb) else np.nan] + list(gm), ':', color=ARMC[arm])
        a2.set_ylabel('L22 ablation effect (dotted, nats)')
        a.set_xticks(np.log1p([0, 10, 50, 200, 1000])); a.set_xticklabels([0, 10, 50, 200, 1000]); a.set_xlabel('Step'); a.set_ylabel('L22 MLP probe AUC (solid; band 95% CI)'); a.set_title('L22 decodability vs. causal effect (fp32)'); _h, _l = a.get_legend_handles_labels(); a2.legend(_h, _l, fontsize=6.5, frameon=True, framealpha=0.9, edgecolor='none', loc='lower left')
        a = ax[1, 2]
        for arm in ('A', 'B', 'C'):
            x = fpD[(fpD.arm == arm) & (fpD.step > 0)]; gm = x.groupby('step').monE_frac_gap.agg(['mean', 'min', 'max']); st = [0] + list(gm.index); xs = np.log1p(st)
            y0 = float(bb.monE_frac_gap.iloc[0]) if len(bb) else np.nan
            a.plot(xs, [y0] + list(gm['mean']), '-o', ms=3, color=ARMC[arm], label=ARML[arm]); a.fill_between(xs, [y0] + list(gm['min']), [y0] + list(gm['max']), color=ARMC[arm], alpha=0.1)
        a.set_xticks(np.log1p([0, 10, 50, 200, 1000])); a.set_xticklabels([0, 10, 50, 200, 1000]); a.set_xlabel('Step'); a.set_ylabel('L20 ablation: fraction of error−clean E gap removed'); a.set_title('L20 → E effect, scale-free (fp32)'); a.axhline(0, color='k', lw=0.5)
    for i, l in enumerate('abcdef'): tag_(ax.flat[i], l)
    fig.tight_layout(); save(fig, name)


def fig_probe(name):
    P = json.load(open(f'{S}/probe_ctrl_summary.json'))['inst']
    mods = [('L20', 'L20'), ('L22mlp', 'L22 MLP'), ('L24attn', 'L24 attn'), ('L25attn', 'L25 attn')]
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.4))
    cats = [('by_type_offset', 'Offset'), ('by_type_carry', 'Carry'), ('by_type_sign', 'Sign')]
    for j, (k, lab) in enumerate(cats):
        v = [P[m][k] for m, _ in mods]
        ax[0].bar(np.arange(4) + (j - 1) * 0.25, [x[0] for x in v], 0.25, label=lab, yerr=np.array([[x[0] - x[1] for x in v], [x[2] - x[0] for x in v]]), capsize=1.5, error_kw={'lw': 0.6})
    for j, (k, lab) in enumerate(cats):
        sb = P[f"surface_baseline_auc_{k.split('_')[-1]}"][0]; ax[0].plot([-0.5, 3.5], [sb, sb], ls=':', lw=0.9, color=f'C{j}')
    ax[0].set_xticks(range(4)); ax[0].set_xticklabels([m[1] for m in mods]); ax[0].set_ylim(0.4, 1.02); ax[0].axhline(0.5, color='k', lw=0.5); ax[0].set_ylabel('Probe AUC'); ax[0].set_title('By error type (dotted: surface baseline)'); ax[0].legend(fontsize=6.5, frameon=False)
    ks = [('orig_error_vs_clean', 'Error vs clean'), ('surface_residualized_auc', 'Surface regressed out'), ('transfer_error_vs_valuematched_clean', 'Error vs value-matched clean'), ('valuematched_clean_vs_clean', 'Value-matched vs clean')]
    for j, (k, lab) in enumerate(ks):
        v = [P[m][k] for m, _ in mods]
        ax[1].bar(np.arange(4) + (j - 1.5) * 0.2, [x[0] for x in v], 0.2, label=lab, yerr=np.array([[x[0] - x[1] for x in v], [x[2] - x[0] for x in v]]), capsize=1.5, error_kw={'lw': 0.6})
    bc = P['behavior_C_auc']
    ax[1].set_xticks(range(4)); ax[1].set_xticklabels([m[1] for m in mods]); ax[1].set_ylim(0.4, 1.0); ax[1].axhline(0.5, color='k', lw=0.5); ax[1].set_ylabel('AUC'); ax[1].set_title(f"Controls (behaviour: {bc['error_vs_clean'][0]:.2f} vs {bc['error_vs_vmatch_inrange'][0]:.2f})"); ax[1].legend(fontsize=6, frameon=False)
    ks = [('orig_error_vs_clean', 'Original'), ('template_transfer_T1', 'T1'), ('template_transfer_T2', 'T2'), ('template_transfer_T3', 'T3')]
    for j, (k, lab) in enumerate(ks):
        v = [P[m][k] for m, _ in mods]
        ax[2].bar(np.arange(4) + (j - 1.5) * 0.2, [x[0] for x in v], 0.2, label=lab, yerr=np.array([[x[0] - x[1] for x in v], [x[2] - x[0] for x in v]]), capsize=1.5, error_kw={'lw': 0.6})
    ax[2].set_xticks(range(4)); ax[2].set_xticklabels([m[1] for m in mods]); ax[2].set_ylim(0.35, 1.0); ax[2].axhline(0.5, color='k', lw=0.5); ax[2].set_ylabel('AUC'); ax[2].set_title('Transfer to new templates'); ax[2].legend(fontsize=6.5, frameon=False)
    for i, l in enumerate('abc'): tag_(ax[i], l)
    fig.tight_layout(); save(fig, name)


if __name__ == '__main__':
    which = sys.argv[1:] or ['arb']
    if 'main4' in which: fig_main4('Fig4_selection')
    if 'lora' in which: fig_lora_arb('FigR6_lora_arbitration')
    if 'long' in which: fig_long('FigR7_longitudinal')
    if 'probe' in which: fig_probe('FigR8_probe_controls')
    if 'cross' in which: fig_crossmodel('FigR5_cross_model')
    if 'seeds' in which: fig_seeds('FigR4_cross_dataset')
    if 'arb' in which:
        fig_cond('inst_chat_s1', 'FigR1_condition_specificity_inst', 'Qwen3-4B, chat format (n = 96 held-out groups)')
        fig_cond('base_raw_s1', 'FigR1b_condition_specificity_base', 'Qwen3-4B-Base, raw format (n = 96 held-out groups)')
        fig_mech('inst_chat_s1', 'FigR2_selection_mechanism_inst', 'Qwen3-4B, chat format')
        fig_mech('base_raw_s1', 'FigR2b_selection_mechanism_base', 'Qwen3-4B-Base, raw format', letters='defg')
        fig_subsets('FigR3_head_interactions')
    print('ok')
