import json, sys, glob, os
import pandas as pd
sys.path.insert(0, 'analysis/rev1')
from an_long import load, tidy
OUT = sys.argv[1]
S = 'results/rev1/summary'
L = json.load(open(f'{S}/long_summary.json'))
b = L['bf16_all']
ARMN = {'A': 'A general', 'B': 'B true repair', 'C': 'C sham repair', 'D': 'D wrong repair', 'D2': "D' same-domain wrong repair"}
rs = []
for k, d in b['run_slopes'].items():
    for run, v in d.items():
        arm, sd = run.split('_')
        rs.append({'metric': k, 'arm': arm, 'seed': int(sd), 'slope_vs_log1p_step': v})
rs = pd.DataFrame(rs); rs['arm'] = rs.arm.replace({'D2': 'D′', 'D3': 'D″'})
main = rs[rs.metric == 'ctl_disc'].pivot(index='seed', columns='arm', values='slope_vs_log1p_step').sort_index()
ct = []
for k, d in b['contrasts'].items():
    for c, v in d.items():
        if v is None: continue
        r = {'metric': k, 'contrast': c, 'diff': v['diff'], 'boot_lo': v['boot_ci'][0], 'boot_hi': v['boot_ci'][1], 'perm_p': v['perm_p_two_sided'], 'perm_method': v.get('perm_method', 'exact'), 'n_a': v['n'][0], 'n_b': v['n'][1]}
        if 'paired' in v: r.update({'paired_n': len(v['paired']['seeds']), 'paired_mean_diff': v['paired']['mean_diff'], 'paired_boot_lo': v['paired'].get('paired_boot_ci', [None, None])[0], 'paired_boot_hi': v['paired'].get('paired_boot_ci', [None, None])[1], 'signflip_p': v['paired']['signflip_p'], 'paired_t_p': v['paired']['paired_t_p'], 'n_negative': v['paired']['n_negative']})
        ct.append(r)
ct = pd.DataFrame(ct)
SEC = [k for k in ('B-D', 'D-C', 'B-A', 'C-A', 'D-A', 'B-D2', 'D2-C', 'B-D3', 'D3-C') if ((ct.metric == 'ctl_disc') & (ct.contrast == k) & ct.signflip_p.notna()).any()]
_ps = sorted((float(ct[(ct.metric == 'ctl_disc') & (ct.contrast == k)].signflip_p.iloc[0]), k) for k in SEC); _holm, _run = {}, 0.0
for _i, (_p, _k) in enumerate(_ps):
    _run = max(_run, min(1.0, (len(_ps) - _i) * _p)); _holm[_k] = _run
_rev = lambda c: '-'.join(c.split('-')[::-1])
_lb = lambda c: c.replace('-', '–').replace('D2', 'D′').replace('D3', 'D″')
ct['role'] = ['primary (not adjusted)' if (m == 'ctl_disc' and c == 'B-C') else ('secondary, Holm family of %d' % len(SEC) if (m == 'ctl_disc' and c in _holm)
              else ('reversed sign of ' + _lb(_rev(c)) + ' (same test)' if (m == 'ctl_disc' and (_rev(c) in _holm or _rev(c) == 'B-C')) else ('exploratory, not reported in Table 7, not adjusted' if m == 'ctl_disc' else 'secondary readout, not adjusted'))) for m, c in zip(ct.metric, ct.contrast)]
ct['holm_p'] = [(_holm.get(c) if m == 'ctl_disc' else None) for m, c in zip(ct.metric, ct.contrast)]
ct['contrast'] = ct.contrast.str.replace('D2', 'D′').str.replace('D3', 'D″')
R = 'results/rev1/rescan'
parts = []
for src, proto in ((f'results/p0/p0_3_rescan_v2.csv', 'bf16 (original pipeline)'), (f'{R}/bf16_new.csv', 'bf16 (revision pipeline)'), (f'{R}/fp32_orig.csv', 'float32'), (f'{R}/bf16_grad.csv', 'bf16 dose response')):
    d = load(src, proto)
    if d is not None: parts.append(tidy(d))
ck = pd.concat(parts, ignore_index=True)
keep = ['proto', 'model', 'arm', 'seed', 'step', 'ctl_err', 'ctl_clean', 'ctl_disc', 'AUC', 'balanced_acc', 'probe_auc_L20', 'probe_auc_L22mlp', 'probe_auc_L24attn', 'probe_auc_L25attn', 'E_err', 'E_clean', 'E_sd_probe', 'resid_norm_L35', 'monE_disc', 'monE_disc_norm', 'monE_frac_gap']
ck = ck[[c for c in keep if c in ck.columns]].sort_values(['proto', 'arm', 'seed', 'step'])
esc = []
for k, d in L.get('escale_bf16_new', {}).items():
    if not isinstance(d, dict) or k == 'runs_per_arm': continue
    for key, v in d.items():
        if isinstance(v, list): esc.append({'quantity': k, 'arm_step': key, 'mean': v[0], 'min': v[1], 'max': v[2], 'n_runs': v[3]})
lora = pd.read_csv(f'{S}/lora_arb_table.csv')
la = json.load(open(f'{S}/lora_arb_summary.json'))
tm = json.load(open('results/rev1/sft_audit/target_matching.json'))
tmr = [{'arm': a, **{k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in tm[a].items()}} for a in ('correction_sft', 'sham_correction', 'wrong_repair', 'wrong_repair_sd', 'wrong_repair_fm') if a in tm]
_lab = {'sham_correction': 'C', 'wrong_repair': 'D', 'wrong_repair_sd': 'D′', 'wrong_repair_fm': 'D″'}
rfq = pd.DataFrame([{'arm': _lab[a], **v} for a, v in tm.get('rank_frequency_vs_B', {}).items()])
tb = json.load(open(f'{S}/token_baseline.json'))
tbr = [{'comparison': 'error vs clean (all types)', 'n_pairs': tb['n_pairs'], 'auc': tb['error_vs_clean'][0], 'ci_lo': tb['error_vs_clean'][1], 'ci_hi': tb['error_vs_clean'][2], **tb['threshold_metrics']['all']}]
tbr += [{'comparison': f'error vs clean ({t})', 'n_pairs': 200, 'auc': tb['by_type'][t][0], 'ci_lo': tb['by_type'][t][1], 'ci_hi': tb['by_type'][t][2], **tb['threshold_metrics'][t]} for t in ('offset', 'sign', 'carry')]
tbr += [{'comparison': 'error vs value-matched clean, in-range, trained directly (Table 5)', 'n_pairs': tb['n_vmatch_inrange_pairs'], 'auc': tb['error_vs_value_matched_inrange_trained'][0], 'ci_lo': tb['error_vs_value_matched_inrange_trained'][1], 'ci_hi': tb['error_vs_value_matched_inrange_trained'][2]},
        {'comparison': 'error vs value-matched clean, in-range, transfer from error-vs-clean training', 'n_pairs': tb['n_vmatch_inrange_pairs'], 'auc': tb['error_vs_value_matched_inrange_transfer'][0], 'ci_lo': tb['error_vs_value_matched_inrange_transfer'][1], 'ci_hi': tb['error_vs_value_matched_inrange_transfer'][2]},
        {'comparison': 'error vs value-matched clean, all constructible pairs incl. out-of-range operands, trained directly', 'n_pairs': tb['n_vmatch_pairs'], 'auc': tb['error_vs_value_matched'][0], 'ci_lo': tb['error_vs_value_matched'][1], 'ci_hi': tb['error_vs_value_matched'][2]}]
tbr = pd.DataFrame(tbr); tbi = pd.DataFrame([{'setting': k, 'value': v} for k, v in tb['implementation'].items()])
readme = pd.DataFrame({'sheet': ['arm labels','run_slopes_L22', 'run_slopes_all', 'arm_contrasts', 'checkpoints', 'E_scale', 'lora_arbitration', 'lora_cluster_inference', 'target_matching', 'target_rank_frequency', 'token_baseline', 'token_baseline_settings'],
                       'content': ["Arms: A general instructions; B true repair; C sham repair; D wrong repair (same erroneous claim, incorrect repair); D′ wrong repair with same-domain attribute (seeds 1–6); D″ wrong repair with one fixed same-domain attribute per subject, matched to B in target frequency (seeds 1–12). In the code these arms are called D2 and D3.",'Per-seed slope of the condition-specific L22 MLP ablation effect against log(1 + step), by arm (bfloat16 checkpoint protocol; Fig. 11b, Table 7).',
                                   'Per-seed slopes for all longitudinal metrics.',
                                   'All arm contrasts: difference in mean slope, run-bootstrap 95% CI, run-label permutation p, seed-paired mean difference with paired bootstrap 95% CI, exact seed-paired sign-flip p, paired t-test p, role and Holm-adjusted p. For the L22 effect (metric ctl_disc), B–C is the primary comparison and the other arm contrasts form one Holm family (as in Table 7); contrasts of other metrics are secondary and not adjusted.',
                                   'All re-scanned checkpoint metrics (verification task).',
                                   'Scale of the internal readout E (Appendix Table A.7).',
                                   'Arbitration-circuit measures at each tracked LoRA checkpoint (Section 4.6, Fig. 7).',
                                   'Cluster-aware inference for the association between R-only accuracy and relative group-7 damage.',
                                   'Matching statistics of the correction targets (Appendix A.5).',
                                   'Rank-frequency profile of the full correction targets of each arm compared with arm B within the same seed: Jensen–Shannon divergence (bits), maximum count difference and Pearson correlation of the rank-frequency profiles (Appendix A.9, Table A.8).',
                                   'Tokenization-aware probe baseline (token-ID unigrams and bigrams plus token counts): AUC with 95% CI over pairs, balanced accuracy, sensitivity and specificity at the default threshold (Section 4.8, Table 5).',
                                   'Implementation settings of the tokenization-aware baseline (Section 3.6).']})
with pd.ExcelWriter(OUT) as w:
    readme.to_excel(w, sheet_name='README', index=False)
    main.reset_index().to_excel(w, sheet_name='run_slopes_L22', index=False)
    rs.to_excel(w, sheet_name='run_slopes_all', index=False)
    ct.to_excel(w, sheet_name='arm_contrasts', index=False)
    ck.to_excel(w, sheet_name='checkpoints', index=False)
    pd.DataFrame(esc).to_excel(w, sheet_name='E_scale', index=False)
    lora.to_excel(w, sheet_name='lora_arbitration', index=False)
    pd.DataFrame([la.get('cluster_inference_rel_damage_vs_acc', {})]).to_excel(w, sheet_name='lora_cluster_inference', index=False)
    pd.DataFrame(tmr).to_excel(w, sheet_name='target_matching', index=False)
    rfq.to_excel(w, sheet_name='target_rank_frequency', index=False)
    tbr.to_excel(w, sheet_name='token_baseline', index=False)
    tbi.to_excel(w, sheet_name='token_baseline_settings', index=False)
print('saved', OUT, main.shape, ct.shape, ck.shape)
