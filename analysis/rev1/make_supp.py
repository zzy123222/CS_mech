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
ct = pd.DataFrame(ct); ct['contrast'] = ct.contrast.str.replace('D2', 'D′').str.replace('D3', 'D″')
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
readme = pd.DataFrame({'sheet': ['arm labels','run_slopes_L22', 'run_slopes_all', 'arm_contrasts', 'checkpoints', 'E_scale', 'lora_arbitration', 'lora_cluster_inference', 'target_matching'],
                       'content': ["Arms: A general instructions; B true repair; C sham repair; D wrong repair (same erroneous claim, incorrect repair); D′ wrong repair with same-domain attribute (seeds 1–6); D″ wrong repair with one fixed same-domain attribute per subject, matched to B in target frequency (seeds 1–12). In the code these arms are called D2 and D3.",'Per-seed slope of the condition-specific L22 MLP ablation effect against log(1 + step), by arm (bfloat16 checkpoint protocol; Fig. 11b, Table 7).',
                                   'Per-seed slopes for all longitudinal metrics.',
                                   'All arm contrasts: difference in mean slope, run-bootstrap 95% CI, run-label permutation p, exact seed-paired sign-flip p and paired t-test p.',
                                   'All re-scanned checkpoint metrics (verification task).',
                                   'Scale of the internal readout E (Appendix Table A.7).',
                                   'Arbitration-circuit measures at each tracked LoRA checkpoint (Section 4.6, Fig. 7).',
                                   'Cluster-aware inference for the association between R-only accuracy and relative group-7 damage.',
                                   'Matching statistics of the correction targets (Appendix A.5).']})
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
print('saved', OUT, main.shape, ct.shape, ck.shape)
