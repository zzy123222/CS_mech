orig = [f'formal:{a}_seed{s}' for a in ('general_sft', 'correction_sft', 'sham_correction') for s in (1, 2, 3)]
L = []
L.append('v01_probe_inst|analysis/rev1/rev1_probe_ctrl.py --model Qwen/Qwen3-4B --tag inst')
L.append('v02_probe_base|analysis/rev1/rev1_probe_ctrl.py --model Qwen/Qwen3-4B-Base --tag base')
L.append('v03_fp32_orig|analysis/rev1/rev1_rescan.py --runs ' + ' '.join(orig) + ' --include_base --include_instruct --dtype float32 --out results/rev1/rescan/fp32_orig.csv')
for st in (50, 200, 1000):
    for a in ('correction_sft', 'sham_correction', 'general_sft'):
        for s in (1, 2, 3):
            L.append(f't_{a}_{s}_{st}|analysis/rev1/rev1_arb.py --model Qwen/Qwen3-4B-Base --adapter posttraining/results/formal/{a}_seed{s}/step_{st:04d} --fmt chat --tag lora_{a}_seed{s}_at{st}_chat --n_groups 64 --n_beh 200 --parts core')
L.append('t_base_chat64|analysis/rev1/rev1_arb.py --model Qwen/Qwen3-4B-Base --fmt chat --tag lora_base_at0_chat --n_groups 64 --n_beh 200 --parts core')
L.append('t_inst_chat64|analysis/rev1/rev1_arb.py --model Qwen/Qwen3-4B --fmt chat --tag lora_inst_chat --n_groups 64 --n_beh 200 --parts core')
for a in ('correction_sft', 'sham_correction', 'general_sft'):
    for s in (1, 2, 3):
        L.append(f'r_{a}_{s}_1000|analysis/rev1/rev1_arb.py --model Qwen/Qwen3-4B-Base --adapter posttraining/results/formal/{a}_seed{s}/step_1000 --fmt raw --tag lora_{a}_seed{s}_at1000_raw --n_groups 64 --n_beh 200 --parts core')
L.append('t_base_raw64|analysis/rev1/rev1_arb.py --model Qwen/Qwen3-4B-Base --fmt raw --tag lora_base_at0_raw --n_groups 64 --n_beh 200 --parts core')
open('q_add.txt', 'w').write('\n'.join(L) + '\n')
print(len(L))
