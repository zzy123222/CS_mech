order = ['wrong_repair:1', 'wrong_repair:2', 'wrong_repair:3', 'correction_sft:4', 'sham_correction:4', 'wrong_repair:4', 'general_sft:4',
         'correction_sft:5', 'sham_correction:5', 'wrong_repair:5', 'correction_sft:6', 'sham_correction:6', 'wrong_repair:6', 'general_sft:5', 'general_sft:6']
L = []
for j in order:
    a, s = j.split(':'); run = f'{a}_seed{s}'
    L.append(f'n_bf16_{run}|analysis/rev1/rev1_rescan.py --runs rev1:{run} --dtype bfloat16 --wait --out results/rev1/rescan/bf16_new/{run}.csv')
    L.append(f'n_fp32_{run}|analysis/rev1/rev1_rescan.py --runs rev1:{run} --dtype float32 --wait --out results/rev1/rescan/fp32_new/{run}.csv')
open('q_add.txt', 'w').write('\n'.join(L) + '\n')
