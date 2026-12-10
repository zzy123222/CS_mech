runs = [('wrong_repair', s) for s in range(1, 7)] + [(a, s) for a in ('correction_sft', 'sham_correction', 'general_sft') for s in (4, 5, 6)]
L = []
for st in (1000, 200, 50):
    for a, s in runs:
        L.append(f'x_{a}_{s}_{st}|analysis/rev1/rev1_arb.py --model Qwen/Qwen3-4B-Base --adapter posttraining/results/rev1/{a}_seed{s}/step_{st:04d} --fmt chat --tag lora_{a}_seed{s}_at{st}_chat --n_groups 64 --n_beh 200 --parts core')
open('analysis/rev1/q_ext.txt', 'w').write('\n'.join(L) + '\n')
print(len(L))
