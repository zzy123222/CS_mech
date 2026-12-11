runs = [(a, s) for a in ('correction_sft', 'sham_correction', 'wrong_repair', 'general_sft') for s in range(7, 13)]
L = []
for st in (1000, 200, 50):
    for a, s in runs:
        L.append(f'y_{a}_{s}_{st}|analysis/rev1/rev1_arb.py --model Qwen/Qwen3-4B-Base --adapter posttraining/results/rev1/{a}_seed{s}/step_{st:04d} --fmt chat --tag lora_{a}_seed{s}_at{st}_chat --n_groups 64 --n_beh 200 --parts core')
open('analysis/rev1/q_ext2.txt', 'w').write('\n'.join(L) + '\n')
print(len(L))
