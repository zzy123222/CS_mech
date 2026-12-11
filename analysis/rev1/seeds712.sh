#!/bin/bash
cd "$(dirname "$0")/../.."
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
PY=${PY:-python}
G=$1; shift
for job in "$@"; do
  arm=${job%:*}; seed=${job#*:}
  GPU=$G bash analysis/rev1/train_queue.sh $arm:$seed
  out=results/rev1/rescan/bf16_new/${arm}_seed${seed}.csv
  [ -f $out ] || CUDA_VISIBLE_DEVICES=$G $PY analysis/rev1/rev1_rescan.py --runs rev1:${arm}_seed${seed} --dtype bfloat16 --out $out > logs/rescan_${arm}_${seed}.log 2>&1
  echo "$(date) rescanned $job rc=$?" >> logs/seeds712_gpu$G.log
done
echo "$(date) CHAIN DONE" >> logs/seeds712_gpu$G.log
