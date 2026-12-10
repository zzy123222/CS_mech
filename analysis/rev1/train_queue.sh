#!/bin/bash
cd "$(dirname "$0")/../.."
PY=${PY:-python}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
GPU=${GPU:-1}
for job in "$@"; do
  arm=${job%:*}; seed=${job#*:}
  od=posttraining/results/rev1/${arm}_seed${seed}
  if [ -f $od/step_1000/adapter_model.safetensors ]; then echo "skip $job"; continue; fi
  echo "$(date) start $job" >> logs/train_queue_gpu${GPU}.log
  CUDA_VISIBLE_DEVICES=$GPU $PY analysis/rev1/train_lora.py --arm $arm --data posttraining/data/sft/${arm}_seed${seed}.jsonl \
    --output_dir $od --seed $seed --checkpoint_steps 10 20 50 100 200 500 1000 --save_opt_state none > logs/train_${arm}_seed${seed}.log 2>&1
  echo "$(date) end $job rc=$?" >> logs/train_queue_gpu${GPU}.log
done
echo "$(date) QUEUE DONE" >> logs/train_queue_gpu${GPU}.log
