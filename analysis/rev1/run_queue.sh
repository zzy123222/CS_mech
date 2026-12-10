#!/bin/bash
cd "$(dirname "$0")/../.."
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
PY=${PY:-python}
Q=$1; GPU=$2
mkdir -p logs/queue
while true; do
  line=$(grep -v '^#' $Q | grep -v '^\s*$' | while read -r l; do id=$(echo "$l" | cut -d'|' -f1); [ -f logs/queue/$id.done ] || [ -f logs/queue/$id.running ] || { echo "$l"; break; }; done)
  [ -z "$line" ] && break
  id=$(echo "$line" | cut -d'|' -f1); cmd=$(echo "$line" | cut -d'|' -f2-)
  touch logs/queue/$id.running
  echo "$(date) GPU$GPU start $id" >> logs/queue/queue.log
  CUDA_VISIBLE_DEVICES=$GPU bash -c "$PY $cmd" > logs/queue/$id.log 2>&1
  rc=$?
  rm -f logs/queue/$id.running
  if [ $rc -eq 0 ]; then touch logs/queue/$id.done; else touch logs/queue/$id.failed; fi
  echo "$(date) GPU$GPU end $id rc=$rc" >> logs/queue/queue.log
done
echo "$(date) GPU$GPU queue $Q empty" >> logs/queue/queue.log
