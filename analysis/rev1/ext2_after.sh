#!/bin/bash
cd "$(dirname "$0")/../.."
while [ "$(grep -c 'D2 DONE' logs/seeds712_gpu0.log logs/seeds712_gpu1.log 2>/dev/null | awk -F: '{s+=$2} END {print s}')" -lt 2 ]; do sleep 60; done
for g in 0 0 1 1; do
  (setsid nohup bash analysis/rev1/run_queue.sh analysis/rev1/q_ext2.txt $g > /dev/null 2>&1 < /dev/null &)
  sleep 25
done
echo "$(date) EXT2 STARTED" >> logs/seeds712_gpu0.log
