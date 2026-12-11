#!/bin/bash
cd "$(dirname "$0")/../.."
G=$1; shift
while ! grep -q "CHAIN DONE" logs/seeds712_gpu$G.log 2>/dev/null; do sleep 60; done
bash analysis/rev1/seeds712.sh $G "$@"
echo "$(date) D2 DONE" >> logs/seeds712_gpu$G.log
