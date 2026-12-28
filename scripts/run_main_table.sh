#!/bin/bash
# Everything needed for the main table (results/main_table.csv), for all seven models.
# Safe to rerun after an interruption: cached features are skipped.
#
#   caffeinate -i bash scripts/run_main_table.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-../.venv/bin/python} -W ignore"
CFG=configs/experiment.json
GPU="--config $CFG --family imagenet --precision fp32 --num-workers 8 --batch-size 64"
NATURAL="imagenet_val imagenet_v2 imagenet_r imagenet_sketch"

$PY scripts/make_config.py --base data
# in groups, because a dataset is run again for a whole group if one of its models is missing
for group in "resnet50 vit_b16 clip_b32" "resnet50_plain resnet50_a1" "resnet101 resnet101_plain"; do
  $PY scripts/01_extract.py $GPU --models $group --datasets $NATURAL imagenet_c_mix
done

# scoring uses a few GB of memory per model, so two at a time
score() { for m in "$@"; do $PY scripts/02_score.py --config $CFG --family imagenet --models "$m" > "results/02_score_$m.log" 2>&1; done; }
score resnet50 resnet50_plain resnet50_a1 resnet101 & a=$!
score vit_b16 clip_b32 resnet101_plain & b=$!
wait $a; wait $b
echo "$(date +%T) scores done"
$PY scripts/06_main_table.py --bootstrap 1000 --out results/main_table.csv > results/06_main_table.log 2>&1
echo "$(date +%T) ALL DONE"
