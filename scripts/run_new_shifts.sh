#!/bin/bash
# The test of our written prediction (JOURNAL.md, section 11): the main table's detectors on three new sets.
# Needs scripts/run_main_table.sh first. Safe to rerun after an interruption.
#
#   python scripts/fetch_new_shifts.py --base data
#   caffeinate -i bash scripts/run_new_shifts.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-../.venv/bin/python} -W ignore"
CFG=configs/experiment.json
NEW="objectnet imagenet_v2_threshold imagenet_v2_top"

$PY scripts/make_config.py --base data
for group in "resnet50 vit_b16 clip_b32" "resnet50_plain resnet50_a1" "resnet101 resnet101_plain"; do
  $PY scripts/01_extract.py --config $CFG --family imagenet --precision fp32 --num-workers 8 --batch-size 64 --models $group --datasets $NEW
done
score() { for m in "$@"; do $PY scripts/02_score.py --config $CFG --family imagenet --shifts $NEW --models "$m"; done > "results/02_score_new_shifts_$1.log" 2>&1; }
score resnet50 resnet50_plain resnet50_a1 resnet101 & a=$!
score vit_b16 clip_b32 resnet101_plain & b=$!
wait $a; wait $b
$PY scripts/06_main_table.py --test-kind new_natural --bootstrap 1000 --out results/new_shifts.csv > results/06_new_shifts.log 2>&1
echo "$(date +%T) ALL DONE"
