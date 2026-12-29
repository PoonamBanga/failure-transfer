#!/bin/bash
# The five extra checks whose rules were written first (JOURNAL.md, section 27). Needs run_main_table.sh and
# run_new_shifts.sh first, and the detectors of the main and the new sets saved in scores_detectors/ (README, "Reproduce the
# paper"). Safe to rerun after an interruption: cached features and finished result files are skipped, so delete a file in
# results/ to make it again.
#
#   caffeinate -i bash scripts/run_extra_checks.sh                 # everything, in order
#   caffeinate -i bash scripts/run_extra_checks.sh cpu             # only some stages: cpu smoke drawn regnet labels_after summary
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-../.venv/bin/python} -W ignore"
CFG=configs/experiment.json
GPU="--config $CFG --family imagenet --precision fp32 --num-workers 8 --batch-size 64"
export TORCH_HOME="$PWD/data/torch"   # torchvision's weights stay in the project's data folder
RESNETS="resnet50 resnet101 resnet50_a1 resnet50_plain resnet101_plain"
SEVEN="resnet50 resnet101 vit_b16 resnet50_a1 clip_b32 resnet50_plain resnet101_plain"
REGNET="regnety032_v1 regnety032_v2"
NATURAL="imagenet_v2 imagenet_r imagenet_sketch"
NEW="objectnet imagenet_v2_threshold imagenet_v2_top"
DRAWN="imagenet_v2_cartoon imagenet_v2_lines1 imagenet_v2_lines2 imagenet_v2_lines3"
LOG=results/run_extra_checks.log

# run <result file> <command...>: skipped when the result file is already there. The file gets its name only at the end.
run() {
  local out=results/$1; shift
  if [ -f "$out" ]; then echo "$(date +%T) have $out"; return; fi
  $PY "$@" --out "$out.part" >> "$LOG" 2>&1
  mv "$out.part" "$out"
  echo "$(date +%T) wrote $out"
}

cpu() {
  # A and B
  [ -f results/imagenet_r_by_type.csv ] || $PY scripts/19_imagenet_r_by_type.py
  [ -f results/v2_multilabel.csv ] || $PY scripts/20_v2_multilabel.py
  # C1: boosted trees
  local G=scores_detectors_gbm
  run gbm_main_table.csv scripts/06_main_table.py --learner gbm --models $SEVEN --save-to $G
  run gbm_new_shifts.csv scripts/06_main_table.py --learner gbm --models $SEVEN --save-to $G --test-kind new_natural
  run gain_split_gbm.csv scripts/10_gain_split.py --detectors $G --average $RESNETS
  run gain_split_gbm_new_shifts.csv scripts/10_gain_split.py --detectors $G --kind new_natural --average $RESNETS
  # C2: the number of training photos. 12,500 is the main table, read again only for the average over the five ResNets
  for n in 1000 2500 5000 25000; do
    run photos_${n}_main_table.csv scripts/06_main_table.py --photos $n --models $SEVEN --save-to scores_detectors_n$n --skip-natural-row --bootstrap 0
    run gain_split_photos_$n.csv scripts/10_gain_split.py --detectors scores_detectors_n$n --average $RESNETS
  done
  run gain_split_photos_12500.csv scripts/10_gain_split.py --average $RESNETS
  run gain_split_new_shifts_resnets.csv scripts/10_gain_split.py --kind new_natural --average $RESNETS   # for Figure 5
}

smoke() {
  $PY scripts/make_config.py --base data
  $PY scripts/01_extract.py $GPU --limit 512 --out cache_smoke_new --models $REGNET --datasets imagenet_val imagenet_v2_lines2
  $PY scripts/22_drawn_examples.py
}

drawn() {
  $PY scripts/make_config.py --base data
  # in groups, because a dataset is run again for a whole group if one of its models is missing
  for group in "resnet50 vit_b16 clip_b32" "resnet50_plain resnet50_a1" "resnet101 resnet101_plain"; do
    $PY scripts/01_extract.py $GPU --models $group --datasets $DRAWN
  done
  if [ ! -f results/drawn.csv ]; then
    for m in $SEVEN; do $PY scripts/02_score.py --config $CFG --family imagenet --shifts $DRAWN --models "$m" >> "$LOG" 2>&1; done
  fi
  run drawn.csv scripts/06_main_table.py --test-kind drawn --models $SEVEN --save-to scores_detectors
  run gain_split_drawn.csv scripts/10_gain_split.py --kind drawn --average $RESNETS
  $PY scripts/17_setup_numbers.py --shifts $DRAWN --files accuracy_drop --prefix drawn_ >> "$LOG" 2>&1
}

regnet() {
  $PY scripts/make_config.py --base data
  $PY scripts/01_extract.py $GPU --models $REGNET --datasets imagenet_val $NATURAL imagenet_c_mix $NEW $DRAWN
  local S=scores_regnet D=scores_detectors_regnet
  if [ ! -f results/regnet_main_table.csv ]; then
    for m in $REGNET; do $PY scripts/02_score.py --config $CFG --family imagenet --models "$m" --out $S >> "$LOG" 2>&1; done
  fi
  run regnet_main_table.csv scripts/06_main_table.py --scores $S --save-to $D
  run regnet_new_shifts.csv scripts/06_main_table.py --scores $S --save-to $D --test-kind new_natural
  run regnet_drawn.csv scripts/06_main_table.py --scores $S --save-to $D --test-kind drawn
  run gain_split_regnet.csv scripts/10_gain_split.py --detectors $D
  run gain_split_regnet_new_shifts.csv scripts/10_gain_split.py --detectors $D --kind new_natural
  run gain_split_regnet_drawn.csv scripts/10_gain_split.py --detectors $D --kind drawn
  run regnet_confidence_damage.csv scripts/09_confidence_damage.py --scores $S --main-table results/regnet_main_table.csv --digits 6
  $PY scripts/17_setup_numbers.py --scores $S --models $REGNET --shifts $NATURAL $NEW $DRAWN --prefix regnet_ >> "$LOG" 2>&1
}

# every valid label for the new V2 versions, the headline numbers, the drawn sets and the RegNets. Decided after seeing check B, so outside the rules
labels_after() {
  run v2_multilabel_new_versions.csv scripts/20_v2_multilabel.py --sets imagenet_v2_threshold imagenet_v2_top --models $SEVEN
  run v2_multilabel_headline.csv scripts/23_v2_multilabel_headline.py
  run v2_multilabel_drawn.csv scripts/20_v2_multilabel.py --sets $DRAWN --models $SEVEN
  run v2_multilabel_regnet.csv scripts/20_v2_multilabel.py --sets imagenet_v2 $DRAWN --models $REGNET --scores scores_regnet --detectors scores_detectors_regnet
}

summary() { $PY scripts/21_new_checks_summary.py; }

for stage in "${@:-cpu smoke drawn regnet labels_after summary}"; do for s in $stage; do echo "$(date +%T) $s"; $s; done; done
echo "$(date +%T) ALL DONE"
