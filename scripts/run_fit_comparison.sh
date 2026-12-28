#!/bin/bash
# Do the familiarity scores improve with more fitting images?
# Fits them on ImageNet training images, 100 and 20 per class, and repeats the analysis:
#   results/100-training-photos-per-class/  100 training images per class
#   results/20-training-photos-per-class/   20 training images per class
#   results/                                the main run: 20 validation images per class
# 20 vs 100 training images shows the effect of the number of images; main run vs 20 training images shows the
# effect of using images the models were trained on.
# Safe to rerun after an interruption: finished downloads and cached features are skipped.
#
#   caffeinate -i bash scripts/run_fit_comparison.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-../.venv/bin/python}
CFG=configs/experiment.json

# finished shards are skipped, so this is quick when the download is already complete
$PY scripts/fetch_train_subset.py --first-shard 500 --num-shards 176 --jobs 8
$PY - <<'CHECK'
import json, sys
m = json.load(open("data/imagenet-train-subset/manifest.json"))
print(f"training photos: {m['images']} images, {m['min_per_class']}-{m['max_per_class']} per class")
if m["images"] < 99_000:
    sys.exit("the training photo download is incomplete")
CHECK
$PY scripts/make_config.py --base data
$PY scripts/01_extract.py --config $CFG --family imagenet --datasets imagenet_train100 \
    --precision fp32 --num-workers 8 --batch-size 64

analyse() {  # name, images per class
  local s=scores_$1 r=results/$1 pids=() p
  mkdir -p "$r"
  $PY scripts/02_score.py --config $CFG --family imagenet --fit-dataset imagenet_train100 \
      --fit-per-class "$2" --out "$s" > "$r/02_score.log" 2>&1
  # these four only read the scores, so they can run side by side
  $PY scripts/03_benchmark.py --scores "$s" --bootstrap 1000 --out "$r/benchmark.csv" > "$r/03_benchmark.log" 2>&1 & pids+=($!)
  $PY scripts/04_quadrants.py --scores "$s" --out "$r/quadrants" > "$r/04_quadrants.log" 2>&1 & pids+=($!)
  $PY scripts/05_transfer.py --scores "$s" --protocol loso --bootstrap 1000 --out "$r/transfer_loso.csv" > "$r/05_loso.log" 2>&1 & pids+=($!)
  $PY scripts/05_transfer.py --scores "$s" --protocol synth2nat --bootstrap 1000 --out "$r/transfer_synth2nat.csv" > "$r/05_synth2nat.log" 2>&1 & pids+=($!)
  for p in "${pids[@]}"; do wait "$p"; done
  echo "$(date +%T) finished $r"
}
analyse 100-training-photos-per-class 100
analyse 20-training-photos-per-class 20
echo "ALL DONE"
