#!/usr/bin/env bash
# Download the three free Pexels clips used in docs/REAL_FOOTAGE.md, scale them
# to 1280x720 (the resolution the per-clip configs are calibrated for), and run
# the pipeline on each. Needs curl and ffmpeg; set PYTHON to pick the interpreter.
# Pexels licence: https://www.pexels.com/license/
set -euo pipefail
OUT=${1:-data/real}
mkdir -p "$OUT"
declare -A CLIPS=([5903898]=parcels [10472351]=crates [3747857]=baggage)
for id in "${!CLIPS[@]}"; do
  name=${CLIPS[$id]}
  raw="$OUT/${id}_raw.mp4"
  [ -f "$raw" ] || curl -fsSL -A "Mozilla/5.0" -o "$raw" "https://www.pexels.com/download/video/${id}/"
  ffmpeg -v error -y -i "$raw" -an -vf scale=1280:720 -c:v libx264 -crf 20 -preset veryfast "$OUT/${id}.mp4"
  "${PYTHON:-python3}" -m scripts.run_pipeline \
    --config "configs/real/pexels_${id}_${name}.yaml" \
    --video "$OUT/${id}.mp4" \
    --output-video "$OUT/annotated_${name}.mp4" \
    --output-metrics "$OUT/${name}_metrics.json"
done
