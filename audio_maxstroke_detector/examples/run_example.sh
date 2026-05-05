#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 /path/to/input_video.MOV [output_dir]" >&2
  exit 2
fi

VIDEO="$1"
OUT="${2:-output/example}"

python -m audio_maxstroke_detector.cli detect "$VIDEO" \
  --out "$OUT" \
  --end 26 \
  --video-fallback 2 \
  --save-frames \
  --save-plots \
  --debug

