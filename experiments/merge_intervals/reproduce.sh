#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
w=${1:?Provide an absolute input directory created by public.py}
[[ "$w" == /* && -d "$w/raw" && -d "$w/eraser" && ! -e "$w/data" ]] || exit 1
d="$w/data"
mkdir "$d"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
python fetch_sources.py up --verify-only
python test_intervals.py
for stage in create join; do
 for label in release fix5461 base5461 fix5579 base5579 main; do
  out=create
  if [[ "$stage" == join ]]; then out="$d/$label.json"; fi
  prefix=""
  if [[ "$label" != release ]]; then prefix="$PWD/up/$label/src:"; fi
  PYTHONPATH="$prefix${PYTHONPATH:-}" python merge.py "$w" "$label" "$out"
 done
done
for backend in pyav torchcodec; do
 python numbered.py "$w" "$d" "$backend"
 python real.py "$w" "$d" "$backend"
done
python real.py "$w" "$d" joined
for step in controls screens isolate subset confirm verify_views reorder hole loss challenge window; do
 python "$step.py" "$w" "$d"
done
python -I -B competitors.py "$w" "$w/refs" > "$d/others.json"
mkdir "$w/replica"
for g in s8 s16; do
 python setup_cases.py "$w/eraser" "$w/replica" "$g" release
 for label in fix5461 fix5579; do
  PYTHONPATH="$PWD/up/$label/src:${PYTHONPATH:-}" python setup_cases.py "$w/eraser" "$w/replica" "$g" "$label"
 done
done
python window.py "$w/replica" "$d" archived
python score.py "$d"
python verify.py "$d"
