#!/usr/bin/env bash
# Run in a fresh local directory. All source files stay in this cache.
set -euo pipefail
cd "$(dirname "$0")"
root=${1:?Supply a cache directory, outside this package}
mkdir -p "$root"
root=$(cd "$root";pwd)
data="$root/rl"
model="$root/base"
dst="$root/new-results"
mkdir -p "$dst"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export HF_HOME="$root/hf" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
# All network reads below are explicit public HTTPS downloads with pinned hashes.
python inputs/fetch_rl.py "$data"
python inputs/fetch_hil.py "$root/hil"
python model_source.py "$model"
python normalization.py "$data" "$model" "$root/saved-scale.safetensors" --fetch > "$dst/scales.json"
python configuration/config_check.py "$data" --fetch > "$dst/config.json"
diff -u configuration/config_result.json "$dst/config.json"
python oracle/oracle.py "$root" > "$dst/recount.json"
diff -u oracle/oracle_counts.json "$dst/recount.json"
python inputs/verify_media.py "$data" > "$dst/media.json"
diff -u inputs/media_result.json "$dst/media.json"
python check_commands.py "$data" --horizon 100 --selection selection_result.json > "$dst/commands.json"
python rollouts.py "$data" "$dst/loader.json"
for k in loader commands; do diff -u "results/$k.json" "$dst/$k.json"; done
python probe.py "$data" "$model" "$dst/probe.json"
python extract.py "$data" "$model" "$root/features.safetensors"
python train.py "$root/features.safetensors" "$dst/head.json"
python secondary.py "$root/features.safetensors" "$dst/secondary.json"
python stress.py "$data" "$model" "$root/saved-scale.safetensors" "$dst/stress.json"
python stress.py "$data" "$model" "$root/saved-scale.safetensors" "$dst/reverse.json" reverse
python verify.py "$dst"
