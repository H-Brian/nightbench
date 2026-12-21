#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
w="$(mktemp -d)"; echo "Trial scratch: $w"
for entry in 'main 7b8becc3678ce997f3ed942d2f46db538642b266 7f86aef3cb2e78e68cd5f4b04720b53bb1184b01dbbfdaebc348c44686f16126' 'merge 9d35b87657a0cd3cdabac54606fab9943cce281f c430c2d5d88907f3b93da3c447766eb0282b2abd3392022b2170117470a7efed'; do
  read -r name rev digest <<<"$entry"
  curl -fsSL "https://codeload.github.com/huggingface/lerobot/tar.gz/$rev" >"$w/$name.tar.gz"
  echo "$digest  $w/$name.tar.gz" | sha256sum -c -
  mkdir "$w/$name"; tar xzf "$w/$name.tar.gz" --strip-components=1 -C "$w/$name"
done
cp -a "$w/merge" "$w/v1"; patch -d "$w/v1" -p1 <shared_boundary_v1.patch
cp -a "$w/merge" "$w/v2"; patch -d "$w/v2" -p1 <shared_boundary_v2.patch
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for ver in merge v1 v2; do
  PYTHONPATH="$w/$ver/src" python layout_probe.py "$w/fixtures" "$w/$ver-results.json"
done
(cd "$w/v2"; PYTHONPATH="$w/v2/src:$w/v2" python -m pytest -q tests/datasets/test_dataset_reader.py)
python fetch_public.py public_input.json "$w/public-box"
python fetch_public.py public_second.json "$w/public-eraser"
PYTHONPATH="$w/main/src" python public_export.py "$w/public-box" "$w/export-box" "$w/public-box-result.json" 17 35 41
PYTHONPATH="$w/main/src" python public_export.py "$w/public-eraser" "$w/export-eraser" "$w/public-eraser-result.json" 0
PYTHONPATH="$w/main/src" python lossless_probe.py "$w/public-box" "$w/export-box/work_41" "$w/export-lossless" "$w/lossless-result.json" 41
mkdir -p "$w/robo/src/utils"
url="https://raw.githubusercontent.com/facebookresearch/robo_jepa/f93106f5f4a451fd526d51778aa8ab7c852eb824"
curl -fsSL "$url/app/robo_jepa/datasets/robot_video_dataset.py" >"$w/robo/robot_video_dataset.py"
curl -fsSL "$url/src/utils/file_system_handler.py" >"$w/robo/src/utils/file_system_handler.py"
echo "6e0bce7bfd6215989ff4821eb1b46fb15b51a56fb814c455144091d57df5ab68  $w/robo/robot_video_dataset.py" | sha256sum -c -
echo "9b85ac743759d403ebfef669a09268be762752445e2adad2da9eda82e28a2e3f  $w/robo/src/utils/file_system_handler.py" | sha256sum -c -
PYTHONPATH="$w/robo:$w/main/src" python robo_jepa_probe.py "$w/robo-fixtures" "$w/robo-results.json"
python robo_check.py "$w/robo-fixtures" "$w/robo-check.json"
