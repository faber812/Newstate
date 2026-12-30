#!/usr/bin/env bash
# Installs the whole studio on a fresh machine: libraries, models, slow-motion tool. Safe to run again.
#   bash setup.sh           tools and models
#   bash setup.sh erangel   the same plus the Erangel terrain for island flights
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"; home="${STUDIO_HOME:-$HOME/.studio}"; mkdir -p "$home/models" "$home/maps" "$home/fonts"
command -v ffmpeg >/dev/null || { echo "ffmpeg is missing"; exit 1; }
get() { # url file sha256
  [ -f "$2" ] && echo "$3  $2" | sha256sum -c --quiet 2>/dev/null && return
  curl -sSL --fail --retry 4 --retry-delay 2 -o "$2.part" "$1"; echo "$3  $2.part" | sha256sum -c --quiet || { echo "checksum mismatch: $1"; exit 1; }; mv "$2.part" "$2"; }
( [ -x "$home/venv/bin/python" ] || python3 -m venv "$home/venv"; "$home/venv/bin/pip" install -q --disable-pip-version-check -r "$here/requirements.txt" ) & p1=$!
( get https://github.com/fabio-sim/Depth-Anything-ONNX/releases/download/v2.0.0/depth_anything_v2_vits_dynamic.onnx "$home/models/depth.onnx" 46c4e8eeda3a27f34701831b6a2ec7753d7b38779b215acb5633424703deed8f ) & p2=$!
( get https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/UVR-MDX-NET-Inst_HQ_3.onnx "$home/models/voice.onnx" 317554b07fe1ea5279a77f2b1520a41ea4b93432560c4ffd08792c30fddf9adc ) & p3=$!
( if [ ! -x "$home/rife/rife-ncnn-vulkan" ]; then
    get https://github.com/nihui/rife-ncnn-vulkan/releases/download/20221029/rife-ncnn-vulkan-20221029-ubuntu.zip "$home/rife.zip" 1e2c7ee7fa7daa326542d50622f0afedc80cf6f1858bda411d16385ffa5cdf68
    rm -rf "$home/rife.new"; mkdir -p "$home/rife.new"; unzip -q -j "$home/rife.zip" '*/rife-ncnn-vulkan' '*/LICENSE' -d "$home/rife.new"; unzip -q -j "$home/rife.zip" '*/rife-v4.6/*' -d "$home/rife.new/rife-v4.6"
    chmod +x "$home/rife.new/rife-ncnn-vulkan"; rm -rf "$home/rife" "$home/rife.zip"; mv "$home/rife.new" "$home/rife"; fi ) & p4=$!
( get https://raw.githubusercontent.com/google/fonts/main/ofl/barlowcondensed/BarlowCondensed-SemiBold.ttf "$home/fonts/BarlowCondensed-SemiBold.ttf" 7b619d14bc2327509a9ef32b0890f709626f7ecc9ff61191c2a4314c5499d2d9 ) & p7=$!
p5=; if [ "${1:-}" = erangel ]; then
  ( get https://media.githubusercontent.com/media/pubg/api-assets/master/Assets/Maps/Erangel_Main_No_Text_High_Res.png "$home/maps/erangel_color.png" 95cfc674988affbf880ac8786ff8db9a104d11069adc3b214ba3490f7822ae42 ) & p5=$!
  ( get https://raw.githubusercontent.com/o2e/pubg-maps/HEAD/erangel/pubg_erangel_height_l16_lod0.png "$home/maps/erangel_height.png" 97405627f1889ad2bb6f5f13976b90fb620bbb2b07b650a170c0966ceb3f0f8e ) & p6=$!; fi
for p in $p1 $p2 $p3 $p4 $p7 $p5 ${p6:-}; do wait "$p"; done
if [ "${1:-}" = erangel ] && [ ! -f "$home/maps/erangel/world.json" ]; then cd "$here"; "$home/venv/bin/python" -m studio.world bake --color "$home/maps/erangel_color.png" --height "$home/maps/erangel_height.png" --out "$home/maps/erangel" --sea 32427 --sun 290,17; fi
echo "studio ready: $home/venv/bin/python -m studio.<tool> (run from $here)"
