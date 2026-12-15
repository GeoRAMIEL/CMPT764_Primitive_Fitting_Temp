#!/usr/bin/env bash
# Render the four slide animations into ../assets/manim:
# 720p30 mp4 (h264, yuv420p, faststart, no audio) plus one poster png each.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="$HERE/../assets/manim"
MANIM="${MANIM:-$HOME/.cache/cmpt764-manim-venv/bin/manim}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$OUT"

# scene class : output name : poster time in seconds
JOBS=(
  "CutFaceDontCare:cutface_dontcare:10.0"
  "DegreeSchedule:degree_schedule:9.6"
  "AdaptiveTreeSplit:adaptive_tree_split:7.1"
  "AblationBars:ablation_bars:5.0"
)
ONLY="${1:-}"
for job in "${JOBS[@]}"; do
  IFS=: read -r scene name t <<<"$job"
  [[ -z "$ONLY" || "$ONLY" == "$scene" || "$ONLY" == "$name" ]] || continue
  (cd "$HERE" && "$MANIM" render -qm --fps 30 --disable_caching --media_dir "$TMP" \
    -v ERROR --progress_bar none scenes.py "$scene")
  ffmpeg -v error -y -i "$TMP/videos/scenes/720p30/$scene.mp4" -an -c:v libx264 -profile:v high \
    -preset slow -crf 18 -pix_fmt yuv420p -movflags +faststart "$OUT/$name.mp4"
  ffmpeg -v error -y -ss "$t" -i "$OUT/$name.mp4" -frames:v 1 "$OUT/${name}_poster.png"
  first_atom="$(grep -abo -m1 -e moov -e mdat "$OUT/$name.mp4" | head -1 | cut -d: -f2)"
  [[ "$first_atom" == "moov" ]] || { echo "$name.mp4 is not faststart" >&2; exit 1; }
  echo "$name.mp4 $(ffprobe -v error -select_streams v:0 \
    -show_entries stream=codec_name,pix_fmt,width,height,r_frame_rate:format=duration,size \
    -of default=nw=1:nk=1 "$OUT/$name.mp4" | tr '\n' ' ') faststart=yes"
done
