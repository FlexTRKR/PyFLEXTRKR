#!/bin/bash
# Copy the tracking output of one radar data set to CFS without the tracking/ folder of each year, then compare all the files by checksum.
# Usage: bash copy_to_cfs.sh <gridrad_v3|gridrad_v4|mrms>          (paths: settings.sh)
set -euo pipefail
shopt -s nullglob
source "$(dirname "${BASH_SOURCE[0]}")/settings.sh"
[ -n "${1:-}" ] && [ -n "${NAME[$1]:-}" ] || { echo "Usage: bash copy_to_cfs.sh <gridrad_v3|gridrad_v4|mrms>"; exit 1; }
S=$RUN/$1/; D=$PROD/${NAME[$1]}/; L=$WORK/log
[ -d "$S" ] || { echo "$S does not exist"; exit 1; }
mkdir -p "$L" "$D" "$PROD/config" || exit 1
nice -n 19 rsync -azP --no-group --exclude='/*/tracking' "$S" "$D" > "$L/rsync_$1.log" 2>&1 || { echo "$1 rsync FAILED"; exit 1; }
# Second pass: full checksums, only a list of differences (dry run); it has to be empty
nice -n 19 rsync -anc --no-group --itemize-changes --exclude='/*/tracking' "$S" "$D" > "$L/rsync_$1.check" 2>&1 || { echo "$1 check FAILED"; exit 1; }
n=$(wc -l < "$L/rsync_$1.check"); echo "$1 copied; files that differ: $n"; [ "$n" -eq 0 ] || exit 1
configs=("$RUN"/config/config_"$1"_????.yml)
[ ${#configs[@]} -gt 0 ] || { echo "no config $RUN/config/config_$1_<year>.yml"; exit 1; }
# The configs, with the CFS folder as root_path (for reading and plotting). Loop over the years; a config that is on CFS already is kept
for f in "${configs[@]}"; do
  y=${f%.yml}; y=${y##*_}; out=$PROD/config/$(basename "$f")
  [ -e "$out" ] && { echo "$out exists, kept"; continue; }
  note="# For reading and plotting: set another root_path before you run the tracking with this file, or it overwrites the production"
  sed "s|^root_path: .*|$note\nroot_path: '$PROD/${NAME[$1]}/$y/'|" "$f" > "$out.part"
  mv "$out.part" "$out"     # (a config that is not finished never has the final name)
done
