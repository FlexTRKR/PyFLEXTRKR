#!/bin/bash
# Archive all frames of one source-year to HPSS in ONE tar and delete them from scratch. Submitted by submit_animations.sh.
# Usage: archive_frames_year.sh <GridRadv3|GridRadv4|MRMS> <year>
# Nothing is archived until every month has its mp4 and every pixel file has its frame.
# The frames are deleted only after the CRC check and the comparison of names and sizes.
#SBATCH --qos=xfer
#SBATCH --constraint=cron
#SBATCH --time=12:00:00
#SBATCH --mem=8G
#SBATCH --licenses=scratch,cfs,hpss
set -uo pipefail
source "${WF:?use --export=ALL,WF=<folder of the scripts>}/settings.sh"
SRC=$1; YEAR=$2; H=$HPSS/animation_frames/$SRC
T=$H/frames_${SRC}_$YEAR.tar; L=$WORK/hpss/${SRC}_$YEAR; mkdir -p "$WORK/hpss"
hsi -q "mkdir -p $H" > /dev/null 2>&1
cd "$WORK/frames/$SRC" || exit 1

# The folder of the pixel files: exactly one period
PIX=("$PROD/$SRC/$YEAR"/mcstracking/*/)
[ ${#PIX[@]} -eq 1 ] && [ -d "${PIX[0]}" ] || { echo "$YEAR: one folder is needed in $PROD/$SRC/$YEAR/mcstracking/"; exit 1; }
PIX=${PIX[0]%/}
MONTHS=$(ls "$PIX" | sed -nE 's/^mcstrack_([0-9]{6}).*\.nc$/\1/p' | sort -u)
[ -n "$MONTHS" ] || { echo "$YEAR: no pixel files"; exit 1; }
# The year must be complete: loop over the months that have pixel files, check the mp4 and the number of frames (empty files do not count)
for YM in $MONTHS; do
  [ -s "$PROD/animations/$SRC/$YEAR/mcsidc_${SRC}_$YM.mp4" ] || { echo "$YM: no mp4, all frames kept"; exit 1; }
  nf=$(ls "$PIX" | grep -c "^mcstrack_$YM"); np=$(find $YM -maxdepth 1 -name '*.png' -size +0 2>/dev/null | wc -l)
  [ $nf -eq $np ] || { echo "$YM: $np frames for $nf files, all frames kept"; exit 1; }
done

# Names and sizes on disk, then the tar with CRCs (kept if it exists: the comparison below decides)
for YM in $MONTHS; do stat -c '%s %n' $YM/*.png; done | sort -k2 > "$L.sizes"
if ! hsi -q "ls $T" > /dev/null 2>&1; then
  awk '{print $2}' "$L.sizes" > "$L.list"
  htar -c -f "$T" -Hcrc -L "$L.list" > "$L.log" 2>&1 || { echo "$YEAR: htar FAILED, frames kept"; exit 1; }
fi

# Read-back with the CRCs, then names and sizes in the tar against the disk
htar -K -Hverify=crc -f "$T" >> "$L.log" 2>&1 || { echo "$YEAR: CRC check FAILED, frames kept"; exit 1; }
htar -tvf "$T" 2>> "$L.log" | awk '$1=="HTAR:" && $2 ~ /^-/ && $7 !~ /HTAR_CF_CHK/ {print $4,$7}' | sort -k2 > "$L.members"
if [ -s "$L.sizes" ] && cmp -s "$L.sizes" "$L.members"; then
  # Delete the month folders of this year only
  for YM in $MONTHS; do /bin/rm -rf "${WORK:?}/frames/${SRC:?}/${YM:?}"; done
  echo "$(date +%T) $YEAR: $(wc -l < "$L.sizes") frames in one HPSS tar and checked, deleted from scratch"
else echo "$YEAR: tar and disk DIFFER, frames kept"; exit 1; fi
