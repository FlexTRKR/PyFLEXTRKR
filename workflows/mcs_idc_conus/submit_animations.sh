#!/bin/bash
# Submit the animation jobs of the source-years on CFS: a render job for each, and an archive job that starts when the render job has succeeded.
# Source-years in <WORK>/submitted.txt are skipped; the job IDs are added to it. Paths and Slurm account: settings.sh
# Usage: bash submit_animations.sh list      (only list what would be submitted)
#        bash submit_animations.sh submit
source "$(dirname "${BASH_SOURCE[0]}")/settings.sh"
MODE=${1:-list}; mkdir -p "$WORK/log"; touch "$WORK/submitted.txt"
export PY ACCOUNT RUN PROD HPSS WORK PLAYBACK_FPS CRF WIDTH        # the jobs use the same settings
# Loop over the source-years on CFS
for p in "$PROD"/{GridRadv3,GridRadv4,MRMS}/20??; do
  [ -d "$p/mcstracking" ] || continue
  y=$(basename "$p"); s=$(basename "$(dirname "$p")")
  grep -q "^$s $y " "$WORK/submitted.txt" && { echo "$s $y: already submitted, skipped"; continue; }
  [ "$MODE" = submit ] || { echo "$s $y: would be submitted"; continue; }
  opt="--parsable -A $ACCOUNT -J ${s}_$y --export=ALL,WF=$WF"
  r=$(sbatch $opt -o "$WORK/log/render_%x_%j.log" "$WF/render_year.sh" $s $y) || exit 1
  a=$(sbatch $opt -o "$WORK/log/archive_%x_%j.log" --dependency=afterok:$r "$WF/archive_frames_year.sh" $s $y) || exit 1
  echo "$s $y $r $a" | tee -a "$WORK/submitted.txt"
done
