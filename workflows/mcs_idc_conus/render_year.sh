#!/bin/bash
# Frames and one mp4 for every month of one source-year (visualization/examples/plot_mcs-idc_tracks.py). Submitted by submit_animations.sh.
# Usage: render_year.sh <GridRadv3|GridRadv4|MRMS> <year> [Dask workers, default 100]
# The mp4 goes to <PROD>/animations/<source>/<year>/; the frames stay in <WORK>/frames until archive_frames_year.sh has archived them.
# Months whose mp4 exists are skipped, so a failed job can be submitted again.
#SBATCH --qos=regular
#SBATCH --constraint=cpu
#SBATCH --nodes=1
#SBATCH --time=02:00:00
#SBATCH --licenses=scratch,cfs
set -uo pipefail
source "${WF:?use --export=ALL,WF=<folder of the scripts>}/settings.sh"
SRC=$1; YEAR=$2; WORKERS=${3:-100}; bad=0
export PYTHONPATH=$CODE HDF5_USE_FILE_LOCKING=FALSE OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
# The folder of the pixel files: exactly one period
PIX=("$PROD/$SRC/$YEAR"/mcstracking/*/)
[ ${#PIX[@]} -eq 1 ] && [ -d "${PIX[0]}" ] || { echo "$YEAR: one folder is needed in $PROD/$SRC/$YEAR/mcstracking/"; exit 1; }
PIX=${PIX[0]%/}
MP4DIR=$PROD/animations/$SRC/$YEAR; mkdir -p "$MP4DIR" "$WORK/log"

# Draw the frames of a period. Arguments: start, end (YYYY-MM-DDTHH), parallel mode (1 Dask, 0 serial), workers, time limit [min]
draw() {
  timeout ${5}m $PY "$CODE/visualization/examples/plot_mcs-idc_tracks.py" --set config_file="$PROD/config/config_${KEY[$SRC]}_$YEAR.yml" \
    --set pixel_path="$PIX/" --set trackstats_file="$PROD/$SRC/$YEAR/stats/mcs_tracks_final_$(basename "$PIX").nc" \
    --set start_date=$1 --set end_date=$2 --set parallel_mode=$3 --set n_workers=$4 --set run_ffmpeg=false \
    --set "title_prefix=US MCS-IDC (PyFLEXTRKR, ${LABEL[$SRC]})" --set figdir="$PNG/" --set animation_dir="$PNG/"
}

# Loop over the months that have pixel files
for YM in $(ls "$PIX" | sed -nE 's/^mcstrack_([0-9]{6}).*\.nc$/\1/p' | sort -u); do
  OUT=$MP4DIR/mcsidc_${SRC}_${YM}.mp4; PNG=$WORK/frames/$SRC/$YM; LOG=$WORK/log/frames_${SRC}_$YM.log
  [ -s "$OUT" ] && { echo "$YM: mp4 exists, skipped"; continue; }
  mkdir -p "$PNG"; m=${YM:0:4}-${YM:4:2}; last=$(date -d "$m-01 +1 month -1 day" +%d)
  draw ${m}-01T00 ${m}-${last}T23 1 $WORKERS 30 > "$LOG" 2>&1 || echo "$YM: drawing ended with an error, checking the frames"
  # Every pixel file needs its frame; a missing one is drawn again on its own
  for f in $(ls "$PIX" | grep "^mcstrack_$YM"); do
    t=${f#mcstrack_}; t=${t%.nc}
    if [ ! -s "$PNG/mcsidc_$t.png" ]; then h=${t:0:4}-${t:4:2}-${t:6:2}T${t:9:2}; echo "$YM: drawing $t again"; draw $h $h 0 1 5 >> "$LOG" 2>&1; fi
  done
  nf=$(ls "$PIX" | grep -c "^mcstrack_$YM"); np=$(find "$PNG" -maxdepth 1 -name '*.png' -size +0 | wc -l)
  [ $nf -eq $np ] || { echo "$YM: $np frames for $nf files, NO mp4"; bad=1; continue; }
  # mp4 on scratch first, then moved to CFS, so that an unfinished file never has the final name
  TMP=$WORK/frames/$SRC/$YM.mp4
  $PY "$CODE/visualization/pngs_to_animation.py" --playback_fps $PLAYBACK_FPS --video_quality $CRF --output_width $WIDTH "$PNG" "$TMP" >> "$LOG" 2>&1 \
    && cp "$TMP" "$OUT.part" && mv "$OUT.part" "$OUT" && /bin/rm "$TMP" && echo "$(date +%T) $YM: $np frames, mp4 $(stat -c %s "$OUT") bytes" \
    || { echo "$YM: mp4 FAILED"; bad=1; }
done
exit $bad
