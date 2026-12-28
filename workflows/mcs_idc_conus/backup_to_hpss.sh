#!/bin/bash
# Back up the tracking output of one radar data set (all years, with tracking/), its configs and jobs, and the code to HPSS as one tar, then read
# it back: CRC of every member, and names and sizes against the disk. Nothing is deleted and no archive is overwritten.
# Usage: source settings.sh
#        sbatch -A $ACCOUNT -J hpss_mrms -o $WORK/log/%x_%j.log --export=ALL,WF=$WF backup_to_hpss.sh mrms
#SBATCH --qos=xfer
#SBATCH --constraint=cron
#SBATCH --time=24:00:00
#SBATCH --mem=8G
#SBATCH --licenses=scratch,cfs,hpss
set -euo pipefail
source "${WF:?use --export=ALL,WF=<folder of the scripts>}/settings.sh"
SRC=$1; T=$HPSS/${NAME[$SRC]}.tar; L=$WORK/hpss/${NAME[$SRC]}; mkdir -p "$WORK/hpss"
if hsi -q "ls $T" > /dev/null 2>&1; then echo "$T exists in HPSS, nothing done"; exit 1; fi
hsi -q "mkdir -p $HPSS" > /dev/null 2>&1
cd "$RUN"
# The code: the committed version of the repository
CODEDIR=code_$SRC; mkdir "$CODEDIR"; git -C "$CODE" archive HEAD | tar -xf - -C "$CODEDIR"; git -C "$CODE" rev-parse HEAD > "$CODEDIR/COMMIT"
# File list, and names and sizes on disk
{ find "$SRC" "$CODEDIR" -type f; ls config/config_"$SRC"_* jobs/job_"$SRC"_*; } | sort > "$L.list"
xargs -d '\n' -a "$L.list" stat -c '%s %n' | sort -k2 > "$L.sizes"
echo "$(date) ${NAME[$SRC]}: $(wc -l < "$L.list") files"
# The tar with CRCs, and the read-back
htar -c -f "$T" -Hcrc -L "$L.list" > "$L.log" 2>&1
htar -K -Hverify=crc -f "$T" >> "$L.log" 2>&1
# Names and sizes in the tar against the disk
htar -tvf "$T" 2>> "$L.log" | awk '$1=="HTAR:" && $2 ~ /^-/ && $7 !~ /HTAR_CF_CHK/ {print $4,$7}' | sort -k2 > "$L.members"
cmp "$L.sizes" "$L.members" || { echo "tar and disk DIFFER"; exit 1; }
echo "$(date) DONE: CRCs, names and sizes checked"
