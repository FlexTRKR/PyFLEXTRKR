# Settings of the steps after the tracking (copy to CFS, HPSS backup, animations) of the CONUS MCS-IDC data. The scripts of this folder read this file.
# A variable that is set in the environment is kept, e.g. PROD=/other/folder bash submit_animations.sh list
WF=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)                    # this folder
CODE=$(cd "$WF/../.." && pwd)                                       # the PyFLEXTRKR repository
: "${PY:=/global/common/software/m1867/python/pyflex26.3/bin/python}"
: "${ACCOUNT:=m2637}"                                               # Slurm account
: "${RUN:=/pscratch/sd/f/feng045/mcs_idc/prod_v2}"                  # tracking output (--root of generate_mcs_idc_year_jobs.py)
: "${PROD:=/global/cfs/cdirs/m2637/zfeng/MCS_IDC_PyFLEXTRKR}"       # final data on CFS: <source>/<year>/, config/, animations/
: "${HPSS:=/home/f/feng045/USA/MCS_IDC_PyFLEXTRKR}"                 # HPSS folder of the backups
: "${WORK:=/pscratch/sd/f/feng045/mcs_idc/animations_v3}"           # scratch folder of the frames, file lists and logs
# Name of each data set in the tracking output (and in the names of the configs) -> name on CFS and in HPSS, and back; label in the titles
declare -A NAME=([gridrad_v3]=GridRadv3 [gridrad_v4]=GridRadv4 [mrms]=MRMS)
declare -A KEY=([GridRadv3]=gridrad_v3 [GridRadv4]=gridrad_v4 [MRMS]=mrms)
declare -A LABEL=([GridRadv3]="GridRad v3.1" [GridRadv4]="GridRad v4.2" [MRMS]="MRMS")
# Video: hourly frames shown per second, quality (CRF, lower is better and larger), width in pixels (0: that of the frames, 3200)
: "${PLAYBACK_FPS:=4}"; : "${CRF:=20}"; : "${WIDTH:=0}"
