#!/bin/bash
###############################################################################################
# This script demonstrates tracking of MCSs and isolated deep convection (MCS-IDC) over the US with
# MergedIR Tb, MRMS 3D radar reflectivity and Stage IV precipitation (13-15 June 2025, 48 hours)
# The input data are made by preprocess/make_mrms_mcs_idc_sample.py
# The method is described in docs/tbradar_mcs_idc.md
# To run this demo script:
# 1. Modify the dir_demo to a directory on your computer to download the sample data
# 2. Run the script: bash demo_mcs_idc_mrms.sh
#
# By default the demo uses 4 processors for parallel processing,
#    assuming most computers have at least 4 CPU cores.
#    If your computer has more processors (and memory), increase 'nprocesses' below to reduce the run time.
###############################################################################################

# Work in the config/ directory: the example config files are there, and the config file of this demo is written there
cd "$(dirname "${BASH_SOURCE[0]}")/../config" || exit 1

# Specify directory for the demo data
dir_demo="${HOME}/data/demo/mcs_tbpfradar3d/mrms_mcs_idc/"
# Number of processors for the tracking and the plots
nprocesses=4

# Example config file name
config_example='config_mcs_idc_mrms_example.yml'
config_demo='config_mcs_idc_demo.yml'

# Demo input data directory
dir_input=${dir_demo}'input/'

# Create the demo directory
mkdir -p ${dir_input}

# Download sample data (48 hourly files):
echo 'Downloading demo input data ...'
wget https://portal.nersc.gov/project/m1867/PyFLEXTRKR/sample_data/tb_radar/mrms_mergedir_mcs_idc.tar.gz -O ${dir_input}mrms_mergedir_mcs_idc.tar.gz

# Extract input data
echo 'Extracting demo input data ...'
tar -xvzf ${dir_input}mrms_mergedir_mcs_idc.tar.gz -C ${dir_input}
# Remove downloaded tar file
rm -fv ${dir_input}mrms_mergedir_mcs_idc.tar.gz

# Fill in the period, the directories and the number of processors in the example config file
# (the directory names in the example end with '/', so the last '/' of the names here is left out)
sed -e "s|STARTDATE|20250613.0600|" -e "s|ENDDATE|20250615.0500|" \
    -e "s|INPUT_DIR|${dir_input%/}|" -e "s|TRACK_DIR|${dir_demo%/}|" \
    -e "s|^nprocesses: .*|nprocesses: ${nprocesses}|" ${config_example} > ${config_demo}
echo 'Created new config file: '${config_demo}

# Run tracking
echo 'Running PyFLEXTRKR ...'
python ../runscripts/run_mcs_tbpf_unified.py ${config_demo}
echo 'Tracking is done.'

# Make quicklook plots and an animation: Tb (top) and radar reflectivity (bottom) with the MCS and the IDC
echo 'Making quicklook plots and animation ...'
python ../visualization/examples/plot_mcs-idc_tracks.py --set config_file=${config_demo} --set track_center=ccs \
    --set start_date=2025-06-13T06 --set end_date=2025-06-15T05 \
    --set layout=top_bottom --set figsize_x=10 --set tight_margins=True --set n_workers=${nprocesses}
echo 'View quicklook plots and animation here: '${dir_demo}'quicklooks_trackpaths/'

echo 'Demo completed!'
