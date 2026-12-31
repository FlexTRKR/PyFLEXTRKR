#!/bin/bash
###############################################################################################
# This script demonstrates running MCS tracking on WRF Tb + radar data
# To run this demo script:
# 1. Modify the dir_demo to a directory on your computer to download the sample data
# 2. Run the script: bash demo_mcs_wrf_tbradar.sh
# 
# By default the demo config uses 8 processors for parallel processing,
#    assuming most computers have at least 8 CPU cores.
#    You may adjust 'nprocesses' in the config_wrf_mcs_tbradar_example.yml.
#    Running with more processors will run the demo faster since the demo WRF data is 
#    a real simulation with a decent size domain 1000 x 1000 (lat x lon) and 96 time frames.
###############################################################################################

# Work in the config/ directory: the example config files are there, and the config file of this demo is written there
cd "$(dirname "${BASH_SOURCE[0]}")/../config" || exit 1

# Specify directory for the demo data
dir_demo="${HOME}/data/demo/mcs_tbpfradar3d/wrf/"

# Example config file name
config_demo='config_mcs_demo.yml'

# Demo input data directory
dir_input=${dir_demo}'input/'

# Create the demo directory
mkdir -p ${dir_input}

# Download sample WRF Tb+Precipitation data:
echo 'Downloading demo input data ...'
wget https://portal.nersc.gov/project/m1867/PyFLEXTRKR/sample_data/tb_radar/wrf_tbradar.tar.gz \
  -O ${dir_input}/wrf_tbradar.tar.gz

# Extract intput data
echo 'Extracting demo input data ...'
tar -xvzf ${dir_input}wrf_tbradar.tar.gz -C ${dir_input}
# Remove downloaded tar file
rm -fv ${dir_input}wrf_tbradar.tar.gz

# Add '\' to each '/' in directory names
dir_input1=$(echo ${dir_input} | sed 's_/_\\/_g')
dir_demo1=$(echo ${dir_demo} | sed 's_/_\\/_g')
# Replace input directory names in example config file
sed 's/INPUT_DIR/'${dir_input1}'/g;s/TRACK_DIR/'${dir_demo1}'/g' config_wrf_mcs_tbradar_example.yml > ${config_demo}
echo 'Created new config file: '${config_demo}

# # Activate PyFLEXTRKR conda environment
# echo 'Activating PyFLEXTRKR environment ...'
# conda activate flextrkr

# Run tracking
echo 'Running PyFLEXTRKR ...'
python ../runscripts/run_mcs_tbpf_unified.py ${config_demo}
echo 'Tracking is done.'

# Make quicklook plots
echo 'Making quicklook plots ...'
quicklook_dir=${dir_demo}'/quicklooks_trackpaths/'
# The options of ../visualization/examples/make_mcs_animation_wrf_tbze.py; the projection is the Lambert conformal grid of the WRF domain
python ../visualization/plot_mcs_tracks.py -s '2015-05-06T00' -e '2015-05-10T00' \
    -c ${config_demo} --track_center ccs --product tbze --panels 2 --layout left_right --var2_varname reflectivity_comp \
    --projection LambertConformal --central_longitude -97 --standard_parallels 31 35 --draw_state 1 \
    --figsize_x 12 --tight_margins 1 --dpi 100 --figbasename mcs_tbze_ -p 1 --workers 8 --output ${quicklook_dir}
echo 'View quicklook plots here: '${quicklook_dir}

# Make animation using ffmpeg
echo 'Making animations from quicklook plots ...'
# (the scale filter makes the width and height even, which yuv420p needs: the figure sizes of these plots are not always even)
ffmpeg -framerate 2 -pattern_type glob -i ${quicklook_dir}'*.png' -vf "scale=trunc(iw/2)*2:trunc(ih/2)*2" \
    -c:v libx264 -r 10 -crf 20 -pix_fmt yuv420p \
    -y ${quicklook_dir}quicklook_animation.mp4
echo 'View animation here: '${quicklook_dir}quicklook_animation.mp4

echo 'Demo completed!'