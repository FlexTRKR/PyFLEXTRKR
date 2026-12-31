#!/bin/bash
###############################################################################################
# This script demonstrates running MCS tracking on GPM IMERG Tb + precipitation data
# To run this demo script:
# 1. Modify the dir_demo to a directory on your computer to download the sample data
# 2. Run the script: bash demo_mcs_imerg.sh
# 
# By default the demo config uses 4 processors for parallel processing, 
#    assuming most computers have at least 4 CPU cores. 
#    If your computer has more than 4 processors, you may modify 'nprocesses' 
#    in config_imerg_mcs_tbpf_example.yml to reduce the run time.
###############################################################################################

# Work in the config/ directory: the example config files are there, and the config file of this demo is written there
cd "$(dirname "${BASH_SOURCE[0]}")/../config" || exit 1

# Specify directory for the demo data
dir_demo="${HOME}/data/demo/mcs_tbpf/imerg/"

# Example config file name
config_demo='config_mcs_demo.yml'

# Demo input data directory
dir_input=${dir_demo}'input/'

# Create the demo directory
mkdir -p ${dir_input}

# Download sample GPM IMERG Tb+Precipitation data:
echo 'Downloading demo input data ...'
wget https://portal.nersc.gov/project/m1867/PyFLEXTRKR/sample_data/tb_pcp/gpm_tb_imerg.tar.gz -O ${dir_input}/gpm_tb_imerg.tar.gz

# Extract intput data
echo 'Extracting demo input data ...'
tar -xvzf ${dir_input}gpm_tb_imerg.tar.gz -C ${dir_input}
# Remove downloaded tar file
rm -fv ${dir_input}gpm_tb_imerg.tar.gz

# Add '\' to each '/' in directory names
dir_input1=$(echo ${dir_input} | sed 's_/_\\/_g')
dir_demo1=$(echo ${dir_demo} | sed 's_/_\\/_g')
# Replace input directory names in example config file
sed 's/INPUT_DIR/'${dir_input1}'/g;s/TRACK_DIR/'${dir_demo1}'/g' config_imerg_mcs_tbpf_example.yml > ${config_demo}
echo 'Created new config file: '${config_demo}

# Activate PyFLEXTRKR conda environment
# echo 'Activating PyFLEXTRKR environment ...'
## sourcing conda
#case $(uname -s) in
#	'Linux')     echo "LinUx" && . $HOME/miniconda3/etc/profile.d/conda.sh;;
#	'Darwin')    echo "Mac" && . $HOME/miniconda3/etc/profile.d/conda.sh;;
#        *);;
#esac
# conda activate flextrkr

# Run tracking
echo 'Running PyFLEXTRKR ...'
python ../runscripts/run_mcs_tbpf_unified.py ${config_demo}
echo 'Tracking is done.'

# Make quicklook plots
echo 'Making quicklook plots ...'
quicklook_dir=${dir_demo}'/quicklooks_trackpaths/'
# The options of ../visualization/examples/make_mcs_animation_imerg_1panel.py: Tb + precipitation on one panel
python ../visualization/plot_mcs_tracks.py -s '2019-01-25T00' -e '2019-01-27T00' \
    -c ${config_demo} --track_center ccs --product tbpf --panels 1 --figsize_x 8 --tight_margins 1 --dpi 100 --cbar_thickness 0.02 --cbar_spacing 0.1 \
    --figbasename mcs_tbpf_ -p 1 --output ${quicklook_dir}
echo 'View quicklook plots here: '${quicklook_dir}

# Make animation using ffmpeg
echo 'Making animations from quicklook plots ...'
#ffmpeg -framerate 2 -pattern_type sequence -start_number 00001 -i ${quicklook_dir}'image%05d.png' -c:v libx264 -r 10 -crf 20 -pix_fmt yuv420p \
# (the scale filter makes the width and height even, which yuv420p needs: the figure sizes of these plots are not always even)
ffmpeg -framerate 2 -pattern_type glob -i ${quicklook_dir}'*.png' -vf "scale=trunc(iw/2)*2:trunc(ih/2)*2" \
    -c:v libx264 -r 10 -crf 20 -pix_fmt yuv420p \
    -y ${quicklook_dir}quicklook_animation.mp4
echo 'View animation here: '${quicklook_dir}quicklook_animation.mp4

echo 'Demo completed!'
