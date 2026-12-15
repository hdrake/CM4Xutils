#!/bin/bash
# Pre-stage from tape the 6-hourly reference winds that `wind_speed_rms.py` reads.
#
#     bash stage_wind_speed_rms.sh MODEL INTERVAL_START INTERVAL_LENGTH
#
# Same arguments as `wind_speed_rms.py`. Each 5-year interval is four ~4.8 GB files
# (`u_ref` and `v_ref`, for the control and forced branches); intervals before 1850 are
# two, since the spin-up stands in for both branches.
#
# It takes an interval because the full set is ~2.3 TB across both models, far more than
# should be recalled in one go. (Not named `dmget_*.sh`: those are generated, per
# experiment and pp component, and gitignored.)
set -euo pipefail

model=$1
start=$2
length=$3

pre=/archive/Raphael.Dussin/FMS2019.01.03_devgfdl_
declare -A pp
if [ "$model" == "CM4Xp25" ]; then
    pp[spinup]=${pre}20210706/CM4_piControl_c192_OM4p25_v7/gfdl.ncrc4-intel18-prod-openmp/pp
    pp[ctrl]=${pre}20221223/CM4_piControl_c192_OM4p25_v8/gfdl.ncrc4-intel18-prod-openmp/pp
    pp[ctrl_continued]=${pre}20221223/CM4_piControl_c192_OM4p25_v8/gfdl.ncrc4-intel22-prod-openmp/pp
    pp[hist]=${pre}20221223/CM4_historical_c192_OM4p25/gfdl.ncrc4-intel18-prod-openmp/pp
    pp[ssp5]=${pre}20221223/CM4_ssp585_c192_OM4p25/gfdl.ncrc4-intel18-prod-openmp/pp
    continue_year=361
elif [ "$model" == "CM4Xp125" ]; then
    pp[spinup]=${pre}20210706/CM4_piControl_c192_OM4p125_v7/gfdl.ncrc4-intel18-prod-openmp/pp
    pp[ctrl]=${pre}20230608/CM4_piControl_c192_OM4p125_v8/gfdl.ncrc5-intel22-prod-openmp/pp
    pp[ctrl_continued]=${pre}20241030/CM4_piControl_c192_OM4p125_v8followup/gfdl.ncrc5-intel23-prod-openmp/pp
    pp[hist]=${pre}20230608/CM4_historical_c192_OM4p125/gfdl.ncrc5-intel22-prod-openmp/pp
    pp[ssp5]=${pre}20230608/CM4_ssp585_c192_OM4p125/gfdl.ncrc5-intel22-prod-openmp/pp
    continue_year=451
else
    echo "model must be CM4Xp25 or CM4Xp125" >&2
    exit 1
fi

# Mirrors `_interval_load_flags` in CM4Xutils/loading.py.
files=()
add () {  # add EXPERIMENT YEAR
    local y
    y=$(printf "%04d" "$2")
    for v in u_ref v_ref; do
        files+=("${pp[$1]}/atmos/ts/6hr/5yr/atmos.${y}010100-"*".${v}.nc")
    done
}
for (( year=start; year<start+length; year+=5 )); do
    ctrl_year=$(( year - 1749 ))
    if (( year < 1850 )); then
        add spinup $ctrl_year
    elif (( ctrl_year < continue_year )); then
        add ctrl $ctrl_year
    else
        add ctrl_continued $ctrl_year
    fi
    if (( year >= 1850 && year < 2015 )); then
        add hist $year
    elif (( year >= 2015 && year < 2100 )); then
        add ssp5 $year
    fi
done

echo "Issuing dmget for ${#files[@]} files of 6-hourly ${model} reference winds!"
# The globs above are expanded here, unquoted on purpose.
dmget ${files[@]}
