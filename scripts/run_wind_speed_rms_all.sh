#!/bin/bash
# Generate the wind-speed product for every 5-year interval of one model.
#
#     bash run_wind_speed_rms_all.sh MODEL OUTDIR [forward|reverse]
#
# For each interval from 1750 to 2095: stage its 6-hourly winds from tape, run
# `wind_speed_rms.py`, and record completion in OUTDIR/_logs/MODEL_YYYY.done. Intervals
# with a `.done` marker are skipped, so the script can be re-run after an interruption
# or a failure and will only redo what is missing. A failed interval is logged
# (`.failed`) and does not stop the loop.
#
# The next few intervals are staged in the background while the current one is
# processed, so the loop is not left waiting on tape for every interval. `PYTHON` selects
# the interpreter (it must be the environment with *this* checkout installed).
set -uo pipefail

model=$1
outdir=$2
order=${3:-forward}
python=${PYTHON:-python}
lookahead=3

here=$(cd "$(dirname "$0")" && pwd)
logs=$outdir/_logs
mkdir -p "$logs"

years=($(seq 1750 5 2095))
if [ "$order" == "reverse" ]; then
    years=($(printf "%s\n" "${years[@]}" | sort -rn))
fi

cd "$here"
for i in "${!years[@]}"; do
    year=${years[$i]}
    tag=${model}_${year}
    if [ -e "$logs/$tag.done" ]; then
        continue
    fi

    # Non-blocking recall of the upcoming intervals.
    for (( j=i+1; j<=i+lookahead && j<${#years[@]}; j++ )); do
        next=${years[$j]}
        if [ ! -e "$logs/${model}_${next}.done" ]; then
            bash stage_wind_speed_rms.sh "$model" "$next" 5 > /dev/null 2>&1 &
        fi
    done

    echo "$(date '+%F %T') $tag: staging"
    if ! bash stage_wind_speed_rms.sh "$model" "$year" 5 > "$logs/$tag.log" 2>&1; then
        echo "$(date '+%F %T') $tag: FAILED (staging)"
        touch "$logs/$tag.failed"
        continue
    fi

    echo "$(date '+%F %T') $tag: processing"
    if "$python" wind_speed_rms.py "$model" "$year" 5 "$outdir" >> "$logs/$tag.log" 2>&1; then
        rm -f "$logs/$tag.failed"
        touch "$logs/$tag.done"
        echo "$(date '+%F %T') $tag: done"
    else
        echo "$(date '+%F %T') $tag: FAILED (processing), see $logs/$tag.log"
        touch "$logs/$tag.failed"
    fi
done
wait
echo "$(date '+%F %T') $model: finished; $(ls "$logs" | grep -c "^${model}_.*\.done$") of ${#years[@]} intervals done"
