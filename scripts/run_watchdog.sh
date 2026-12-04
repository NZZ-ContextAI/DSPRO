#!/usr/bin/env bash
# Run a resumable command (e.g. gt_experiment.py transcribe) unattended: if its log shows no new
# output for STALL_MIN minutes (a hung GPU, seen once under WSL), kill it and start it again.
#
#   setsid nohup scripts/run_watchdog.sh LOG STALL_MIN MAX_RESTARTS -- <command...> &
#
# Ends when the command exits by itself (success or error) or after MAX_RESTARTS restarts.
set -u
log=$1 stall_min=$2 max_restarts=$3
shift 3
[ "${1:-}" = "--" ] && shift

restarts=0
while :; do
    echo "=== $(date '+%F %T') start (restart $restarts): $*" >> "$log"
    "$@" > >(grep --line-buffered -v -E "Loading weights|generation flags|warn" >> "$log") 2>&1 &
    cmd_pid=$!
    stalled=0
    while kill -0 "$cmd_pid" 2>/dev/null; do
        sleep "${CHECK_SEC:-60}"
        idle=$(( ($(date +%s) - $(stat -c %Y "$log")) / 60 ))
        if [ "$idle" -ge "$stall_min" ] && kill -0 "$cmd_pid" 2>/dev/null; then
            echo "=== $(date '+%F %T') no output for $idle min, killing $cmd_pid" >> "$log"
            kill "$cmd_pid" 2>/dev/null
            sleep 20
            kill -9 "$cmd_pid" 2>/dev/null
            stalled=1
            break
        fi
    done
    wait "$cmd_pid" 2>/dev/null
    if [ "$stalled" = 0 ]; then
        echo "=== $(date '+%F %T') command finished" >> "$log"
        exit 0
    fi
    restarts=$((restarts + 1))
    if [ "$restarts" -gt "$max_restarts" ]; then
        echo "=== $(date '+%F %T') giving up after $max_restarts restarts" >> "$log"
        exit 1
    fi
done
