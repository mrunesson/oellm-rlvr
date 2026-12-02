# Why did a job fail? Recent jobs, the setup log, and the end of the last training job's log.
#   bash scripts/leonardo_cc/why.sh        (or: LC_ALL=C ssh leonardo 'bash -s' < scripts/leonardo_cc/why.sh)
source ~/.bash_profile
set -u
cd "${REPO:-$OELLM_WORK/oellm-rlvr-harbor}"
SETUP=$(cat logs/harbor-setup.jobid 2>/dev/null) JOB=${JOB:-$(cat logs/cc-last.jobid 2>/dev/null)}
echo "--- my recent jobs"
sacct -u "$USER" -S now-5days -X -o JobID,JobName%20,State,Elapsed,ExitCode,End | grep -E "skyrl|modal" | tail -12
if [ -n "$SETUP" ]; then
  LOG=logs/$SETUP.skyrl-harbor-setup.out
  echo "--- setup $SETUP: section markers and errors"
  grep -n -E "^===|Error|error:|FAILED|Traceback|\"ok\"|staged|SOURCE|sha256|OK$" "$LOG" | cut -c1-240 | tail -25
  echo "--- setup $SETUP: last 20 lines"; tail -20 "$LOG" | cut -c1-300
fi
if [ -n "$JOB" ] && [ -r "logs/$JOB.skyrl-cc-modal.out" ]; then
  echo "--- training job $JOB: last 40 lines"; tail -40 "logs/$JOB.skyrl-cc-modal.out" | cut -c1-300
fi
