# Where is the last job from submit.sh, and how are its trials doing? Safe to run any time.
#   bash scripts/leonardo_cc/check.sh        (or: LC_ALL=C ssh leonardo 'bash -s' < scripts/leonardo_cc/check.sh)
# JOB=<id> RUN_NAME=<name> look at another job.
source ~/.bash_profile
set -u
cd "${REPO:-$OELLM_WORK/oellm-rlvr-harbor}"
JOB=${JOB:-$(cat logs/cc-last.jobid)} RUN_NAME=${RUN_NAME:-$(cat logs/cc-last.runname)}
RUN=$OELLM_SCRATCH/oellm-rl/outputs/skyrl/$RUN_NAME
PROXY=$(squeue -h -u "$USER" -n modal-proxy -t R -o %i | head -1)
echo "--- queue (state, reason, expected start)"
squeue -u "$USER" -o "%.10i %.16j %.9T %.10M %.20R %.20S"
echo "--- jobs"
sacct -j "$JOB${PROXY:+,$PROXY}" -X -o JobID,JobName%16,State,Elapsed,ExitCode,NodeList
[ -n "$PROXY" ] && { echo "--- proxy log"; tail -3 "logs/$PROXY.modal-proxy.out" 2>/dev/null; }
OUT=logs/$JOB.skyrl-cc-modal.out
[ -r "$OUT" ] || { echo "--- job $JOB has not started yet"; exit 0; }
echo "--- job start: proxy, driver, Modal preflight"
grep -E "modal proxy:|cuDriverGetVersion|OELLM_MODAL_PROXY active|\"ok\"|\"stdout\"|\"error\"" "$OUT" | head -12
echo "--- step metrics and problems (last 40)"
grep -E -i "global_step|avg_raw_reward|reward/|pass_at|num_masked|grad_norm|policy_weight_version|OutOfMemory|Traceback|Error:|ContextLength|AgentTimeout|exception" \
  "$RUN/logs/training-$JOB.log" 2>/dev/null | grep -v -E "^Binary|DeprecationError|max_grad_norm|run_until_complete" | cut -c1-240 | tail -40
echo "--- trial outcomes in $RUN/trials"
python3 - "$RUN/trials" <<'PY'
import json, os, sys, collections
root = sys.argv[1]; rewards = collections.Counter(); errors = collections.Counter(); n = 0
for dirpath, _, files in os.walk(root):
    if "result.json" not in files or dirpath == root:
        continue
    try:
        r = json.load(open(os.path.join(dirpath, "result.json")))
    except Exception:
        continue
    if "verifier_result" not in r and "agent_result" not in r:
        continue  # a job-level summary, not a trial
    n += 1
    v = r.get("verifier_result") or {}
    rewards[str((v.get("rewards") or {}).get("reward"))] += 1
    e = r.get("exception_info") or {}
    errors[e.get("exception_type") or "none"] += 1
print("trials:", n); print("reward counts:", dict(rewards)); print("exceptions:", dict(errors))
PY
echo "--- tail of job log"
grep -v -E "DeprecationError|run_until_complete|^.{0,40}$" "$OUT" | tail -8 | cut -c1-240
