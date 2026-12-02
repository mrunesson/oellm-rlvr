# Submit a CodeContests training job, after checking that setup finished, Modal works and the SFT model is staged,
# and make sure a Modal proxy will be running when it starts. All job settings pass through from the environment, e.g.
#   MAX_STEPS=2 TRAIN_BATCH=4 N_SAMPLES=4 RUN_NAME=cc-smoke3 TIME=01:00:00 bash scripts/leonardo_cc/submit.sh
#   MAX_STEPS=2 TRAIN_BATCH=4 N_SAMPLES=16 MAX_TOKENS_PER_TURN=8192 MAX_MODEL_LEN=32768 RUN_NAME=cc-probe32k \
#     TIME=02:00:00 bash scripts/leonardo_cc/submit.sh
# From a laptop, put the variables inside the remote command:
#   LC_ALL=C ssh leonardo 'MAX_STEPS=2 ... bash -s' < scripts/leonardo_cc/submit.sh
source ~/.bash_profile
set -eu
cd "${REPO:-$OELLM_WORK/oellm-rlvr-harbor}"
mkdir -p logs
R=$OELLM_SCRATCH/oellm-rl
: "${RUN_NAME:?set RUN_NAME}" "${TIME:=01:00:00}"
export RUN_NAME

# 1. Setup finished (a setup that failed only at its last step, the Modal probe, is fine once step 2 passes).
SETUP=$(cat logs/harbor-setup.jobid)
STATE=$(sacct -j "$SETUP" -X -n -o State | tr -d ' ')
LOG=logs/$SETUP.skyrl-harbor-setup.out
ONLY_PROBE_FAILED=0
grep -q "^=== 5. Modal sandbox probe" "$LOG" && grep -q '"ok": false' "$LOG" && ONLY_PROBE_FAILED=1
if [ "$STATE" != COMPLETED ] && [ "$ONLY_PROBE_FAILED" != 1 ]; then
  echo "--- setup job $SETUP is $STATE; not submitting. Last 30 lines of $LOG:"; tail -30 "$LOG" | cut -c1-240; exit 1
fi
grep -q '"model": "openeurollm/Prelude-SFT-Propella-Excellent-v0.2"' "$R/models/prelude-sft-propella-v0.2/SOURCE.json" \
  || { echo "--- the SFT model is not staged; not submitting"; exit 1; }

# 2. A fresh Modal sandbox starts (catches an exhausted spend limit before any GPU time is spent).
echo "--- Modal probe (one small sandbox)"
PROBE=$(srun -A "$OELLM_ACCOUNT" -p lrd_all_serial -c 2 --mem=4G -t 00:10:00 -J modal-probe \
  env MODAL_IMAGE_BUILDER_VERSION=2025.06 \
  singularity exec -B /leonardo_work,/leonardo_scratch "$R/containers/vllm-openai-v0.32.0-x86_64-cu129.sif" \
  env -u PYTHONPATH -u VIRTUAL_ENV "$R/venvs/skyrl-v030-harbor/bin/python" scripts/probe_modal_sandbox.py \
  --task-dir "$R/data/harbor/CodeContests/code_contests-0000" 2>&1 </dev/null | grep -v -i warning || true)
echo "$PROBE" | grep -E '"ok"|"error"|"stdout"' | cut -c1-240
echo "$PROBE" | grep -q '"ok": true' || { echo "--- Modal probe failed (spend limit? token?); not submitting"; exit 1; }

# 3. Proxy. Reuse one only if a successor is already queued, or the running one has more than 150 min left: a proxy
#    successor exits if no skyrl-cc-modal job is queued when it starts, so an old proxy could end the chain before
#    this job leaves the queue.
PROXY=$(squeue -h -u "$USER" -n modal-proxy -t PD -o %i | head -1)
if [ -z "$PROXY" ]; then
  PROXY=$(squeue -h -u "$USER" -n modal-proxy -t R -o "%i %L" | while read -r id left; do
    s=0; IFS=: read -r -a p <<< "${left#*-}"; for x in "${p[@]}"; do s=$((s * 60 + 10#$x)); done
    [[ $left == *-* ]] && s=$((s + ${left%%-*} * 86400)); (( s > 9000 )) && echo "$id"; done | head -1)
fi
if [ -n "$PROXY" ]; then
  echo "--- reusing proxy job $PROXY"; DEP=()
else
  rm -f "$R/proxy-modal/STOP"
  PROXY=$(sbatch --parsable -A "$OELLM_ACCOUNT" --export=ALL scripts/leonardo_modal_proxy.sbatch)
  echo "--- started proxy job $PROXY"; DEP=(--dependency=after:"$PROXY")
fi

# 4. The training job (normal queue; the debug queue's 30 min is too short, startup alone takes ~16 min).
JOB=$(sbatch --parsable -A "$OELLM_ACCOUNT" --time="$TIME" "${DEP[@]}" --export=ALL \
  scripts/leonardo_skyrl_harbor_codecontests.sbatch)
echo "$JOB" > logs/cc-last.jobid
echo "$RUN_NAME" > logs/cc-last.runname
echo "proxy=$PROXY job=$JOB run=$RUN_NAME"
squeue -u "$USER" -o "%.10i %.16j %.9T %.10M %.20R"
