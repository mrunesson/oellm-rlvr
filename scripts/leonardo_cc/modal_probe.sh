# Start one small Modal sandbox (1 CPU, 1 GB, a few seconds, well under a cent) from the first CodeContests task, on an
# internet-connected serial node. Shows whether Modal works for this account (token, spend limit, image builder).
# Run on a login node:   bash scripts/leonardo_cc/modal_probe.sh
# or from a laptop:      LC_ALL=C ssh leonardo 'bash -s' < scripts/leonardo_cc/modal_probe.sh
source ~/.bash_profile
set -eu
cd "${REPO:-$OELLM_WORK/oellm-rlvr-harbor}"
R=$OELLM_SCRATCH/oellm-rl
# </dev/null: srun would otherwise read the rest of a script piped in through 'ssh bash -s'.
srun -A "$OELLM_ACCOUNT" -p lrd_all_serial -c 2 --mem=4G -t 00:10:00 -J modal-probe \
  env MODAL_IMAGE_BUILDER_VERSION=2025.06 \
  singularity exec -B /leonardo_work,/leonardo_scratch "$R/containers/vllm-openai-v0.32.0-x86_64-cu129.sif" \
  env -u PYTHONPATH -u VIRTUAL_ENV "$R/venvs/skyrl-v030-harbor/bin/python" scripts/probe_modal_sandbox.py \
  --task-dir "$R/data/harbor/CodeContests/code_contests-0000" 2>&1 </dev/null | grep -v -i "warning" | tail -20
