# Guide: agentic GRPO on CodeContests with Prelude SFT on Leonardo, sandboxes on Modal

This guide explains how to repeat this work, starting from a Leonardo account. It also records what happened when we
did it in November 2026. It trains `openeurollm/Prelude-SFT-Propella-Excellent-v0.2` (9B) with reinforcement learning
(GRPO, in the SkyRL framework) as a coding agent. Every step says what it does, what you should see, and what to do if
something goes wrong. Pinned versions, the training recipe and the risks are in the runbook,
[leonardo-skyrl-harbor-codecontests.md](leonardo-skyrl-harbor-codecontests.md).

**Status (2026-12-02): the pipeline works end to end, but the model does not earn any reward.** The measurement run
`cc-probe32k` (job 65611991) scored 0 on all 128 trials, even with longer turns, a 32k context and 16 attempts per
task. Part E records what happened.

## What happens, in one paragraph

Each training step takes a few programming-contest tasks from
[`open-thoughts/CodeContests`](https://huggingface.co/datasets/open-thoughts/CodeContests) (9,644 tasks). For each
task, the model gets N attempts, called **trials**. In a trial, the model acts as Harbor's `terminus-2` agent inside a
Linux sandbox. On every **turn** it replies with JSON that holds shell keystrokes. Harbor types them into the sandbox
and sends the terminal output back. When the agent is done, a verifier runs the task's tests on `/app/solution.py`:
reward 1 if they pass, otherwise 0. GRPO then moves the model toward the attempts that did better than the other
attempts at the same task. If every attempt at a task scores 0, that task teaches nothing.

The work is split across machines:

| What | Where | Why |
|---|---|---|
| Learner (FSDP2) and 4 vLLM engines | 1 Leonardo booster node, 4 x A100 64 GB | GPUs |
| Sandboxes (the agent's terminal and the verifier) | [Modal](https://modal.com), in the cloud | GPU nodes cannot run containers for 128 trials at once |
| Proxy to reach Modal | `lrd_all_serial` jobs (internet, at most 4 h each) | GPU nodes have no internet |

There is one proxy job at a time. Each proxy submits its own successor 30 minutes before it ends, so the chain renews
itself. A successor that starts while no training job is queued or running exits, which ends the chain.

## Conventions used below

- You need an account on Leonardo, the `OELLM_ACCOUNT`, `OELLM_WORK` and `OELLM_SCRATCH` variables (see Step 1 of
  [LEONARDO_SKYRL_GSM8K_GUIDE.md](LEONARDO_SKYRL_GSM8K_GUIDE.md)), and a Modal account whose token you can create.
- Everything runs from a **separate clone**, `$OELLM_WORK/oellm-rlvr-harbor`, so that another checkout with
  uncommitted work is left alone. Every helper script accepts `REPO=<path>` to use a different clone.
- The helper scripts live in `scripts/leonardo_cc/`. Run them in one of two ways:
  - on a Leonardo login node: `bash scripts/leonardo_cc/<script>.sh`
  - from a laptop with an `ssh leonardo` alias: `LC_ALL=C ssh leonardo 'bash -s' < scripts/leonardo_cc/<script>.sh`.
    Use `LC_ALL=C` because Leonardo rejects some laptop locales. Every script begins with `source ~/.bash_profile`,
    so the `OELLM_*` variables are set inside it.
- The account and cluster are shared. Only cancel or change jobs, directories and ports that you created yourself.

| Helper | What it does |
|---|---|
| `modal_probe.sh` | Starts one small Modal sandbox and prints `"ok": true/false` and the error. Costs well under a cent. |
| `submit.sh` | Checks that setup finished, Modal works and the model is staged. Makes sure a proxy will be running, then submits the training job. Passes on every job setting from the environment. |
| `check.sh` | Shows the queue, job states, proxy log, step metrics, and reward and exception counts. |
| `trials_stats.sh` | Gives a detailed reading of the trials: reasoning, turn endings, parser errors, cut-off turns, and the first prompt and two replies decoded. |
| `why.sh` | Shows recent jobs, the setup log and the end of the last training log. Use it when something failed. |

---

## Part A: one-time setup (about 1 hour, mostly waiting)

### Step 1. Get the code

```bash
cd $OELLM_WORK
git clone <this repository> oellm-rlvr-harbor     # or: cd oellm-rlvr-harbor && git fetch && git checkout <commit>
cd oellm-rlvr-harbor && mkdir -p logs
```

This guide was written against commit `72a39ac` or later. That commit includes the SFT model and reasoning on.

### Step 2. Modal credentials and spend limit

Create a Modal token in the Modal web UI. Then write it to `~/.modal.toml` on Leonardo yourself, and keep the file
private:

```bash
printf '[default]\ntoken_id = "%s"\ntoken_secret = "%s"\nactive = true\n' <id> <secret> > ~/.modal.toml
chmod 600 ~/.modal.toml
```

In the Modal web UI, check the **workspace spend limit** (workspace settings → usage/billing). It is separate from the
credit balance. In our first attempts, every sandbox failed with `ResourceExhaustedError: Workspace … exceeded its
spend limit` even though there was credit left. Raising the limit fixed it.

### Step 3. Install, stage the model and data, probe Modal

```bash
sbatch --parsable -A $OELLM_ACCOUNT --export=ALL scripts/leonardo_skyrl_harbor_setup.sbatch > logs/harbor-setup.jobid
```

The job runs on `lrd_all_serial`, which has internet. It does the following:

1. Builds the venv `venvs/skyrl-v030-harbor`: SkyRL v0.3.0 with its FSDP and Harbor extras, Harbor `3de07a0`,
   Modal 1.5.1 and its proxy extra.
2. Stages the model at revision `5daebfa` into `models/prelude-sft-propella-v0.2`, with its own tokenizer and its own
   chat template (sha256 `826f27fc…`). It rewrites the generation eos to `[4]` (`<|im_end|>`). The model repository
   also lists 151645, which in this tokenizer is an ordinary text piece and would stop generation mid-sentence.
3. Downloads CodeContests `@11f66f5` into `data/harbor/CodeContests` and checks that there are 9,644 tasks.
4. Starts one Modal sandbox, which also builds the task image on Modal the first time.

Expected: `sacct -j $(cat logs/harbor-setup.jobid)` shows `COMPLETED`. If it fails, run `why.sh`. Failures we hit:

| Message in the setup log | Cause | Fix |
|---|---|---|
| `ResourceExhaustedError … exceeded its spend limit` (section 5) | Modal workspace spend limit | raise it in the Modal UI, then resubmit Step 3 (staged parts are skipped) |
| `VersionError` for the image builder | the workspace's newest builder is too new for Modal 1.5.1 | already handled: jobs set `MODAL_IMAGE_BUILDER_VERSION=2025.06` |
| the job waits a long time | a 30 GB setup job does not fit beside a running proxy (per-user `lrd_all_serial` limits) | wait, or start setup while no proxy runs |

If only section 5 (the Modal probe) failed, you do not need to resubmit. `submit.sh` accepts that, as long as its own
fresh Modal probe passes.

---

## Part B: a short test run (about 1 hour)

### Step 4. Submit a 2-step smoke

```bash
MAX_STEPS=2 TRAIN_BATCH=4 N_SAMPLES=4 RUN_NAME=cc-smoke TIME=01:00:00 bash scripts/leonardo_cc/submit.sh
```

This runs 4 tasks × 4 trials = 16 trials per step, for 2 steps. Use the normal queue: startup alone takes about
16 minutes, which leaves too little of the debug queue's 30 minutes. `submit.sh` prints
`proxy=<id> job=<id> run=cc-smoke`. It stores the job id and run name in `logs/cc-last.jobid` and
`logs/cc-last.runname`, so the other helpers pick them up.

Reasoning is on by default (`THINKING=think`):

- The chat template gets `thinking_instruction=think`, which appends `/think` to the system prompt.
- vLLM's `qwen3` reasoning parser splits `<think>…</think>` off the reply, so that `terminus-2` looks for its JSON in
  the answer only, not in the reasoning. Training still uses the raw tokens, reasoning included.

Set `THINKING=no_think` to turn reasoning off, or `THINKING=auto` to leave it to the model.

### Step 5. Follow it

```bash
bash scripts/leonardo_cc/check.sh          # every 10-15 minutes
```

What you should see, in order:

1. The job goes from `PENDING (Dependency)` (waiting for its proxy) or `PENDING (Priority)` to `RUNNING`.
2. Under "job start": the line `modal proxy: …`, the line `OELLM_MODAL_PROXY active`, and a Modal preflight with
   `"ok": true`. The job checks that one sandbox starts through the proxy before it uses any GPU time.
3. After about 16 minutes, trials start to appear under "trial outcomes", and then `global_step` metrics.

Then read the trials in detail:

```bash
bash scripts/leonardo_cc/trials_stats.sh
```

How to read the output:

- `'/think' in prompt: True`: reasoning was requested.
- `turns with real reasoning`: compare it with `turns`. These are turns where more than 5 tokens come before
  `</think>`.
- `turns with parsing errors` and the four kinds below it: `terminus-2` could not read the reply as its JSON.
- `turns cut off at the turn limit`: the reply hit `MAX_TOKENS_PER_TURN`.
- `reward=1.0`: the number of trials that passed. **This is the number that matters.**

### Step 6. Decide

GRPO only learns from a task whose attempts got **different** rewards, so one passing trial is enough to learn from.

- **Some reward > 0, and parser errors on under about half of the turns:** go to Part C.
- **All rewards 0:** stop here and read Part E. A long run would spend GPU hours and Modal credit without learning.

---

## Part C: the training run

```bash
RUN_NAME=prelude-sft-codecontests-modal TIME=24:00:00 bash scripts/leonardo_cc/submit.sh
```

The defaults are 32 tasks × 8 trials per step, one epoch (301 steps), a checkpoint every 10 steps and an HF export
every 20. To resume after the time limit, run the same command again; paths depend only on `RUN_NAME`. Add the
settings that worked in Part B, for example `MAX_TOKENS_PER_TURN=8192 MAX_MODEL_LEN=32768`. Stop the proxy chain when
you are done:

```bash
touch $OELLM_SCRATCH/oellm-rl/proxy-modal/STOP     # the chain ends at the next handover
```

Outputs go to `$OELLM_SCRATCH/oellm-rl/outputs/skyrl/<RUN_NAME>/`:

- `logs/training-<job>.log`
- `trials/<trial>/`, which holds `agent/trajectory.json` (every turn: message, reasoning, terminal output),
  `verifier/test-stdout.txt`, `reward.txt`, `result.json` (including the token ids that were trained on) and
  `exception.txt`
- `checkpoints/`, `exports/`
- `manifests/` (commits, model and data sources, `thinking-<job>.txt`)

---

## Part D: when things fail

| Symptom | Cause | What to do |
|---|---|---|
| `srun: error: Unable to confirm allocation … Socket timed out` at the start of the job | the Slurm controller was overloaded (job 65593713) | resubmit with `submit.sh`; nothing is wrong with the setup |
| the job stays `PENDING (Dependency)`, and the proxy job is gone | the proxy chain ended (a successor found no training job queued) | `scancel` only your own pending job, then rerun `submit.sh`, which starts a new proxy |
| a trial ends with `ResourceExhaustedError` or `NotFoundError` | Modal spend limit (sandboxes are refused or stopped) | raise the limit; check with `modal_probe.sh` |
| a trial ends with `ContextLengthExceededError` | the conversation filled `MAX_MODEL_LEN` | expected sometimes; scored 0. If frequent, raise `MAX_MODEL_LEN` |
| `OutOfMemory` in the training log | learner memory, mostly the 262k-vocabulary logits | lower `MAX_MODEL_LEN`, or `POLICY_CPU_OFFLOAD=true` |
| `Sandbox.ls() … DeprecationError` lines | Harbor uses an older Modal call | harmless |
| a script started with `ssh 'bash -s'` stops after an `srun` line | `srun` read the rest of the piped script as its input | the helpers already use `</dev/null` on `srun` |
| `UnicodeEncodeError` in Python under `LC_ALL=C` | the C locale cannot print model text | set `PYTHONIOENCODING=utf-8` (`trials_stats.sh` does) |

---

## Part E: what happened, in order (November 2026)

### E1. Choices

- **Data:** CodeContests `@11f66f5`, all 9,644 tasks. There is no evaluation set; set `EVAL_DATA` to add one.
- **Model:** we first started from `prelude-base` with a reasoning tokenizer. We then switched to
  `Prelude-SFT-Propella-Excellent-v0.2@5daebfa`, with **its own** tokenizer and chat template (commit `0b36523`).
  Two things had to be fixed while staging it:
  - Its template refuses to render a finished assistant turn that has no reasoning. Our staging check of the end token
    now includes a `<think>` block.
  - Its `generation_config.json` lists the stray eos 151645, which is the text piece `▁Уточ` in this tokenizer.
    Staging removes it, leaving `[4]`.
- **Reasoning on during training** (commit `72a39ac`): `THINKING=think` plus vLLM's `qwen3` reasoning parser, as
  described in Step 4. Without the parser, `terminus-2` takes the first `{` in the reply as the start of the JSON, and
  that `{` can come from code in the reasoning.

  A side effect: the template removes `<think>` blocks from earlier turns, so a turn's prompt no longer starts with
  the previous turn's tokens. Each turn then becomes its own training sequence. That is still correct, but it gives
  the learner more work.

### E2. Getting it to run

| Job | What | Result |
|---|---|---|
| `cc-smoke2` (prelude-base, earlier) | first smoke | everything worked up to the verifier; 26 of 32 trials failed on the Modal spend limit, 6 filled the 16k context |
| 65302689, 65589271 | setup for the SFT model | failed in section 5: Modal spend limit. The account had credit, but the **workspace spend limit** was reached. Raised in the Modal UI |
| 65590461 | setup | `COMPLETED` |
| 65591258 / 65591260 | proxy / smoke `cc-smoke3` (4 × 4, 2 steps, 4,096 tokens per turn, 16k context) | ran; see E3 |
| 65593713 | `cc-probe32k`, first try | `FAILED` at startup: Slurm controller socket timeout (cluster side). Because of this, the proxy successor found no training job and ended the chain |
| 65611990 / 65611991 | proxy / `cc-probe32k` again | `COMPLETED` in 1 h 03 min on 2026-11-30, both steps; see E5 |

After job 65593713, the reuse rule in `submit.sh` was changed: reuse a proxy only if a successor is already queued, or
if the running proxy has more than 150 minutes left.

### E3. First reading of the SFT model as an agent (`cc-smoke3`, 13 trials, 214 turns)

| Measure | Value | Meaning |
|---|---|---|
| `/think` in the system prompt | yes | reasoning was requested |
| turns with `</think>` | 158 of 214 | the model mostly uses the think format… |
| turns with real reasoning (> 5 tokens) | 44 | …but usually with an empty think block |
| turns with a `terminus-2` parsing error | 109 of 214 (51%) | No valid JSON 79, Extra text 65, Invalid JSON 20, Missing fields 10 (a turn can have several) |
| first reply | cut off at 4,096 tokens | the turn limit is too small for its first reply |
| trials verified | 8, **all reward 0** | |
| `ContextLengthExceededError` | 5 | the 16k context filled up |

Conclusion: the pipeline is sound, but **GRPO has no signal to learn from**. The main reason is that the model often
does not answer in `terminus-2`'s JSON format. On LUMI, an earlier 9B SFT checkpoint failed in the same way
([qualification-harbor-training-2026-09-08.md](qualification-harbor-training-2026-09-08.md)).

### E4. Options considered, and the one chosen

1. Finish the 2-step smoke as is. This would only confirm that training steps run; it gives no new information on
   reward.
2. **Chosen:** measure with more room and more attempts: 8,192 tokens per turn, a 32k context, and 16 attempts per
   task (4 tasks × 16 = 64 trials per step). This is `cc-probe32k`:
   ```bash
   MAX_STEPS=2 TRAIN_BATCH=4 N_SAMPLES=16 MAX_TOKENS_PER_TURN=8192 MAX_MODEL_LEN=32768 \
     RUN_NAME=cc-probe32k TIME=02:00:00 bash scripts/leonardo_cc/submit.sh
   ```
   Questions it answers:
   - Does any of the 64 trials per step score above 0?
   - Do parser errors drop below about half of the turns?
   - How many turns still hit the turn limit?
   - Does a 32k context fit in learner memory, or do we see `OutOfMemory`?
3. Switch `terminus-2` to its XML reply format, which may suit the model better than JSON.
4. Fine-tune briefly on `terminus-2` traces before RL, so that the model learns the reply format first.

Decision after `cc-probe32k` (E5): no reward and an unchanged parser error rate, so the next step is option 4, a
short fine-tune on `terminus-2` traces to teach the reply format, possibly after a cheap check of option 3.

### E5. Result of `cc-probe32k` (job 65611991)

| Measure | Value |
|---|---|
| job | `COMPLETED`, 2 steps, checkpoint saved; proxy and Modal preflight fine |
| trials | 128 (2 steps × 4 tasks × 16) |
| rewards | **all 0** (`reward/avg_pass_at_16` 0.0 on both steps) |
| exceptions | `AgentTimeoutError` 76 (the 1,200 s per-trial limit), none 52 |
| `generate/num_masked_instances` | 4 per step (= all 4 tasks) |
| `policy/grad_norm`, `policy_entropy`, `response_length` | 0, 0, 1.0 |

`trials_stats.sh` on the same run, compared with `cc-smoke3`:

| Measure | `cc-smoke3` (4k turns, 16k) | `cc-probe32k` (8k turns, 32k) |
|---|---|---|
| turns per trial | 16 | 5.6 (718 turns in 128 trials) |
| turns with a parsing error | 51% | 50% (358 of 718: No valid JSON 210, Extra text 173, Invalid JSON 72, Missing fields 60) |
| `</think>` turns with real reasoning | 28% (44 of 158) | 45% (277 of 610) |
| turns mentioning `solution.py` | | 325 of 718 |

The model reasons more often and does work on `solution.py`, but half its replies still fail `terminus-2`'s format, and
with longer turns it gets through only about 6 turns before the 1,200 s trial limit. When a reply exceeds the turn cap,
`terminus-2` asks it to re-issue in smaller chunks; the decoded example shows the model answering that with an empty
`commands` list, losing the turn. (The script's "cut off at the turn limit" counter found none, although that example
shows one happened: the cut-off message appears in the next prompt, not where the counter looks, so do not trust that
counter.)

The answer to option 2 is **no**: more room and more attempts gave no passing trial. Most trials now run out of
wall-clock time instead of context; longer reasoning turns are slow. The learner metrics (response length 1, entropy
0, every instance masked) suggest that nothing real reached the learner in this run, so **this run does not show that
a 32k context fits in learner memory**. That still has to be tested once there is a reward signal.

Job 65611991 was submitted before the helpers were moved into the repository, so its id is in `logs/cc-smoke.jobid`
and not in `logs/cc-last.jobid`. To check on it:

```bash
JOB=65611991 RUN_NAME=cc-probe32k bash scripts/leonardo_cc/check.sh
RUN_NAME=cc-probe32k bash scripts/leonardo_cc/trials_stats.sh
```
