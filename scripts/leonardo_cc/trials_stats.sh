# Read the trials of a run: rewards, how many turns reasoned, ended cleanly, hit the turn cap, or failed terminus-2's
# JSON parser; plus the first prompt and two replies decoded with the model's tokenizer (to see /think and the format).
#   bash scripts/leonardo_cc/trials_stats.sh   (or: LC_ALL=C ssh leonardo 'bash -s' < scripts/leonardo_cc/trials_stats.sh)
# RUN_NAME=<name> reads another run. Token ids: 4 = <|im_end|>, 17 = </think> (Prelude SFT tokenizer).
source ~/.bash_profile
set -u
R=$OELLM_SCRATCH/oellm-rl
RUN_NAME=${RUN_NAME:-$(cat "${REPO:-$OELLM_WORK/oellm-rlvr-harbor}/logs/cc-last.runname")}
RUN=$R/outputs/skyrl/$RUN_NAME
export PYTHONIOENCODING=utf-8
singularity exec -B /leonardo_work,/leonardo_scratch "$R/containers/vllm-openai-v0.32.0-x86_64-cu129.sif" \
  env -u PYTHONPATH PYTHONIOENCODING=utf-8 "$R/venvs/skyrl-v030-harbor/bin/python" -I - "$RUN/trials" "$R/models/prelude-sft-propella-v0.2/tokenizer.json" <<'PY'
import collections, glob, json, os, sys
from tokenizers import Tokenizer
root, tok_path = sys.argv[1], sys.argv[2]
tok = Tokenizer.from_file(tok_path)
results = sorted(glob.glob(f"{root}/**/result.json", recursive=True))
agg = collections.Counter(); shown = False
for path in results:
    r = json.load(open(path))
    if "agent_result" not in r and "verifier_result" not in r:
        continue
    agg["trials"] += 1
    rew = ((r.get("verifier_result") or {}).get("rewards") or {}).get("reward")
    agg[f"reward={rew}"] += 1
    rd = ((r.get("agent_result") or {}).get("rollout_details") or [{}])[0]
    prompts, comps = rd.get("prompt_token_ids") or [], rd.get("completion_token_ids") or []
    agg["turns"] += len(comps)
    for c in comps:
        if 17 in c:
            agg["turns with </think>"] += 1
            if len(c[:c.index(17)]) > 5: agg["turns with real reasoning (>5 tokens before </think>)"] += 1
        if c[-1:] != [4]: agg["turns not ending in <|im_end|>"] += 1
    if prompts and not shown:
        shown = True
        text = tok.decode(prompts[0], skip_special_tokens=False)
        print("=== first prompt of", os.path.dirname(path).split("/")[-1], f"({len(prompts[0])} tokens)")
        print("HEAD:", repr(text[:160])); print("TAIL:", repr(text[-200:]))
        print("'/think' in prompt:", "/think" in text)
        for i in (0, 1):
            if i < len(comps):
                print(f"--- completion {i} ({len(comps[i])} tokens):", repr(tok.decode(comps[i], skip_special_tokens=False)[:700]))
    traj = os.path.join(os.path.dirname(path), "agent", "trajectory.json")
    if os.path.exists(traj):
        t = json.load(open(traj))
        for s in t.get("steps") or []:
            o = json.dumps(s.get("observation") or "")
            if "parsing errors" in o: agg["turns with parsing errors"] += 1
            if "truncated response" in o or "breaking it into chunks" in o: agg["turns cut off at the turn limit"] += 1
            for key in ("Missing required fields", "No valid JSON", "Invalid JSON", "Extra text detected"):
                if key in o: agg[f"  {key}"] += 1
            if "solution.py" in json.dumps(s.get("message") or ""): agg["turns mentioning solution.py"] += 1
print("=== all trials:")
for k, v in agg.items(): print(f"{k}: {v}")
PY
