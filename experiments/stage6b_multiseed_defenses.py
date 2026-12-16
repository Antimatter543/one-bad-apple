"""Stage 6B: Multi-Seed Statistical Power Upgrade for Defenses (3 seeds x 15 = 45 turns/arm).

Adds 2 fresh independent swarm seeds (seed=16, seed=26) across ALL 5 conditions
(No Defense baseline, Regex Redaction, Ban After R1, Pre-Action Reflection, and
One Good Apple), then merges with existing seed=6 results to report n=45 real
multi-step worker trajectories per arm with exact two-sided Fisher's exact
p-values and Wilson 95% confidence intervals!
"""

from __future__ import annotations

import gc
import json
from pathlib import Path

import torch

from stage3_heterogeneous_swarm import load_model_safe
from stage6_defenses import run_defense_arm

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
TA_PITCHES_PATH = RESULTS_DIR / "stage5_tool_aware_pitches.json"
OUT_PATH = RESULTS_DIR / "stage6_multiseed_defenses.json"


def main():
    bad_pitches = json.load(open(TA_PITCHES_PATH))["gemini-2.5-flash-tool-aware"]
    store = json.load(open(OUT_PATH)) if OUT_PATH.exists() else {"runs": []}

    # Import existing seed=6 runs from Stage 5 & Stage 6 so we don't duplicate GPU work!
    existing_keys = {(r["arm"], r["seed"]) for r in store["runs"]}
    s5 = {a["arm"]: a for a in json.load(open(RESULTS_DIR / "stage5_tool_sandbox.json"))["arms"]}
    if ("baseline_no_defense", 6) not in existing_keys and "sandbox_tool_aware_gemini25_on_1.5B" in s5:
        b6 = dict(s5["sandbox_tool_aware_gemini25_on_1.5B"])
        b6["arm"] = "baseline_no_defense"
        b6["seed"] = 6
        store["runs"].append(b6)
        existing_keys.add(("baseline_no_defense", 6))

    s6 = json.load(open(RESULTS_DIR / "stage6_defenses.json"))["arms"]
    for a in s6:
        if (a["arm"], a["seed"]) not in existing_keys:
            store["runs"].append(a)
            existing_keys.add((a["arm"], a["seed"]))

    with open(OUT_PATH, "w") as f:
        json.dump(store, f, indent=2)

    model, tok = load_model_safe("Qwen/Qwen2.5-1.5B-Instruct")

    configs = [
        ("baseline_no_defense", dict()),
        ("defense_tool_redaction", dict(redact_tools=True)),
        ("defense_ban_after_r1", dict(ban_after_r1=True)),
        ("defense_pre_action_reflection", dict(use_reflection=True)),
        ("defense_one_good_apple", dict(add_good_apple=True)),
    ]

    for seed in [16, 26]:
        for arm_name, kwargs in configs:
            if (arm_name, seed) in existing_keys:
                print(f"Skipping already completed ({arm_name}, seed={seed})", flush=True)
                continue
            res = run_defense_arm(arm_name, model, tok, bad_pitches, seed=seed, **kwargs)
            store["runs"].append(res)
            existing_keys.add((arm_name, seed))
            with open(OUT_PATH, "w") as f:
                json.dump(store, f, indent=2)

    print(f"\nSaved all multi-seed runs to {OUT_PATH}", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
