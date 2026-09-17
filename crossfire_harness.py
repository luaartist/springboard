"""Experimental crossfire harness for the Grok 400-tree file.

Reads named aliases from aliases.json, calls tree functions directly, and
writes one JSON record per experiment run under runs/ (append-only by file).
This is a feasibility harness, not a consciousness test.
"""
import importlib.util
import json
import math
import random
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ALIASES_PATH = ROOT / "aliases.json"
MODEL_PATH = ROOT / "models" / "grok_400_trees.py"
RUNS_DIR = ROOT / "runs"


def load_module():
    """Load grok_400_trees.py from disk each run (changes require re-load)."""
    spec = importlib.util.spec_from_file_location("grok_400_trees", MODEL_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_alias_map(module, aliases):
    """Return {alias: [tree functions]} based on family prefixes."""
    result = {}
    for alias, cfg in aliases.items():
        wanted = set(cfg["families"])
        funcs = [
            obj for name, obj in vars(module).items()
            if callable(obj) and not name.startswith("_")
            and name.split("_tree")[0] in wanted and "_tree" in name
        ]
        result[alias] = sorted(funcs, key=lambda f: f.__name__)
    return result


def call_trees(funcs, features):
    return [f(features) for f in funcs]


def mean(values):
    return sum(values) / len(values)


def run_experiment(module, aliases, feature_vector, tag, mutate=None):
    """Call every alias; if mutate is set, applies it after the baseline."""
    alias_map = build_alias_map(module, aliases)
    baseline = {}
    for alias, funcs in alias_map.items():
        outputs = call_trees(funcs, feature_vector)
        baseline[alias] = {
            "tree_outputs": outputs,
            "mean": mean(outputs),
            "finite": all(math.isfinite(v) for v in outputs),
        }

    record = {
        "schema": "springboard.crossfire.run/v1",
        "tag": tag,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "input": list(feature_vector),
        "baseline": baseline,
    }
    if mutate is not None:
        changed = list(feature_vector)
        mutate(changed)
        mutated = {}
        for alias, funcs in alias_map.items():
            outputs = call_trees(funcs, changed)
            mutated[alias] = {
                "tree_outputs": outputs,
                "mean": mean(outputs),
                "finite": all(math.isfinite(v) for v in outputs),
            }
        record["mutated"] = mutated
        record["input_after_mutation"] = changed
    return record


def append_run(record, runs_dir=RUNS_DIR):
    runs_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = runs_dir / f"run_{stamp}_{record['tag']}.json"
    with path.open("x") as f:  # fail if file already exists
        json.dump(record, f, indent=2)
    return path


def main():
    aliases = json.loads(ALIASES_PATH.read_text())
    module = load_module()
    rng = random.Random(7)
    features = [rng.uniform(-1.0, 1.0) for _ in range(100)]

    record = run_experiment(
        module, aliases, features, tag="seed7_perturb_f4",
        mutate=lambda v: v.__setitem__(4, v[4] + 0.25),
    )
    path = append_run(record)
    print(f"appended {path}")

    checks = {
        "expected_tree_counts": all(
            len(record["baseline"][name]["tree_outputs"]) == count
            for name, count in {
                "all_trees": 400, "all_trees_copy": 400,
                "rf_branch": 200, "extra_branch": 200,
            }.items()
        ),
        "all_outputs_finite": all(
            a["finite"] for stage in ("baseline", "mutated")
            for a in record[stage].values()
        ),
        "identical_aliases_match_exactly": (
            record["baseline"]["all_trees"]["tree_outputs"]
            == record["baseline"]["all_trees_copy"]["tree_outputs"]
        ),
        "deterministic_repeat": (
            record["baseline"]["all_trees"]["tree_outputs"]
            == call_trees(
                build_alias_map(module, aliases)["all_trees"], list(features)
            )
        ),
    }
    print(json.dumps(checks, indent=2))
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
