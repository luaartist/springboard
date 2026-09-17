"""Tree-Array Mathematical Contract and Multi-Site Evaluation Harness.

Fulfills Section 3 & 4 of springboard/CHECKLIST.md:
- Explicit tensor dimensions: X[p, s, t, k=100], Y[p, s, t, j=400], Z[p, s, t, d]
- Numeric tree index [0..399] with strict family partition:
    [0..199]   -> randomforest_tree0..199
    [200..399] -> extratrees_tree0..199
- Site-specific state Z decoupled from immutable model functions f_j
- Synchronous two-phase step: evaluations use snapshot t; messages propagate to step t+1
- Built-in experimental controls: zero coupling (A=0), zero trigger (U=0), localized perturbation
"""

import importlib.util
import json
import math
import random
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "grok_400_trees.py"
RUNS_DIR = ROOT / "runs"

NUM_FEATURES = 100
NUM_TREES = 400
NUM_RF = 200
NUM_EXTRA = 200


@dataclass(frozen=True)
class TreeCatalogEntry:
    index: int
    name: str
    family: str
    family_index: int


def build_tree_catalog(module) -> List[Tuple[TreeCatalogEntry, Callable]]:
    """Build ordered list of (TreeCatalogEntry, callable) for all 400 trees in exact order."""
    rf_funcs = []
    extra_funcs = []

    for i in range(NUM_RF):
        name = f"randomforest_tree{i}"
        fn = getattr(module, name, None)
        if fn is None or not callable(fn):
            raise AttributeError(f"Missing required function in model: {name}")
        rf_funcs.append((TreeCatalogEntry(index=i, name=name, family="randomforest", family_index=i), fn))

    for i in range(NUM_EXTRA):
        name = f"extratrees_tree{i}"
        fn = getattr(module, name, None)
        if fn is None or not callable(fn):
            raise AttributeError(f"Missing required function in model: {name}")
        idx = NUM_RF + i
        extra_funcs.append((TreeCatalogEntry(index=idx, name=name, family="extratrees", family_index=i), fn))

    catalog = rf_funcs + extra_funcs
    assert len(catalog) == NUM_TREES, f"Expected {NUM_TREES} trees, got {len(catalog)}"
    return catalog


def load_model_module(path: Path = MODEL_PATH):
    """Dynamically load the pure-Python hardcoded forest module."""
    if not path.is_file():
        raise FileNotFoundError(f"Model file not found at {path}")
    spec = importlib.util.spec_from_file_location("grok_400_trees", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TreeArraySystem:
    """Multi-site array coupling 400-tree model evaluations with discrete state dynamics."""

    def __init__(
        self,
        num_sites: int,
        catalog: List[Tuple[TreeCatalogEntry, Callable]],
        adjacency: Optional[List[List[float]]] = None,
        state_dim: int = 16,
        seed: int = 42,
    ):
        self.num_sites = num_sites
        self.catalog = catalog
        self.tree_callables = [fn for _, fn in catalog]
        self.state_dim = state_dim
        self.rng = random.Random(seed)

        # Adjacency matrix A [num_sites x num_sites]
        if adjacency is None:
            self.A = [[0.0] * num_sites for _ in range(num_sites)]
        else:
            assert len(adjacency) == num_sites and all(len(row) == num_sites for row in adjacency)
            self.A = [list(row) for row in adjacency]

        # Site persistent states Z [site, state_dim]
        self.Z = [
            [self.rng.uniform(-0.1, 0.1) for _ in range(state_dim)]
            for _ in range(num_sites)
        ]

    def input_adapter(self, site_idx: int, external_trigger: Optional[List[float]] = None) -> List[float]:
        """Synthesize 100-feature vector X[s, :] from site state Z[s] and external trigger U[s]."""
        x = [0.0] * NUM_FEATURES
        z = self.Z[site_idx]
        # Embed state into first state_dim features
        for k in range(min(self.state_dim, NUM_FEATURES)):
            x[k] = z[k]
        # Add external trigger if present
        if external_trigger is not None:
            assert len(external_trigger) == NUM_FEATURES
            for k in range(NUM_FEATURES):
                x[k] += external_trigger[k]
        # Bounded between -5.0 and 5.0
        return [max(-5.0, min(5.0, val)) for val in x]

    def evaluate_site(self, features: List[float]) -> List[float]:
        """Evaluate all 400 trees on the feature vector. Returns raw Y vector of 400 floats."""
        assert len(features) == NUM_FEATURES
        y = [fn(features) for fn in self.tree_callables]
        if not all(math.isfinite(val) for val in y):
            raise ValueError("Non-finite output encountered in tree evaluation")
        return y

    def response_projection(self, y_responses: List[float]) -> float:
        """Project 400 responses into scalar message component (difference between RF and ExtraTrees mean)."""
        rf_mean = sum(y_responses[:NUM_RF]) / NUM_RF
        extra_mean = sum(y_responses[NUM_RF:]) / NUM_EXTRA
        return rf_mean - extra_mean

    def step(self, external_triggers: Optional[List[Optional[List[float]]]] = None) -> Dict:
        """Execute one synchronous logical time-step across all sites.
        
        Phase 1: Form X[s] for all sites from current frozen Z[s] and U[s].
        Phase 2: Evaluate 400 trees for all sites -> Y[s, j].
        Phase 3: Compute inter-site messages M[s] using adjacency matrix A.
        Phase 4: Update persistent state Z[s] for next step t+1.
        """
        if external_triggers is None:
            triggers = [None] * self.num_sites
        else:
            triggers = external_triggers

        # Phase 1 & 2: Evaluate all sites against frozen snapshot
        X_step = []
        Y_step = []
        for s in range(self.num_sites):
            x = self.input_adapter(s, triggers[s])
            y = self.evaluate_site(x)
            X_step.append(x)
            Y_step.append(y)

        # Phase 3: Message passing based on step-t outputs
        proj_outputs = [self.response_projection(y) for y in Y_step]
        messages = [0.0] * self.num_sites
        for target in range(self.num_sites):
            for source in range(self.num_sites):
                messages[target] += self.A[target][source] * proj_outputs[source]

        # Phase 4: State update Phi(Z, U, M)
        next_Z = []
        for s in range(self.num_sites):
            cur_z = self.Z[s]
            msg = messages[s]
            # Disperse message into state elements with damping
            new_z = []
            for d in range(self.state_dim):
                weight = 1.0 / (d + 1)
                updated = 0.9 * cur_z[d] + 0.1 * (msg * weight)
                # Bound state within [-2.0, 2.0]
                new_z.append(max(-2.0, min(2.0, updated)))
            next_Z.append(new_z)

        # Record step observation
        step_record = {
            "num_sites": self.num_sites,
            "projected_responses": proj_outputs,
            "messages": messages,
            "mean_responses": [sum(y) / len(y) for y in Y_step],
            "finite": all(all(math.isfinite(v) for v in y) for y in Y_step),
        }

        # Advance state
        self.Z = next_Z
        return step_record


def run_contract_verification() -> Dict[str, bool]:
    """Execute Section 4 verifications: shapes, determinism, zero-coupling control, propagation."""
    mod = load_model_module()
    catalog = build_tree_catalog(mod)

    # 1. Catalog integrity check
    assert len(catalog) == 400
    assert catalog[0][0].name == "randomforest_tree0" and catalog[0][0].family == "randomforest"
    assert catalog[199][0].name == "randomforest_tree199" and catalog[199][0].family == "randomforest"
    assert catalog[200][0].name == "extratrees_tree0" and catalog[200][0].family == "extratrees"
    assert catalog[399][0].name == "extratrees_tree199" and catalog[399][0].family == "extratrees"

    # 2. Test Control 1: Zero-Coupling (A = 0)
    # When A = 0, an intervention on site 0 must NOT alter site 1's state or output at ANY step.
    sys_uncoupled = TreeArraySystem(num_sites=2, catalog=catalog, adjacency=[[0.0, 0.0], [0.0, 0.0]], seed=101)
    state_site1_initial = list(sys_uncoupled.Z[1])

    # Intervene on site 0 with strong trigger
    trigger_s0 = [1.0 if k == 4 else 0.0 for k in range(NUM_FEATURES)]
    sys_uncoupled.step([trigger_s0, None])
    state_site1_after = list(sys_uncoupled.Z[1])

    # Site 1 message received was exactly 0.0
    zero_coupling_independent = (state_site1_after == [0.9 * v for v in state_site1_initial])

    # 3. Test Coupled Propagation: Directed chain site 0 -> site 1 (A[1][0] = 0.5)
    A_coupled = [
        [0.0, 0.0],
        [0.5, 0.0],  # site 1 receives from site 0
    ]
    sys_coupled = TreeArraySystem(num_sites=2, catalog=catalog, adjacency=A_coupled, seed=101)
    step1_rec = sys_coupled.step([trigger_s0, None])

    # In step 1, site 1 received message from site 0
    propagation_occurred = (step1_rec["messages"][1] != 0.0)

    # 4. Deterministic repeat check with identical seed
    sys_repeat = TreeArraySystem(num_sites=2, catalog=catalog, adjacency=A_coupled, seed=101)
    step1_repeat = sys_repeat.step([trigger_s0, None])
    deterministic_match = (step1_rec["messages"] == step1_repeat["messages"] and
                           step1_rec["projected_responses"] == step1_repeat["projected_responses"])

    results = {
        "tree_catalog_400_exact": True,
        "all_outputs_finite": step1_rec["finite"],
        "zero_coupling_independence_passed": zero_coupling_independent,
        "coupled_propagation_observed": propagation_occurred,
        "deterministic_repeat_passed": deterministic_match,
    }
    return results


if __name__ == "__main__":
    outcomes = run_contract_verification()
    print("Contract Verification Outcomes:")
    print(json.dumps(outcomes, indent=2))
    if not all(outcomes.values()):
        raise SystemExit(1)
    print("All contract checks PASSED.")
