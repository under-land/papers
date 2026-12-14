"""Generate and verify portable type-0 DBMOPP artifacts with DESDEO 1.5.0.

Run this script only in the separate generator environment documented in
README.md. Optimization workers use the saved JSON artifacts and need no
DESDEO installation.
"""

from __future__ import annotations

import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
from desdeo_problem.testproblems.DBMOPP.DBMOPP_generator import DBMOPP_generator


ROOT = Path(__file__).resolve().parent
GENERATOR = {
    "package": "desdeo-problem",
    "version": "1.5.0",
    "source": "https://github.com/industrial-optimization-group/desdeo-problem",
    "source_commit": "abf4ef6efd6f8a8c8539efacd177bee9cb1df1ed",
    "original_matlab": "https://github.com/fieldsend/DBMOPP_generator",
}


def specifications() -> list[tuple[str, dict[str, object], int]]:
    specs = []
    for local_sets in range(10):
        for resistance_regions in range(2):
            name = f"dbmopp_l{local_sets}_d{resistance_regions}"
            params: dict[str, object] = {
                "k": 2,
                "n": 10,
                "nlp": local_sets,
                "ndr": resistance_regions,
                "ngp": 1,
                "prop_constraint_checker": 0.0,
                "pareto_set_type": 0,
                "constraint_type": 0,
                "ndo": 0,
                "vary_sol_density": False,
                "vary_objective_scales": False,
                "prop_neutral": 0.0,
                "nm": 10000,
            }
            specs.append((name, params, 2026110100 + 10 * local_sets + resistance_regions))
    return specs


def main() -> None:
    import sys

    if version("desdeo-problem") != GENERATOR["version"]:
        raise RuntimeError("Regeneration requires the pinned DESDEO package version.")
    sys.path.insert(0, str(ROOT.parents[1]))
    from src.problems.dbmopp import DBMOPPProblem

    output_dir = ROOT / "dbmopp_instances"
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, params, seed in specifications():
        np.random.seed(seed)
        generator = DBMOPP_generator(**params)
        instance = {
            "schema": "alice.dbmopp.type0.v1",
            "generator": GENERATOR,
            "seed": seed,
            "parameters": params,
            "attractors": [
                np.asarray(attractor.locations, dtype=float).tolist()
                for attractor in generator.obj.attractors
            ],
            "pi1": (
                np.asarray(generator.obj.pi1, dtype=bool).tolist()
                if generator.obj.pi1 is not None else []
            ),
            "pi2": (
                np.asarray(generator.obj.pi2, dtype=bool).tolist()
                if generator.obj.pi2 is not None else []
            ),
            "rescale_multiplier": float(generator.obj.rescaleMultiplier),
            "rescale_constant": float(generator.obj.rescaleConstant),
        }
        problem = DBMOPPProblem(instance=instance)
        validation_rng = np.random.default_rng(seed + 1)
        for candidate in validation_rng.uniform(-1, 1, size=(32, problem.dimension)):
            original = np.asarray(generator.evaluate(candidate)["obj_vector"], dtype=float).reshape(-1)
            portable = problem.evaluate(candidate)
            if not np.allclose(original, portable, rtol=1e-12, atol=1e-12):
                raise AssertionError(f"Portable evaluator differs from DESDEO for {name}.")
        (output_dir / f"{name}.json").write_text(
            json.dumps(instance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(f"Generated and verified {name}")


if __name__ == "__main__":
    main()
