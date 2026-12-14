"""Load and render public problem-description artifacts for analysis reports."""

from __future__ import annotations

from html import escape
from pathlib import Path
import re
from typing import Any


DESCRIPTION_DIRECTORY = Path(__file__).resolve().parent / "problems" / "descriptions"

# Closely related variants intentionally share one domain artifact. Keys are
# serialized class names, so descriptions also resolve when reports are rebuilt
# from saved experiment.json files rather than live problem objects.
PROBLEM_DESCRIPTION_CATALOG: dict[str, tuple[str, str]] = {
    **{
        name: ("analytic_scalar.md", "A bounded analytic test function with its decision domain, objective direction, optimum, and any Alice normalization documented here.")
        for name in (
            "SphereProblem", "BohachevskyProblem", "NormalizedBohachevskyProblem",
            "H1Problem", "NormalizedH1Problem", "SchafferProblem",
            "NormalizedSchafferProblem", "RastriginProblem",
            "NormalizedRastriginProblem", "RosenbrockProblem", "SchwefelProblem",
            "NormalizedSchwefelProblem", "GriewankProblem", "NormalizedGriewankProblem",
        )
    },
    **{name: ("zdt.md", "This ZDT problem uses a continuous unit-box domain and a two-objective minimization front documented here.") for name in ("ZDT1Problem", "ZDT2Problem", "ZDT3Problem")},
    "DTLZ2Problem": ("dtlz2.md", "DTLZ2 maps a continuous unit hypercube to a configurable spherical multi-objective minimization front."),
    **{name: ("wfg.md", "This WFG problem uses position and distance parameters in coordinate-specific canonical bounds, with internal normalization during evaluation.") for name in ("WFG1Problem", "WFG2Problem", "WFG3Problem")},
    **{name: ("binary_landscapes.md", "This problem searches binary strings; its neighborhood, objective direction, and landscape construction are documented here.") for name in ("BinaryOneMaxProblem", "BinaryTwoPeaksProblem", "NKLandscapeProblem")},
    "RhoMNKLandscapeProblem": ("rho_mnk.md", "rho-MNK searches binary strings on correlated multi-objective NK landscapes generated from recorded seeds and tables."),
    "RandomQUBOProblem": ("random_qubo.md", "Random QUBO minimizes binary pair interactions sampled from a zero-mean Gaussian, with a strictly upper-triangular matrix and zero diagonal."),
    "QUBOFromDataset": ("qubo_dataset.md", "One fixed binary QUBO is sampled without replacement from an external dataset using a seeded instance index."),
    "QUBOFromSATQUBOLIB": ("qubo_dataset.md", "A fixed SATQUBOLIB formula is converted to a binary QUBO using a recorded upstream transformation, defaulting to NuessleinNMSAT."),
    "MaxCutProblem": ("maxcut.md", "MaxCut maximizes crossing edge weight over one binary partition bit per vertex of a fixed graph."),
    "Max3SATProblem": ("max3sat.md", "Direct Max-3SAT maximizes the number of satisfied clauses using one bit per declared SAT variable."),
    "MaxCutFromDataset": ("maxcut.md", "A fixed weighted MaxCut graph is selected reproducibly from an external collection, without replacement."),
    "QUBOFromMaxCut": ("maxcut.md", "An exact n-bit MaxCut QUBO minimizes a selected MQLib or DIMOD reference formulation with its recorded energy offset."),
    "IOHProblem": ("ioh.md", "This problem delegates evaluation and canonical bounds to the pinned IOH problem suite."),
    "BBOBPairProblem": ("bbob_pair.md", "A shared bounded vector is mapped independently into two IOH BBOB objectives; the transformations and score normalization are documented here."),
    "BBOBBiobjProblem": ("bbob_biobj.md", "This is an official COCO bbob-biobj function and instance, evaluated on COCO's decision region with raw bi-objective values and no Alice transformation."),
    "DBMOPPProblem": ("dbmopp.md", "DBMOPP evaluates a bounded continuous vector through a saved projection and attractor geometry."),
    "RoomWalkProblem": ("room_walk.md", "Room Walk scores a bounded two-dimensional path through a room; the normalized variant only rescales the score."),
    "NormalizedRoomWalkProblem": ("room_walk.md", "Room Walk scores a bounded two-dimensional path through a room; the normalized variant only rescales the score."),
    "FactoryRobotRouteProblem": ("factory_routing.md", "Factory Robot Route chooses one station per fixed-order task under Euclidean or Manhattan travel cost."),
    "FactoryRobotRoute": ("factory_routing.md", "Factory Robot Route chooses one station per fixed-order task under Euclidean or Manhattan travel cost."),
    "NonEuclideanFactoryRobotRouteProblem": ("factory_routing.md", "The non-Euclidean route variant chooses stations using explicit task-specific directed cost matrices."),
    "NonEuclideanFactoryRobotRoute": ("factory_routing.md", "The non-Euclidean route variant chooses stations using explicit task-specific directed cost matrices."),
    "OptimizationProblem": ("custom_function.md", "This legacy compatibility problem evaluates a caller-supplied scalar objective over its serialized bounded domain."),
    "PopulationProblem": ("population.md", "PopulationProblem lifts a configured member problem to a fixed-size population decision domain."),
    "CEC2009UFProblem": ("cec2009_uf.md", "UF is evaluated by jMetalPy after Alice maps its normalized unit-cube coordinates to the canonical CEC 2009 domain."),
}


def description_metadata(problem: Any) -> dict[str, str] | None:
    metadata = (
        problem.get("metadata", {}) if isinstance(problem, dict)
        else getattr(problem, "metadata", {})
    )
    artifact = metadata.get("description_artifact")
    short = metadata.get("description_short")
    if not isinstance(artifact, str) or not isinstance(short, str):
        class_path = (
            str(problem.get("class", "")) if isinstance(problem, dict)
            else f"{type(problem).__module__}.{type(problem).__qualname__}"
        )
        configured = PROBLEM_DESCRIPTION_CATALOG.get(class_path.rsplit(".", 1)[-1])
        if configured is None:
            return None
        artifact, short = configured
    return load_description(artifact, short)


def load_description(artifact: str, short: str) -> dict[str, str]:
    filename = Path(artifact).name
    if filename != artifact or not filename.endswith(".md"):
        raise ValueError(f"Unsafe problem-description artifact: {artifact!r}")
    source = DESCRIPTION_DIRECTORY / filename
    return {"artifact": filename, "short": short, "markdown": source.read_text(encoding="utf-8")}


def materialize_description(metadata: dict[str, str], analysis_dir: Path) -> Path:
    target_dir = analysis_dir / "problem_descriptions"
    target_dir.mkdir(exist_ok=True)
    target = target_dir / metadata["artifact"]
    target.write_text(metadata["markdown"], encoding="utf-8")
    return target


def markdown_to_html(markdown: str) -> str:
    """Render the small, controlled Markdown subset used by descriptions."""
    def inline(value: str) -> str:
        rendered = escape(value)
        rendered = re.sub(
            r"\[([^]]+)\]\((https?://[^)]+)\)",
            lambda match: (
                f'<a href="{escape(match.group(2), quote=True)}" '
                f'target="_blank" rel="noopener noreferrer">{match.group(1)}</a>'
            ),
            rendered,
        )
        return re.sub(r"`([^`]+)`", r"<code>\1</code>", rendered)

    blocks: list[str] = []
    paragraph: list[str] = []
    for line in [*markdown.splitlines(), ""]:
        if line.startswith("# ") or line.startswith("## "):
            if paragraph:
                blocks.append(f"<p>{inline(' '.join(paragraph))}</p>")
                paragraph = []
            level = 2 if line.startswith("# ") else 3
            blocks.append(f"<h{level}>{inline(line.lstrip('# '))}</h{level}>")
        elif line.strip():
            paragraph.append(line.strip())
        elif paragraph:
            blocks.append(f"<p>{inline(' '.join(paragraph))}</p>")
            paragraph = []
    return "\n".join(blocks)
