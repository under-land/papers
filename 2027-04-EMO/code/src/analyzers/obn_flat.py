"""Two-dimensional roundel views of saved multi-objective OBN/STN graphs.

The flat renderer shares the graph layout and quality calculations with the
fancy renderer, but has its own HTML view and no 3D/base-plane controls.
Existing fancy JSON may be reused during backfills to avoid recomputing MDS
or benchmark evaluations. New pipelines only require the graph artifacts.
"""

from __future__ import annotations

from dataclasses import dataclass
from html import escape
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.experiment import Experiment, JsonDict, to_jsonable
from src.problem_descriptions import description_metadata, markdown_to_html, materialize_description
from src.storage import read_json, write_json

from .base import Analyzer, AnalyzerLevel
from .common import completed_run_dirs
from .obn_comparison import load_comparison_template
from .obn_fitness import add_fitness_popup, write_experiment_fitness
from .obn_projection import add_projection_summary
from .obn_basic_metrics import add_basic_metrics, basic_graph_metrics
from .obn_focus_export import add_focus_exports, write_focus_export_assets
from .obn_threshold_labels import add_threshold_annotations
from .obn import (
    OBN_FLAVOR_LABELS,
    POPULATION_OBN_ARTIFACT_DIRECTORY,
    comparable_objective_values,
    evaluate_objective_matrix,
    stn_candidate_indexes,
    stn_decision_location,
)
from .obn_fancy import fancy_network_data_from_artifact
from .pca import load_trace_steps


FLAT_COMPARISON_FLAVORS = (
    "population_genome",
    "population_objective",
    "archive_genome",
    "archive_objective",
)


def trace_iterations(run_dirs: list[Path]) -> dict[str, list[int]]:
    """Map saved nonempty trajectory observations to actual iteration values."""
    result: dict[str, list[int]] = {}
    for run_dir in run_dirs:
        path = run_dir / "trace.jsonl"
        if not path.is_file():
            continue
        result[run_dir.name] = [
            int(step["iteration"])
            for step in load_trace_steps(path)
            if step.get("current_solutions")
        ]
    return result


def first_iterations_from_observations(
    artifact: JsonDict,
    iterations_by_run: dict[str, list[int]],
) -> dict[str, int]:
    """Recover oldest spot member from saved run:sequence observation IDs."""
    first: dict[str, int] = {}
    sequences_by_run: dict[str, set[int]] = {}
    for observation_id, spot_id in (artifact.get("observation_spots") or {}).items():
        run_name, separator, sequence_text = observation_id.rpartition(":")
        if not separator or not sequence_text.isdecimal():
            raise ValueError(f"Unrecognized OBN observation ID: {observation_id}")
        sequence = int(sequence_text)
        iterations = iterations_by_run.get(run_name)
        if iterations is None or sequence >= len(iterations):
            raise ValueError(f"Missing saved iteration for {observation_id}")
        sequences_by_run.setdefault(run_name, set()).add(sequence)
        first[str(spot_id)] = min(first.get(str(spot_id), iterations[sequence]), iterations[sequence])
    for run_name, sequences in sequences_by_run.items():
        if sequences != set(range(len(iterations_by_run[run_name]))):
            raise ValueError(
                f"Saved observations do not cover every nonempty trace step for {run_name}; "
                "old graph artifact cannot safely recover first iterations."
            )
    return first


def stn_trace_node_metadata(
    artifact: JsonDict,
    problem: Any,
    run_dirs: list[Path],
) -> tuple[dict[str, int], dict[str, int]]:
    """Replay saved STN selections to recover first visits and terminal runs.

    Older STN artifacts did not store observation membership. This reuses their
    saved ideal point and weight vectors; it does not run an optimizer or alter
    the graph. New STN artifacts store first_iteration directly.
    """
    nodes = artifact["network"]["nodes"]
    locations = {tuple(node["location"]): str(node["id"]) for node in nodes}
    directions = list(getattr(
        problem, "objectives_minimize", [bool(getattr(problem, "minimize", True))]
    ))
    weights = np.asarray(artifact["weight_vectors"], dtype=float)
    ideal = np.asarray(artifact["ideal_point_comparable_objectives"], dtype=float)
    precision = float(artifact["matcher"]["location_precision"])
    first: dict[str, int] = {}
    terminal_runs: dict[str, set[str]] = {}
    for run_dir in run_dirs:
        prepared = []
        for step in load_trace_steps(run_dir / "trace.jsonl"):
            solutions = [
                np.asarray(solution, dtype=float).reshape(-1).tolist()
                for solution in (step.get("current_solutions") or [])
            ]
            if not solutions:
                continue
            objectives = evaluate_objective_matrix(
                solutions, problem, int(problem.objective_count)
            )
            if len(objectives) != len(solutions):
                continue
            prepared.append((step, solutions, objectives))
        for sequence_index, (step, solutions, objectives) in enumerate(prepared):
            indexes = stn_candidate_indexes(objectives, directions, len(weights))
            candidates = comparable_objective_values(objectives[indexes], directions)
            for weight in weights:
                effective = np.where(weight > 0.0, weight, 1e-6)
                scalar = np.max(effective * np.abs(candidates - ideal), axis=1)
                tied = np.flatnonzero(np.isclose(scalar, np.min(scalar), rtol=1e-12, atol=1e-15))
                chosen = solutions[indexes[int(tied[-1])]]
                location = stn_decision_location(chosen, problem, precision)
                identifier = locations.get(location)
                if identifier is None:
                    raise ValueError("Saved STN location could not be recovered from its trace.")
                iteration = int(step["iteration"])
                first[identifier] = min(first.get(identifier, iteration), iteration)
                if sequence_index == len(prepared) - 1:
                    terminal_runs.setdefault(identifier, set()).add(run_dir.name)
    if set(first) != {str(node["id"]) for node in nodes}:
        raise ValueError("Saved STN trace does not cover every graph location.")
    return first, {identifier: len(runs) for identifier, runs in terminal_runs.items()}


def first_iterations_from_stn_trace(
    artifact: JsonDict,
    problem: Any,
    run_dirs: list[Path],
) -> dict[str, int]:
    """Recover first STN visits from an older saved graph and trace."""
    return stn_trace_node_metadata(artifact, problem, run_dirs)[0]


def flat_network_data(
    fancy_payload: JsonDict,
    artifact: JsonDict,
    *,
    problem: Any,
    run_dirs: list[Path],
    iterations_by_run: dict[str, list[int]] | None = None,
) -> JsonDict:
    """Retain the complete graph payload and add exact color provenance."""
    if any(node.get("quality") is None or not np.isfinite(node["quality"])
           for node in fancy_payload["nodes"]):
        raise ValueError("Flat views require finite node fitness; repair invalid artifacts first.")
    iterations_by_run = iterations_by_run or trace_iterations(run_dirs)
    stored = {
        str(node["id"]): int(node["first_iteration"])
        for node in artifact["network"]["nodes"]
        if node.get("first_iteration") is not None
    }
    node_ids = {str(node["id"]) for node in fancy_payload["nodes"]}
    terminal_run_counts: dict[str, int] = {}
    if artifact.get("flavor") in ("stn_moo", "stn_so"):
        terminal_run_counts = {
            str(node["id"]): int(node["terminal_run_count"])
            for node in artifact["network"]["nodes"]
            if node.get("terminal_run_count") is not None
        }
        if set(stored) == node_ids and set(terminal_run_counts) == node_ids:
            first = stored
            source = "graph_artifact"
        else:
            replayed_first, replayed_terminal = stn_trace_node_metadata(
                artifact, problem, run_dirs
            )
            first = stored if set(stored) == node_ids else replayed_first
            terminal_run_counts = (
                terminal_run_counts if set(terminal_run_counts) == node_ids
                else {identifier: replayed_terminal.get(identifier, 0) for identifier in node_ids}
            )
            source = "graph_artifact" if set(stored) == node_ids else "saved_stn_trace_replay"
    elif set(stored) == node_ids:
        first = stored
        source = "graph_artifact"
    else:
        first = first_iterations_from_observations(artifact, iterations_by_run)
        source = "saved_observation_spots_and_trace"
    if set(first) != node_ids:
        raise ValueError("Some flat-view nodes have no first member iteration.")

    data = {**fancy_payload}
    # Membership, rather than a graph-wide minimum iteration, also handles
    # runs whose first recorded generations differ and internal spot views.
    initial_spots = {
        str(spot_id)
        for observation_id, spot_id in (artifact.get("observation_spots") or {}).items()
        if observation_id.rpartition(":")[2].isdecimal()
        and int(observation_id.rpartition(":")[2]) == 0
    }
    data["schema"] = "alice.obn_flat.v1"
    data["visualizer"] = "flat"
    data["nodes"] = [
        {
            **node,
            "first_iteration": first[str(node["id"])],
            "contains_initial": (
                str(node["id"]) in initial_spots
                if artifact.get("flavor") not in ("stn_moo", "stn_so")
                else first[str(node["id"])] == min(first.values())
            ),
            **({"terminal_run_count": terminal_run_counts[str(node["id"])]}
               if artifact.get("flavor") in ("stn_moo", "stn_so") else {}),
        }
        for node in fancy_payload["nodes"]
    ]
    data["time_color"] = {
        "source": source,
        "meaning": "Minimum saved iteration among observations assigned to this node",
        "minimum": min((min(values) for values in iterations_by_run.values() if values), default=min(first.values())),
        "maximum": max((max(values) for values in iterations_by_run.values() if values), default=max(first.values())),
    }
    data["sidebar"] = flat_sidebar_metadata(
        fancy_payload["sidebar"], fancy_payload["flavor"],
        fancy_payload.get("layout_mode", ""),
        objective_count=int(fancy_payload.get("objective_count", 2)),
        merging_rule=str(artifact.get("merging_rule", "default")),
        threshold_rule=str(artifact.get("threshold_rule", "default")),
        threshold_calibration=artifact.get("threshold_calibration"),
    )
    return to_jsonable(data)


def flat_sidebar_metadata(
    sidebar: JsonDict, flavor: str, layout_mode: str = "", *,
    objective_count: int = 2,
    merging_rule: str = "default",
    threshold_rule: str = "default",
    threshold_calibration: JsonDict | None = None,
) -> JsonDict:
    """Adapt shared scientific descriptions to the flat roundel encoding."""
    stn = flavor in ("stn_moo", "stn_so")
    result = {**sidebar}
    result["interaction_help"] = "Hover roundels or edges for details. This is a fixed two-dimensional graph; it has no camera or base-plane layers."
    if stn:
        result["interaction_help"] = "Hover STN locations or edges for details. This is a fixed two-dimensional graph; it has no camera or base-plane layers."
        result["statistics"] = {**sidebar["statistics"], "nodes_label": "STN locations"}
        result["controls"] = {**sidebar["controls"], "spot_size_label": "Overall circle size"}
    result["layout"] = {
        **sidebar["layout"],
        "description": (
            sidebar["layout"]["description"].replace("spot anchors", "roundel anchors")
            + (
                " Axis endpoint numbers are raw objective values."
                if layout_mode == "objective_space_2d" else
                " Axis endpoint numbers are projected, rescaled display coordinates."
            )
        ),
    }
    stn_color = (
        "Circle fill colour shows normalised single-objective improvement by default, "
        if objective_count == 1 else
        "Circle fill colour shows normalised approximated hypervolume by default, "
    ) + "or the earliest selected iteration. Directed edges retain run-count width and opacity."
    population_color = (
        "Roundel fill colour shows normalised single-objective improvement by default, "
        if objective_count == 1 else
        "Roundel fill colour shows normalised approximated hypervolume by default, "
    ) + "or the earliest member iteration. Directed edges retain run-count width and opacity."
    result["network"] = {
        **sidebar["network"],
        "heading": "STN locations and transitions" if stn else sidebar["network"]["heading"],
        "weight_description": (
            "Circle area increases with the number of recorded STN visits: times this "
            "discretised solution location was selected by a trajectory. "
            "A black outline marks a terminal location, and thickens with the number "
            "of distinct optimiser runs ending here. There is no departure ring."
            if stn else
            "Opaque inner-circle area increases with w_merged (transitions hidden within this spot). "
            "The semitransparent outer ring thickens with w_leave (runs leaving here). "
            "The black outline thickens with w_stop (runs ending here)."
        ),
        "merged_description": (
            stn_color if stn else population_color
        ),
    }
    if merging_rule == "full_matrix" and not stn:
        description = (
            "Spots are connected components of all observation pairs at or below "
            "this threshold; transitive chains may contain farther-apart members. "
            f"Threshold rule: {threshold_rule}"
            + (f" ({threshold_calibration['rule']})" if threshold_calibration else "")
            + "."
        )
        if threshold_calibration and "refinement_cap" in threshold_calibration:
            description += (
                " This internal threshold is capped at half the parent threshold "
                f"(raw {float(threshold_calibration['raw_value']):.6g}; "
                f"effective {float(threshold_calibration['value']):.6g})."
            )
        result["aggregation"] = {
            **sidebar["aggregation"],
            "parameter_label": "Merging threshold D",
            "description": description,
        }
    result["fitness_scaling"] = {
        **sidebar["fitness_scaling"],
        "title": "Where fitness colours come from",
        "description": sidebar["fitness_scaling"]["description"]
            .replace("Height is", "The fitness scalar is")
            .replace("height is zero", "the fitness scalar uses relative graph values"),
    }
    return result


def render_flat_selector(title: str, entries: list[JsonDict], default_threshold_rule: str = "show_all_init") -> str:
    """Experiment-level flavor, distance, and optional threshold selector."""
    data = json.dumps(entries, separators=(",", ":")).replace("</", "<\\/")
    candidates = [item for item in entries if item["flavor"] == "population_genome"] or entries
    candidates = [item for item in candidates if item["distance"] == "sinkhorn"] or candidates
    default = next((item for item in candidates
                    if item.get("threshold_rule", "default") == default_threshold_rule), candidates[0])
    return add_threshold_annotations(f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{escape(title)} · flat OBN</title><style>html,body{{margin:0;height:100%;font-family:system-ui}}header{{height:58px;padding:10px 18px;background:#172033;color:white;display:flex;gap:14px;align-items:center}}label{{font-size:12px;color:#c8d4e5}}select{{padding:7px;margin-left:5px}}iframe{{border:0;width:100%;height:calc(100% - 58px)}}</style></head><body><header><strong>Flat OBN</strong><label>Flavour<select id="flavor"></select></label><label>Distance<select id="distance"></select></label><label id="threshold-label" hidden>Threshold rule<select id="threshold-rule"></select></label></header><iframe id="view" src="{escape(default["html"])}" title="Flat OBN"></iframe><script>"use strict";
const DEFAULT_THRESHOLD_RULE={json.dumps(default_threshold_rule)};
const entries={data},flavor=document.getElementById("flavor"),distance=document.getElementById("distance"),rule=document.getElementById("threshold-rule"),ruleLabel=document.getElementById("threshold-label"),view=document.getElementById("view");
function fill(select,items,preferred){{select.replaceChildren(...items.map(([value,label])=>{{const option=document.createElement("option");option.value=value;option.textContent=label;return option}}));select.value=items.some(([value])=>value===preferred)?preferred:items[0]?.[0]||""}}
function refreshDistances(){{const values=[...new Set(entries.filter(item=>item.flavor===flavor.value).map(item=>item.distance))];fill(distance,values.map(value=>[value,value.replaceAll("_"," ")]),values.includes(distance.value)?distance.value:values.includes("sinkhorn")?"sinkhorn":values[0]);refreshRules()}}
function refreshRules(){{const values=[...new Set(entries.filter(item=>item.flavor===flavor.value&&item.distance===distance.value).map(item=>item.threshold_rule||"default"))];ruleLabel.hidden=values.length<2;fill(rule,values.map(value=>[value,value.replaceAll("_"," ")]),rule.value&&values.includes(rule.value)?rule.value:values.includes(DEFAULT_THRESHOLD_RULE)?DEFAULT_THRESHOLD_RULE:values[0]);show()}}
function show(){{const item=entries.find(item=>item.flavor===flavor.value&&item.distance===distance.value&&(item.threshold_rule||"default")===rule.value);if(item)view.src=item.html}}
const fontChoices=[1,1.25,1.5,1.75,2,2.25,2.5,2.75,3],fontKey="alice.obn_flat.comparison_font_scale";let rememberedFontScale=1;try{{const stored=Number(sessionStorage.getItem(fontKey));if(fontChoices.includes(stored))rememberedFontScale=stored}}catch{{}}
view.addEventListener("load",()=>view.contentWindow.postMessage({{type:"alice.obn_flat.restore_font_scale",value:rememberedFontScale}},"*"));
window.addEventListener("message",event=>{{if(event.source!==view.contentWindow||event.data?.type!=="alice.obn_flat.comparison_font_scale")return;const value=Number(event.data.value);if(!fontChoices.includes(value))return;rememberedFontScale=value;try{{sessionStorage.setItem(fontKey,String(value))}}catch{{}}}});
fill(flavor,[...new Map(entries.map(item=>[item.flavor,item.flavor_label])).entries()],"population_genome");flavor.addEventListener("change",refreshDistances);distance.addEventListener("change",refreshRules);rule.addEventListener("change",show);refreshDistances();</script></body></html>''')


def reuse_or_materialize_description(description: JsonDict, analysis_dir: Path) -> Path:
    """Keep an existing problem description untouched during additive analysis."""
    target = analysis_dir / "problem_descriptions" / str(description["artifact"])
    if target.is_file():
        if target.read_text(encoding="utf-8") != description["markdown"]:
            raise ValueError(f"Existing problem description differs: {target}")
        return target
    return materialize_description(description, analysis_dir)


def flat_comparison_view(payload: JsonDict) -> JsonDict:
    """Keep only the graph fields needed for a self-contained publication plate."""
    node_keys = (
        "id", "x", "y", "objective_centroid", "quality",
        "w_merged", "w_leave", "w_stop", "first_iteration", "contains_initial",
    )
    edge_keys = ("source", "target", "run_count")
    return {
        "flavor": payload["flavor"],
        "distance": payload["distance"],
        "threshold_rule": payload.get("threshold_rule", "default"),
        "layout_mode": payload["layout_mode"],
        "axis_labels": payload["base_plane"]["axis_labels"],
        "threshold": payload["threshold"],
        "runs": payload["statistics"]["runs"],
        "fitness_scale": payload["fitness_scale"],
        "time_color": payload["time_color"],
        "nodes": [
            {key: node[key] for key in node_keys if key in node}
            for node in payload["nodes"]
        ],
        "edges": [
            {key: edge[key] for key in edge_keys if key in edge}
            for edge in payload["edges"]
        ],
    }


def saved_representative_distances(artifact: JsonDict, analysis_dir: Path) -> np.ndarray | None:
    """Reuse medoid distances from the observation matrix for flat MDS."""
    relative = artifact.get("distance_matrix")
    if not relative:
        return None
    metadata_path = analysis_dir / str(relative)
    metadata = read_json(metadata_path)
    if metadata.get("status") != "complete":
        raise ValueError(f"Observation-distance matrix is incomplete: {metadata_path}")
    matrix = np.load(metadata_path.parent / str(metadata["matrix"]), mmap_mode="r")
    observation_ids = [str(value) for value in metadata["observation_ids"]]
    if matrix.shape != (len(observation_ids), len(observation_ids)):
        raise ValueError("Saved observation-distance matrix has the wrong shape.")
    by_id = {identifier: index for index, identifier in enumerate(observation_ids)}
    representative_ids = artifact.get("representative_observation_ids") or {}
    indexes = [by_id[str(representative_ids[spot_id])] for spot_id in artifact["spot_ids"]]
    return np.asarray(matrix[np.ix_(indexes, indexes)])


def comparison_basename(distance: str, threshold_rule: str) -> str:
    return f"comparison__{distance}" + (
        f"__{threshold_rule}" if threshold_rule != "default" else ""
    )


@dataclass
class OBNFlatAnalyzer(Analyzer):
    name: str = "obn_flat"
    level: AnalyzerLevel = "experiment"
    html_filename: str = "obn_flat.html"
    data_filename: str = "obn_flat.json"
    artifact_directory: str = POPULATION_OBN_ARTIFACT_DIRECTORY
    view_directory: str = "obn_flat"
    fitness_scale: JsonDict | None = None
    include_graph_metrics: bool = True
    include_fitness_history: bool = True
    default_threshold_rule: str = "show_all_init"
    compact_json: bool = False
    reuse_fitness_history: bool = False
    fitness_history_filename: str = "obn_fitness.html"

    def analyze_experiment(self, experiment: Experiment, experiment_dir: Path) -> None:
        analysis_dir = experiment_dir / "analysis"
        analysis_dir.mkdir(parents=True, exist_ok=True)
        artifact_paths = sorted((analysis_dir / self.artifact_directory).glob("*.json"))
        if not artifact_paths:
            write_json(analysis_dir / self.data_filename, {
                "status": "skipped", "reason": "No saved OBN graph artifacts were found."
            })
            return
        run_dirs = completed_run_dirs(experiment_dir)
        iterations = trace_iterations(run_dirs)
        template = add_projection_summary(Path(__file__).with_name("obn_flat_template.html").read_text(encoding="utf-8"))
        template = template.replace('<body>', f'<body data-default-threshold-rule="{escape(self.default_threshold_rule, quote=True)}">', 1)
        internal_template = template
        if self.include_fitness_history:
            if self.reuse_fitness_history:
                if not (analysis_dir / self.fitness_history_filename).is_file():
                    raise FileNotFoundError("Requested reuse of a missing fitness-history viewer.")
            else:
                write_experiment_fitness(experiment_dir, self.fitness_scale)
            template = add_fitness_popup(template, "../" + self.fitness_history_filename)
            internal_template = add_fitness_popup(internal_template, "../../" + self.fitness_history_filename)
        template = add_threshold_annotations(template)
        internal_template = add_threshold_annotations(internal_template)
        template = add_focus_exports(template)
        internal_template = add_focus_exports(internal_template, internal=True)
        comparison_template = load_comparison_template()
        saved_artifacts = [(path, read_json(path)) for path in artifact_paths]
        distances_by_flavor: dict[str, set[tuple[str, str]]] = {
            flavor: set() for flavor in FLAT_COMPARISON_FLAVORS
        }
        for path, artifact in saved_artifacts:
            flavor = str(artifact.get("flavor", "population_genome"))
            if flavor in distances_by_flavor:
                distances_by_flavor[flavor].add((
                    str(artifact.get("distance_id", path.stem)),
                    str(artifact.get("threshold_rule", "default")),
                ))
        common_combinations = sorted(set.intersection(*distances_by_flavor.values()))
        output_dir = analysis_dir / self.view_directory
        output_dir.mkdir(exist_ok=True)
        description = description_metadata(experiment.problem)
        problem_note = problem_dialog = ""
        if description is not None:
            description_path = reuse_or_materialize_description(description, analysis_dir)
            problem_note = (
                '<button type="button" class="problem-note" id="problem-description-button">'
                f'{escape(description["short"])}</button>'
            )
            problem_dialog = (
                '<dialog id="problem-description-dialog" class="problem-dialog">'
                '<div class="dialog-head"><h2>Problem and decision domain</h2>'
                '<button type="button" id="close-problem-description">Close</button></div>'
                f'<div class="problem-description">{markdown_to_html(description["markdown"])}</div>'
                f'<p><a href="../problem_descriptions/{escape(description_path.name)}" '
                'target="_blank">Open the Markdown artifact</a></p></dialog>'
            )
        entries = []
        payloads: dict[tuple[str, str, str], JsonDict] = {}
        render_targets = []
        for path, artifact in saved_artifacts:
            fancy_path = analysis_dir / "obn_fancy" / path.name
            prepared = (
                read_json(fancy_path) if fancy_path.is_file() else
                fancy_network_data_from_artifact(
                    experiment.problem, artifact, self.fitness_scale,
                    include_graph_metrics=self.include_graph_metrics,
                    precomputed_distances=saved_representative_distances(artifact, analysis_dir),
                )
            )
            if not self.include_graph_metrics:
                prepared = {**prepared, "metric_values": {}}
            payload = flat_network_data(
                prepared, artifact, problem=experiment.problem,
                run_dirs=run_dirs, iterations_by_run=iterations,
            )
            payload["experiment"] = experiment_dir.name
            if self.compact_json:
                payload["nodes"] = [{key: value for key, value in node.items()
                                     if key not in ("centroid_population", "representative_set", "representative_state")}
                                    for node in payload["nodes"]]
            payload["obn_artifact"] = f"{self.artifact_directory}/{path.name}"
            payload["threshold_rule"] = str(artifact.get("threshold_rule", "default"))
            payload["merging_rule"] = str(artifact.get("merging_rule", "default"))
            if artifact.get("threshold_calibration") is not None:
                payload["threshold_calibration"] = artifact["threshold_calibration"]
            write_json(output_dir / path.name, payload)
            flavor = str(artifact.get("flavor", "population_genome"))
            distance = str(artifact.get("distance_id", path.stem))
            threshold_rule = str(artifact.get("threshold_rule", "default"))
            payloads[(flavor, distance, threshold_rule)] = payload
            comparison_key = (
                (distance, threshold_rule) if (distance, threshold_rule) in common_combinations else
                next((key for key in common_combinations if key == ("sinkhorn", "show_all_init")), None)
                or next((key for key in common_combinations if key[0] == "sinkhorn" and key[1] == threshold_rule), None)
                or (common_combinations[0] if common_combinations else None)
            )
            comparison_file = (
                f"{comparison_basename(*comparison_key)}.html"
                if comparison_key is not None else None
            )
            render_targets.append((path, artifact, payload, comparison_file, comparison_key))
            entries.append({
                "label": str(artifact.get("label", path.stem)),
                "flavor": flavor,
                "flavor_label": OBN_FLAVOR_LABELS.get(flavor, flavor),
                "distance": distance,
                "threshold_rule": threshold_rule,
                "html": f"{self.view_directory}/{path.stem}.html",
            })
        for path, artifact, payload, comparison_file, comparison_key in render_targets:
            display = {**payload, "nodes": [
                {key: value for key, value in node.items()
                 if key not in ("centroid_population", "representative_set", "representative_state")}
                for node in payload["nodes"]
            ]}
            display["threshold_choices"] = [
                {"rule": entry["threshold_rule"], "html": Path(entry["html"]).name}
                for entry in entries
                if entry["flavor"] == payload["flavor"]
                and entry["distance"] == payload["distance"]
                and entry["threshold_rule"] != "default"
            ]
            if artifact.get("internal_views"):
                display["drilldown"] = {
                    "spot_id": str(artifact["internal_parent_spot"]),
                    "views": [
                        {
                            "rule": str(item["threshold_rule"]),
                            "html": f"internal/{Path(str(item['path'])).stem}.html",
                        }
                        for item in artifact["internal_views"]
                    ],
                }
            embedded = json.dumps(display, separators=(",", ":")).replace("</", "<\\/")
            (output_dir / f"{path.stem}.html").write_text(
                add_basic_metrics(template.replace("__FLAT_TITLE__", escape(f"{experiment_dir.name}: {artifact.get('label', path.stem)}"))
                .replace("__VIEW_TYPE__", "flat STN" if artifact.get("flavor") in ("stn_moo", "stn_so") else "flat OBN")
                .replace("__COMPARISON_FILE__", json.dumps(comparison_file))
                .replace("__COMPARISON_DISTANCE__", json.dumps(comparison_key[0] if comparison_key else None))
                .replace("__PROBLEM_NOTE__", problem_note)
                .replace("__PROBLEM_DIALOG__", problem_dialog)
                .replace("__FLAT_DATA__", embedded), basic_graph_metrics(payload["nodes"], payload["edges"])),
                encoding="utf-8",
            )
        comparisons = []
        for distance, threshold_rule in common_combinations:
            bundle = {
                "schema": "alice.obn_flat_comparison.v1",
                "setting": experiment_dir.parent.name,
                "experiment": experiment_dir.name,
                "distance": distance,
                "threshold_rule": threshold_rule,
                "views": [
                    flat_comparison_view(payloads[(flavor, distance, threshold_rule)])
                    for flavor in FLAT_COMPARISON_FLAVORS
                ],
            }
            basename = comparison_basename(distance, threshold_rule)
            write_json(output_dir / f"{basename}.json", bundle)
            embedded = json.dumps(bundle, separators=(",", ":")).replace("</", "<\\/")
            (output_dir / f"{basename}.html").write_text(
                comparison_template.replace("__COMPARISON_DATA__", embedded),
                encoding="utf-8",
            )
            comparisons.append({
                "distance": distance,
                "threshold_rule": threshold_rule,
                "html": f"{self.view_directory}/{basename}.html",
                "json": f"{self.view_directory}/{basename}.json",
            })
        internal_views = []
        internal_dir = output_dir / "internal"
        internal_paths = {
            str(item["path"])
            for _path, artifact in saved_artifacts
            for item in artifact.get("internal_views", [])
        }
        internal_by_parent = {
            str(artifact["artifact_id"]): artifact["internal_views"]
            for _path, artifact in saved_artifacts
            if artifact.get("internal_views")
        }
        if internal_paths:
            write_focus_export_assets(analysis_dir / "obn_export_assets")
        for relative in sorted(internal_paths):
            path = analysis_dir / relative
            artifact = read_json(path)
            if artifact.get("schema") != "alice.obn_internal.v1":
                raise ValueError(f"Unsupported internal OBN artifact: {path}")
            internal_dir.mkdir(exist_ok=True)
            prepared = fancy_network_data_from_artifact(
                experiment.problem, artifact, self.fitness_scale,
                include_graph_metrics=self.include_graph_metrics,
                precomputed_distances=saved_representative_distances(artifact, analysis_dir),
            )
            if not self.include_graph_metrics:
                prepared = {**prepared, "metric_values": {}}
            payload = flat_network_data(
                prepared, artifact, problem=experiment.problem,
                run_dirs=run_dirs, iterations_by_run=iterations,
            )
            payload["experiment"] = experiment_dir.name
            payload["obn_artifact"] = relative
            payload["threshold_rule"] = str(artifact["threshold_rule"])
            payload["merging_rule"] = "full_matrix"
            payload["threshold_calibration"] = artifact["threshold_calibration"]
            payload["parent_spot_id"] = artifact["parent_spot_id"]
            if self.compact_json:
                payload["nodes"] = [{key: value for key, value in node.items()
                                     if key not in ("centroid_population", "representative_set", "representative_state")}
                                    for node in payload["nodes"]]
            write_json(internal_dir / path.name, payload)
            parent_id = Path(str(artifact["parent_artifact"])).stem
            siblings = internal_by_parent[parent_id]
            display = {**payload, "nodes": [
                {key: value for key, value in node.items()
                 if key not in ("centroid_population", "representative_set", "representative_state")}
                for node in payload["nodes"]
            ]}
            display["threshold_choices"] = [
                {"rule": str(item["threshold_rule"]),
                 "html": f"{Path(str(item['path'])).stem}.html"}
                for item in siblings
            ]
            embedded = json.dumps(display, separators=(",", ":")).replace("</", "<\\/")
            (internal_dir / f"{path.stem}.html").write_text(
                add_basic_metrics(internal_template.replace("__FLAT_TITLE__", escape(f"{experiment_dir.name}: {artifact['label']}"))
                .replace("__VIEW_TYPE__", "internal flat OBN")
                .replace("__COMPARISON_FILE__", "null")
                .replace("__COMPARISON_DISTANCE__", "null")
                .replace("__PROBLEM_NOTE__", problem_note)
                .replace("__PROBLEM_DIALOG__", problem_dialog.replace(
                    "../problem_descriptions/", "../../problem_descriptions/"
                ))
                .replace("__FLAT_DATA__", embedded), basic_graph_metrics(payload["nodes"], payload["edges"])),
                encoding="utf-8",
            )
            internal_views.append({
                "parent_spot_id": str(artifact["parent_spot_id"]),
                "threshold_rule": str(artifact["threshold_rule"]),
                "html": f"{self.view_directory}/internal/{path.stem}.html",
                "json": f"{self.view_directory}/internal/{path.name}",
            })
        write_json(analysis_dir / self.data_filename, {
            "schema": "alice.obn_flat_index.v1", "status": "complete",
            "artifacts": entries, "comparisons": comparisons,
            "internal_views": internal_views,
        })
        (analysis_dir / self.html_filename).write_text(
            render_flat_selector(experiment_dir.name, entries, self.default_threshold_rule), encoding="utf-8"
        )

    def to_json(self) -> JsonDict:
        data = super().to_json()
        data.update({
            "html_filename": self.html_filename,
            "data_filename": self.data_filename,
            "artifact_directory": self.artifact_directory,
            "view_directory": self.view_directory,
            "fitness_scale": self.fitness_scale,
            "include_graph_metrics": self.include_graph_metrics,
            "include_fitness_history": self.include_fitness_history,
            "default_threshold_rule": self.default_threshold_rule,
            "compact_json": self.compact_json,
            "reuse_fitness_history": self.reuse_fitness_history,
            "fitness_history_filename": self.fitness_history_filename,
        })
        return data
