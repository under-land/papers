from __future__ import annotations

import html
import json
import math
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from src.problem_descriptions import load_description, markdown_to_html, materialize_description

from src.experiment import JsonDict, to_jsonable
from src.plotting import ObjectiveCurve, load_objective_curve
from src.storage import load_status, read_json

from .experiment_level import hypervolume_2d_minimization
from .common import completed_run_dirs
from .obn_threshold_labels import add_threshold_annotations
from .computed_bounds import RUN_BOUNDS_FILENAME
from .multiobjective import comparable_objective_values, pareto_front_mask


GRAPH_METRIC_DESCRIPTIONS = {
    "n_nodes": "Number of distinct spots in the aggregate graph.",
    "n_best": "Number of spots tied for the best fitness or hypervolume.",
    "n_sinks": "Number of spots with no outgoing non-self edge.",
    "n_edges": "Number of unique directed transitions between different spots.",
    "density": "Observed directed edges divided by all possible directed non-self edges.",
    "avg_deg": "Mean total degree (in-degree plus out-degree) across all spots.",
    "max_in_deg": "Largest number of distinct incoming edges at any spot.",
    "max_out_deg": "Largest number of distinct outgoing edges at any spot.",
    "n_components": "Number of weakly connected components, ignoring edge direction.",
    "prop_reach_best": "Fraction of source spots that can reach a best spot along directed edges.",
    "count_best": "Fraction of matched observations assigned to best spots.",
    "avg_path_best": "Mean directed shortest-path length from sources that reach a best spot.",
    "avg_in_deg_best": "Mean incoming degree across spots tied for best.",
    "avg_fit_dev": "Mean absolute difference between each spot value and the best spot value.",
    "n_sources": "Number of spots with no incoming edge.",
    "prop_improving": "Fraction of directed edges whose target has a better value.",
    "prop_worsening": "Fraction of directed edges whose target has a worse value.",
    "prop_equal": "Fraction of directed edges whose endpoints have equal or unavailable values.",
    "best_basin_weight": "Fraction of within-spot consecutive stays assigned to best spots.",
    "avg_basin_weight": "Mean within-spot consecutive-stay count across all spots.",
}


@dataclass
class StudyAnalyzer:
    name: str
    level: str = "study"

    def analyze_study(self, study_dir: Path, experiment_dirs: list[Path]) -> None:
        raise NotImplementedError("Study analyzers must implement analyze_study().")

    def to_json(self) -> JsonDict:
        return to_jsonable(
            {
                "class": f"{type(self).__module__}.{type(self).__qualname__}",
                "name": self.name,
                "level": self.level,
            }
        )


@dataclass
class FancyFitnessScaleStudyAnalyzer(StudyAnalyzer):
    """Reduce per-run extrema to shared boxes without rendering views."""

    name: str = "fancy_fitness_scales"
    output_filename: str = "fancy_fitness_scales.json"
    experiment_groups: dict[str, dict[str, str]] | None = None
    margin_fraction: float = 0.05
    run_bounds_filename: str = RUN_BOUNDS_FILENAME
    provides_computed_bounds: ClassVar[bool] = True

    def analyze_study(self, study_dir: Path, experiment_dirs: list[Path]) -> None:
        from src.runner import load_experiment
        by_name = {path.name: path for path in experiment_dirs}
        by_relative = {path.relative_to(study_dir).as_posix(): path for path in experiment_dirs}
        configured = self.experiment_groups or {
            path.name: {path.name: path.name} for path in experiment_dirs
        }
        scales: JsonDict = {}
        for setting, algorithms in configured.items():
            paths = [by_relative.get(name) or by_name.get(name) for name in algorithms.values()]
            paths = [path for path in paths if path is not None]
            if not paths:
                continue
            experiment = load_experiment(paths[0] / "setup.py")
            objective_count = int(getattr(experiment.problem, "objective_count", 1))
            metadata = getattr(experiment.problem, "metadata", {}) or {}
            fixed_lower = np.asarray(metadata.get("objective_lower_bounds", []), dtype=float)
            fixed_upper = np.asarray(metadata.get("objective_upper_bounds", []), dtype=float)
            fixed = (
                fixed_lower.shape == (objective_count,)
                and fixed_upper.shape == (objective_count,)
                and np.all(np.isfinite(fixed_lower))
                and np.all(np.isfinite(fixed_upper))
                and np.all(fixed_upper > fixed_lower)
            )
            if fixed:
                scales[setting] = {
                    "source": "problem_metadata",
                    "lower_bounds": fixed_lower.tolist(),
                    "upper_bounds": fixed_upper.tolist(),
                    "experiments": [path.name for path in paths],
                }
                continue

            lower_rows, upper_rows, sample_count = [], [], 0
            run_artifacts: list[str] = []
            missing_run_artifacts: list[str] = []
            for path in paths:
                for run_dir in completed_run_dirs(path):
                    bound_path = run_dir / "analysis" / self.run_bounds_filename
                    if not bound_path.is_file():
                        missing_run_artifacts.append(str(bound_path.relative_to(study_dir)))
                        continue
                    bound = json.loads(bound_path.read_text(encoding="utf-8"))
                    if bound.get("status") != "complete":
                        continue
                    if int(bound.get("objective_count", -1)) != objective_count:
                        raise ValueError(f"Objective-count mismatch in {bound_path}")
                    lower = np.asarray(bound.get("lower"), dtype=float)
                    upper = np.asarray(bound.get("upper"), dtype=float)
                    if (lower.shape != (objective_count,) or upper.shape != (objective_count,)
                            or not np.all(np.isfinite(lower)) or not np.all(np.isfinite(upper))):
                        raise ValueError(f"Invalid objective bounds in {bound_path}")
                    lower_rows.append(lower)
                    upper_rows.append(upper)
                    sample_count += int(bound.get("observations", 0))
                    run_artifacts.append(str(bound_path.relative_to(study_dir)))

            if missing_run_artifacts and run_artifacts:
                raise FileNotFoundError(
                    "Partial run-bound analysis for setting " + setting + ": "
                    + ", ".join(missing_run_artifacts[:3])
                )
            # Compatibility with already-saved studies that predate run-level
            # bounds. Fresh studies use the small run artifacts above.
            if not run_artifacts:
                for path in paths:
                    candidates = sorted(
                        (path / "analysis" / "obn_graphs").glob("population_objective__*.json")
                    )
                    if not candidates:
                        continue
                    artifact = json.loads(candidates[0].read_text(encoding="utf-8"))
                    observed = artifact.get("observed_objective_bounds") or {}
                    if observed.get("lower") is not None and observed.get("upper") is not None:
                        lower_rows.append(np.asarray(observed["lower"], dtype=float))
                        upper_rows.append(np.asarray(observed["upper"], dtype=float))
                        sample_count += int(observed.get("observations", 0))
                        continue
                    representatives = artifact.get("representative_sets") or {}
                    rows = [row for values in representatives.values() for row in values]
                    if rows:
                        matrix = np.asarray(rows, dtype=float)
                        lower_rows.append(np.min(matrix, axis=0))
                        upper_rows.append(np.max(matrix, axis=0))
                        sample_count += int(len(matrix))
            if not lower_rows:
                continue
            observed_lower = np.min(np.vstack(lower_rows), axis=0)
            observed_upper = np.max(np.vstack(upper_rows), axis=0)
            span = observed_upper - observed_lower
            padding = self.margin_fraction * np.where(
                span > 0, span, np.maximum(np.abs(observed_upper), 1.0)
            )
            scale = {
                "source": "study_calibration",
                "method": "pooled_observed_extrema_with_symmetric_margin",
                "margin_fraction": self.margin_fraction,
                "observed_lower_bounds": observed_lower.tolist(),
                "observed_upper_bounds": observed_upper.tolist(),
                "lower_bounds": (observed_lower - padding).tolist(),
                "upper_bounds": (observed_upper + padding).tolist(),
                "objective_observations": sample_count,
                "run_bounds_artifacts": run_artifacts,
                "experiments": [path.name for path in paths],
                "artifact": f"analysis/{self.output_filename}",
            }
            scales[setting] = scale

        analysis_dir = study_dir / "analysis"
        analysis_dir.mkdir(parents=True, exist_ok=True)
        write_json(analysis_dir / self.output_filename, {
            "schema": "alice.fancy_fitness_scales.v1",
            "status": "complete" if scales else "skipped",
            "margin_fraction": self.margin_fraction,
            "run_bounds_filename": self.run_bounds_filename,
            "settings": scales,
        })

    def to_json(self) -> JsonDict:
        data = super().to_json()
        data.update({
            "output_filename": self.output_filename,
            "experiment_groups": self.experiment_groups,
            "margin_fraction": self.margin_fraction,
        })
        return data


@dataclass
class GlobalFancyStudyAnalyzer(StudyAnalyzer):
    """Build one study-wide selector over saved experiment fancy OBN views."""

    name: str = "obn_fancy_global"
    output_filename: str = "obn_fancy_global.html"
    summary_filename: str = "obn_fancy_global.json"
    experiment_groups: dict[str, dict[str, str]] | None = None
    setting_labels: dict[str, str] | None = None
    algorithm_labels: dict[str, str] | None = None
    title: str | None = None
    index_filename: str = "obn_fancy.json"

    def render_html(self, title: str, data: JsonDict) -> str:
        return render_global_fancy_html(title, data)

    def default_title(self, study_dir: Path) -> str:
        return f"{study_dir.name}: global fancy OBN explorer"

    def view_key(self, flavor: str, distance: str, threshold_rule: str) -> str:
        return f"{flavor}__{distance}"

    def analyze_study(self, study_dir: Path, experiment_dirs: list[Path]) -> None:
        by_name = {path.name: path for path in experiment_dirs}
        by_relative = {
            path.relative_to(study_dir).as_posix(): path for path in experiment_dirs
        }
        configured = self.experiment_groups or {
            path.name: {path.name: path.name} for path in sorted(experiment_dirs)
        }
        data: JsonDict = {}
        missing = []
        for setting, algorithms in configured.items():
            available = {}
            for algorithm, experiment_name in algorithms.items():
                experiment_dir = by_relative.get(experiment_name) or by_name.get(
                    experiment_name
                )
                if experiment_dir is None:
                    missing.append(experiment_name)
                    continue
                index_path = experiment_dir / "analysis" / self.index_filename
                if not index_path.is_file():
                    missing.append(experiment_name)
                    continue
                try:
                    index = json.loads(index_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    missing.append(experiment_name)
                    continue
                views = {}
                for artifact in index.get("artifacts", []):
                    flavor = str(artifact.get("flavor", "population_genome"))
                    distance = str(artifact.get("distance", "earth_mover"))
                    threshold_rule = str(artifact.get("threshold_rule", "default"))
                    relative_html = str(artifact.get("html", ""))
                    if not relative_html:
                        continue
                    views[self.view_key(flavor, distance, threshold_rule)] = {
                        "flavor": flavor,
                        "flavor_label": str(artifact.get("flavor_label", flavor)),
                        "distance": distance,
                        "threshold_rule": threshold_rule,
                        "label": str(artifact.get("label", distance)),
                        "url": f"../{experiment_name}/analysis/{relative_html}",
                    }
                if views:
                    available[algorithm] = {
                        "label": (self.algorithm_labels or {}).get(algorithm, algorithm),
                        "experiment": experiment_name,
                        "views": views,
                    }
            if available:
                data[setting] = {
                    "label": (self.setting_labels or {}).get(setting, setting),
                    "algorithms": available,
                }

        analysis_dir = study_dir / "analysis"
        analysis_dir.mkdir(parents=True, exist_ok=True)
        summary = {
            "status": "complete" if data else "skipped",
            "output": f"analysis/{self.output_filename}" if data else None,
            "settings": data,
            "missing_experiments": sorted(set(missing)),
        }
        write_json(analysis_dir / self.summary_filename, summary)
        if data:
            (analysis_dir / self.output_filename).write_text(
                self.render_html(
                    self.title or self.default_title(study_dir),
                    data,
                ),
                encoding="utf-8",
            )

    def to_json(self) -> JsonDict:
        data = super().to_json()
        data.update({
            "output_filename": self.output_filename,
            "summary_filename": self.summary_filename,
            "experiment_groups": self.experiment_groups,
            "setting_labels": self.setting_labels,
            "algorithm_labels": self.algorithm_labels,
            "title": self.title,
            "index_filename": self.index_filename,
        })
        return data


@dataclass
class GlobalFlatStudyAnalyzer(GlobalFancyStudyAnalyzer):
    """Build one study-wide selector over saved experiment flat views."""

    name: str = "obn_flat_global"
    output_filename: str = "obn_flat_global.html"
    summary_filename: str = "obn_flat_global.json"
    index_filename: str = "obn_flat.json"
    default_threshold_rule: str = "show_all_init"
    rebuild_fitness_history: bool = True

    def analyze_study(self, study_dir: Path, experiment_dirs: list[Path]) -> None:
        super().analyze_study(study_dir, experiment_dirs)
        if not self.rebuild_fitness_history:
            return
        from .obn_fitness import fitness_bundle, render_fitness_html
        summary = read_json(study_dir / "analysis" / self.summary_filename)
        for setting, group in summary.get("settings", {}).items():
            histories, destinations, labels = [], [], {}
            for entry in group["algorithms"].values():
                directory = study_dir / entry["experiment"] / "analysis"
                source = directory / "obn_fitness.json"
                if not source.is_file():
                    continue
                history = read_json(source)
                histories.append(history)
                destinations.append(directory / "obn_fitness.html")
                if history.get("algorithm"):
                    labels[history["algorithm"]["id"]] = entry["label"]
            if histories:
                document = render_fitness_html(fitness_bundle(histories, group.get("label", setting), labels))
                for destination in destinations:
                    destination.write_text(document, encoding="utf-8")

    def view_key(self, flavor: str, distance: str, threshold_rule: str) -> str:
        return f"{flavor}__{distance}__{threshold_rule}"

    def render_html(self, title: str, data: JsonDict) -> str:
        return render_global_flat_html(title, data, self.default_threshold_rule)

    def to_json(self) -> JsonDict:
        return {**super().to_json(), "default_threshold_rule": self.default_threshold_rule, "rebuild_fitness_history": self.rebuild_fitness_history}

    def default_title(self, study_dir: Path) -> str:
        return f"{study_dir.name}: global flat OBN explorer"


def render_global_fancy_html(title: str, data: JsonDict) -> str:
    return _render_global_obn_html(title, data, "Fancy OBN visualization")


def render_global_flat_html(title: str, data: JsonDict, default_threshold_rule: str = "show_all_init") -> str:
    embedded = json.dumps(to_jsonable(data), separators=(",", ":")).replace("</", "<\\/")
    escaped_title = html.escape(title)
    return add_threshold_annotations(f'''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{escaped_title}</title>
<style>:root{{font-family:system-ui;color:#172840;background:#edf3fa}}*{{box-sizing:border-box}}html,body{{margin:0;height:100%}}.toolbar{{display:flex;align-items:end;gap:14px;flex-wrap:wrap;padding:12px 18px;background:#fff;border-bottom:1px solid #cbd9e9;min-height:76px}}h1{{font-size:19px;margin:0 12px 8px 0}}.control{{display:grid;gap:4px;color:#52677f;font-size:12px}}.control select{{min-width:155px;padding:7px 9px;border:1px solid #9db2ca;border-radius:6px;background:#fff;color:#172840;font:inherit;font-size:14px}}a{{margin-left:auto;margin-bottom:8px;color:#195b99;font-weight:600;text-decoration:none}}iframe{{display:block;border:0;width:100%;height:calc(100vh - 76px);min-height:650px;background:#fff}}@media(max-width:1050px){{a{{margin-left:0}}iframe{{height:calc(100vh - 150px)}}}}</style></head><body>
<div class="toolbar"><h1>{escaped_title}</h1><label class="control">Setting<select id="setting"></select></label><label class="control">Algorithm<select id="algorithm"></select></label><label class="control">OBN flavor<select id="flavor"></select></label><label class="control">Set distance<select id="distance"></select></label><label class="control" id="threshold-label" hidden>Merging threshold<select id="threshold-rule"></select></label><a id="open" target="_blank" rel="noopener">Open view ↗</a></div>
<iframe id="view" title="Flat OBN visualization"></iframe><script>"use strict";
const DEFAULT_THRESHOLD_RULE={json.dumps(default_threshold_rule)};
const DATA={embedded},setting=document.getElementById("setting"),algorithm=document.getElementById("algorithm"),flavor=document.getElementById("flavor"),distance=document.getElementById("distance"),rule=document.getElementById("threshold-rule"),ruleLabel=document.getElementById("threshold-label"),view=document.getElementById("view"),open=document.getElementById("open");
function fill(select,entries,preferred){{select.replaceChildren(...entries.map(([value,label])=>{{const option=document.createElement("option");option.value=value;option.textContent=label;return option}}));select.value=entries.some(([value])=>value===preferred)?preferred:entries[0]?.[0]||""}}
function algorithms(){{return DATA[setting.value].algorithms}}function views(){{return algorithms()[algorithm.value].views}}function items(){{return Object.values(views())}}
function updateAlgorithms(){{const preferred=algorithm.value,available=algorithms();fill(algorithm,Object.entries(available).map(([key,item])=>[key,item.label]),preferred);updateFlavors()}}
function updateFlavors(){{const preferred=flavor.value,labels={{}};for(const item of items())labels[item.flavor]=item.flavor_label;fill(flavor,Object.entries(labels),labels[preferred]?preferred:labels.population_genome?"population_genome":Object.keys(labels)[0]);updateDistances()}}
function updateDistances(){{const preferred=distance.value,available=[...new Set(items().filter(item=>item.flavor===flavor.value).map(item=>item.distance))];fill(distance,available.map(value=>[value,value.replaceAll("_"," ")]),available.includes(preferred)?preferred:available.includes("sinkhorn")?"sinkhorn":available[0]);updateRules()}}
function updateRules(){{const preferred=rule.value,available=[...new Set(items().filter(item=>item.flavor===flavor.value&&item.distance===distance.value).map(item=>item.threshold_rule||"default"))];ruleLabel.hidden=available.length<2;fill(rule,available.map(value=>[value,value.replaceAll("_"," ")]),available.includes(preferred)?preferred:available.includes(DEFAULT_THRESHOLD_RULE)?DEFAULT_THRESHOLD_RULE:available[0]);show()}}
function show(){{const item=views()[`${{flavor.value}}__${{distance.value}}__${{rule.value}}`];if(!item)return;view.src=item.url;view.title=`${{DATA[setting.value].label}} · ${{algorithms()[algorithm.value].label}} · ${{item.label}}`;open.href=item.url}}
const fontChoices=[1,1.25,1.5,1.75,2,2.25,2.5,2.75,3],fontKey="alice.obn_flat.comparison_font_scale";let rememberedFontScale=1;try{{const stored=Number(sessionStorage.getItem(fontKey));if(fontChoices.includes(stored))rememberedFontScale=stored}}catch{{}}
view.addEventListener("load",()=>view.contentWindow.postMessage({{type:"alice.obn_flat.restore_font_scale",value:rememberedFontScale}},"*"));
window.addEventListener("message",event=>{{if(event.source!==view.contentWindow||event.data?.type!=="alice.obn_flat.comparison_font_scale")return;const value=Number(event.data.value);if(!fontChoices.includes(value))return;rememberedFontScale=value;try{{sessionStorage.setItem(fontKey,String(value))}}catch{{}}}});
fill(setting,Object.entries(DATA).map(([key,item])=>[key,item.label]));setting.addEventListener("change",updateAlgorithms);algorithm.addEventListener("change",updateFlavors);flavor.addEventListener("change",updateDistances);distance.addEventListener("change",updateRules);rule.addEventListener("change",show);updateAlgorithms();</script></body></html>''')


def _render_global_obn_html(title: str, data: JsonDict, view_title: str) -> str:
    embedded = json.dumps(to_jsonable(data), separators=(",", ":")).replace("</", "<\\/")
    escaped_title = html.escape(title)
    escaped_view_title = html.escape(view_title)
    return f'''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{escaped_title}</title>
<style>:root{{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;color:#172840;background:#edf3fa}}*{{box-sizing:border-box}}html,body{{margin:0;height:100%}}.toolbar{{display:flex;align-items:end;gap:14px;flex-wrap:wrap;padding:12px 18px;background:#fff;border-bottom:1px solid #cbd9e9;min-height:76px}}h1{{font-size:19px;margin:0 12px 8px 0}}.control{{display:grid;gap:4px;color:#52677f;font-size:12px}}.control select{{min-width:170px;padding:7px 9px;border:1px solid #9db2ca;border-radius:6px;background:#fff;color:#172840;font:inherit;font-size:14px}}a{{margin-left:auto;margin-bottom:8px;color:#195b99;font-weight:600;text-decoration:none}}iframe{{display:block;border:0;width:100%;height:calc(100vh - 76px);min-height:650px;background:#fff}}@media(max-width:1050px){{.toolbar{{align-items:stretch}}a{{margin-left:0}}iframe{{height:calc(100vh - 150px)}}}}</style></head><body>
<div class="toolbar"><h1>{escaped_title}</h1><label class="control">Setting<select id="setting"></select></label><label class="control">Algorithm<select id="algorithm"></select></label><label class="control">OBN flavor<select id="flavor"></select></label><label class="control">Set distance<select id="distance"></select></label><a id="open" target="_blank" rel="noopener">Open view ↗</a></div>
<iframe id="view" title="{escaped_view_title}"></iframe><script>"use strict";const DATA={embedded},setting=document.getElementById("setting"),algorithm=document.getElementById("algorithm"),flavor=document.getElementById("flavor"),distance=document.getElementById("distance"),view=document.getElementById("view"),open=document.getElementById("open");function fill(select,entries,preferred){{select.replaceChildren(...entries.map(([value,label])=>{{const option=document.createElement("option");option.value=value;option.textContent=label;option.selected=value===preferred;return option}}))}}function algorithms(){{return DATA[setting.value].algorithms}}function views(){{return algorithms()[algorithm.value].views}}function updateAlgorithms(){{const previous=algorithm.value,items=algorithms();fill(algorithm,Object.entries(items).map(([key,item])=>[key,item.label]),items[previous]?previous:Object.keys(items)[0]);updateFlavors()}}function updateFlavors(){{const previous=flavor.value,items=views(),labels={{}};Object.values(items).forEach(item=>labels[item.flavor]=item.flavor_label);const preferred=labels[previous]?previous:(labels.population_genome?"population_genome":Object.keys(labels)[0]);fill(flavor,Object.entries(labels),preferred);updateDistances()}}function updateDistances(){{const previous=distance.value,items=Object.values(views()).filter(item=>item.flavor===flavor.value),available=Object.fromEntries(items.map(item=>[item.distance,item]));const preferred=available[previous]?previous:(available.sinkhorn?"sinkhorn":Object.keys(available)[0]);fill(distance,items.map(item=>[item.distance,item.label.split(" · ").at(-1)]),preferred);show()}}function show(){{const item=views()[`${{flavor.value}}__${{distance.value}}`];if(!item)return;view.src=item.url;view.title=`${{DATA[setting.value].label}} · ${{algorithms()[algorithm.value].label}} · ${{item.label}}`;open.href=item.url}}fill(setting,Object.entries(DATA).map(([key,item])=>[key,item.label]));setting.addEventListener("change",updateAlgorithms);algorithm.addEventListener("change",updateFlavors);flavor.addEventListener("change",updateDistances);distance.addEventListener("change",show);flavor.value="population_genome";distance.value="sinkhorn";updateAlgorithms();</script></body></html>'''


@dataclass
class ComparativeStudyAnalyzer(StudyAnalyzer):
    name: str = "comparative_study"
    output_filename: str = "comparative_study.html"
    summary_filename: str = "comparative_study.json"
    experiment_names: list[str] | None = None
    title: str | None = None

    def analyze_study(self, study_dir: Path, experiment_dirs: list[Path]) -> None:
        selected_dirs = self.selected_experiment_dirs(study_dir, experiment_dirs)
        analysis_dir = study_dir / "analysis"
        analysis_dir.mkdir(parents=True, exist_ok=True)
        metadata_path = analysis_dir / self.summary_filename
        html_path = analysis_dir / self.output_filename

        experiment_data = [collect_experiment_summary(path, study_dir) for path in selected_dirs]
        complete_data = [item for item in experiment_data if item["curves"]]
        if len(complete_data) < 2:
            write_json(
                metadata_path,
                {
                    "status": "skipped",
                    "reason": "At least two experiments with objective curves are required.",
                    "experiments": [item["summary"] for item in experiment_data],
                },
            )
            return

        summary = {
            "status": "complete",
            "output": str(html_path.relative_to(study_dir)),
            "experiments": [item["summary"] for item in experiment_data],
            "comparability": comparability_report(complete_data),
        }
        write_json(metadata_path, summary)
        html_path.write_text(
            render_comparison_html(
                title=self.title or f"{study_dir.name}: comparative study",
                summary=summary,
                experiment_data=complete_data,
            ),
            encoding="utf-8",
        )

    def selected_experiment_dirs(
        self,
        study_dir: Path,
        experiment_dirs: list[Path],
    ) -> list[Path]:
        if self.experiment_names is None:
            return sorted(experiment_dirs)
        by_name = {path.name: path for path in experiment_dirs}
        missing = [name for name in self.experiment_names if name not in by_name]
        truly_missing = [
            name for name in missing if not (study_dir / name / "setup.py").exists()
        ]
        if truly_missing:
            raise FileNotFoundError(
                "No setup.py found for study comparison experiment(s): "
                + ", ".join(truly_missing)
            )
        return [by_name[name] for name in self.experiment_names if name in by_name]


@dataclass
class AlgorithmGraphMetricCorrelationAnalyzer(StudyAnalyzer):
    """Correlate aggregate graph metrics with performance across problems."""

    name: str = "algorithm_graph_metric_correlations"
    output_filename: str = "algorithm_graph_metric_correlations.html"
    summary_filename: str = "algorithm_graph_metric_correlations.json"
    algorithm_groups: dict[str, list[str]] | None = None
    problem_groups: dict[str, list[str]] | None = None
    normalization_groups: dict[str, list[str]] | None = None
    problem_labels: dict[str, str] | None = None
    performance_measure: str = "final_best"
    title: str | None = None
    artifact_directory: str = "obn_graphs"
    metrics_directory: str = "obn_graph_metrics"
    problem_group_descriptions: dict[str, dict[str, str]] | None = None

    def analyze_study(self, study_dir: Path, experiment_dirs: list[Path]) -> None:
        analysis_dir = study_dir / "analysis"
        analysis_dir.mkdir(parents=True, exist_ok=True)
        fitness_scales = load_fancy_fitness_scales(study_dir)
        artifact_names = sorted({
            path.name for experiment_dir in experiment_dirs
            for path in (experiment_dir / "analysis" / self.artifact_directory).glob("*.json")
        })
        artifact_summaries = {}
        detail_dir = analysis_dir / Path(self.output_filename).stem
        detail_dir.mkdir(exist_ok=True)
        rendered_descriptions = {}
        for group, configured in (self.problem_group_descriptions or {}).items():
            description = load_description(
                str(configured["artifact"]), str(configured["short"])
            )
            materialize_description(description, analysis_dir)
            rendered_descriptions[group] = description
        for artifact_name in artifact_names:
            records = [record for experiment_dir in sorted(experiment_dirs) if (
                record := collect_graph_metric_performance(
                    experiment_dir, performance_measure=self.performance_measure,
                    study_dir=study_dir,
                    fitness_scales=fitness_scales,
                    metrics_path=experiment_dir / "analysis" / self.metrics_directory / artifact_name,
                )
            ) is not None]
            if self.problem_labels:
                records = [{**record, "problem": self.problem_labels.get(
                    str(record["experiment"]), str(record["experiment"])
                )} for record in records]
            analyses = {
            problem_group: {
                "groups": groups,
                "correlations": {
                    algorithm_group: graph_metric_performance_correlations(
                        items, self.normalization_groups
                    )
                    for algorithm_group, items in groups.items()
                },
            }
            for problem_group, selected_records in self.problem_group_records(records).items()
            if (groups := self.group_records(selected_records))
            }
            combined = analyses.get(
                "Combined", next(iter(analyses.values()), {"groups": {}, "correlations": {}})
            )
            artifact_summary = {
            "schema": "alice.algorithm_graph_metric_correlations.v2",
            "status": "complete" if analyses else "skipped",
            "performance_measure": self.performance_measure,
            "performance": performance_measure_description(self.performance_measure),
            "graph_artifact": artifact_name,
            "problem_groups": self.problem_groups,
            "normalization_groups": self.normalization_groups,
            "problem_labels": self.problem_labels,
            "normalization": (
                "Before pooling problem families, each graph metric and performance "
                "value is z-standardized within its configured normalization group."
                if self.normalization_groups
                else "None; correlations use raw graph metrics and performance values."
            ),
            "analyses": analyses,
            # Retain the combined (or first configured) analysis for v1 consumers.
            "groups": combined["groups"],
            "correlations": combined["correlations"],
            "output": self.output_filename,
            "problem_group_descriptions": rendered_descriptions,
            }
            artifact_summaries[artifact_name] = artifact_summary
            (detail_dir / f"{Path(artifact_name).stem}.html").write_text(
                render_graph_metric_correlation_html(
                    f"{self.title or study_dir.name}: {Path(artifact_name).stem}", artifact_summary
                ), encoding="utf-8"
            )
        first = next(iter(artifact_summaries.values()), {})
        summary = {
            "schema": "alice.algorithm_graph_metric_correlations.v3",
            "status": "complete" if artifact_summaries else "skipped",
            "artifacts": artifact_summaries,
            "analyses": first.get("analyses", {}),
            "groups": first.get("groups", {}),
            "correlations": first.get("correlations", {}),
        }
        write_json(analysis_dir / self.summary_filename, summary)
        (analysis_dir / self.output_filename).write_text(
            render_correlation_artifact_selector(
                self.title or f"{study_dir.name}: graph metrics and performance",
                [(name, f"{detail_dir.name}/{Path(name).stem}.html") for name in artifact_names],
            ),
            encoding="utf-8",
        )

    def group_records(self, records: list[JsonDict]) -> dict[str, list[JsonDict]]:
        if self.algorithm_groups is None:
            grouped: dict[str, list[JsonDict]] = {}
            for record in records:
                grouped.setdefault(str(record["algorithm"]), []).append(record)
            return {name: items for name, items in grouped.items() if len(items) >= 2}
        by_experiment = {str(record["experiment"]): record for record in records}
        return {
            name: [by_experiment[item] for item in experiment_names if item in by_experiment]
            for name, experiment_names in self.algorithm_groups.items()
            if sum(item in by_experiment for item in experiment_names) >= 2
        }

    def problem_group_records(
        self, records: list[JsonDict]
    ) -> dict[str, list[JsonDict]]:
        if self.problem_groups is None:
            return {"Combined": records}
        by_experiment = {str(record["experiment"]): record for record in records}
        return {
            name: [by_experiment[item] for item in experiment_names if item in by_experiment]
            for name, experiment_names in self.problem_groups.items()
        }

    def to_json(self) -> JsonDict:
        data = super().to_json()
        data.update(
            {
                "output_filename": self.output_filename,
                "summary_filename": self.summary_filename,
                "algorithm_groups": self.algorithm_groups,
                "problem_groups": self.problem_groups,
                "normalization_groups": self.normalization_groups,
                "problem_labels": self.problem_labels,
                "performance_measure": self.performance_measure,
                "title": self.title,
                "artifact_directory": self.artifact_directory,
                "metrics_directory": self.metrics_directory,
                "problem_group_descriptions": self.problem_group_descriptions,
            }
        )
        return data


def collect_experiment_summary(experiment_dir: Path, study_dir: Path) -> dict[str, Any]:
    run_dirs = completed_run_dirs(experiment_dir)
    runs = []
    curves: list[ObjectiveCurve] = []
    for run_index, run_dir in enumerate(run_dirs):
        curve = load_objective_curve(run_dir)
        if curve is None:
            continue
        curves.append(curve)
        runs.append(
            {
                "run_dir": str(run_dir.relative_to(study_dir)),
                "run_index": run_index,
                "steps": len(curve.best_values),
                "final_current": curve.current_values[-1],
                "final_best": curve.best_values[-1],
                "best_value": min(curve.best_values) if curve.minimize else max(curve.best_values),
            }
        )

    final_best_values = [float(curve.best_values[-1]) for curve in curves]
    lon = load_lon_summaries(experiment_dir)
    summary = {
        "name": experiment_dir.name,
        "path": str(experiment_dir.relative_to(study_dir)),
        "completed_runs": len(run_dirs),
        "curves": len(curves),
        "steps": [len(curve.best_values) for curve in curves],
        "curve_points": sum(len(curve.best_values) for curve in curves),
        "run_trace_samples": (lon.get("run_sampled") or {}).get("samples"),
        "objective_sampled_samples": (lon.get("objective_sampled") or {}).get("samples"),
        "minimize": bool(curves[0].minimize) if curves else None,
        "final_best": describe_values(final_best_values),
        "lon": lon,
    }
    return {
        "experiment_dir": experiment_dir,
        "summary": summary,
        "runs": runs,
        "curves": curves,
        "series": mean_best_series(curves),
    }


def completed_run_dirs(experiment_dir: Path) -> list[Path]:
    run_dirs = []
    for run_dir in sorted(experiment_dir.glob("run-*")):
        if not run_dir.is_dir():
            continue
        status = load_status(run_dir)
        if status and status.get("status") == "complete":
            run_dirs.append(run_dir)
    return run_dirs


def describe_values(values: list[float]) -> JsonDict:
    if not values:
        return {}
    return {
        "count": len(values),
        "mean": float(statistics.fmean(values)),
        "std": float(statistics.pstdev(values)) if len(values) > 1 else 0.0,
        "median": float(statistics.median(values)),
        "min": float(min(values)),
        "max": float(max(values)),
    }


def mean_best_series(curves: list[ObjectiveCurve]) -> list[JsonDict]:
    if not curves:
        return []
    max_steps = max(len(curve.best_values) for curve in curves)
    series = []
    for index in range(max_steps):
        values = [curve.best_values[index] for curve in curves if index < len(curve.best_values)]
        series.append(
            {
                "iteration": index,
                "mean": float(statistics.fmean(values)),
                "std": float(statistics.pstdev(values)) if len(values) > 1 else 0.0,
            }
        )
    return series


def load_lon_summaries(experiment_dir: Path) -> JsonDict:
    analysis_dir = experiment_dir / "analysis"
    result: JsonDict = {}
    for key, filename in [
        ("run_sampled", "sample_only_approximate_lon.json"),
        ("objective_sampled", "objective_sampled_approximate_lon.json"),
    ]:
        path = analysis_dir / filename
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        panels = data.get("assignment_panels") or data.get("radius_panels") or []
        result[key] = {
            "status": data.get("status"),
            "samples": data.get("samples"),
            "unique_samples": data.get("unique_samples"),
            "runs": data.get("runs"),
            "html_output": data.get("html_output"),
            "panels": [
                {
                    "label": panel.get("label", f"radius={panel.get('radius')}"),
                    "nodes": panel.get("nodes"),
                    "edges": panel.get("edges"),
                    "visualized_nodes": panel.get("visualized_nodes"),
                }
                for panel in panels
            ],
        }
    return result


def comparability_report(experiment_data: list[dict[str, Any]]) -> JsonDict:
    summaries = [item["summary"] for item in experiment_data]
    keys = {
        "completed_runs": {summary["completed_runs"] for summary in summaries},
        "curve_count": {summary["curves"] for summary in summaries},
        "curve_points": {summary["curve_points"] for summary in summaries},
        "run_trace_samples": {summary["run_trace_samples"] for summary in summaries},
        "objective_sampled_samples": {
            summary["objective_sampled_samples"] for summary in summaries
        },
        "minimize": {summary["minimize"] for summary in summaries},
        "step_lengths": {tuple(summary["steps"]) for summary in summaries},
    }
    warnings = []
    if len(keys["completed_runs"]) > 1:
        warnings.append("Completed run counts differ.")
    if len(keys["curve_count"]) > 1:
        warnings.append("Objective-curve counts differ.")
    if len(keys["curve_points"]) > 1:
        warnings.append("Objective-curve point counts differ.")
    if len(keys["run_trace_samples"]) > 1:
        warnings.append("Run trace sample counts differ.")
    if len(keys["objective_sampled_samples"]) > 1:
        warnings.append("Objective-sampled analysis sample counts differ.")
    if len(keys["minimize"]) > 1:
        warnings.append("Optimization directions differ.")
    if len(keys["step_lengths"]) > 1:
        warnings.append("Per-run trace lengths differ.")
    return {
        "sufficiently_comparable": not warnings,
        "warnings": warnings,
        "checks": {key: sorted(str(value) for value in values) for key, values in keys.items()},
    }


def collect_graph_metric_performance(
    experiment_dir: Path,
    *,
    performance_measure: str = "final_best",
    study_dir: Path | None = None,
    fitness_scales: JsonDict | None = None,
    metrics_path: Path | None = None,
) -> JsonDict | None:
    metrics_path = metrics_path or experiment_dir / "analysis" / "obn_graph_metrics.json"
    if not metrics_path.exists():
        return None
    try:
        metrics_payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    metrics = (metrics_payload.get("default_graph") or {}).get("metrics")
    if not isinstance(metrics, dict):
        return None

    settings = load_experiment_settings(experiment_dir)
    if settings is None:
        return None
    problem = settings.get("problem") or {}
    performance_reference_source = None
    if performance_measure == "pareto_front_hypervolume":
        objective_bounds = None
        metadata = problem.get("metadata") or {}
        if (
            problem.get("objective_lower_bounds", metadata.get("objective_lower_bounds"))
            is None
            and study_dir is not None
        ):
            objective_bounds = study_fitness_bounds(
                study_dir, experiment_dir, fitness_scales or {}
            )
        performance_reference_source = (
            "study_fitness_scales" if objective_bounds is not None else "problem_metadata"
        )
        final_values = load_archive_hypervolumes(
            experiment_dir, problem, objective_bounds=objective_bounds
        )
        minimize = False
    elif performance_measure == "final_best":
        minimize = bool(problem.get("minimize", True))
        final_values = load_obn_run_performance(experiment_dir, minimize=minimize)
    else:
        raise ValueError(f"Unknown performance measure: {performance_measure}")
    if not final_values:
        return None
    mean_final = float(statistics.fmean(final_values))
    optimizer = settings.get("optimizer") or {}
    algorithm = str(optimizer.get("name") or optimizer.get("class") or "unknown")
    return {
        "experiment": (
            str(experiment_dir.relative_to(study_dir))
            if study_dir is not None
            else experiment_dir.name
        ),
        "algorithm": algorithm,
        "runs": len(final_values),
        (
            "mean_final_hypervolume"
            if performance_measure == "pareto_front_hypervolume"
            else "mean_final_best"
        ): mean_final,
        "minimize": minimize,
        "performance_measure": performance_measure,
        "performance_reference_source": performance_reference_source,
        "performance": -mean_final if minimize else mean_final,
        "metrics": metrics,
    }


def performance_measure_description(performance_measure: str) -> str:
    if performance_measure == "pareto_front_hypervolume":
        return (
            "Mean final dominated hypervolume of each completed run's nondominated "
            "archive (its attained Pareto-front approximation). The reference point "
            "is derived from the problem's declared worst objective bounds, or from "
            "the saved study-wide fitness calibration when fixed bounds are absent. "
            "Higher performance means a larger attained region of objective space."
        )
    if performance_measure == "final_best":
        return (
            "Performance is the mean final best result across completed runs. For "
            "minimization, the objective value is sign-inverted; for maximization, "
            "it is unchanged. Higher performance therefore means an objective value "
            "closer to the global optimum."
        )
    raise ValueError(f"Unknown performance measure: {performance_measure}")


def render_correlation_artifact_selector(
    title: str, entries: list[tuple[str, str]]
) -> str:
    if not entries:
        return f"<!doctype html><meta charset='utf-8'><title>{html.escape(title)}</title><p>No saved OBN graph artifacts were found.</p>"
    default_name, default_href = next(
        (
            (name, href)
            for name, href in entries
            if Path(name).stem == "earth_mover"
        ),
        entries[0],
    )
    options = "".join(
        f'<option value="{html.escape(href)}"'
        f'{" selected" if name == default_name else ""}>'
        f'{html.escape(Path(name).stem.replace("_", " "))}</option>'
        for name, href in entries
    )
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(title)}</title>
<style>html,body{{margin:0;height:100%;font-family:system-ui}}header{{height:58px;padding:10px 18px;background:#172033;color:white;display:flex;gap:14px;align-items:center}}select{{padding:7px}}iframe{{border:0;width:100%;height:calc(100% - 58px)}}</style></head>
<body><header><strong>OBN graph artifact</strong><select id="artifact">{options}</select></header>
<iframe id="view" src="{html.escape(default_href)}" title="Correlation analysis"></iframe>
<script>
const s=document.getElementById('artifact'),view=document.getElementById('view');
let correlationColors=null;
function restoreColorSetting() {{
  if (correlationColors===null || !view.contentWindow) return;
  view.contentWindow.postMessage({{
    type:'alice-correlation-colors-apply',checked:correlationColors
  }},'*');
}}
s.addEventListener('change',()=>{{view.src=s.value;}});
view.addEventListener('load',restoreColorSetting);
window.addEventListener('message',event=>{{
  if (event.source!==view.contentWindow || !event.data) return;
  if (event.data.type==='alice-correlation-colors-state') {{
    correlationColors=!!event.data.checked;
  }} else if (event.data.type==='alice-correlation-colors-ready') {{
    restoreColorSetting();
  }}
}});
</script></body></html>"""


def load_archive_hypervolumes(
    experiment_dir: Path,
    problem: JsonDict,
    *,
    objective_bounds: tuple[list[float], list[float]] | None = None,
) -> list[float]:
    """Load one fixed-reference 2-D hypervolume from each completed run archive."""
    objective_count = int(problem.get("objective_count", 1))
    objectives_minimize = list(
        problem.get("objectives_minimize")
        or [bool(problem.get("minimize", True))] * objective_count
    )
    metadata = problem.get("metadata") or {}
    if objective_bounds is None:
        lower = problem.get("objective_lower_bounds", metadata.get("objective_lower_bounds"))
        upper = problem.get("objective_upper_bounds", metadata.get("objective_upper_bounds"))
    else:
        lower, upper = objective_bounds
    if objective_count != 2 or len(objectives_minimize) != 2:
        return []
    if not isinstance(lower, list) or not isinstance(upper, list):
        return []
    if len(lower) != 2 or len(upper) != 2:
        return []

    reference_original = np.asarray(
        [
            upper[index] if minimize else lower[index]
            for index, minimize in enumerate(objectives_minimize)
        ],
        dtype=float,
    )
    reference = comparable_objective_values(
        reference_original.reshape(1, -1), objectives_minimize
    )[0]
    values: list[float] = []
    for run_dir in completed_run_dirs(experiment_dir):
        try:
            result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        rows = []
        for item in (result.get("metadata") or {}).get("archive") or []:
            try:
                row = np.asarray(item["objectives"], dtype=float).reshape(-1)
            except (KeyError, TypeError, ValueError):
                continue
            if row.size == 2 and np.all(np.isfinite(row)):
                rows.append(row)
        if not rows:
            continue
        objective_matrix = np.vstack(rows)
        front = objective_matrix[pareto_front_mask(objective_matrix, objectives_minimize)]
        comparable_front = comparable_objective_values(front, objectives_minimize)
        values.append(hypervolume_2d_minimization(comparable_front, reference))
    return values


def load_fancy_fitness_scales(study_dir: Path) -> JsonDict:
    """Load completed study calibration settings when they are available."""
    path = study_dir / "analysis" / "fancy_fitness_scales.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    settings = payload.get("settings") or {}
    return settings if isinstance(settings, dict) else {}


def study_fitness_bounds(
    study_dir: Path,
    experiment_dir: Path,
    fitness_scales: JsonDict,
) -> tuple[list[float], list[float]] | None:
    """Resolve a nested experiment's saved study-wide objective box."""
    try:
        relative_parent = experiment_dir.relative_to(study_dir).parent.as_posix()
    except ValueError:
        return None
    scale = fitness_scales.get(relative_parent)
    if not isinstance(scale, dict):
        return None
    lower, upper = scale.get("lower_bounds"), scale.get("upper_bounds")
    if not isinstance(lower, list) or not isinstance(upper, list):
        return None
    return lower, upper


def load_algorithm_name(experiment_dir: Path) -> str:
    settings = load_experiment_settings(experiment_dir)
    if settings is None:
        return "unknown"
    optimizer = settings.get("optimizer") or {}
    return str(optimizer.get("name") or optimizer.get("class") or "unknown")


def load_experiment_settings(experiment_dir: Path) -> JsonDict | None:
    for run_dir in completed_run_dirs(experiment_dir):
        settings_path = run_dir / "experiment.json"
        try:
            settings = read_json(settings_path)
        except (OSError, ValueError):
            continue
        return settings
    return None


def load_obn_run_performance(experiment_dir: Path, *, minimize: bool) -> list[float]:
    observations_path = experiment_dir / "analysis" / "obn_observations.jsonl"
    try:
        lines = observations_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    values_by_run: dict[str, list[float]] = {}
    for line in lines:
        try:
            observation = json.loads(line)
            value = float(observation["objective_value"])
            run_dir = str(observation["run_dir"])
        except (KeyError, TypeError, ValueError):
            continue
        if math.isfinite(value):
            values_by_run.setdefault(run_dir, []).append(value)
    return [
        min(values) if minimize else max(values)
        for _, values in sorted(values_by_run.items())
        if values
    ]


def graph_metric_performance_correlations(
    records: list[JsonDict],
    normalization_groups: dict[str, list[str]] | None = None,
) -> list[JsonDict]:
    metric_names = sorted(
        {
            metric
            for record in records
            for metric in record.get("metrics", {})
        }
    )
    rows = []
    for metric in metric_names:
        metric_values, performance_values = correlation_values(
            records, metric, normalization_groups
        )
        rows.append(
            {
                "metric": metric,
                "pearson_correlation": pearson(metric_values, performance_values),
                "experiments": finite_pair_count(metric_values, performance_values),
            }
        )
    return rows


def correlation_values(
    records: list[JsonDict],
    metric: str,
    normalization_groups: dict[str, list[str]] | None,
) -> tuple[list[float], list[float]]:
    if not normalization_groups:
        return finite_pairs_as_columns(
            [record.get("metrics", {}).get(metric) for record in records],
            [record.get("performance") for record in records],
        )

    by_experiment = {str(record["experiment"]): record for record in records}
    assigned: set[str] = set()
    strata: list[list[JsonDict]] = []
    for experiment_names in normalization_groups.values():
        overlap = assigned.intersection(experiment_names)
        if overlap:
            raise ValueError(
                "Experiments may occur in only one normalization group: "
                + ", ".join(sorted(overlap))
            )
        assigned.update(experiment_names)
        stratum = [by_experiment[name] for name in experiment_names if name in by_experiment]
        if stratum:
            strata.append(stratum)
    unassigned = [
        record for record in records if str(record["experiment"]) not in assigned
    ]
    if unassigned:
        strata.append(unassigned)

    normalized_metrics: list[float] = []
    normalized_performance: list[float] = []
    for stratum in strata:
        metric_values, performance_values = finite_pairs_as_columns(
            [record.get("metrics", {}).get(metric) for record in stratum],
            [record.get("performance") for record in stratum],
        )
        standardized_metrics = z_standardize(metric_values)
        standardized_performance = z_standardize(performance_values)
        if standardized_metrics is None or standardized_performance is None:
            continue
        normalized_metrics.extend(standardized_metrics)
        normalized_performance.extend(standardized_performance)
    return normalized_metrics, normalized_performance


def finite_pairs_as_columns(
    first: list[Any], second: list[Any]
) -> tuple[list[float], list[float]]:
    pairs = []
    for left, right in zip(first, second):
        try:
            pair = (float(left), float(right))
        except (TypeError, ValueError):
            continue
        if all(math.isfinite(value) for value in pair):
            pairs.append(pair)
    return ([left for left, _ in pairs], [right for _, right in pairs])


def z_standardize(values: list[float]) -> list[float] | None:
    if len(values) < 2:
        return None
    mean = statistics.fmean(values)
    scale = math.sqrt(statistics.fmean((value - mean) ** 2 for value in values))
    if not scale:
        return None
    return [(value - mean) / scale for value in values]


def finite_pair_count(first: list[Any], second: list[Any]) -> int:
    count = 0
    for left, right in zip(first, second):
        try:
            values = (float(left), float(right))
        except (TypeError, ValueError):
            continue
        if all(math.isfinite(value) for value in values):
            count += 1
    return count


def pearson(first: list[Any], second: list[Any]) -> float | None:
    pairs = []
    for left, right in zip(first, second):
        try:
            pair = (float(left), float(right))
        except (TypeError, ValueError):
            continue
        if all(math.isfinite(value) for value in pair):
            pairs.append(pair)
    if len(pairs) < 2:
        return None
    left_values, right_values = zip(*pairs)
    left_mean, right_mean = statistics.fmean(left_values), statistics.fmean(right_values)
    numerator = sum(
        (left - left_mean) * (right - right_mean)
        for left, right in pairs
    )
    denominator = math.sqrt(
        sum((value - left_mean) ** 2 for value in left_values)
        * sum((value - right_mean) ** 2 for value in right_values)
    )
    if not denominator:
        return None
    return max(-1.0, min(1.0, numerator / denominator))


def render_graph_metric_correlation_html(title: str, summary: JsonDict) -> str:
    def fmt(value: Any) -> str:
        return "n/a" if value is None else f"{float(value):.6g}"

    sections = []
    dialogs = []
    analyses = summary.get("analyses") or {
        "Combined": {
            "groups": summary.get("groups", {}),
            "correlations": summary.get("correlations", {}),
        }
    }
    for problem_group, analysis in analyses.items():
        group_description = (summary.get("problem_group_descriptions") or {}).get(
            problem_group
        )
        description_note = ""
        if group_description:
            problem_dialog_id = f"problem-dialog-{len(sections)}"
            description_note = (
                '<button type="button" class="problem-note" '
                f'data-dialog-id="{problem_dialog_id}">'
                f'{html.escape(str(group_description["short"]))}</button>'
            )
            dialogs.append(
                f'<dialog id="{problem_dialog_id}" class="metric-dialog problem-dialog">'
                '<div class="dialog-header"><h2>Problem and decision domain</h2>'
                '<button type="button" class="dialog-close">Close</button></div>'
                f'<div class="dialog-body problem-description">'
                f'{markdown_to_html(str(group_description["markdown"]))}'
                f'<p><a href="../problem_descriptions/'
                f'{html.escape(str(group_description["artifact"]))}" target="_blank">'
                'Open the Markdown artifact</a></p></div></dialog>'
            )
        correlations = analysis.get("correlations", {})
        algorithm_groups = list(correlations)
        rows_by_group = {
            group: {str(row["metric"]): row for row in rows}
            for group, rows in correlations.items()
        }
        metric_names = sorted(
            {metric for rows in rows_by_group.values() for metric in rows}
        )
        if algorithm_groups and metric_names:
            headers = "".join(
                f"<th>{html.escape(group)}<br><span class=\"column-detail\">Pearson r (graphs)</span></th>"
                for group in algorithm_groups
            )
            body_rows = []
            for metric_index, metric in enumerate(metric_names):
                dialog_id = f"metric-dialog-{len(sections)}-{metric_index}"
                description = GRAPH_METRIC_DESCRIPTIONS.get(
                    metric, "No description available."
                )
                body_rows.append(
                    "<tr>"
                    "<td><button type=\"button\" class=\"metric-name\" "
                    f"data-dialog-id=\"{dialog_id}\" data-description=\""
                    f"{html.escape(description, quote=True)}\">"
                    f"{html.escape(metric)}</button></td>"
                    + "".join(
                        correlation_table_cell(rows_by_group[group].get(metric), fmt)
                        for group in algorithm_groups
                    )
                    + "</tr>"
                )
                dialogs.append(
                    render_metric_dialog(
                        dialog_id=dialog_id,
                        problem_group=str(problem_group),
                        metric=metric,
                        description=description,
                        algorithm_groups=algorithm_groups,
                        analysis=analysis,
                        rows_by_group=rows_by_group,
                        fmt=fmt,
                    )
                )
            body = "\n".join(body_rows)
            counts = ", ".join(
                f"{group}: {len(analysis.get('groups', {}).get(group, []))} graphs"
                for group in algorithm_groups
            )
            sections.append(
                f"<section><h2>{html.escape(str(problem_group))}</h2>"
                f"{description_note}"
                f"<p>{html.escape(counts)}.</p>"
                "<table><thead><tr><th>Graph metric</th>"
                f"{headers}</tr></thead><tbody>{body}</tbody></table></section>"
            )
    content = "\n".join(sections) or "<p>No algorithm group had two usable graphs.</p>"
    dialog_content = "\n".join(dialogs)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title>
<style>
:root {{ --ink:#172033; --muted:#667085; --line:#d9e1ec; --page:#f5f7fb; --panel:#fff; }}
* {{ box-sizing:border-box; }} body {{ margin:0; background:var(--page); color:var(--ink); font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; }}
main {{ max-width:980px; margin:0 auto; padding:28px 18px 44px; }} h1 {{ margin:0 0 8px; }} h2 {{ margin:0 0 14px; }} h3 {{ margin:24px 0 6px; }} p {{ color:var(--muted); line-height:1.45; }}
section {{ background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:16px; margin:16px 0; }}
table {{ width:100%; border-collapse:collapse; }} th,td {{ border-bottom:1px solid var(--line); padding:8px 10px; text-align:right; }} th:first-child,td:first-child {{ text-align:left; }} th {{ background:#f8fafc; color:#475467; }}
.column-detail,.sample-count {{ color:var(--muted); font-size:11px; font-weight:400; }} .sample-count {{ margin-left:4px; white-space:nowrap; }}
.toggle {{ display:flex; align-items:center; gap:8px; width:max-content; color:var(--muted); font-size:14px; }} .toggle input {{ margin:0; }}
.metric-name {{ position:relative; border:0; padding:0; background:none; color:#175cd3; font:inherit; cursor:pointer; text-decoration:underline dotted #98a2b3; text-underline-offset:3px; }}
.metric-name:hover::after,.metric-name:focus::after {{ content:attr(data-description); position:absolute; z-index:5; left:8px; top:calc(100% + 5px); width:280px; padding:8px 10px; border-radius:6px; background:#172033; color:#fff; box-shadow:0 5px 18px #0003; font-size:12px; font-weight:400; line-height:1.4; text-align:left; white-space:normal; }}
.problem-note {{ display:block; max-width:760px; padding:0; border:0; background:none; color:#175cd3; font:inherit; line-height:1.45; text-align:left; text-decoration:underline; text-underline-offset:3px; cursor:pointer; }}
.metric-dialog {{ width:min(1180px,calc(100vw - 32px)); max-height:calc(100vh - 32px); padding:0; border:1px solid var(--line); border-radius:10px; color:var(--ink); box-shadow:0 18px 55px #0005; }}
.problem-dialog {{ width:min(900px,50vw); min-width:min(620px,calc(100vw - 32px)); }} .problem-description p {{ color:var(--ink); }} .problem-description code {{ background:#eef3f8; padding:1px 4px; border-radius:3px; }} .problem-description a {{ color:#175cd3; }}
.metric-dialog::backdrop {{ background:#17203399; }} .dialog-header {{ position:sticky; top:0; z-index:2; display:flex; justify-content:space-between; gap:16px; padding:18px 20px; border-bottom:1px solid var(--line); background:#fff; }}
.dialog-header h2 {{ margin:0; }} .dialog-close {{ align-self:start; border:1px solid var(--line); border-radius:6px; padding:6px 10px; background:#fff; cursor:pointer; }} .dialog-body {{ padding:4px 20px 22px; overflow:auto; }}
.dialog-note {{ padding:10px 12px; border-radius:6px; background:#f8fafc; }} .detail-table th {{ white-space:nowrap; }} .detail-table td:first-child {{ font-weight:600; }}
.color-correlations .corr-pos-weak {{ background:#ecfdf5; }} .color-correlations .corr-pos-medium {{ background:#bbf7d0; }} .color-correlations .corr-pos-strong {{ background:#4ade80; color:#052e16; font-weight:700; }}
.color-correlations .corr-neg-weak {{ background:#fff7ed; }} .color-correlations .corr-neg-medium {{ background:#fed7aa; }} .color-correlations .corr-neg-strong {{ background:#fb923c; color:#431407; font-weight:700; }}
</style></head><body><main><h1>{html.escape(title)}</h1>
<p>Pearson correlation across problem graphs within each algorithm group. {html.escape(str(summary.get("performance") or performance_measure_description("final_best")))} A positive correlation means larger graph-metric values are associated with better performance; a negative correlation means they are associated with worse performance. Graph metrics come from each experiment's default whole-population Earth-Mover graph. Before problem families are pooled, both the graph metric and performance are z-standardized within each configured normalization group. This removes differences in units and scale between families while preserving each family's internal association.</p>
<label class="toggle"><input id="correlation-color-toggle" type="checkbox"> Color all correlations</label>
{content}</main>
{dialog_content}
<script>
const toggle=document.getElementById("correlation-color-toggle");
function applyCorrelationColors(checked) {{
  toggle.checked=!!checked;
  document.querySelector("main").classList.toggle("color-correlations",toggle.checked);
}}
toggle.addEventListener("change",()=>{{
  applyCorrelationColors(toggle.checked);
  window.parent.postMessage({{type:"alice-correlation-colors-state",checked:toggle.checked}},"*");
}});
window.addEventListener("message",event=>{{
  if (event.data?.type==="alice-correlation-colors-apply") applyCorrelationColors(event.data.checked);
}});
window.parent.postMessage({{type:"alice-correlation-colors-ready"}},"*");
document.querySelectorAll("[data-dialog-id]").forEach(button=>button.addEventListener("click",()=>document.getElementById(button.dataset.dialogId).showModal()));
document.querySelectorAll(".dialog-close").forEach(button=>button.addEventListener("click",()=>button.closest("dialog").close()));
document.querySelectorAll("dialog").forEach(dialog=>dialog.addEventListener("click",event=>{{if(event.target===dialog)dialog.close();}}));
</script></body></html>"""


def render_metric_dialog(
    *,
    dialog_id: str,
    problem_group: str,
    metric: str,
    description: str,
    algorithm_groups: list[str],
    analysis: JsonDict,
    rows_by_group: dict[str, dict[str, JsonDict]],
    fmt: Any,
) -> str:
    summary_rows = "".join(
        "<tr>"
        f"<td>{html.escape(group)}</td>"
        f"<td>{fmt((rows_by_group[group].get(metric) or {}).get('pearson_correlation'))}</td>"
        f"<td>{(rows_by_group[group].get(metric) or {}).get('experiments', 0)}</td>"
        "</tr>"
        for group in algorithm_groups
    )
    records_by_group = {
        group: {
            str(record.get("problem", record.get("experiment"))): record
            for record in analysis.get("groups", {}).get(group, [])
        }
        for group in algorithm_groups
    }
    problems = list(
        dict.fromkeys(
            problem
            for group in algorithm_groups
            for problem in records_by_group[group]
        )
    )
    detail_headers = "".join(
        f"<th colspan=\"2\">{html.escape(group)}</th>" for group in algorithm_groups
    )
    detail_subheaders = "".join(
        "<th>Raw metric</th><th>Performance</th>" for _ in algorithm_groups
    )
    detail_rows = []
    for problem in problems:
        cells = []
        for group in algorithm_groups:
            record = records_by_group[group].get(problem)
            if record is None:
                cells.append("<td>n/a</td><td>n/a</td>")
                continue
            cells.append(
                f"<td>{fmt(record.get('metrics', {}).get(metric))}</td>"
                f"<td>{fmt(record.get('performance'))}</td>"
            )
        detail_rows.append(
            f"<tr><td>{html.escape(problem)}</td>{''.join(cells)}</tr>"
        )
    return (
        f'<dialog class="metric-dialog" id="{html.escape(dialog_id, quote=True)}">'
        '<div class="dialog-header"><div>'
        f"<h2>{html.escape(problem_group)} · {html.escape(metric)}</h2>"
        f"<p>{html.escape(description)}</p></div>"
        '<button type="button" class="dialog-close" aria-label="Close">Close</button></div>'
        '<div class="dialog-body">'
        '<p class="dialog-note">Correlation is calculated across the listed problems, '
        'not separately for an individual problem. Raw metric values are shown below; '
        'performance is direction-adjusted so higher is better. Configured normalization '
        'is applied only when calculating the correlation.</p>'
        '<h3>Correlation with performance</h3>'
        '<table><thead><tr><th>Algorithm</th><th>Pearson r</th><th>Graphs</th></tr></thead>'
        f"<tbody>{summary_rows}</tbody></table>"
        '<h3>Problem values</h3><table class="detail-table"><thead>'
        f"<tr><th rowspan=\"2\">Problem</th>{detail_headers}</tr>"
        f"<tr>{detail_subheaders}</tr></thead><tbody>{''.join(detail_rows)}</tbody></table>"
        "</div></dialog>"
    )


def correlation_table_cell(row: JsonDict | None, fmt: Any) -> str:
    if row is None:
        return '<td class="correlation corr-none">n/a</td>'
    value = row.get("pearson_correlation")
    experiments = row.get("experiments", 0)
    return (
        f'<td class="correlation {correlation_css_class(value)}">'
        f'{fmt(value)} <span class="sample-count">(n={experiments})</span></td>'
    )


def correlation_css_class(value: Any) -> str:
    if value is None:
        return "corr-none"
    number = float(value)
    if not math.isfinite(number) or number == 0.0:
        return "corr-none"
    direction = "pos" if number > 0 else "neg"
    magnitude = abs(number)
    if magnitude >= 0.7:
        strength = "strong"
    elif magnitude >= 0.4:
        strength = "medium"
    elif magnitude >= 0.2:
        strength = "weak"
    else:
        return "corr-none"
    return f"corr-{direction}-{strength}"


def render_comparison_html(
    title: str,
    summary: JsonDict,
    experiment_data: list[dict[str, Any]],
) -> str:
    payload = {
        "title": title,
        "summary": summary,
        "experiments": [
            {
                "summary": item["summary"],
                "runs": item["runs"],
                "series": item["series"],
            }
            for item in experiment_data
        ],
    }
    data_json = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title>
<style>
:root {{ --ink:#172033; --muted:#647084; --line:#d7deea; --page:#f6f8fb; --panel:#fff; --accent:#0f766e; --warn:#b45309; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; color:var(--ink); background:var(--page); }}
main {{ max-width:1200px; margin:0 auto; padding:28px; }}
h1 {{ margin:0 0 6px; font-size:26px; }}
h2 {{ margin:28px 0 12px; font-size:18px; }}
p {{ color:var(--muted); line-height:1.45; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(260px,1fr)); gap:14px; }}
.card {{ background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:14px; }}
table {{ width:100%; border-collapse:collapse; background:var(--panel); border:1px solid var(--line); }}
th,td {{ padding:9px 10px; border-bottom:1px solid var(--line); text-align:right; font-size:13px; }}
th:first-child,td:first-child {{ text-align:left; }}
th {{ background:#eef2f7; }}
svg {{ width:100%; height:auto; background:var(--panel); border:1px solid var(--line); border-radius:8px; }}
.ok {{ color:var(--accent); font-weight:700; }}
.warn {{ color:var(--warn); font-weight:700; }}
.small {{ font-size:12px; color:var(--muted); }}
</style>
</head>
<body>
<main>
<h1>{html.escape(title)}</h1>
<p id="subtitle"></p>
<section class="grid" id="cards"></section>
<h2>Mean Best-So-Far Progress</h2>
<svg id="progress" viewBox="0 0 980 430" role="img" aria-label="Mean best-so-far progress"></svg>
<h2>Final Best Distribution</h2>
<svg id="finals" viewBox="0 0 980 340" role="img" aria-label="Final best distribution"></svg>
<h2>Summary</h2>
<div id="summary-table"></div>
<h2>LON Summary</h2>
<div id="lon-table"></div>
</main>
<script>
const DATA={data_json};
const colors=["#0f766e","#7c3aed","#2563eb","#dc2626","#ca8a04"];
const fmt=value=>Number.isFinite(value)?Number(value).toPrecision(5):"";
document.getElementById("subtitle").innerHTML=DATA.summary.comparability.sufficiently_comparable
  ? '<span class="ok">Comparable run/sample structure.</span>'
  : '<span class="warn">Comparison warnings:</span> '+DATA.summary.comparability.warnings.join("; ");

function el(tag, attrs={{}}, text="") {{
  const node=document.createElement(tag);
  for (const [key,value] of Object.entries(attrs)) node.setAttribute(key,value);
  node.textContent=text;
  return node;
}}

const cards=document.getElementById("cards");
DATA.experiments.forEach((exp,index)=>{{
  const s=exp.summary, f=s.final_best;
  const card=el("div",{{class:"card"}});
  card.innerHTML=`<strong style="color:${{colors[index%colors.length]}}">${{s.name}}</strong>
    <p>runs=${{s.curves}} · trace samples=${{s.run_trace_samples??"n/a"}} · objective samples=${{s.objective_sampled_samples??"n/a"}}</p>
    <p>final best mean=${{fmt(f.mean)}}<br>median=${{fmt(f.median)}} · min=${{fmt(f.min)}} · max=${{fmt(f.max)}}</p>`;
  cards.appendChild(card);
}});

function drawProgress() {{
  const svg=document.getElementById("progress"), W=980,H=430,L=58,R=24,T=24,B=48;
  const all=DATA.experiments.flatMap(exp=>exp.series.map(d=>d.mean));
  const maxX=Math.max(...DATA.experiments.map(exp=>exp.series.length-1));
  const minY=Math.min(...all), maxY=Math.max(...all), pad=(maxY-minY||1)*0.08;
  const x=i=>L+(W-L-R)*(i/Math.max(maxX,1));
  const y=v=>T+(H-T-B)*(1-(v-(minY-pad))/((maxY+pad)-(minY-pad)||1));
  svg.innerHTML=`<line x1="${{L}}" y1="${{H-B}}" x2="${{W-R}}" y2="${{H-B}}" stroke="#95a1b3"/>
    <line x1="${{L}}" y1="${{T}}" x2="${{L}}" y2="${{H-B}}" stroke="#95a1b3"/>
    <text x="${{W/2}}" y="${{H-12}}" text-anchor="middle" fill="#647084" font-size="13">iteration</text>
    <text x="16" y="${{H/2}}" transform="rotate(-90 16 ${{H/2}})" text-anchor="middle" fill="#647084" font-size="13">mean best-so-far objective</text>`;
  DATA.experiments.forEach((exp,index)=>{{
    const points=exp.series.map(d=>`${{x(d.iteration)}},${{y(d.mean)}}`).join(" ");
    svg.insertAdjacentHTML("beforeend",`<polyline fill="none" stroke="${{colors[index%colors.length]}}" stroke-width="2.4" points="${{points}}"/>`);
    const last=exp.series[exp.series.length-1];
    svg.insertAdjacentHTML("beforeend",`<text x="${{x(last.iteration)+6}}" y="${{y(last.mean)}}" fill="${{colors[index%colors.length]}}" font-size="12">${{exp.summary.name}}</text>`);
  }});
}}

function drawFinals() {{
  const svg=document.getElementById("finals"), W=980,H=340,L=58,R=24,T=24,B=54;
  const values=DATA.experiments.flatMap(exp=>exp.runs.map(run=>run.final_best));
  const minY=Math.min(...values), maxY=Math.max(...values), pad=(maxY-minY||1)*0.1;
  const y=v=>T+(H-T-B)*(1-(v-(minY-pad))/((maxY+pad)-(minY-pad)||1));
  const groupW=(W-L-R)/DATA.experiments.length;
  svg.innerHTML=`<line x1="${{L}}" y1="${{H-B}}" x2="${{W-R}}" y2="${{H-B}}" stroke="#95a1b3"/>
    <line x1="${{L}}" y1="${{T}}" x2="${{L}}" y2="${{H-B}}" stroke="#95a1b3"/>
    <text x="16" y="${{H/2}}" transform="rotate(-90 16 ${{H/2}})" text-anchor="middle" fill="#647084" font-size="13">final best objective</text>`;
  DATA.experiments.forEach((exp,index)=>{{
    const cx=L+groupW*(index+.5), runs=exp.runs, color=colors[index%colors.length];
    runs.forEach((run,j)=>{{
      const jitter=((j%5)-2)*7;
      svg.insertAdjacentHTML("beforeend",`<circle cx="${{cx+jitter}}" cy="${{y(run.final_best)}}" r="4" fill="${{color}}" opacity=".75"/>`);
    }});
    const f=exp.summary.final_best;
    svg.insertAdjacentHTML("beforeend",`<line x1="${{cx-42}}" y1="${{y(f.median)}}" x2="${{cx+42}}" y2="${{y(f.median)}}" stroke="${{color}}" stroke-width="3"/>
      <text x="${{cx}}" y="${{H-20}}" text-anchor="middle" fill="#647084" font-size="12">${{exp.summary.name}}</text>`);
  }});
}}

function table(headers, rows) {{
  return `<table><thead><tr>${{headers.map(h=>`<th>${{h}}</th>`).join("")}}</tr></thead><tbody>${{rows.map(row=>`<tr>${{row.map(c=>`<td>${{c}}</td>`).join("")}}</tr>`).join("")}}</tbody></table>`;
}}

document.getElementById("summary-table").innerHTML=table(
  ["experiment","runs","curve points","trace samples","objective samples","mean final best","std","median","min","max"],
  DATA.experiments.map(exp=>{{
    const s=exp.summary, f=s.final_best;
    return [s.name,s.curves,s.curve_points,s.run_trace_samples??"",s.objective_sampled_samples??"",fmt(f.mean),fmt(f.std),fmt(f.median),fmt(f.min),fmt(f.max)];
  }})
);

const lonRows=[];
DATA.experiments.forEach(exp=>{{
  for (const [kind,lon] of Object.entries(exp.summary.lon||{{}})) {{
    (lon.panels||[]).forEach(panel=>lonRows.push([exp.summary.name,kind,panel.label,panel.nodes,panel.edges,panel.visualized_nodes]));
  }}
}});
document.getElementById("lon-table").innerHTML=table(
  ["experiment","source","assignment","nodes","edges","shown"],
  lonRows
);
drawProgress();
drawFinals();
</script>
</body>
</html>
"""


def write_json(path: Path, data: JsonDict) -> None:
    path.write_text(json.dumps(to_jsonable(data), indent=2, sort_keys=True) + "\n")
