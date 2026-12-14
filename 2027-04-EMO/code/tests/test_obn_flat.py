from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.analyzers.obn_flat import (
    first_iterations_from_observations,
    first_iterations_from_stn_trace,
    flat_comparison_view,
    flat_network_data,
    render_flat_selector,
    reuse_or_materialize_description,
    stn_trace_node_metadata,
    trace_iterations,
)


class SimpleBiobjectiveProblem:
    objective_count = 2
    objectives_minimize = [True, True]
    variable_type = "continuous"
    lower_bound = 0.0
    upper_bound = 1.0

    def objectives(self, solution):
        value = float(solution[0])
        return [value, 1.0 - value]

    def evaluate(self, solution):
        return self.objectives(solution)


class FlatAnalyzerTests(unittest.TestCase):
    def test_existing_problem_description_is_reused_not_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            analysis_dir = Path(directory)
            description = {"artifact": "example.md", "markdown": "Original description"}
            target = analysis_dir / "problem_descriptions" / "example.md"
            target.parent.mkdir()
            target.write_text("Original description", encoding="utf-8")
            with patch("src.analyzers.obn_flat.materialize_description") as writer:
                self.assertEqual(
                    reuse_or_materialize_description(description, analysis_dir), target
                )
                writer.assert_not_called()
            with self.assertRaisesRegex(ValueError, "Existing problem description differs"):
                reuse_or_materialize_description(
                    {**description, "markdown": "Changed description"}, analysis_dir
                )
            self.assertEqual(target.read_text(encoding="utf-8"), "Original description")

    def test_saved_observation_membership_uses_actual_iteration(self) -> None:
        artifact = {"observation_spots": {
            "run-a:000000": "spot-1", "run-a:000001": "spot-2",
            "run-b:000000": "spot-2", "run-b:000001": "spot-1",
        }}
        first = first_iterations_from_observations(
            artifact, {"run-a": [2, 5], "run-b": [1, 9]}
        )
        self.assertEqual(first, {"spot-1": 2, "spot-2": 1})

    def test_flat_payload_retains_graph_and_fitness_values(self) -> None:
        fancy = {
            "flavor": "population_objective", "distance": "sinkhorn",
            "nodes": [
                {"id": "a", "x": -1, "y": 0, "z": 0, "quality": 3, "w_stop": 0, "w_leave": 1, "w_merged": 2},
                {"id": "b", "x": 1, "y": 0, "z": 0, "quality": 4, "w_stop": 1, "w_leave": 0, "w_merged": 0},
            ],
            "edges": [{"source": "a", "target": "b", "run_count": 1}],
            "metric_values": {"n_nodes": 2},
            "fitness_scale": {"normalization_volume": 10},
            "sidebar": {
                "layout": {"label": "Layout", "description": "Two-objective spot anchors are plotted directly."},
                "network": {"heading": "Spots and transitions", "weight_description": "old", "merged_description": "old"},
                "fitness_scaling": {"title": "Where the fitness height comes from", "description": "Height is hypervolume divided by a reference box."},
            },
        }
        artifact = {
            "flavor": "population_objective",
            "observation_spots": {"run-a:000000": "a", "run-a:000001": "b"},
            "network": {"nodes": [{"id": "a"}, {"id": "b"}]},
        }
        payload = flat_network_data(
            fancy, artifact, problem=SimpleBiobjectiveProblem(), run_dirs=[],
            iterations_by_run={"run-a": [0, 7]},
        )
        self.assertEqual(payload["schema"], "alice.obn_flat.v1")
        self.assertEqual([node["first_iteration"] for node in payload["nodes"]], [0, 7])
        self.assertEqual(payload["edges"], fancy["edges"])
        self.assertEqual(payload["nodes"][0]["quality"], 3)
        self.assertEqual(payload["time_color"]["maximum"], 7)
        self.assertEqual([node["contains_initial"] for node in payload["nodes"]], [True, False])
        # Each run's initial observation matters even with different iteration
        # origins; a graph-wide minimum would omit node a in this example.
        artifact["observation_spots"] = {
            "run-a:000000": "a", "run-a:000001": "b",
            "run-b:000000": "b", "run-b:000001": "a",
        }
        differing_starts = flat_network_data(
            fancy, artifact, problem=SimpleBiobjectiveProblem(), run_dirs=[],
            iterations_by_run={"run-a": [2, 5], "run-b": [1, 9]},
        )
        self.assertEqual(
            [node["contains_initial"] for node in differing_starts["nodes"]], [True, True]
        )
        self.assertTrue(all(node["contains_initial"] for node in
                            flat_comparison_view({
                                **differing_starts, "layout_mode": "set_distance_mds",
                                "threshold": .1, "statistics": {"runs": 2},
                                "base_plane": {"axis_labels": ["MDS 1", "MDS 2"]},
                            })["nodes"]))
        self.assertIn("black outline", payload["sidebar"]["network"]["weight_description"])

    def test_old_stn_trace_replay_recovers_first_selected_iteration(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory) / "run-a"
            run_dir.mkdir()
            steps = [
                {"iteration": 2, "current_solutions": [[0.2]]},
                {"iteration": 6, "current_solutions": [[0.8]]},
                {"iteration": 8, "current_solutions": [[0.2]]},
            ]
            (run_dir / "trace.jsonl").write_text("\n".join(json.dumps(step) for step in steps) + "\n")
            artifact = {
                "weight_vectors": [[.5, .5]],
                "ideal_point_comparable_objectives": [0, 0],
                "matcher": {"location_precision": .1},
                "network": {"nodes": [
                    {"id": "a", "location": [2]}, {"id": "b", "location": [8]},
                ]},
            }
            self.assertEqual(trace_iterations([run_dir]), {"run-a": [2, 6, 8]})
            self.assertEqual(
                first_iterations_from_stn_trace(
                    artifact, SimpleBiobjectiveProblem(), [run_dir]
                ),
                {"a": 2, "b": 6},
            )
            self.assertEqual(
                stn_trace_node_metadata(
                    artifact, SimpleBiobjectiveProblem(), [run_dir]
                )[1],
                {"a": 1},
            )

    def test_selector_and_template_exclude_3d_controls(self) -> None:
        selector = render_flat_selector("Test", [
            {"flavor": "population_genome", "flavor_label": "Population · genome", "distance": "sinkhorn", "html": "obn_flat/population_genome__sinkhorn.html"},
        ])
        self.assertIn('id="flavor"', selector)
        self.assertIn('id="distance"', selector)
        self.assertIn('alice.obn_flat.restore_font_scale', selector)
        self.assertIn('rememberedFontScale=value', selector)
        template = (Path(__file__).parents[1] / "src" / "analyzers" / "obn_flat_template.html").read_text()
        self.assertIn('id="color-mode"', template)
        self.assertIn('id="spot-size"', template)
        self.assertIn('id="line-size"', template)
        self.assertNotIn('id="base-plane"', template)
        self.assertNotIn('id="reset-camera"', template)
        self.assertNotIn('id="height-explanation"', template)
        self.assertIn('if(isSTN){const visits=Number(node.observation_count)', template)
        self.assertIn('if(!isSTN)group.append', template)
        self.assertIn('if(r.border>0)group.append', template)
        self.assertIn('if(a.node.id===b.node.id){', template)
        self.assertIn('if(length<start+end+4){', template)
        self.assertIn('class="plot-frame"', template)
        for axis_end in ("x-min", "x-max", "y-min", "y-max"):
            self.assertIn(f'id="{axis_end}"', template)
        self.assertIn('function axisNumber(value)', template)
        self.assertIn('DATA.layout_mode!=="objective_space_2d"', template)
        self.assertIn('node.objective_centroid?.[objectiveIndex]', template)
        self.assertIn('id="comparison-button"', template)
        self.assertIn('id="comparison-frame"', template)
        self.assertIn('fontScale:comparisonFontScale', template)
        self.assertIn('event.source!==comparisonFrame.contentWindow', template)
        self.assertIn('comparisonFrame.src="about:blank"', template)

    def test_comparison_bundle_keeps_only_rendering_data(self) -> None:
        payload = {
            "flavor": "population_genome", "distance": "sinkhorn",
            "layout_mode": "set_distance_mds", "threshold": .2,
            "statistics": {"runs": 2}, "fitness_scale": {"normalization_volume": 10},
            "time_color": {"minimum": 0, "maximum": 9},
            "base_plane": {"axis_labels": ["MDS 1", "MDS 2"]},
            "nodes": [{"id": "a", "x": 1, "y": 2, "quality": 3,
                       "w_merged": 1, "w_leave": 2, "w_stop": 0,
                       "first_iteration": 4, "representative_set": [[1, 2]]}],
            "edges": [{"source": "a", "target": "a", "run_count": 1,
                       "event_count": 3}],
        }
        compact = flat_comparison_view(payload)
        self.assertEqual(compact["nodes"][0]["first_iteration"], 4)
        self.assertNotIn("representative_set", compact["nodes"][0])
        self.assertNotIn("event_count", compact["edges"][0])
        comparison = (Path(__file__).parents[1] / "src" / "analyzers" /
                      "obn_flat_comparison_template.html").read_text()
        self.assertIn('width="4800" height="3600"', comparison)
        self.assertIn('canvas.toBlob(', comparison)
        self.assertIn('id="save-plain-png"', comparison)
        self.assertIn('id="preview-mode"', comparison)
        self.assertIn('id="font-scale"', comparison)
        for choice in ("1", "1.25", "1.5", "1.75", "2", "2.25", "2.5", "2.75", "3"):
            self.assertIn(f'<option value="{choice}">{choice}em</option>', comparison)
        self.assertIn('SETTINGS.fontScale-1', comparison)
        self.assertIn('font.replace(/(\\d+(?:\\.\\d+)?)px/g', comparison)
        self.assertIn('sessionStorage.setItem(FONT_SCALE_KEY', comparison)
        self.assertIn('window.parent.postMessage({type:"alice.obn_flat.comparison_font_scale",value}', comparison)
        self.assertIn('"(a) population/decision"', comparison)
        self.assertIn('"(d) archive/objective"', comparison)
        self.assertIn('function drawColorAxis(', comparison)
        self.assertIn('ctx.fillRect(x,frame.y,width,frame.h)', comparison)
        self.assertIn('const layout=plateGeometry(activeMode)', comparison)
        self.assertIn('if(mode==="annotated"){', comparison)
        self.assertIn('threshold D = ${axisNumber(Number(view.threshold))}', comparison)
        self.assertIn('annotated?205:155', comparison)


if __name__ == "__main__":
    unittest.main()
