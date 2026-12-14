"""Add optional instance-wide MDS coordinates to saved co-occurrence views.

The original coordinates and all population assets remain unchanged. Work one
instance at a time, including when the saved views use lazy script assets.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np

from src.storage import write_json
from .candidate_cooccurrence import candidate_mds, embedded


def read_script_payload(path: Path, prefix: str):
    text = path.read_text(encoding="utf-8")
    if not text.startswith(prefix):
        raise ValueError(f"Unexpected co-occurrence asset: {path.name}")
    return json.loads(text[len(prefix):].rstrip(";\n"))


def load_saved_view(index: Path):
    manifest = json.loads(index.read_text(encoding="utf-8"))
    if manifest.get("data_format") != "chunked":
        return manifest, manifest
    data = read_script_payload(index.parent / manifest["assets"][0],
                               "window.ALICE_COOCCURRENCE_DATA=")
    return manifest, data


def candidate_encodings(index: Path, data: dict) -> np.ndarray:
    binary = data["layout"]["individual_distance"] == "normalized_hamming"
    dtype = np.uint8 if binary else float
    vectors = np.empty((len(data["nodes"]), data["dimension"]), dtype=dtype)
    seen = np.zeros(len(vectors), dtype=bool)
    if "asset_files" in data:
        for key, relative in data["asset_files"].items():
            if not key.startswith("encodings-"):
                continue
            prefix = ("window.ALICE_COOCCURRENCE_ASSETS=window.ALICE_COOCCURRENCE_ASSETS||{};"
                      f"window.ALICE_COOCCURRENCE_ASSETS[{embedded(key)}]=")
            rows = read_script_payload(index.parent / relative, prefix)
            ids = [row[0] for row in rows]
            values = np.asarray([row[1] for row in rows])
            if (len(set(ids)) != len(ids) or any(i < 0 or i >= len(vectors) for i in ids)
                    or np.any(seen[ids]) or values.shape != (len(ids), data["dimension"])):
                raise ValueError("Invalid or repeated candidate encoding IDs.")
            if binary and not np.all(np.isin(values, [0, 1])):
                raise ValueError("Shared binary MDS requires binary encodings.")
            vectors[ids] = values
            seen[ids] = True
        if not np.all(seen):
            raise ValueError("Missing saved candidate encodings.")
    else:
        values = np.asarray([node["encoding"] for node in data["nodes"]])
        if binary and not np.all(np.isin(values, [0, 1])):
            raise ValueError("Shared binary MDS requires binary encodings.")
        vectors[:] = values
    if not np.all(np.isfinite(vectors)):
        raise ValueError("Shared MDS requires finite encodings.")
    return vectors


def shared_layouts(views: list[tuple[dict, np.ndarray]], *, max_landmarks=256, seed=0):
    """Fit to the sorted, deduplicated union, independent of algorithm order.

    Each input must represent the same problem instance and encoding. Native
    representations (for example two different QUBO transformations) must be
    grouped separately by the caller.
    """
    first = views[0][0]
    signature = (first["dimension"], first["layout"]["individual_distance"],
                 first["layout"].get("distance_bounds"))
    for data, vectors in views:
        if (data["dimension"], data["layout"]["individual_distance"],
                data["layout"].get("distance_bounds")) != signature:
            raise ValueError("Shared MDS requires the same dimension, metric and bounds.")
        if vectors.shape != (len(data["nodes"]), first["dimension"]):
            raise ValueError("Candidate encodings do not match the saved view.")
    binary = signature[1] == "normalized_hamming"
    if binary:
        problem = SimpleNamespace(variable_type="binary")
    elif signature[1] == "normalized_l1" and signature[2]:
        problem = SimpleNamespace(lower_bound=signature[2][0], upper_bound=signature[2][1])
    else:
        raise ValueError("Shared continuous MDS needs saved normalization bounds.")
    union, inverse = np.unique(np.concatenate([v for _, v in views]), axis=0, return_inverse=True)
    coordinates, layout = candidate_mds(union, problem, max_landmarks, seed,
                                        fast_binary_distances=True)
    layout["scope"] = "all_available_algorithms_runs_and_generations_of_this_instance"
    bounds = {"min_x": float(coordinates[:, 0].min()), "max_x": float(coordinates[:, 0].max()),
              "min_y": float(coordinates[:, 1].min()), "max_y": float(coordinates[:, 1].max())}
    identity = hashlib.sha256(union.tobytes() + embedded(layout).encode()).hexdigest()
    result, offset = [], 0
    for data, vectors in views:
        points = (data.get("true_solutions") or {}).get("points", [])
        solutions = []
        if points:
            # New overlays can provide native encodings for exact projection.
            # Older overlays lack them; never display their local coordinates
            # as though they belonged to the shared axes.
            if all("encoding" in point for point in points) and binary:
                from .candidate_projection import binary_mds_extension, project_binary_mds
                ids = layout["landmark_candidate_ids"]
                extension = binary_mds_extension(union[ids], coordinates[ids])
                solutions = project_binary_mds([p["encoding"] for p in points], union[ids], extension).tolist()
            else:
                solutions = None
        result.append({"id": identity, "layout": layout, "bounds": bounds,
                       "candidate_count": len(union), "algorithm_count": len(views),
                       "candidate_coordinates": coordinates[inverse[offset:offset + len(vectors)]].tolist(),
                       "satisfying_coordinates": solutions})
        offset += len(vectors)
    return result


def upgrade_view_html(html: str, template: str) -> str:
    """Install controls while retaining local defaults and extension scripts."""
    label = '<label for="shared-embedding"><input id="shared-embedding" type="checkbox"> Use shared embedding</label>'
    if 'id="shared-embedding"' not in html:
        html = html.replace('<h2>Projection</h2>', label + '\n<h2>Projection</h2>', 1)
    for name in ("visibleBounds", "candidateCoordinate", "solutionCoordinate"):
        pattern = rf"^function {name}\([^\n]+"
        replacement = re.search(pattern, template, re.MULTILINE).group(0)
        html, count = re.subn(pattern, lambda _: replacement, html, count=1, flags=re.MULTILINE)
        if count != 1:
            raise ValueError(f"Cannot upgrade saved {name} renderer.")
    # Older profile exporters drew every solution independently of the star
    # checkbox. Do not export coordinates belonging to a different embedding.
    for name in ("drawProfileCanvas", "profileSvg"):
        pattern = rf"^function {name}\([^\n]+"
        html = re.sub(pattern, lambda match: match.group(0).replace(
            "trueSolutions.length", "displayedTrueSolutions().length"), html, flags=re.MULTILINE)
    start, end = "// Shared embedding controls.", "// End shared embedding controls."
    block = template[template.index(start):template.index(end) + len(end)]
    if start in html:
        html = html[:html.index(start)] + block + html[html.index(end) + len(end):]
    else:
        html = html.replace("new ResizeObserver(resize)", block + "\nnew ResizeObserver(resize)", 1)
    return html


def save_shared_view(index: Path, manifest: dict, data: dict, shared: dict):
    template = Path(__file__).with_name("candidate_cooccurrence_template.html").read_text(encoding="utf-8")
    target = index.parent / data.get("html", "candidate_cooccurrence.html")
    html = upgrade_view_html(target.read_text(encoding="utf-8"), template)
    if manifest.get("data_format") == "chunked":
        key = "shared-embedding"
        payload = {k: shared[k] for k in ("candidate_coordinates", "satisfying_coordinates")}
        content = ("window.ALICE_COOCCURRENCE_ASSETS=window.ALICE_COOCCURRENCE_ASSETS||{};"
                   f"window.ALICE_COOCCURRENCE_ASSETS[{embedded(key)}]={embedded(payload)};\n")
        asset_dir = Path(manifest["assets"][0]).parent
        relative = (asset_dir / f"{key}-{hashlib.sha256(content.encode()).hexdigest()[:16]}.js").as_posix()
        (index.parent / relative).write_text(content, encoding="utf-8")
        previous_shared = data["asset_files"].get(key)
        data["asset_files"][key] = relative
        data["shared_embedding"] = {k: v for k, v in shared.items() if k not in payload}
        data["shared_embedding"]["asset"] = key
        bootstrap = "window.ALICE_COOCCURRENCE_DATA=" + embedded(data) + ";\n"
        base = (asset_dir / f"base-{hashlib.sha256(bootstrap.encode()).hexdigest()[:16]}.js").as_posix()
        (index.parent / base).write_text(bootstrap, encoding="utf-8")
        old_base = manifest["assets"][0]
        manifest["assets"] = [base, *[a for a in manifest["assets"][1:]
                                      if a != previous_shared], relative]
        html = html.replace(f'src="{old_base}"', f'src="{base}"', 1)
        write_json(index, manifest)
    else:
        data["shared_embedding"] = shared
        begin = html.index("const DATA=") + len("const DATA=")
        _, length = json.JSONDecoder().raw_decode(html[begin:])
        html = html[:begin] + embedded(data) + html[begin + length:]
        write_json(index, data)
    target.write_text(html, encoding="utf-8")


def add_shared_embeddings(study_dir: Path, settings: dict, *, max_landmarks=256, seed=0, progress=None):
    """Augment an existing explorer's relative views, without reading traces."""
    from urllib.parse import unquote, urlsplit
    for setting, group in settings.items():
        loaded = []
        for algorithm, item in group["algorithms"].items():
            target = (study_dir / "analysis" / unquote(urlsplit(item["url"]).path)).resolve()
            target.relative_to(study_dir.resolve())
            index = target.with_suffix(".json")
            manifest, data = load_saved_view(index)
            loaded.append((item, index, manifest, data, candidate_encodings(index, data)))
        shared = shared_layouts([(entry[3], entry[4]) for entry in loaded],
                                max_landmarks=max_landmarks, seed=seed)
        for (item, index, manifest, data, _), layout in zip(loaded, shared):
            save_shared_view(index, manifest, data, layout)
            item["shared_embedding"] = True
        if progress:
            progress(setting, shared[0]["candidate_count"], len(loaded))
