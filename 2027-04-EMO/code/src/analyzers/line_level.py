from __future__ import annotations

from dataclasses import dataclass, field
from html import escape
import json
from pathlib import Path

from src.experiment import JsonDict, to_jsonable


@dataclass
class LineAnalyzer:
    name: str
    level: str = "line"

    def analyze_line(self, line_dir: Path, experiment_dirs: list[Path]) -> None:
        raise NotImplementedError

    def to_json(self) -> JsonDict:
        return to_jsonable({
            "class": f"{type(self).__module__}.{type(self).__qualname__}",
            "name": self.name,
            "level": self.level,
        })


@dataclass
class FancyLineAnalyzer(LineAnalyzer):
    """Build a line-local selector over child fancy OBN reports."""

    name: str = "obn_fancy"
    output_filename: str = "obn_fancy.html"
    algorithm_labels: dict[str, str] = field(default_factory=dict)

    def analyze_line(self, line_dir: Path, experiment_dirs: list[Path]) -> None:
        reports = {}
        for experiment_dir in sorted(experiment_dirs):
            report = experiment_dir / "analysis" / "obn_fancy.html"
            if report.is_file():
                reports[experiment_dir.name] = {
                    "label": self.algorithm_labels.get(experiment_dir.name, experiment_dir.name),
                    "url": f"../{experiment_dir.name}/analysis/obn_fancy.html",
                }
        if not reports:
            return
        choices = "".join(
            '<label><input type="radio" name="algorithm" '
            f'value="{escape(name)}"{" checked" if index == 0 else ""}>'
            f'{escape(item["label"])}</label>'
            for index, (name, item) in enumerate(reports.items())
        )
        data = json.dumps(reports, separators=(",", ":")).replace("</", "<\\/")
        html = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>__TITLE__ · fancy OBN</title>
<style>:root{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;color:#172840;background:#edf3fa}*{box-sizing:border-box}body{margin:0}.toolbar{display:flex;align-items:center;gap:18px;flex-wrap:wrap;padding:14px 20px;background:white;border-bottom:1px solid #cbd9e9}h1{font-size:20px;margin:0}.choices{display:flex;flex-wrap:wrap}.choices label{padding:8px 12px;border:1px solid #9db2ca;cursor:pointer}.choices input{position:absolute;opacity:0}.choices label:has(input:checked){background:#1e5a9c;color:white}a{margin-left:auto;color:#195b99}iframe{display:block;border:0;width:100%;height:calc(100vh - 72px);min-height:650px;background:white}</style></head><body>
<div class="toolbar"><h1>__TITLE__</h1><div class="choices">__CHOICES__</div><a id="open" target="_blank" rel="noopener">Open report ↗</a></div>
<iframe id="report" title="Fancy OBN report"></iframe><script>"use strict";const reports=__REPORTS__,frame=document.getElementById("report"),link=document.getElementById("open");function show(){const key=document.querySelector('input[name="algorithm"]:checked').value,item=reports[key];frame.src=item.url;frame.title=`${item.label} fancy OBN`;link.href=item.url}document.querySelectorAll('input[name="algorithm"]').forEach(x=>x.addEventListener("change",show));show();</script></body></html>"""
        analysis_dir = line_dir / "analysis"
        analysis_dir.mkdir(parents=True, exist_ok=True)
        (analysis_dir / self.output_filename).write_text(
            html.replace("__TITLE__", escape(line_dir.name))
            .replace("__CHOICES__", choices)
            .replace("__REPORTS__", data),
            encoding="utf-8",
        )

    def to_json(self) -> JsonDict:
        data = super().to_json()
        data.update({
            "output_filename": self.output_filename,
            "algorithm_labels": self.algorithm_labels,
        })
        return data
