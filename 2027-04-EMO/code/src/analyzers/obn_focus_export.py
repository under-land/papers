"""Graph-only downloads for internal OBN popup views."""
from functools import lru_cache
import json
from runpy import run_path
from pathlib import Path


@lru_cache(maxsize=1)
def _focus_script():
    return Path(__file__).with_suffix(".js").read_text(encoding="utf-8")


def write_focus_export_assets(directory: Path) -> None:
    """Share bundled fonts and vector export libraries across an experiment's views."""
    directory.mkdir(parents=True, exist_ok=True)
    vendor = Path(__file__).with_name("vendor")
    for filename, license_file in (("jspdf-4.2.1.umd.min.js", "jspdf-LICENSE.txt"),
                                   ("svg2pdf-2.9.0.umd.min.js", "svg2pdf-LICENSE.txt"),
                                   ("opentype-2.0.0.min.js", "opentype-LICENSE.txt")):
        content = ("/*\n" + (vendor / license_file).read_text(encoding="utf-8") +
                   "\n*/\n" + (vendor / filename).read_text(encoding="utf-8"))
        path = directory / filename
        if not path.exists() or path.read_text(encoding="utf-8") != content:
            path.write_text(content, encoding="utf-8")

    directory_source = Path(__file__).parent
    font_css = run_path(str(directory_source / "obn_comparison.py"))["publication_font_css"]()
    assets = {
        "computer-modern.js": "window.ALICE_OBN_EXPORT_FONT_CSS=" + json.dumps(font_css) + ";\n",
        "obn_comparison_svg.js": (directory_source / "obn_comparison_svg.js").read_text(encoding="utf-8"),
    }
    for filename, content in assets.items():
        path = directory / filename
        if not path.exists() or path.read_text(encoding="utf-8") != content:
            path.write_text(content, encoding="utf-8")


def add_focus_exports(html: str, *, internal: bool = False,
                      asset_base: str = "../../obn_export_assets/") -> str:
    """Add popup controls; internal pages also handle graph-only downloads."""
    start, end = "<!-- OBN_FOCUS_EXPORT_START -->", "<!-- OBN_FOCUS_EXPORT_END -->"
    if start in html:
        index = html.index(start)
        tail = html[html.index(end, index) + len(end):]
        html = html[:index] + tail.removeprefix("\n")
    config = json.dumps({"internal": internal, "assetBase": asset_base}).replace("</", "<\\/")
    script = _focus_script().replace("__FOCUS_EXPORT_CONFIG__", config)
    block = start + '\n<script>\n' + script + '\n</script>\n' + end
    return html.replace("</body>", block + "\n</body>")
