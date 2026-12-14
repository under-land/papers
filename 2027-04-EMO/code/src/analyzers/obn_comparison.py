"""Self-contained typography for the publication OBN comparison figure."""
from base64 import b64encode
from functools import lru_cache
from pathlib import Path
from runpy import run_path


@lru_cache(maxsize=1)
def publication_font_css() -> str:
    """Licensed regular/bold fonts shared by comparison and internal figures."""
    directory = Path(__file__).parent
    fonts = directory / "fonts" / "computer-modern"
    rules = ["/*\n" + (fonts / "OFL.txt").read_text(encoding="utf-8") + "\n*/"]
    for weight, filename in ((400, "cmunrm.otf"), (700, "cmunbx.otf")):
        encoded = b64encode((fonts / filename).read_bytes()).decode("ascii")
        rules.append(
            '@font-face{font-family:"Computer Modern";font-style:normal;'
            f'font-weight:{weight};font-display:block;'
            f'src:url("data:font/otf;base64,{encoded}") format("opentype");}}'
        )
    return "\n".join(rules)


@lru_cache(maxsize=1)
def load_comparison_template() -> str:
    """Embed regular and bold Computer Modern so offline PNGs use real fonts.

    Include the redistribution notice in
    each self-contained HTML document along with the unmodified font files.
    """
    directory = Path(__file__).parent
    # Keep this loader usable through runpy, without importing the analyzer
    # package and its scientific dependencies during presentation-only updates.
    add_threshold_annotations = run_path(str(directory / "obn_threshold_labels.py"))["add_threshold_annotations"]
    template = (directory / "obn_flat_comparison_template.html").read_text(encoding="utf-8")
    vector_script = (directory / "obn_comparison_svg.js").read_text(encoding="utf-8")
    libraries = []
    for filename, license_file in (("jspdf-4.2.1.umd.min.js", "jspdf-LICENSE.txt"),
                                   ("svg2pdf-2.9.0.umd.min.js", "svg2pdf-LICENSE.txt"),
                                   ("opentype-2.0.0.min.js", "opentype-LICENSE.txt")):
        source = (directory / "vendor" / filename).read_text(encoding="utf-8").replace("</script", "<\\/script")
        license_text = (directory / "vendor" / license_file).read_text(encoding="utf-8")
        libraries.append("<script>/*\n" + license_text + "\n*/\n" + source + "\n</script>")
    return add_threshold_annotations(template.replace("__COMPARISON_FONT_CSS__", publication_font_css())
            .replace("__COMPARISON_VECTOR_SCRIPT__", vector_script)
            .replace("__COMPARISON_PDF_LIBRARIES__", "\n".join(libraries)))
