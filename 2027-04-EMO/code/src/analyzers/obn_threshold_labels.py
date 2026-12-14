"""Presentation-only mathematical annotations for the two OBN threshold rules."""
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def _annotation_block() -> str:
    script = Path(__file__).with_suffix(".js").read_text(encoding="utf-8")
    return ('<!-- OBN_THRESHOLD_LABELS_START -->\n'
            '<script data-obn-threshold-labels>\n' + script +
            '\n</script>\n<!-- OBN_THRESHOLD_LABELS_END -->')


def add_threshold_annotations(html: str) -> str:
    """Annotate displayed names without modifying saved rules or calculations.

    Native selects get a Unicode text equivalent; adjacent MathML renders the
    requested notation offline, without adding a JavaScript math dependency.
    """
    start, end = "<!-- OBN_THRESHOLD_LABELS_START -->", "<!-- OBN_THRESHOLD_LABELS_END -->"
    if start in html:
        index = html.index(start)
        html = html[:index] + html[html.index(end, index) + len(end):]
    return html.replace("</head>", _annotation_block() + "\n</head>", 1)
