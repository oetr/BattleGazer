"""Offline browser builds: Marked 15.0.12 and DOMPurify 3.4.17.

DOMPurify: https://github.com/cure53/DOMPurify/releases/tag/3.4.17
License notices for both libraries are retained in assets/markdown.min.js.
"""

from pathlib import Path

MARKDOWN_LIBRARIES = (
    Path(__file__).resolve().parent / "assets" / "markdown.min.js"
).read_text(encoding="utf-8")

HIGHLIGHT_JS = (
    Path(__file__).resolve().parent / "assets" / "highlight.min.js"
).read_text(encoding="utf-8")
