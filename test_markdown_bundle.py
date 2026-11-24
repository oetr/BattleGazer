"""The committed browser libraries must work offline and independently of cwd."""
from __future__ import annotations

import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class MarkdownBundleTests(unittest.TestCase):
    def test_pinned_asset_retains_existing_marked_and_official_purifier(self):
        root = Path(__file__).resolve().parent
        asset = (root / "assets" / "markdown.min.js").read_bytes()
        self.assertIn(b"marked v15.0.12", asset[:200])
        self.assertEqual(asset.count(b"/*! @license DOMPurify 3.4.17 |"), 1)
        # Reproducible combined asset: original Marked bytes followed by the
        # integrity-verified official DOMPurify browser build, with a separator.
        self.assertEqual(hashlib.sha256(asset).hexdigest(),
                         "c1882ee8df0854ebfe3446c04e4a40774831935c29ad785a2d14749014e222b3")
        self.assertNotIn(b"</script", asset.lower())
        loader = (root / "_markdown_bundle.py").read_text(encoding="utf-8")
        self.assertNotIn("import base64", loader)
        self.assertNotIn("import lzma", loader)

    def test_imports_and_reload_from_another_working_directory(self):
        root = Path(__file__).resolve().parent
        script = f"""
import importlib
from pathlib import Path
import sys
sys.path.insert(0, {str(root)!r})
for name in ('_markdown_bundle', '_conversation_frontend', 'conversation_window'):
    module = importlib.import_module(name)
    importlib.reload(module)
import _markdown_bundle as bundle
from _conversation_frontend import conversation_html
from conversation_window import HTML
assert bundle.MARKDOWN_LIBRARIES == (Path({str(root)!r}) / 'assets' / 'markdown.min.js').read_text(encoding='utf-8')
assert bundle.HIGHLIGHT_JS == (Path({str(root)!r}) / 'assets' / 'highlight.min.js').read_text(encoding='utf-8')
assert HTML == conversation_html()
assert 'DOMPurify 3.4.17' in HTML
assert 'marked v15.0.12' in HTML
for placeholder in ('@@STYLES@@', '@@QT_WEBCHANNEL_JS@@', '@@MARKDOWN_LIBRARIES@@', '@@HIGHLIGHT_JS@@', '@@SCRIPT@@'):
    assert placeholder not in HTML
"""
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run([sys.executable, "-c", script], cwd=directory,
                                    capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
