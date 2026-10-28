"""Verify that the WeVisOne-VL inference runtime is bundled with the plugin.

Run from the plugin root (inside the ComfyUI python environment):

    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
if str(PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT))

from wevisone_comfy.runtime import ensure_package  # noqa: E402


class VendoredRuntimeTests(unittest.TestCase):
    def test_files_are_present(self):
        base = PLUGIN_ROOT / "wevisone_comfy" / "wevisone_vl"
        for name in (
            "__init__.py",
            "engine.py",
            "decoder.py",
            "mask_decoder.py",
            "msda.py",
            "feature_bridge.py",
            "config.py",
            "prompts.py",
            "LICENSE",
        ):
            self.assertTrue((base / name).is_file(), f"missing vendored file: {name}")

    def test_runtime_imports_from_plugin(self):
        package = ensure_package()
        self.assertTrue(hasattr(package, "WeVisOneVL"))
        self.assertTrue(hasattr(package, "build_prompt"))
        self.assertIn("wevisone_comfy", package.__name__)


if __name__ == "__main__":
    unittest.main()
