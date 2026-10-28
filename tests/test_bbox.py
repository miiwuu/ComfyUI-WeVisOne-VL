"""Unit tests for bbox geometry helpers.

Run from the plugin root:

    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from wevisone_comfy.bbox import (  # noqa: E402
    BBox,
    expand_and_clip,
    select_boxes,
    union_xyxy,
)


class BBoxTests(unittest.TestCase):
    def test_expand_and_clip(self):
        box = BBox(100, 100, 200, 200)
        self.assertEqual(
            expand_and_clip(box, left=10, right=20, top=5, bottom=15, width=1000, height=1000),
            (90, 95, 220, 215),
        )

    def test_expand_clips_to_image(self):
        box = BBox(5, 5, 95, 95)
        self.assertEqual(
            expand_and_clip(box, left=50, right=50, top=50, bottom=50, width=100, height=100),
            (0, 0, 100, 100),
        )

    def test_negative_expand_shrinks(self):
        box = BBox(100, 100, 200, 200)
        self.assertEqual(
            expand_and_clip(box, left=-10, right=-10, top=-10, bottom=-10, width=1000, height=1000),
            (110, 110, 190, 190),
        )

    def test_never_empty(self):
        box = BBox(10, 10, 20, 20)
        x1, y1, x2, y2 = expand_and_clip(
            box, left=100, right=100, top=100, bottom=100, width=100, height=100
        )
        self.assertGreater(x2, x1)
        self.assertGreater(y2, y1)

    def test_union(self):
        boxes = [BBox(10, 20, 30, 40), BBox(50, 5, 60, 15)]
        self.assertEqual(union_xyxy(boxes), (10, 5, 60, 40))

    def test_scaled_to(self):
        box = BBox(10, 20, 30, 40, image_width=100, image_height=100)
        scaled = box.scaled_to(200, 300)
        self.assertEqual(scaled.xyxy, (20, 60, 60, 120))
        self.assertEqual((scaled.image_width, scaled.image_height), (200, 300))

    def test_select_modes(self):
        small = BBox(0, 0, 10, 10)
        large = BBox(0, 0, 100, 100)
        self.assertEqual(select_boxes([small, large], "union_all"), [small, large])
        self.assertEqual(select_boxes([small, large], "largest"), [large])
        self.assertEqual(select_boxes([small, large], "first"), [small])

    def test_clipped(self):
        box = BBox(-10, -10, 150, 50, image_width=100, image_height=100)
        clipped = box.clipped(100, 100)
        self.assertEqual(clipped.xyxy, (0, 0, 100, 50))
        self.assertEqual((clipped.image_width, clipped.image_height), (100, 100))


if __name__ == "__main__":
    unittest.main()