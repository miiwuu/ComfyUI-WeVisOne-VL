"""Unit tests for the response parser (no ComfyUI / model required).

Run from the plugin root:

    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from wevisone_comfy.parser import parse_response  # noqa: E402


class ParserTests(unittest.TestCase):
    def test_detection_boxes(self):
        text = (
            "<ref>pattern</ref><box><100><200><300><400>,<500><500><600><700></box>"
            "<|im_end|>"
        )
        result = parse_response(text, 1000, 1000)
        self.assertEqual(len(result.boxes), 2)
        self.assertEqual([box.to_list(rounded=True) for box in result.boxes], [
            [100, 200, 300, 400],
            [500, 500, 600, 700],
        ])
        self.assertEqual([box.label for box in result.boxes], ["pattern", "pattern"])
        self.assertEqual(result.count, 2)

    def test_non_square_pixels(self):
        text = "<ref>logo</ref><box><0><0><500><1000></box>"
        result = parse_response(text, 800, 400)
        box = result.boxes[0]
        self.assertEqual(box.to_list(rounded=True), [0, 0, 400, 400])

    def test_points(self):
        text = "<ref>dogs</ref><point><320><460>,<640><510></point>"
        result = parse_response(text, 1000, 1000)
        self.assertEqual(len(result.instances), 2)
        self.assertEqual(len(result.boxes), 0)
        self.assertEqual(result.instances[0].kind, "point")
        self.assertAlmostEqual(result.instances[0].point[0], 320.0)
        self.assertAlmostEqual(result.instances[1].point[1], 510.0)

    def test_masks_follow_obj_tokens(self):
        text = "<ref>person</ref><box><100><100><500><500><OBJ>,<600><100><900><400><OBJ></box>"
        masks = ["mask-a", "mask-b"]
        result = parse_response(text, 1000, 1000, masks=masks)
        self.assertEqual([instance.mask_index for instance in result.instances], [0, 1])

    def test_mask_fallback_without_obj(self):
        text = "<ref>cup</ref><box><100><100><500><500>,<600><100><900><400></box>"
        result = parse_response(text, 1000, 1000, masks=["only-mask"])
        self.assertEqual(result.instances[0].mask_index, 0)
        self.assertIsNone(result.instances[1].mask_index)

    def test_bare_boxes_without_ref(self):
        text = "```\n<box><10><20><30><40></box>\n```"
        result = parse_response(text, 100, 100)
        self.assertEqual(len(result.boxes), 1)
        self.assertEqual(result.boxes[0].to_list(rounded=True), [1, 2, 3, 4])

    def test_truncated_response(self):
        text = "<ref>a</ref><box><100><100><200><200>,<300><300><400><400>"
        result = parse_response(text, 1000, 1000)
        self.assertEqual(len(result.boxes), 2)

    def test_degenerate_box_dropped(self):
        text = "<ref>a</ref><box><500><500><500><900></box>"
        result = parse_response(text, 1000, 1000)
        self.assertEqual(result.boxes, [])
        self.assertEqual(result.instances, [])

    def test_none_answer(self):
        result = parse_response("None", 100, 100)
        self.assertEqual(result.boxes, [])
        self.assertEqual(result.instances, [])
        self.assertIsNone(result.count)

    def test_polygon(self):
        text = "<ref>shape</ref><polygon><100><100><400><100><250><400></polygon>"
        result = parse_response(text, 1000, 1000)
        self.assertEqual(len(result.instances), 1)
        instance = result.instances[0]
        self.assertEqual(instance.kind, "polygon")
        self.assertEqual(instance.bbox.to_list(rounded=True), [100, 100, 400, 400])
        self.assertEqual(len(instance.polygon), 6)

    def test_counting_answer(self):
        text = (
            "<ref>white chess pieces</ref><box><100><100><200><200></box>\n"
            "Total number: 1"
        )
        result = parse_response(text, 1000, 1000)
        self.assertEqual(result.count, 1)

    def test_batch_index_propagates(self):
        result = parse_response("<ref>a</ref><box><1><1><2><2></box>", 100, 100, batch_index=3)
        self.assertEqual(result.boxes[0].batch_index, 3)
        self.assertEqual(result.instances[0].batch_index, 3)

    def test_labels_with_commas_are_kept(self):
        text = "<ref>red, white pattern</ref><box><100><100><200><200></box>"
        result = parse_response(text, 1000, 1000)
        self.assertEqual(result.boxes[0].label, "red, white pattern")


if __name__ == "__main__":
    unittest.main()