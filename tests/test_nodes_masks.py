"""The main node must always return a real MASK tensor.

ComfyUI's ``Preview Mask`` node calls ``mask.reshape(...)`` directly, so a
``None`` output crashes with ``'NoneType' object has no attribute 'reshape'``.
These tests run the node against a fake engine (no model / VRAM required).
"""

from __future__ import annotations

import sys
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
if str(PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT))

from wevisone_comfy import nodes  # noqa: E402
from wevisone_comfy.nodes import WeVisOneVLDetect  # noqa: E402

HEIGHT, WIDTH = 24, 32


class _FakeEngine:
    """Minimal stand-in for ``wevisone_vl.engine.WeVisOneVL``."""

    def __init__(self, response: str, masks):
        self.response = response
        self.masks = masks
        self.calls = []

    def predict(self, image, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(response=self.response, masks=self.masks)


class _FakeHandle:
    def __init__(self, engine):
        self.engine = engine

    @contextmanager
    def session(self):
        yield self.engine


def _run_detect(task: str, response: str, masks, decode_masks: bool = True):
    engine = _FakeEngine(response, masks)
    handle = _FakeHandle(engine)
    image = torch.zeros((1, HEIGHT, WIDTH, 3), dtype=torch.float32)
    node = WeVisOneVLDetect()
    with mock.patch.object(nodes, "_coerce_handle", lambda model: handle):
        result = node.detect(
            image,
            task=task,
            prompt="图案",
            temperature=0.0,
            top_p=0.95,
            top_k=50,
            max_new_tokens=16,
            repetition_penalty=1.05,
            decode_masks=decode_masks,
        )
    return result, engine


class DetectMaskOutputTests(unittest.TestCase):
    @staticmethod
    def _assert_preview_mask_accepts(masks):
        """Mirror ComfyUI's ``UI.PreviewMask`` line that used to crash."""
        preview = (
            masks.reshape((-1, 1, masks.shape[-2], masks.shape[-1]))
            .movedim(1, -1)
            .expand(-1, -1, -1, 3)
        )
        return tuple(preview.shape)

    def test_detection_returns_blank_mask_instead_of_none(self):
        result, engine = _run_detect("detection", "None", [])

        masks = result[3]
        self.assertIsNotNone(masks, "MASK 输出不能是 None，否则 Preview Mask 会崩溃")
        self.assertTrue(torch.is_tensor(masks))
        self.assertEqual(tuple(masks.shape), (1, HEIGHT, WIDTH))
        self.assertEqual(float(masks.max()), 0.0)
        self.assertEqual(
            self._assert_preview_mask_accepts(masks), (1, HEIGHT, WIDTH, 3)
        )
        self.assertFalse(engine.calls[0]["decode_matting"])

    def test_segmentation_without_obj_tokens_returns_blank_mask(self):
        result, _ = _run_detect("segmentation", "None", [])

        masks = result[3]
        self.assertIsNotNone(masks)
        self.assertEqual(tuple(masks.shape), (1, HEIGHT, WIDTH))
        self.assertEqual(
            self._assert_preview_mask_accepts(masks), (1, HEIGHT, WIDTH, 3)
        )

    def test_decoded_masks_are_stacked(self):
        response = (
            "<ref>pattern</ref><box><10><10><80><80><OBJ>,<20><20><90><90><OBJ></box>"
        )
        first = np.ones((HEIGHT, WIDTH), dtype=np.float32)
        second = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
        result, engine = _run_detect("segmentation", response, [first, second])

        masks = result[3]
        self.assertEqual(tuple(masks.shape), (2, HEIGHT, WIDTH))
        self.assertEqual(float(masks[0].min()), 1.0)
        self.assertEqual(float(masks[1].max()), 0.0)
        self.assertEqual(
            self._assert_preview_mask_accepts(masks), (2, HEIGHT, WIDTH, 3)
        )
        self.assertTrue(engine.calls[0]["decode_matting"])


    def test_segmentation_with_decode_masks_off_returns_blank_mask(self):
        result, engine = _run_detect(
            "segmentation", "None", [], decode_masks=False
        )

        self.assertEqual(tuple(result[3].shape), (1, HEIGHT, WIDTH))
        self.assertFalse(engine.calls[0]["decode_matting"])

    def test_empty_image_batch_still_returns_tensor(self):
        engine = _FakeEngine("None", [])
        handle = _FakeHandle(engine)
        image = torch.zeros((0, HEIGHT, WIDTH, 3), dtype=torch.float32)
        node = WeVisOneVLDetect()
        with mock.patch.object(nodes, "_coerce_handle", lambda model: handle):
            result = node.detect(
                image,
                task="detection",
                prompt="图案",
                temperature=0.0,
                top_p=0.95,
                top_k=50,
                max_new_tokens=16,
                repetition_penalty=1.05,
            )

        self.assertEqual(tuple(result[3].shape), (1, HEIGHT, WIDTH))


if __name__ == "__main__":
    unittest.main()
