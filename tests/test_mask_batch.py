"""Adaptive mask-decoding batches must shrink instead of OOM.

Measured on the real mask decoder at 900x1200: 1 mask peaks at ~1.8 GB, 4 masks
at ~5.5 GB, 8 masks at ~10.4 GB.  A fixed batch of 16 therefore OOMs whenever
the model emits more than a handful of ``<OBJ>`` masks.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
if str(PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT))

from wevisone_comfy.wevisone_vl.engine import _decode_masks_in_batches  # noqa: E402


def _mask():
    return np.zeros((2, 2), dtype=np.float32)


class AdaptiveMaskBatchTests(unittest.TestCase):
    def test_halves_batch_until_the_chunk_fits(self):
        attempts = []

        def run_batch(start, end):
            size = end - start
            attempts.append(size)
            if size > 2:
                raise torch.cuda.OutOfMemoryError("Allocation on device")
            return [_mask() for _ in range(size)]

        masks, batch_size = _decode_masks_in_batches(7, 16, run_batch)

        self.assertEqual(len(masks), 7)
        self.assertEqual(batch_size, 2, "最终批大小应降到能放下的 2")
        self.assertEqual(attempts[0], 7, "第一次仍按原批大小尝试")
        self.assertIn(4, attempts)
        self.assertIn(2, attempts)

    def test_falls_back_to_one_mask_at_a_time(self):
        calls = []

        def run_batch(start, end):
            size = end - start
            calls.append((start, end))
            if size > 1:
                raise torch.cuda.OutOfMemoryError("Allocation on device")
            return [_mask()]

        masks, batch_size = _decode_masks_in_batches(5, 16, run_batch)

        self.assertEqual(len(masks), 5)
        self.assertEqual(batch_size, 1)
        self.assertEqual(calls[-1], (4, 5))

    def test_reraises_when_a_single_mask_still_does_not_fit(self):
        def run_batch(start, end):
            raise torch.cuda.OutOfMemoryError("Allocation on device")

        with self.assertRaises(torch.cuda.OutOfMemoryError):
            _decode_masks_in_batches(3, 4, run_batch)

    def test_keeps_batch_when_nothing_fails(self):
        attempts = []

        def run_batch(start, end):
            attempts.append((start, end))
            return [_mask() for _ in range(end - start)]

        masks, batch_size = _decode_masks_in_batches(5, 4, run_batch)

        self.assertEqual(len(masks), 5)
        self.assertEqual(batch_size, 4)
        self.assertEqual(attempts, [(0, 4), (4, 5)])


if __name__ == "__main__":
    unittest.main()
