"""Our own OOM must free ComfyUI's idle models and retry once.

The 2026-12-07 log showed WeVisOne mask decoding failing with
``Allocation on device`` while a Qwen-Image stack was still resident: ComfyUI
never got a chance to evict its own models because the plugin does not call
``load_models_gpu``.  These tests use a fake engine and a fake
``comfy.model_management`` (no weights, no allocation).
"""

from __future__ import annotations

import sys
import types
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
if str(PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT))

from wevisone_comfy import nodes, runtime  # noqa: E402
from wevisone_comfy.nodes import WeVisOneVLDetect  # noqa: E402

HEIGHT, WIDTH = 24, 32


class _PredictScript:
    """Engine that fails ``failures`` times, then succeeds."""

    def __init__(self, failures: int = 1, error: BaseException | None = None):
        self.failures = failures
        self.error = error
        self.calls = 0

    def predict(self, image, **kwargs):
        self.calls += 1
        if self.calls <= self.failures:
            raise self.error or torch.cuda.OutOfMemoryError(
                "Allocation on device 0 would exceed allowed memory"
            )
        return SimpleNamespace(response="None", masks=[])


class _FakeHandle:
    def __init__(self, engine):
        self.engine = engine

    @contextmanager
    def session(self):
        yield self.engine


def _fake_comfy():
    comfy = types.ModuleType("comfy")
    comfy.__path__ = []
    model_management = types.ModuleType("comfy.model_management")
    state = {"unloads": 0, "free_calls": 0}

    def free_memory(*args, **kwargs):
        state["free_calls"] += 1
        return []

    def unload_all_models():
        state["unloads"] += 1
        free_memory(1e30, torch.device("cuda:0"))

    model_management.free_memory = free_memory
    model_management.unload_all_models = unload_all_models
    model_management.soft_empty_cache = lambda *args, **kwargs: None
    model_management.get_free_memory = lambda *args, **kwargs: 1
    comfy.model_management = model_management
    return comfy, model_management, state


def _detect(engine):
    node = WeVisOneVLDetect()
    image = torch.zeros((1, HEIGHT, WIDTH, 3), dtype=torch.float32)
    with mock.patch.object(nodes, "_coerce_handle", lambda model: _FakeHandle(engine)):
        return node.detect(
            image,
            task="detection",
            prompt="图案",
            temperature=0.0,
            top_p=0.95,
            top_k=50,
            max_new_tokens=16,
            repetition_penalty=1.05,
        )


class OomRetryTests(unittest.TestCase):
    def setUp(self):
        self._original_backup = runtime._ORIGINAL_UNLOAD_ALL_MODELS

    def tearDown(self):
        runtime._ORIGINAL_UNLOAD_ALL_MODELS = self._original_backup

    def test_oom_frees_comfy_models_and_retries_once(self):
        engine = _PredictScript(failures=1)
        comfy, model_management, state = _fake_comfy()

        with mock.patch.dict(
            sys.modules, {"comfy": comfy, "comfy.model_management": model_management}
        ):
            self.assertTrue(runtime.install_comfy_unload_hook())
            result = _detect(engine)

        self.assertEqual(engine.calls, 2, "OOM 后应重试一次")
        self.assertEqual(state["unloads"], 1, "重试前必须先卸掉 ComfyUI 的模型")
        self.assertIsNotNone(result[3])
        self.assertTrue(torch.is_tensor(result[3]))

    def test_non_oom_error_is_not_retried(self):
        engine = _PredictScript(failures=1, error=RuntimeError("boom"))
        comfy, model_management, state = _fake_comfy()

        with mock.patch.dict(
            sys.modules, {"comfy": comfy, "comfy.model_management": model_management}
        ):
            self.assertTrue(runtime.install_comfy_unload_hook())
            with self.assertRaises(RuntimeError) as caught:
                _detect(engine)

        self.assertEqual(engine.calls, 1)
        self.assertEqual(state["unloads"], 0)
        self.assertIn("推理失败", str(caught.exception))

    def test_second_oom_is_reported(self):
        engine = _PredictScript(failures=2)
        comfy, model_management, state = _fake_comfy()

        with mock.patch.dict(
            sys.modules, {"comfy": comfy, "comfy.model_management": model_management}
        ):
            self.assertTrue(runtime.install_comfy_unload_hook())
            with self.assertRaises(RuntimeError):
                _detect(engine)

        self.assertEqual(engine.calls, 2, "只重试一次，不能无限循环")
        self.assertEqual(state["unloads"], 1)


if __name__ == "__main__":
    unittest.main()
