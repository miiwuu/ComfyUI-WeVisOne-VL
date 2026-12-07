"""Unloading must actually release the WeVisOne-VL engine's VRAM.

ComfyUI's ``Unload Models`` / ``Free model and node cache`` buttons end up in
``comfy.model_management.unload_all_models()``, which only knows the models
registered in ``current_loaded_models``.  The plugin loads the HF model itself,
so without a hook the 5-10 GB stay allocated.  These tests use fake engines
(no model weights, no GPU).
"""

from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path
from unittest import mock

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
if str(PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT))

from wevisone_comfy import runtime  # noqa: E402


class _FakeEngine:
    def __init__(self):
        self.model = object()
        self.mask_decoder = object()


def _fake_handle(engine, *, device="cpu", dtype="bfloat16", max_pixels=1024):
    handle = runtime.ModelHandle.__new__(runtime.ModelHandle)
    handle.resolved_path = "dummy-model"
    handle.device = device
    handle.dtype = dtype
    handle.min_pixels = 16
    handle.max_pixels = max_pixels
    handle.attention = "sdpa"
    handle.keep_loaded = True
    handle.engine = engine
    handle.engine_generation = runtime._ENGINE_GENERATION
    runtime._ACTIVE_HANDLES[id(handle)] = handle
    return handle


class UnloadTests(unittest.TestCase):
    def setUp(self):
        self._cache_backup = dict(runtime._ENGINE_CACHE)
        runtime._ENGINE_CACHE.clear()

    def tearDown(self):
        runtime._ENGINE_CACHE.clear()
        runtime._ENGINE_CACHE.update(self._cache_backup)

    def test_unload_all_releases_cached_engine(self):
        engine = _FakeEngine()
        handle = _fake_handle(engine)
        runtime._ENGINE_CACHE[handle.key] = engine

        runtime.unload_all()

        self.assertEqual(dict(runtime._ENGINE_CACHE), {})
        self.assertIsNone(engine.model, "engine.model 必须被释放，否则显存不会归还")
        self.assertIsNone(engine.mask_decoder)
        self.assertIsNone(handle.engine, "旧 handle 不能继续指向已释放的 engine")

    def test_stale_handle_reloads_instead_of_reusing_released_engine(self):
        old_engine = _FakeEngine()
        handle = _fake_handle(old_engine)
        runtime._ENGINE_CACHE[handle.key] = old_engine
        runtime.unload_all()

        new_engine = _FakeEngine()
        with mock.patch.object(runtime, "_create_engine", return_value=new_engine):
            loaded = handle.ensure_loaded()

        self.assertIs(loaded, new_engine)
        self.assertIs(handle.engine, new_engine)
        self.assertIs(runtime._ENGINE_CACHE[handle.key], new_engine)

    def test_config_change_releases_previous_engine(self):
        old_engine = _FakeEngine()
        old_handle = _fake_handle(old_engine, dtype="bfloat16")
        runtime._ENGINE_CACHE[old_handle.key] = old_engine

        new_handle = _fake_handle(None, dtype="float16")
        new_engine = _FakeEngine()
        with mock.patch.object(runtime, "_create_engine", return_value=new_engine):
            loaded = new_handle.ensure_loaded()

        self.assertIs(loaded, new_engine)
        self.assertIsNone(
            old_engine.model,
            "换配置时旧模型必须释放，否则两张 9GB 会同时占显存",
        )
        self.assertIsNone(old_handle.engine)
        self.assertNotIn(old_handle.key, runtime._ENGINE_CACHE)
        self.assertIs(runtime._ENGINE_CACHE[new_handle.key], new_engine)

    def test_unload_all_is_safe_when_nothing_is_loaded(self):
        runtime.unload_all()
        self.assertEqual(dict(runtime._ENGINE_CACHE), {})

    def test_comfy_unload_hook_releases_engine_and_calls_original(self):
        comfy = types.ModuleType("comfy")
        comfy.__path__ = []  # mark as package
        model_management = types.ModuleType("comfy.model_management")
        original_calls = []
        model_management.unload_all_models = lambda: original_calls.append("comfy")
        comfy.model_management = model_management

        engine = _FakeEngine()
        handle = _fake_handle(engine)
        runtime._ENGINE_CACHE[handle.key] = engine

        with mock.patch.dict(
            sys.modules, {"comfy": comfy, "comfy.model_management": model_management}
        ):
            self.assertTrue(runtime.install_comfy_unload_hook())
            self.assertFalse(
                runtime.install_comfy_unload_hook(), "钩子只能安装一次"
            )
            model_management.unload_all_models()

        self.assertEqual(original_calls, ["comfy"], "必须继续执行 ComfyUI 原有卸载")
        self.assertEqual(dict(runtime._ENGINE_CACHE), {})
        self.assertIsNone(engine.model)


if __name__ == "__main__":
    unittest.main()
