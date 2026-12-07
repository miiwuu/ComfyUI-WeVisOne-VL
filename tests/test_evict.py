"""ComfyUI must be able to evict WeVisOne-VL when it runs short of VRAM.

``comfy.model_management.free_memory()`` is what ``load_models_gpu()`` calls
before loading another model.  The engine is invisible to it, so without a hook
a 9 GB WeVisOne model can make the next SDXL/Flux load OOM.  These tests use a
fake ``comfy.model_management`` module (no weights, no allocation).
"""

from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import torch

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
if str(PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT))

from wevisone_comfy import runtime  # noqa: E402

GB = 1024**3
DEVICE_0 = torch.device("cuda:0")
DEVICE_1 = torch.device("cuda:1")


class _FakeEngine:
    def __init__(self, device: torch.device = DEVICE_0):
        self.model = object()
        self.mask_decoder = object()
        self.device = device


def _register(engine, device: str = "cuda:0"):
    handle = runtime.ModelHandle.__new__(runtime.ModelHandle)
    handle.resolved_path = "dummy-model"
    handle.device = device
    handle.dtype = "bfloat16"
    handle.min_pixels = 16
    handle.max_pixels = 1024
    handle.attention = "sdpa"
    handle.keep_loaded = True
    handle.engine = engine
    handle.engine_generation = runtime._ENGINE_GENERATION
    runtime._ACTIVE_HANDLES[id(handle)] = handle
    runtime._ENGINE_CACHE[handle.key] = engine
    return handle


class _FakeComfy:
    """Minimal ``comfy.model_management`` double."""

    def __init__(self, free_bytes: int, freed_by_comfy: int = 0):
        self.free_bytes = free_bytes
        self.freed_by_comfy = freed_by_comfy
        self.free_calls = []
        self.unload_calls = 0

    def get_free_memory(self, device=None, torch_free_too=False):
        return self.free_bytes

    def free_memory(self, memory_required, device, *args, **kwargs):
        self.free_calls.append((memory_required, device))
        self.free_bytes += self.freed_by_comfy
        return ["comfy-model-unloaded"] if self.freed_by_comfy else []


def _install(fake: _FakeComfy):
    comfy = types.ModuleType("comfy")
    comfy.__path__ = []
    model_management = types.ModuleType("comfy.model_management")
    model_management.get_free_memory = fake.get_free_memory
    model_management.free_memory = fake.free_memory
    comfy.model_management = model_management
    patcher = mock.patch.dict(
        sys.modules, {"comfy": comfy, "comfy.model_management": model_management}
    )
    return patcher, model_management


class FreeMemoryHookTests(unittest.TestCase):
    def setUp(self):
        self._cache_backup = dict(runtime._ENGINE_CACHE)
        self._generation_backup = runtime._ENGINE_GENERATION
        runtime._ENGINE_CACHE.clear()

    def tearDown(self):
        runtime._ENGINE_CACHE.clear()
        runtime._ENGINE_CACHE.update(self._cache_backup)
        runtime._ENGINE_GENERATION = self._generation_backup

    def test_evicts_engine_when_comfyui_is_still_short(self):
        engine = _FakeEngine()
        handle = _register(engine)
        fake = _FakeComfy(free_bytes=1 * GB)

        patcher, model_management = _install(fake)
        with patcher:
            self.assertTrue(runtime.install_comfy_free_memory_hook())
            model_management.free_memory(5 * GB, DEVICE_0)

        self.assertEqual(fake.free_calls, [(5 * GB, DEVICE_0)], "必须调用 ComfyUI 原函数")
        self.assertIsNone(engine.model, "显存不够时必须卸载 WeVisOne-VL")
        self.assertIsNone(handle.engine)
        self.assertEqual(dict(runtime._ENGINE_CACHE), {})

    def test_keeps_engine_when_comfyui_freed_enough_room(self):
        engine = _FakeEngine()
        handle = _register(engine)
        fake = _FakeComfy(free_bytes=1 * GB, freed_by_comfy=10 * GB)

        patcher, model_management = _install(fake)
        with patcher:
            self.assertTrue(runtime.install_comfy_free_memory_hook())
            model_management.free_memory(5 * GB, DEVICE_0)

        self.assertIs(handle.engine, engine, "ComfyUI 自己的模型腾出空间后不应动我们")
        self.assertIsNotNone(engine.model)
        self.assertTrue(runtime._ENGINE_CACHE)

    def test_does_not_evict_when_engine_is_on_another_device(self):
        engine = _FakeEngine(device=DEVICE_0)
        _register(engine)
        fake = _FakeComfy(free_bytes=1 * GB)

        patcher, model_management = _install(fake)
        with patcher:
            self.assertTrue(runtime.install_comfy_free_memory_hook())
            model_management.free_memory(5 * GB, DEVICE_1)

        self.assertIsNotNone(engine.model, "cuda:1 缺显存不应卸载 cuda:0 的模型")

    def test_does_not_evict_during_our_own_inference(self):
        engine = _FakeEngine()
        handle = _register(engine)
        fake = _FakeComfy(free_bytes=1 * GB)

        patcher, model_management = _install(fake)
        with patcher:
            self.assertTrue(runtime.install_comfy_free_memory_hook())
            with runtime._self_inference():
                model_management.free_memory(5 * GB, DEVICE_0)

        self.assertIs(handle.engine, engine, "自己推理时不能被自己的钩子卸掉")
        self.assertIsNotNone(engine.model)

    def test_hook_is_installed_only_once(self):
        fake = _FakeComfy(free_bytes=1 * GB)
        patcher, _ = _install(fake)
        with patcher:
            self.assertTrue(runtime.install_comfy_free_memory_hook())
            self.assertFalse(runtime.install_comfy_free_memory_hook())


if __name__ == "__main__":
    unittest.main()
