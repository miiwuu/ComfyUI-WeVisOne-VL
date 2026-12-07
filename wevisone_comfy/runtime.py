"""Model loading / caching for the WeVisOne-VL ComfyUI nodes.

The model is large (~10 GB for the 4B checkpoint), so the engine is cached and
reused between node executions.  Two options control memory behaviour:

* ``keep_loaded`` -- keep the model resident after a run (fast, but it keeps the
  VRAM occupied for the rest of the ComfyUI session),
* ``unload_other_models`` -- ask ComfyUI to release its own models right before
  loading WeVisOne-VL (avoids an out-of-memory error in mixed workflows).
"""

from __future__ import annotations

import gc
import threading
import time
import weakref
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Tuple

from . import config as plugin_config

_INFER_LOCK = threading.RLock()
_ENGINE_CACHE: Dict[Tuple[Any, ...], Any] = {}
# Bumped whenever the cache is cleared; handles holding an older engine reload.
_ENGINE_GENERATION = 0
_PACKAGE: Any = None
# ``comfy.model_management.unload_all_models`` before our hook wrapped it.
_ORIGINAL_UNLOAD_ALL_MODELS: Any = None
# >0 while one of our engines is executing (set per thread).
_INFERENCE_LOCAL = threading.local()


@contextmanager
def _self_inference() -> Iterator[None]:
    """Mark that our own engine is in use so eviction hooks back off."""
    depth = getattr(_INFERENCE_LOCAL, "depth", 0)
    _INFERENCE_LOCAL.depth = depth + 1
    try:
        yield
    finally:
        _INFERENCE_LOCAL.depth = depth


def _inference_active() -> bool:
    return getattr(_INFERENCE_LOCAL, "depth", 0) > 0


# --------------------------------------------------------------------------- #
# python package / dependencies
# --------------------------------------------------------------------------- #
def ensure_package() -> Any:
    """Import the WeVisOne-VL runtime bundled inside this plugin."""
    global _PACKAGE
    with _INFER_LOCK:
        if _PACKAGE is not None:
            return _PACKAGE

        try:
            from . import wevisone_vl as package
        except Exception as exc:
            raise RuntimeError(
                "[WeVisOne-VL] 无法导入内置推理模块。请确认已在 ComfyUI 的 python 环境执行：\n"
                "  pip install -r requirements.txt\n"
                f"原始错误：{exc}"
            ) from exc

        _check_dependencies()
        _PACKAGE = package
        print(f"[WeVisOne-VL] 内置推理模块: {getattr(package, '__file__', package)}")
        return package


def _check_dependencies() -> None:
    import torch  # noqa: F401  (ComfyUI always ships torch)

    try:
        import transformers
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "[WeVisOne-VL] 缺少 transformers，请在 ComfyUI 的 python 环境里安装 transformers>=4.57.0"
        ) from exc

    version = str(getattr(transformers, "__version__", "0"))
    parts = version.split(".")
    try:
        major, minor = int(parts[0]), int(parts[1])
    except (IndexError, ValueError):
        return
    if major < 4 or (major == 4 and minor < 57):
        raise RuntimeError(
            f"[WeVisOne-VL] 需要 transformers>=4.57.0（Qwen3-VL），当前为 {version}。\n"
            "请在 ComfyUI 的 python 环境里升级：pip install -U \"transformers>=4.57.0\""
        )


# --------------------------------------------------------------------------- #
# device helpers
# --------------------------------------------------------------------------- #
def resolve_device(device: str) -> str:
    device = (device or "auto").strip()
    if device == "auto":
        try:
            import comfy.model_management as model_management  # type: ignore

            torch_device = model_management.get_torch_device()
            if torch_device is not None and getattr(torch_device, "type", "cpu") != "cpu":
                return str(torch_device)
        except Exception:
            pass
        return "auto"
    return device


def _soft_empty_cache() -> None:
    try:
        import comfy.model_management as model_management  # type: ignore

        model_management.soft_empty_cache()
        return
    except Exception:
        pass
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def free_comfy_models() -> None:
    """Release models that ComfyUI currently keeps in VRAM.

    Uses the *original* ``unload_all_models`` so freeing ComfyUI's models never
    unloads our own engine (important when called during our inference).
    """
    try:
        import comfy.model_management as model_management  # type: ignore

        unload = _ORIGINAL_UNLOAD_ALL_MODELS or getattr(
            model_management, "unload_all_models", None
        )
        if not callable(unload):
            return
        unload()
        model_management.soft_empty_cache()
        print("[WeVisOne-VL] 已卸载 ComfyUI 正在占用的模型，释放显存。")
    except Exception as exc:
        print(f"[WeVisOne-VL] 卸载 ComfyUI 模型失败（忽略）：{exc}")


def _vram_report() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / 1024**3
            reserved = torch.cuda.memory_reserved() / 1024**3
            return f"VRAM allocated={allocated:.2f}GB reserved={reserved:.2f}GB"
    except Exception:
        pass
    return ""


# --------------------------------------------------------------------------- #
# handle
# --------------------------------------------------------------------------- #
@dataclass
class ModelHandle:
    """Small object passed between the loader and the inference nodes."""

    model_name: str = ""
    model_path: str = ""
    auto_download: bool = True
    device: str = "auto"
    dtype: str = "bfloat16"
    min_pixels: int = 16 * 32 * 32
    max_pixels: int = 2025 * 32 * 32
    attention: str = "sdpa"
    keep_loaded: bool = True
    unload_other_models: bool = False
    resolved_path: str = field(init=False, default="")
    engine: Any = field(init=False, default=None, repr=False)
    engine_generation: int = field(init=False, default=-1, repr=False)

    def __post_init__(self) -> None:
        self.model_name = plugin_config.normalize_model_name(self.model_name)
        self.dtype = (self.dtype or "bfloat16").strip()
        self.attention = (self.attention or "sdpa").strip()
        self.device = (self.device or "auto").strip()
        self.min_pixels = int(self.min_pixels)
        self.max_pixels = int(self.max_pixels)
        if self.min_pixels > self.max_pixels:
            self.min_pixels, self.max_pixels = self.max_pixels, self.min_pixels
        self.resolved_path = plugin_config.resolve_model_path(
            self.model_path,
            model_name=self.model_name,
            auto_download=bool(self.auto_download),
        )
        _ACTIVE_HANDLES[id(self)] = self

    # ------------------------------------------------------------------ cache
    @property
    def key(self) -> Tuple[Any, ...]:
        return (
            self.resolved_path,
            self.device,
            self.dtype,
            self.min_pixels,
            self.max_pixels,
            self.attention,
        )

    def ensure_loaded(self) -> Any:
        with _INFER_LOCK:
            if (
                self.engine is not None
                and self.engine_generation == _ENGINE_GENERATION
            ):
                return self.engine
            if self.engine is not None:
                # ``unload_all()`` released this engine; never reuse it.
                self.engine = None

            cached = _ENGINE_CACHE.get(self.key)
            if cached is not None:
                self.engine = cached
                self.engine_generation = _ENGINE_GENERATION
                return cached

            # Only one copy of this large model is kept in memory.  Dropping
            # the cache entry alone is not enough: the previous handle may still
            # reference the engine, so invalidate those handles and release it.
            stale = []
            for other_key in list(_ENGINE_CACHE.keys()):
                if other_key != self.key:
                    stale.append(_ENGINE_CACHE.pop(other_key, None))
            if stale:
                for handle in list(_ACTIVE_HANDLES.values()):
                    if handle.engine is not None and any(
                        handle.engine is engine for engine in stale
                    ):
                        handle.engine = None
                        handle.engine_generation = -1
                released = sum(
                    1 for engine in stale if _release_engine(engine)
                )
                stale.clear()
                gc.collect()
                if released:
                    print(
                        f"[WeVisOne-VL] 配置已变更，释放旧的 WeVisOne-VL 模型"
                        f"（{released} 个）。"
                    )

            self.engine = _create_engine(self)
            self.engine_generation = _ENGINE_GENERATION
            if self.keep_loaded:
                _ENGINE_CACHE[self.key] = self.engine
            return self.engine

    def warmup(self) -> None:
        """Load the model now so configuration errors show up in the loader."""
        with self.session():
            pass

    @contextmanager
    def session(self) -> Iterator[Any]:
        """Run inference while holding the global model lock."""
        with _INFER_LOCK:
            engine = self.ensure_loaded()
            with _self_inference():
                try:
                    yield engine
                finally:
                    if not self.keep_loaded:
                        self.release()

    def release(self) -> None:
        with _INFER_LOCK:
            _drop_cached_locked(self.key)
            if self.engine is not None:
                self.engine = None
        gc.collect()
        _soft_empty_cache()

    def __repr__(self) -> str:  # pragma: no cover - display only
        return (
            f"ModelHandle(name={self.model_name!r}, path={self.resolved_path!r}, "
            f"device={self.device!r}, dtype={self.dtype!r}, "
            f"keep_loaded={self.keep_loaded})"
        )


# Weak references so cached ComfyUI node outputs do not keep handles alive.
_ACTIVE_HANDLES: "weakref.WeakValueDictionary[int, ModelHandle]" = (
    weakref.WeakValueDictionary()
)


def _drop_cached_locked(key: Tuple[Any, ...]) -> None:
    if key in _ENGINE_CACHE:
        _ENGINE_CACHE.pop(key, None)
        gc.collect()


def _release_engine(engine: Any) -> bool:
    """Drop the GPU-owning modules of ``engine`` so their VRAM is returned.

    The engines are plain HuggingFace transformer models, not ComfyUI
    ``ModelPatcher`` objects, so ComfyUI cannot free them on its own.  Dropping
    the last reference plus ``torch.cuda.empty_cache()`` (in
    :func:`_soft_empty_cache`) is what actually returns the memory.
    """
    if engine is None:
        return False

    released = False
    for attribute in ("mask_decoder", "model"):
        try:
            module = getattr(engine, attribute, None)
        except Exception:  # pragma: no cover - defensive
            module = None
        if module is None:
            continue
        try:
            setattr(engine, attribute, None)
            released = True
        except Exception:  # pragma: no cover - defensive
            pass

    # The vLLM backend (not used by the ComfyUI nodes) owns its GPU memory.
    vllm = getattr(engine, "vllm", None)
    if vllm is not None:
        for name in ("shutdown", "close"):
            method = getattr(vllm, name, None)
            if callable(method):
                try:
                    method()
                except Exception:  # pragma: no cover - defensive
                    pass
                break
        try:
            setattr(engine, "vllm", None)
            released = True
        except Exception:  # pragma: no cover - defensive
            pass
    return released


def unload_all() -> None:
    """Release every cached engine, including its VRAM.

    ComfyUI's *Unload Models* / *Free model and node cache* buttons call
    ``comfy.model_management.unload_all_models()``; :func:`install_comfy_unload_hook`
    routes that through this function.
    """
    global _ENGINE_GENERATION
    with _INFER_LOCK:
        _ENGINE_GENERATION += 1
        engines = list(_ENGINE_CACHE.values())
        _ENGINE_CACHE.clear()
        for handle in list(_ACTIVE_HANDLES.values()):
            if handle.engine is not None:
                engines.append(handle.engine)
                handle.engine = None
                handle.engine_generation = -1

    released = 0
    seen = set()
    for engine in engines:
        if engine is None or id(engine) in seen:
            continue
        seen.add(id(engine))
        if _release_engine(engine):
            released += 1

    gc.collect()
    _soft_empty_cache()
    if released:
        print(
            f"[WeVisOne-VL] 已卸载 WeVisOne-VL 模型（{released} 个），释放显存。"
            f"{_vram_report()}"
        )


def install_comfy_unload_hook() -> bool:
    """Let ComfyUI's unload buttons release the WeVisOne-VL engine too.

    Returns ``True`` when the hook was installed by this call.
    """
    global _ORIGINAL_UNLOAD_ALL_MODELS
    try:
        import comfy.model_management as model_management  # type: ignore
    except Exception:
        return False

    if getattr(model_management, "_wevisone_unload_hook", False):
        return False
    original = getattr(model_management, "unload_all_models", None)
    if not callable(original):
        return False

    def unload_all_models(*args, **kwargs):
        try:
            unload_all()
        except Exception as exc:  # pragma: no cover - defensive
            print(f"[WeVisOne-VL] 释放自身显存失败（忽略）：{exc}")
        return original(*args, **kwargs)

    try:
        model_management.unload_all_models = unload_all_models
        model_management._wevisone_unload_hook = True
        _ORIGINAL_UNLOAD_ALL_MODELS = original
    except Exception:  # pragma: no cover - defensive
        return False
    return True


def _engine_on_device(engine: Any, device: Any) -> bool:
    """Whether ``engine`` lives on the same accelerator as ``device``."""
    engine_device = getattr(engine, "device", None)
    if engine_device is None or device is None:
        return False
    try:
        import torch

        engine_device = torch.device(engine_device)
        device = torch.device(device)
    except Exception:  # pragma: no cover - defensive
        return False
    if engine_device.type != device.type:
        return False
    if device.index is None or engine_device.index is None:
        return True
    return engine_device.index == device.index


def _should_evict_for(device: Any, memory_required: Any) -> bool:
    """True when ComfyUI still cannot satisfy ``memory_required`` on ``device``."""
    if device is None or memory_required is None:
        return False
    try:
        required = float(memory_required)
    except (TypeError, ValueError):
        return False
    if required <= 0:
        return False
    if _inference_active():
        # We are already running; evicting ourselves mid-inference would crash.
        return False
    try:
        import torch

        if torch.device(device).type == "cpu":
            return False
    except Exception:  # pragma: no cover - defensive
        return False

    with _INFER_LOCK:
        engines = list(_ENGINE_CACHE.values())
    if not any(_engine_on_device(engine, device) for engine in engines):
        return False

    try:
        import comfy.model_management as model_management  # type: ignore

        return required > model_management.get_free_memory(device)
    except Exception:  # pragma: no cover - defensive
        return False


def install_comfy_free_memory_hook() -> bool:
    """Allow ComfyUI to evict WeVisOne-VL before another model OOMs.

    ``load_models_gpu()`` calls ``comfy.model_management.free_memory()`` before
    loading a model.  ComfyUI first unloads its own cached models; if that is
    still not enough, this hook releases the WeVisOne-VL engine so the new model
    fits.  The handle reloads the engine transparently on its next run.

    Returns ``True`` when the hook was installed by this call.
    """
    try:
        import comfy.model_management as model_management  # type: ignore
    except Exception:
        return False

    if getattr(model_management, "_wevisone_free_hook", False):
        return False
    original = getattr(model_management, "free_memory", None)
    if not callable(original):
        return False

    def free_memory(memory_required, device, *args, **kwargs):
        result = original(memory_required, device, *args, **kwargs)
        try:
            if _should_evict_for(device, memory_required):
                try:
                    free_gb = model_management.get_free_memory(device) / 1024**3
                    free_text = f"{free_gb:.2f}GB"
                except Exception:  # pragma: no cover - defensive
                    free_text = "未知"
                print(
                    "[WeVisOne-VL] ComfyUI 需要更多显存"
                    f"（需要 {float(memory_required) / 1024**3:.2f}GB，可用 {free_text}），"
                    "自动卸载 WeVisOne-VL，下次运行会自动重新加载。"
                )
                unload_all()
        except Exception as exc:  # pragma: no cover - defensive
            print(f"[WeVisOne-VL] 自动释放显存失败（忽略）：{exc}")
        return result

    try:
        model_management.free_memory = free_memory
        model_management._wevisone_free_hook = True
    except Exception:  # pragma: no cover - defensive
        return False
    return True


def _create_engine(handle: ModelHandle) -> Any:
    package = ensure_package()

    if handle.unload_other_models:
        free_comfy_models()

    device = resolve_device(handle.device)
    if device.startswith("cuda"):
        try:
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError(
                    "[WeVisOne-VL] 选择了 CUDA 设备，但当前 torch 无法使用 CUDA。"
                )
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("[WeVisOne-VL] 未安装 torch。") from exc

    print(
        "[WeVisOne-VL] 正在加载模型：\n"
        f"  model     = {handle.model_name}\n"
        f"  path      = {handle.resolved_path}\n"
        f"  device    = {device} (requested {handle.device})\n"
        f"  dtype     = {handle.dtype}\n"
        f"  pixels    = {handle.min_pixels} .. {handle.max_pixels}\n"
        f"  attention = {handle.attention}"
    )
    started = time.perf_counter()
    try:
        engine = package.WeVisOneVL(
            handle.resolved_path,
            backend="transformers",
            device=device,
            dtype=handle.dtype,
            min_pixels=handle.min_pixels,
            max_pixels=handle.max_pixels,
            attention_implementation=handle.attention,
        )
    except Exception as exc:
        raise RuntimeError(f"[WeVisOne-VL] 模型加载失败：{exc}") from exc

    elapsed = time.perf_counter() - started
    print(f"[WeVisOne-VL] 模型加载完成，用时 {elapsed:.1f}s。{_vram_report()}")
    return engine


def describe_runtime() -> str:
    lines = [plugin_config.plugin_summary()]
    try:
        package = ensure_package()
        lines.append(f"inference runtime: {getattr(package, '__file__', package)}")
    except Exception as exc:
        lines.append(f"inference runtime: <error> ({exc})")
    name = plugin_config.default_model_name()
    try:
        lines.append(
            f"model ({name}): {plugin_config.default_model_path() or '<not downloaded>'}"
        )
    except Exception as exc:
        lines.append(f"model ({name}): <not found> ({exc})")
    return "\n".join(lines)