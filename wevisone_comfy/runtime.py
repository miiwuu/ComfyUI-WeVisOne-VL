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
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Tuple

from . import config as plugin_config

_INFER_LOCK = threading.RLock()
_ENGINE_CACHE: Dict[Tuple[Any, ...], Any] = {}
_PACKAGE: Any = None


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
    """Release models that ComfyUI currently keeps in VRAM."""
    try:
        import comfy.model_management as model_management  # type: ignore

        model_management.unload_all_models()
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
            if self.engine is not None:
                return self.engine

            cached = _ENGINE_CACHE.get(self.key)
            if cached is not None:
                self.engine = cached
                return cached

            # Only one copy of this large model is kept in memory.
            for other_key in list(_ENGINE_CACHE.keys()):
                if other_key != self.key:
                    _drop_cached_locked(other_key)

            self.engine = _create_engine(self)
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


def _drop_cached_locked(key: Tuple[Any, ...]) -> None:
    if key in _ENGINE_CACHE:
        _ENGINE_CACHE.pop(key, None)
        gc.collect()


def unload_all() -> None:
    """Drop every cached engine (used by the unload helper / debugging)."""
    with _INFER_LOCK:
        _ENGINE_CACHE.clear()
    gc.collect()
    _soft_empty_cache()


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