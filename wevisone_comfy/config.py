"""Path / configuration helpers for ComfyUI-WeVisOne-VL.

Model layout
------------
The loader supports two checkpoints::

    <ComfyUI>/models/WeVisOne/WeVisOne-VL-4B/   (config.json, mask_decoder.pt, model.safetensors)
    <ComfyUI>/models/WeVisOne/WeVisOne-VL-2B/

``models/WeVisOne-VL/`` is accepted as an alias so an existing folder named
``WeVisOne-VL`` keeps working.  When a selected model is not present it can be
downloaded from HuggingFace into that folder automatically.

The WeVisOne-VL inference runtime is bundled inside this plugin
(``wevisone_comfy/wevisone_vl``), so no separate source checkout or package
installation is required.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

PLUGIN_DIR = Path(__file__).resolve().parent.parent
CONFIG_FILE = PLUGIN_DIR / "config.json"

MODEL_CHOICES = ("WeVisOne-VL-4B", "WeVisOne-VL-2B")
DEFAULT_MODEL = MODEL_CHOICES[0]
MODEL_REPOS = {
    "WeVisOne-VL-4B": "tencent/WeVisOne-VL-4B",
    "WeVisOne-VL-2B": "tencent/WeVisOne-VL-2B",
}
MODEL_FILES = ("config.json", "mask_decoder.pt")
WEIGHT_FILE = "model.safetensors"

# Qwen3-VL text hidden sizes: 4B -> 2560, 2B -> 2048
_HIDDEN_SIZE_TO_MODEL = {2560: "WeVisOne-VL-4B", 2048: "WeVisOne-VL-2B"}

_HF_REPO_RE = re.compile(r"^[\w.\-]+/[\w.\-]+$")

# --------------------------------------------------------------------------- #
# configuration file
# --------------------------------------------------------------------------- #
def load_plugin_config() -> Dict[str, Any]:
    """Read the optional local ``config.json``."""
    path = CONFIG_FILE
    if not path.is_file():
        return {}
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except Exception as exc:  # pragma: no cover - only reported to the user
        print(f"[WeVisOne-VL] 无法读取配置文件 {path}: {exc}")
        return {}
    return data if isinstance(data, dict) else {}


def _config_value(*keys: str) -> Optional[str]:
    config = load_plugin_config()
    for key in keys:
        value = config.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _expand_path(value: Any) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(str(value).strip())))


# --------------------------------------------------------------------------- #
# ComfyUI specific helpers
# --------------------------------------------------------------------------- #
def comfy_models_root() -> Optional[Path]:
    """Return ``<ComfyUI>/models`` when running inside ComfyUI."""
    try:
        import folder_paths  # type: ignore
    except Exception:
        folder_paths = None

    if folder_paths is not None:
        for attr in ("models_dir", "models_path"):
            value = getattr(folder_paths, attr, None)
            if value:
                return Path(value)
        try:
            paths = folder_paths.get_folder_paths("checkpoints")
            if paths:
                return Path(paths[0]).parent
        except Exception:
            pass

    # <plugin>/../../models works when the plugin lives in ComfyUI/custom_nodes
    candidate = PLUGIN_DIR.parent.parent / "models"
    if candidate.is_dir():
        return candidate
    return None


# --------------------------------------------------------------------------- #
# model names / detection
# --------------------------------------------------------------------------- #
def normalize_model_name(value: Any = None) -> str:
    """Map aliases such as ``4b`` / ``tencent/WeVisOne-VL-4B`` to a choice."""
    text = str(value or "").strip()
    low = text.lower().replace("_", "-").replace(" ", "")
    if low in ("wevisone-vl-4b", "4b", "tencent/wevisone-vl-4b", "wevisone4b"):
        return "WeVisOne-VL-4B"
    if low in ("wevisone-vl-2b", "2b", "tencent/wevisone-vl-2b", "wevisone2b"):
        return "WeVisOne-VL-2B"
    if not text:
        return DEFAULT_MODEL
    if "2b" in low:
        return "WeVisOne-VL-2B"
    if "4b" in low:
        return "WeVisOne-VL-4B"
    return DEFAULT_MODEL


def model_repo_id(model_name: Any) -> str:
    return MODEL_REPOS[normalize_model_name(model_name)]


def default_model_name() -> str:
    """Configured model, otherwise the first model found locally, else 4B."""
    configured = _config_value("model_name", "model")
    if configured:
        name = normalize_model_name(configured)
        if name in MODEL_CHOICES:
            return name
    for name in MODEL_CHOICES:
        try:
            if find_model_dir(name) is not None:
                return name
        except Exception:
            continue
    return DEFAULT_MODEL


def detect_model_name(path: Path | str) -> Optional[str]:
    """Read ``config.json`` to tell the 4B and 2B checkpoints apart."""
    path = Path(path)
    config_path = path / "config.json"
    if config_path.is_file():
        try:
            data = json.loads(config_path.read_text(encoding="utf-8"))
            hidden = data.get("text_config", {}).get("hidden_size")
            name = _HIDDEN_SIZE_TO_MODEL.get(int(hidden))  # type: ignore[arg-type]
            if name is not None:
                return name
        except Exception:
            pass

    base = path.name.lower()
    if "2b" in base:
        return "WeVisOne-VL-2B"
    if "4b" in base:
        return "WeVisOne-VL-4B"
    return None


# --------------------------------------------------------------------------- #
# model directory
# --------------------------------------------------------------------------- #
def _has_weights(path: Path) -> bool:
    if (path / WEIGHT_FILE).is_file():
        return True
    if (path / f"{WEIGHT_FILE}.index.json").is_file():
        return True
    try:
        return any(path.glob("*.safetensors"))
    except OSError:
        return False


def is_model_dir(path: Path | str) -> bool:
    """Complete checkpoint directory (config + decoder + weights)."""
    path = Path(path)
    try:
        return (
            path.is_dir()
            and all((path / name).is_file() for name in MODEL_FILES)
            and _has_weights(path)
        )
    except OSError:
        return False


def is_ready_model_dir(path: Path | str, model_name: Optional[str] = None) -> bool:
    """Complete directory that belongs to ``model_name``."""
    path = Path(path)
    if not is_model_dir(path):
        return False
    if not model_name:
        return True
    name = normalize_model_name(model_name)
    detected = detect_model_name(path)
    if detected is None:
        return path.name.lower() == name.lower()
    return detected == name


def model_roots() -> List[Path]:
    """Folders that may contain ``<model_name>/`` sub-directories."""
    roots: List[Path] = []

    for value in (
        _config_value("model_root", "models_root"),
        os.environ.get("WEVISONE_MODEL_ROOT"),
    ):
        if value:
            roots.append(_expand_path(value))

    models_root = comfy_models_root()
    if models_root is not None:
        # preferred layout: models/WeVisOne/<model>
        # alias layout:     models/WeVisOne-VL/<model>
        roots.extend([models_root / "WeVisOne", models_root / "WeVisOne-VL", models_root])

    # local / legacy folders next to this plugin
    roots.extend(
        [
            PLUGIN_DIR.parent / "models",
            PLUGIN_DIR.parent / "WeVisOne",
            PLUGIN_DIR.parent / "WeVisOne-VL",
        ]
    )

    seen = set()
    unique: List[Path] = []
    for root in roots:
        key = str(root).lower()
        if key not in seen:
            seen.add(key)
            unique.append(root)
    return unique


def _root_hint() -> str:
    models_root = comfy_models_root()
    if models_root is not None:
        return str(models_root / "WeVisOne" / "<模型名>")
    return str(PLUGIN_DIR.parent / "models" / "<模型名>")


def find_model_dir(
    model_name: Any = None,
    explicit_path: str = "",
    roots: Optional[Sequence[Path]] = None,
) -> Optional[Path]:
    """Locate a complete local checkpoint for ``model_name``.

    ``explicit_path`` wins when it points at a complete model directory.
    """
    name = normalize_model_name(model_name)
    explicit = (explicit_path or "").strip()

    if explicit:
        path = _expand_path(explicit)
        # allow either the model directory itself or a parent folder
        candidate = path / name
        if is_ready_model_dir(candidate, name):
            return candidate
        if is_model_dir(path):
            detected = detect_model_name(path)
            if detected is not None and detected != name:
                print(
                    f"[WeVisOne-VL] 注意：指定的模型目录实际是 {detected}，"
                    f"但当前选择的是 {name}（以手动指定的路径为准）。"
                )
            return path
        return None

    search_roots = list(roots) if roots is not None else model_roots()
    for root in search_roots:
        candidate = root / name
        if is_ready_model_dir(candidate, name):
            return candidate
        if is_ready_model_dir(root, name):  # root itself is the checkpoint
            return root

    # one level deep: models/WeVisOne-VL/WeVisOne-VL-4B, models/WeVisOne-VL-4B ...
    for root in search_roots:
        if not root.is_dir():
            continue
        try:
            children: Iterable[Path] = sorted(root.iterdir())
        except OSError:
            continue
        for child in children:
            if child.is_dir() and is_ready_model_dir(child, name):
                return child
    return None


def download_root(explicit_path: str = "") -> Path:
    """Folder that receives ``<model_name>/`` when auto-downloading."""
    explicit = (explicit_path or "").strip()
    if explicit and not _HF_REPO_RE.match(explicit):
        return _expand_path(explicit)

    for value in (
        _config_value("model_root", "models_root"),
        os.environ.get("WEVISONE_MODEL_ROOT"),
    ):
        if value:
            return _expand_path(value)

    models_root = comfy_models_root()
    if models_root is not None:
        preferred = models_root / "WeVisOne"
        alias = models_root / "WeVisOne-VL"
        if preferred.is_dir():
            return preferred
        if alias.is_dir():  # keep both checkpoints in the existing folder
            return alias
        return preferred

    fallback = PLUGIN_DIR.parent / "models"
    if fallback.is_dir():
        return fallback
    return PLUGIN_DIR / "models"


def hf_endpoint() -> str:
    for value in (
        _config_value("hf_endpoint", "endpoint"),
        os.environ.get("HF_ENDPOINT"),
        os.environ.get("WEVISONE_HF_ENDPOINT"),
        os.environ.get("HF_MIRROR"),
    ):
        if value:
            return value.strip().rstrip("/")
    return ""


def download_model(model_name: Any, target: Path) -> Path:
    """Download one checkpoint into ``target`` (resumes partial downloads)."""
    name = normalize_model_name(model_name)
    repo_id = MODEL_REPOS[name]
    target = Path(target)
    target.mkdir(parents=True, exist_ok=True)

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "[WeVisOne-VL] 自动下载需要 huggingface_hub，请在 ComfyUI 的 python 环境里安装：\n"
            "  pip install -U huggingface_hub"
        ) from exc

    endpoint = hf_endpoint()
    token = (
        _config_value("hf_token")
        or os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    )
    revision = _config_value("revision", "model_revision") or os.environ.get(
        "WEVISONE_MODEL_REVISION"
    )

    kwargs: Dict[str, Any] = {
        "repo_id": repo_id,
        "local_dir": str(target),
        "max_workers": 4,
    }
    if endpoint:
        kwargs["endpoint"] = endpoint
    if token:
        kwargs["token"] = token
    if revision:
        kwargs["revision"] = revision

    print(
        f"[WeVisOne-VL] 本地未找到 {name}，开始下载 {repo_id}\n"
        f"  目标目录: {target}\n"
        f"  下载源:   {endpoint or 'https://huggingface.co'}\n"
        "  首次下载约 5~10GB，请耐心等待；中断后再次执行会断点续传。"
    )
    try:
        snapshot_download(**kwargs)
    except Exception as exc:
        hint = (
            "\n  可以更换下载源后重试：在 config.json 中设置\n"
            '    "hf_endpoint": "https://hf-mirror.com"   （国内镜像）\n'
            '    "hf_endpoint": "https://huggingface.co"  （官方）\n'
            "  或设置环境变量 HF_ENDPOINT；中断后再次执行会断点续传。"
        )
        raise RuntimeError(
            f"[WeVisOne-VL] 下载 {repo_id} 失败：{exc}\n"
            f"  目标目录: {target}{hint}\n"
            f"  也可以手动下载后把文件放到该目录。"
        ) from exc

    if not is_model_dir(target):
        missing = [
            name
            for name in (*MODEL_FILES, WEIGHT_FILE)
            if not (target / name).exists()
        ]
        raise RuntimeError(
            f"[WeVisOne-VL] 下载结束但模型目录不完整：{target}\n"
            f"  缺少文件: {', '.join(missing) or '未知'}"
        )
    detected = detect_model_name(target)
    if detected is not None and detected != name:
        raise RuntimeError(
            f"[WeVisOne-VL] 下载目录中的模型实际是 {detected}，与选择的 {name} 不一致：{target}"
        )
    print(f"[WeVisOne-VL] {name} 下载完成: {target}")
    return target


def _looks_like_partial_model(path: Path) -> bool:
    """True when a folder already holds (some) model files of one checkpoint."""
    return any(
        (path / name).exists()
        for name in (*MODEL_FILES, WEIGHT_FILE)
    )


def resolve_model_path(
    value: str = "",
    model_name: Any = None,
    auto_download: bool = False,
) -> str:
    """Return a local checkpoint directory (downloading it when enabled).

    ``value`` is the optional manual override from the loader widget.  A value
    that looks like ``org/name`` is treated as a remote HuggingFace repo id.
    """
    name = normalize_model_name(model_name)
    explicit = (value or "").strip()

    found = find_model_dir(name, explicit)
    if found is not None:
        return str(found.resolve())

    if explicit:
        path = _expand_path(explicit)
        if not path.exists() and _HF_REPO_RE.match(explicit):
            print(f"[WeVisOne-VL] 使用远程 HuggingFace 仓库：{explicit}")
            return explicit
        if path.is_dir() and not _looks_like_partial_model(path):
            # e.g. models/WeVisOne-VL -> models/WeVisOne-VL/<model_name>
            target = path / name
        else:
            target = path
    else:
        target = download_root() / name

    if not auto_download:
        repo_id = MODEL_REPOS[name]
        searched = "\n".join(f"  - {root / name}" for root in model_roots())
        raise RuntimeError(
            f"[WeVisOne-VL] 本地找不到模型 {name}。\n"
            f"已搜索：\n{searched}\n"
            f"  期望位置: {_root_hint()}\n"
            f"  手动指定：在模型加载器的 model_path 里填写目录，"
            f"或把 auto_download 设为 true 自动从 {repo_id} 下载。\n"
            f"  HuggingFace: https://huggingface.co/{repo_id}"
        )

    download_model(name, target)
    return str(target.resolve())


# --------------------------------------------------------------------------- #
# WeVisOne-VL python package
# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
# defaults used by the node widgets
# --------------------------------------------------------------------------- #
def default_model_path() -> str:
    """Resolved directory of the default model ("" when not downloaded yet)."""
    try:
        found = find_model_dir(default_model_name())
        return str(found.resolve()) if found is not None else ""
    except Exception:
        return ""


def default_device() -> str:
    value = _config_value("device")
    return value or "auto"


def default_dtype() -> str:
    value = _config_value("dtype")
    return value if value in ("bfloat16", "float16", "float32") else "bfloat16"


def default_keep_loaded() -> bool:
    config = load_plugin_config()
    value = config.get("keep_loaded", True)
    return bool(value)


def default_auto_download() -> bool:
    config = load_plugin_config()
    value = config.get("auto_download", True)
    return bool(value)


def default_unload_other_models() -> bool:
    config = load_plugin_config()
    value = config.get("unload_other_models", True)
    return bool(value)


def plugin_summary() -> str:
    return f"ComfyUI-WeVisOne-VL (plugin dir: {PLUGIN_DIR})"