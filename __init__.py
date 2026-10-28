"""ComfyUI-WeVisOne-VL -- WeVisOne-VL nodes for ComfyUI.

Adds four nodes under the ``WeVisOne-VL`` category:

* WeVisOne-VL 模型加载器          (load / cache the checkpoint)
* WeVisOne-VL 主节点（识别 / 定位） (image + prompt -> instances + bboxes)
* WeVisOne-VL 合并裁剪（BBox → 图像） (merge boxes, expand, crop)
* WeVisOne-VL 画框预览            (draw boxes for debugging)

The plugin never fails at import time: a missing model / python package is
reported when a node actually runs, so the rest of ComfyUI keeps working.
"""

from __future__ import annotations

import os
import sys

_PLUGIN_DIR = os.path.dirname(os.path.abspath(__file__))
if _PLUGIN_DIR not in sys.path:
    sys.path.insert(0, _PLUGIN_DIR)

from wevisone_comfy.nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS  # noqa: E402

try:
    from wevisone_comfy import __version__ as _VERSION
except Exception:  # pragma: no cover
    _VERSION = "unknown"

print(
    f"[WeVisOne-VL] 插件已加载 v{_VERSION}，"
    f"共 {len(NODE_CLASS_MAPPINGS)} 个节点（分类：WeVisOne-VL）。"
)

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]