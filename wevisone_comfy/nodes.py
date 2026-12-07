"""ComfyUI nodes for WeVisOne-VL.

Nodes
-----
* ``WeVisOneVLModelLoader`` -- load / cache the checkpoint (optional node).
* ``WeVisOneVLDetect``      -- main node: image + prompt -> instances + bboxes.
* ``WeVisOneVLMergeBBox``   -- merge bboxes, expand by pixels and crop.
* ``WeVisOneVLDrawBBoxes``  -- quick visual check of the predictions.
"""

from __future__ import annotations

import time
from typing import Any, List, Optional, Sequence, Tuple

import torch

from . import config as plugin_config
from .bbox import BBox, Instance, expand_and_clip, select_boxes, union_xyxy
from .image_utils import (
    blank_mask,
    comfy_image_batch_to_pil,
    draw_annotations,
    stack_mask_arrays,
    stack_pil_images,
)
from .parser import format_boxes, parse_response
from .runtime import ModelHandle, free_comfy_models

MODEL_TYPE = "WEVISONE_MODEL"
INSTANCES_TYPE = "WEVISONE_INSTANCES"
BBOXES_TYPE = "WEVISONE_BBOXES"
BBOX_TYPE = "WEVISONE_BBOX"

# Values must match ``wevisone_vl.prompts.TASKS`` (the checkpoint instruction set).
TASK_CHOICES = [
    "detection",
    "referring",
    "segmentation",
    "matting",
    "point",
    "count_box",
    "count_point",
    "ocr",
    "ocr_grounding",
    "visual_prompt",
    "freeform",
]

TASK_TOOLTIP = (
    "任务类型（与官方 checkpoint 的训练指令一一对应）：\n"
    "detection=开放词汇检测（prompt 每行一个类别）；\n"
    "referring=按一句话描述定位；\n"
    "segmentation/matting=输出框 + 掩码/Alpha（可裁剪图案）；\n"
    "point=输出点；count_box/count_point=计数；\n"
    "ocr=识别所有文字；ocr_grounding=定位指定文字；\n"
    "visual_prompt=根据参考框找相似目标（需连接 reference_boxes）；\n"
    "freeform=把 prompt 原样发给模型。"
)

_EMPTY_MASKS_NOTE = "模型没有输出掩码（只有 segmentation / matting 任务会解码掩码）"


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _coerce_handle(model: Any) -> ModelHandle:
    if isinstance(model, ModelHandle):
        return model
    if model is not None:
        raise TypeError("model 输入必须来自「WeVisOne-VL 模型加载器」节点")

    config = plugin_config.load_plugin_config()
    try:
        min_pixels = int(config.get("min_pixels", 16 * 32 * 32))
        max_pixels = int(config.get("max_pixels", 2025 * 32 * 32))
    except (TypeError, ValueError):
        min_pixels, max_pixels = 16 * 32 * 32, 2025 * 32 * 32
    model_name = plugin_config.default_model_name()
    model_path = config.get("model_path")
    if not isinstance(model_path, str):
        model_path = ""
    print(
        "[WeVisOne-VL] 主节点未连接模型加载器，使用 config.json / 自动检测的默认配置 "
        f"({model_name}, device={plugin_config.default_device()}, "
        f"dtype={plugin_config.default_dtype()})。"
    )
    return ModelHandle(
        model_name=model_name,
        model_path=model_path,
        auto_download=plugin_config.default_auto_download(),
        device=plugin_config.default_device(),
        dtype=plugin_config.default_dtype(),
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        keep_loaded=plugin_config.default_keep_loaded(),
        unload_other_models=plugin_config.default_unload_other_models(),
    )


def _is_cuda_oom(exc: BaseException) -> bool:
    """Whether ``exc`` is a CUDA out-of-memory error (torch or cudaMalloc)."""
    oom_type = getattr(torch.cuda, "OutOfMemoryError", None)
    if oom_type is not None and isinstance(exc, oom_type):
        return True
    text = str(exc).lower()
    return "out of memory" in text or "allocation on device" in text


def _index_instances(instances: Sequence[Instance]) -> None:
    """Give every bbox a global (across the image batch) index."""
    for index, instance in enumerate(instances):
        if instance.bbox is not None:
            instance.bbox.index = index


# --------------------------------------------------------------------------- #
# model loader
# --------------------------------------------------------------------------- #
class WeVisOneVLModelLoader:
    DESCRIPTION = (
        "加载 WeVisOne-VL 模型，可选 WeVisOne-VL-4B（约 10GB 显存）或 "
        "WeVisOne-VL-2B（约 5GB 显存）。默认读取 ComfyUI/models/WeVisOne/<模型名>；"
        "本地没有时会自动从 HuggingFace 下载。"
    )
    CATEGORY = "WeVisOne-VL"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_name": (
                    list(plugin_config.MODEL_CHOICES),
                    {
                        "default": plugin_config.default_model_name(),
                        "tooltip": (
                            "选择模型：WeVisOne-VL-4B（更准，约 10GB 显存）或 "
                            "WeVisOne-VL-2B（更轻，约 5GB 显存）。"
                        ),
                    },
                ),
                "model_path": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": (
                            "可选：手动指定模型目录。留空则自动使用 "
                            "ComfyUI/models/WeVisOne/<模型名>（也兼容 models/WeVisOne-VL）。"
                        ),
                    },
                ),
                "auto_download": (
                    "BOOLEAN",
                    {
                        "default": plugin_config.default_auto_download(),
                        "tooltip": (
                            "本地找不到所选模型时，自动从 HuggingFace 下载到 "
                            "ComfyUI/models/WeVisOne/<模型名>（中断后可续传）。"
                        ),
                    },
                ),
                "device": (
                    ["auto", "cuda:0", "cuda:1", "cuda:2", "cuda:3", "cpu"],
                    {
                        "default": plugin_config.default_device()
                        if plugin_config.default_device()
                        in ("auto", "cuda:0", "cuda:1", "cuda:2", "cuda:3", "cpu")
                        else "auto",
                        "tooltip": "auto 使用 ComfyUI 当前 GPU；显存不足时可手动选择。",
                    },
                ),
                "dtype": (
                    ["bfloat16", "float16", "float32"],
                    {
                        "default": plugin_config.default_dtype(),
                        "tooltip": "bfloat16 推荐；老显卡（不支持 bf16）请选 float16。",
                    },
                ),
                "min_pixels": (
                    "INT",
                    {
                        "default": 16 * 32 * 32,
                        "min": 1024,
                        "max": 16777216,
                        "step": 1024,
                        "tooltip": "视觉编码器最小像素数（官方默认 16384）。",
                    },
                ),
                "max_pixels": (
                    "INT",
                    {
                        "default": 2025 * 32 * 32,
                        "min": 16384,
                        "max": 16777216,
                        "step": 16384,
                        "tooltip": "视觉编码器最大像素数（越大越准、越慢）。",
                    },
                ),
                "attention": (
                    ["sdpa", "flash_attention_2", "eager"],
                    {
                        "default": "sdpa",
                        "tooltip": "sdpa 通用；flash_attention_2 需要安装 flash-attn。",
                    },
                ),
                "keep_loaded": (
                    "BOOLEAN",
                    {
                        "default": plugin_config.default_keep_loaded(),
                        "tooltip": (
                            "开启：模型常驻显存，下次推理更快；"
                            "关闭：每次执行后释放显存，给其他模型让路。"
                        ),
                    },
                ),
                "unload_other_models": (
                    "BOOLEAN",
                    {
                        "default": plugin_config.default_unload_other_models(),
                        "tooltip": (
                            "加载前卸载 ComfyUI 已占用的模型，避免显存不足；"
                            "后续节点需要时会自动重新加载。"
                        ),
                    },
                ),
            }
        }

    RETURN_TYPES = (MODEL_TYPE,)
    RETURN_NAMES = ("model",)
    FUNCTION = "load"
    OUTPUT_NODE = False

    def load(
        self,
        model_name: str,
        model_path: str,
        auto_download: bool,
        device: str,
        dtype: str,
        min_pixels: int,
        max_pixels: int,
        attention: str,
        keep_loaded: bool,
        unload_other_models: bool = False,
    ):
        handle = ModelHandle(
            model_name=model_name,
            model_path=model_path,
            auto_download=bool(auto_download),
            device=device,
            dtype=dtype,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            attention=attention,
            keep_loaded=bool(keep_loaded),
            unload_other_models=bool(unload_other_models),
        )
        print(f"[WeVisOne-VL] {handle}")
        if handle.keep_loaded:
            handle.warmup()  # surface load errors early
        return (handle,)


# --------------------------------------------------------------------------- #
# main node
# --------------------------------------------------------------------------- #
class WeVisOneVLDetect:
    DESCRIPTION = (
        "WeVisOne-VL 主节点：输入图像 + 提示词，按 task 输出 instances（含标签/点/掩码索引）"
        "与 bboxes（像素坐标）。商品图案裁剪请用 task=detection 或 referring。"
    )
    CATEGORY = "WeVisOne-VL"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "task": (
                    TASK_CHOICES,
                    {"default": "detection", "tooltip": TASK_TOOLTIP},
                ),
                "prompt": (
                    "STRING",
                    {
                        "default": "图案",
                        "multiline": True,
                        "tooltip": (
                            "提示词。detection 时每行一个类别（如：图案 / 花纹 / logo）；"
                            "referring 时写一句描述；ocr 任务忽略此项。"
                        ),
                    },
                ),
                "temperature": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 2.0,
                        "step": 0.01,
                        "tooltip": "0 = 贪心解码（定位最稳定，推荐）；>0 才有随机性。",
                    },
                ),
                "top_p": (
                    "FLOAT",
                    {
                        "default": 0.95,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.01,
                        "tooltip": "nucleus 采样阈值（temperature>0 时生效）。",
                    },
                ),
                "top_k": (
                    "INT",
                    {
                        "default": 50,
                        "min": 0,
                        "max": 1000,
                        "step": 1,
                        "tooltip": "top-k 采样（temperature>0 时生效）。",
                    },
                ),
                "max_new_tokens": (
                    "INT",
                    {
                        "default": 1024,
                        "min": 1,
                        "max": 16384,
                        "step": 64,
                        "tooltip": "最多生成的新 token 数。目标很多时可调大。",
                    },
                ),
                "repetition_penalty": (
                    "FLOAT",
                    {
                        "default": 1.05,
                        "min": 0.5,
                        "max": 3.0,
                        "step": 0.01,
                        "tooltip": "重复惩罚，官方默认 1.05。",
                    },
                ),
            },
            "optional": {
                "model": (MODEL_TYPE,),
                "reference_boxes": (
                    BBOXES_TYPE,
                    {"tooltip": "visual_prompt 任务的参考框（像素坐标，来自同一张图）。"},
                ),
                "decode_masks": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "segmentation / matting 任务是否解码掩码（更慢，但可得到 Alpha）。",
                    },
                ),
            },
        }

    RETURN_TYPES = (INSTANCES_TYPE, BBOXES_TYPE, "STRING", "MASK")
    RETURN_NAMES = ("instances", "bboxes", "response", "masks")
    FUNCTION = "detect"
    OUTPUT_NODE = False

    def detect(
        self,
        image: torch.Tensor,
        task: str,
        prompt: str,
        temperature: float,
        top_p: float,
        top_k: int,
        max_new_tokens: int,
        repetition_penalty: float,
        model: Optional[ModelHandle] = None,
        reference_boxes: Optional[Sequence[BBox]] = None,
        decode_masks: bool = True,
    ):
        handle = _coerce_handle(model)
        images = comfy_image_batch_to_pil(image)

        task = (task or "detection").strip().lower()
        if task not in TASK_CHOICES:
            raise ValueError(f"未知任务 {task!r}，可选：{', '.join(TASK_CHOICES)}")
        query = (prompt or "").strip()
        if not query and task not in ("ocr", "freeform"):
            print(f"[WeVisOne-VL] 警告：任务 {task} 的提示词为空，模型可能返回 None。")

        reference_boxes = list(reference_boxes or [])
        if task == "visual_prompt" and not reference_boxes:
            raise ValueError("visual_prompt 任务需要在 reference_boxes 输入上连接参考框")

        decode = bool(decode_masks) and task in ("segmentation", "matting")

        instances: List[Instance] = []
        boxes: List[BBox] = []
        masks: List[Any] = []
        responses: List[str] = []
        started = time.perf_counter()

        try:
            with handle.session() as engine:
                for batch_index, pil_image in enumerate(images):
                    image_started = time.perf_counter()
                    reference = None
                    if task == "visual_prompt":
                        # keep the reference boxes aligned with this image size
                        reference = [
                            list(box.scaled_to(pil_image.width, pil_image.height).xyxy)
                            for box in reference_boxes
                        ]
                    predict_kwargs = dict(
                        task=task,
                        query=query,
                        reference_boxes=reference,
                        decode_matting=decode,
                        max_new_tokens=int(max_new_tokens),
                        temperature=float(temperature),
                        top_p=float(top_p),
                        top_k=int(top_k),
                        repetition_penalty=float(repetition_penalty),
                    )
                    try:
                        result = engine.predict(pil_image, **predict_kwargs)
                    except Exception as exc:
                        if not _is_cuda_oom(exc):
                            raise
                        # The model is resident; free ComfyUI's idle models
                        # (e.g. a Qwen/Flux stack) and retry once.
                        print(
                            "[WeVisOne-VL] 推理显存不足，先卸载 ComfyUI 其它模型再重试一次："
                            f"{exc}"
                        )
                        free_comfy_models()
                        result = engine.predict(pil_image, **predict_kwargs)
                    image_masks = result.masks if decode else []
                    parsed = parse_response(
                        result.response,
                        pil_image.width,
                        pil_image.height,
                        masks=image_masks,
                        batch_index=batch_index,
                    )

                    offset = len(masks)
                    for instance in parsed.instances:
                        if instance.mask_index is not None:
                            instance.mask_index += offset
                    instances.extend(parsed.instances)
                    boxes.extend(parsed.boxes)
                    masks.extend(image_masks)
                    responses.append(result.response)

                    elapsed = time.perf_counter() - image_started
                    print(
                        f"[WeVisOne-VL] 任务={task} 图片={batch_index} "
                        f"耗时={elapsed:.2f}s 目标数={len(parsed.instances)} "
                        f"框数={len(parsed.boxes)} 掩码数={len(image_masks)}\n"
                        f"  响应: {result.response[:300]}"
                    )
                    if parsed.boxes:
                        print(f"  框: {format_boxes(parsed.boxes)}")
                    elif not parsed.instances:
                        print("  模型未返回任何目标（可能是 None，或提示词与图像内容不符）。")
        except Exception as exc:
            raise RuntimeError(f"WeVisOne-VL 推理失败：{exc}") from exc

        _index_instances(instances)
        total = time.perf_counter() - started
        print(
            f"[WeVisOne-VL] 完成：{len(images)} 张图，共 {len(instances)} 个目标 / "
            f"{len(boxes)} 个框，总耗时 {total:.2f}s。"
        )
        mask_tensor = stack_mask_arrays(masks)
        if mask_tensor is None:
            # A MASK output must never be None: ComfyUI's Preview Mask calls
            # mask.reshape(...) directly and would raise AttributeError.
            if images:
                height, width = images[0].height, images[0].width
            else:  # empty image batch -> still return a valid tensor
                height, width = int(image.shape[-3]), int(image.shape[-2])
            mask_tensor = blank_mask(height, width)
            if decode:
                print(f"[WeVisOne-VL] {_EMPTY_MASKS_NOTE}，masks 输出为全 0 空掩码。")
            elif task in ("segmentation", "matting"):
                print(
                    "[WeVisOne-VL] decode_masks 已关闭，masks 输出为全 0 空掩码；"
                    "需要掩码请把 decode_masks 设为 true。"
                )
            else:
                print(
                    "[WeVisOne-VL] 当前任务不解码掩码（只有 segmentation / matting 会输出），"
                    "masks 输出为全 0 空掩码。"
                )

        return (
            instances,
            boxes,
            "\n---\n".join(responses),
            mask_tensor,
        )


# --------------------------------------------------------------------------- #
# merge bboxes + crop
# --------------------------------------------------------------------------- #
class WeVisOneVLMergeBBox:
    DESCRIPTION = (
        "把多个 bbox 合并成一个，按上下左右扩展像素后，从原图裁剪对应区域。"
        "适合把 WeVisOne-VL 检测到的商品图案框合并后裁出图案。"
    )
    CATEGORY = "WeVisOne-VL"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "bboxes": (BBOXES_TYPE,),
                "select": (
                    ["union_all", "largest", "first"],
                    {
                        "default": "union_all",
                        "tooltip": "union_all=合并所有框；largest=只取面积最大的；first=只取第一个。",
                    },
                ),
                "expand_left": (
                    "INT",
                    {"default": 0, "min": -8192, "max": 8192, "step": 1, "tooltip": "向左扩展像素（负数=收缩）。"},
                ),
                "expand_right": (
                    "INT",
                    {"default": 0, "min": -8192, "max": 8192, "step": 1, "tooltip": "向右扩展像素。"},
                ),
                "expand_top": (
                    "INT",
                    {"default": 0, "min": -8192, "max": 8192, "step": 1, "tooltip": "向上扩展像素。"},
                ),
                "expand_bottom": (
                    "INT",
                    {"default": 0, "min": -8192, "max": 8192, "step": 1, "tooltip": "向下扩展像素。"},
                ),
                "scale_boxes": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "当 bbox 的来源分辨率与输入图不同（例如中途缩放/高清化）时自动等比缩放。",
                    },
                ),
                "on_empty": (
                    ["full_image", "error"],
                    {
                        "default": "full_image",
                        "tooltip": "没有检测到框时：输出整张图 / 直接报错。",
                    },
                ),
            }
        }

    RETURN_TYPES = (BBOX_TYPE, "IMAGE", "INT", "INT", "INT", "INT")
    RETURN_NAMES = ("merged_bbox", "cropped_image", "x1", "y1", "x2", "y2")
    FUNCTION = "merge"
    OUTPUT_NODE = False

    def merge(
        self,
        image: torch.Tensor,
        bboxes: Optional[Sequence[BBox]],
        select: str,
        expand_left: int,
        expand_right: int,
        expand_top: int,
        expand_bottom: int,
        scale_boxes: bool = True,
        on_empty: str = "full_image",
    ):
        images = comfy_image_batch_to_pil(image)
        boxes = [box for box in (bboxes or []) if isinstance(box, BBox)]

        merged_boxes: List[BBox] = []
        crops: List[Any] = []

        for batch_index, pil_image in enumerate(images):
            if len(images) == 1:
                group = boxes
            else:
                group = [box for box in boxes if box.batch_index == batch_index]

            if scale_boxes:
                group = [box.scaled_to(pil_image.width, pil_image.height) for box in group]

            chosen = select_boxes(group, select)
            if not chosen:
                if on_empty == "error":
                    raise RuntimeError(
                        "没有可用的 bbox（模型可能返回了 None）。"
                        "可以把 on_empty 设为 full_image 以输出整张图。"
                    )
                print(f"[WeVisOne-VL] 第 {batch_index} 张图没有 bbox，回退为整张图。")
                x1, y1, x2, y2 = 0, 0, pil_image.width, pil_image.height
                label = "full_image"
            else:
                union = union_xyxy(chosen)
                assert union is not None
                x1, y1, x2, y2 = expand_and_clip(
                    union,
                    left=int(expand_left),
                    right=int(expand_right),
                    top=int(expand_top),
                    bottom=int(expand_bottom),
                    width=pil_image.width,
                    height=pil_image.height,
                )
                label = chosen[0].label or "merged"
                print(
                    f"[WeVisOne-VL] 第 {batch_index} 张图：选中 {len(chosen)} 个框，"
                    f"合并并扩展后 = ({x1}, {y1}, {x2}, {y2})，裁剪尺寸 "
                    f"{x2 - x1}x{y2 - y1}。"
                )

            merged = BBox(
                float(x1),
                float(y1),
                float(x2),
                float(y2),
                label=label,
                image_width=pil_image.width,
                image_height=pil_image.height,
                batch_index=batch_index,
                index=batch_index,
            )
            merged_boxes.append(merged)
            crops.append(pil_image.crop((x1, y1, x2, y2)))

        if len(images) > 1:
            print(
                "[WeVisOne-VL] 输入是图像批次：cropped_image 会补齐为相同尺寸，"
                "merged_bbox / x1..y2 只对应第一张图。"
            )

        first = merged_boxes[0]
        return (
            first,
            stack_pil_images(crops),
            int(first.x1),
            int(first.y1),
            int(first.x2),
            int(first.y2),
        )


# --------------------------------------------------------------------------- #
# visualisation
# --------------------------------------------------------------------------- #
class WeVisOneVLDrawBBoxes:
    DESCRIPTION = "把 bbox / 点 / 多边形画到图像上，方便调试提示词与检查检测效果。"
    CATEGORY = "WeVisOne-VL"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "line_width": (
                    "INT",
                    {"default": 3, "min": 1, "max": 32, "step": 1, "tooltip": "框线宽度（像素）。"},
                ),
                "draw_labels": (
                    "BOOLEAN",
                    {"default": True, "tooltip": "是否绘制类别文字。"},
                ),
                "font_size": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 256,
                        "step": 1,
                        "tooltip": "文字大小，0 = 根据图像大小自动。",
                    },
                ),
                "color": (
                    "STRING",
                    {
                        "default": "#FF5C7C",
                        "multiline": False,
                        "tooltip": "十六进制颜色；留空则按类别自动配色。",
                    },
                ),
            },
            "optional": {
                "bboxes": (BBOXES_TYPE,),
                "instances": (INSTANCES_TYPE,),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "render"
    OUTPUT_NODE = False

    def render(
        self,
        image: torch.Tensor,
        line_width: int,
        draw_labels: bool,
        font_size: int,
        color: str,
        bboxes: Optional[Sequence[BBox]] = None,
        instances: Optional[Sequence[Instance]] = None,
    ):
        images = comfy_image_batch_to_pil(image)
        box_list = [box for box in (bboxes or []) if isinstance(box, BBox)]
        instance_list = [item for item in (instances or []) if isinstance(item, Instance)]

        rendered = []
        for batch_index, pil_image in enumerate(images):
            if len(images) > 1:
                group_boxes = [box for box in box_list if box.batch_index == batch_index]
                group_instances = [
                    item for item in instance_list if item.batch_index == batch_index
                ]
            else:
                group_boxes = box_list
                group_instances = instance_list
            rendered.append(
                draw_annotations(
                    pil_image,
                    group_boxes,
                    group_instances,
                    line_width=int(line_width),
                    draw_labels=bool(draw_labels),
                    font_size=int(font_size),
                    color=str(color or ""),
                )
            )
        return (stack_pil_images(rendered),)


# --------------------------------------------------------------------------- #
# registration
# --------------------------------------------------------------------------- #
NODE_CLASS_MAPPINGS = {
    "WeVisOneVLModelLoader": WeVisOneVLModelLoader,
    "WeVisOneVLDetect": WeVisOneVLDetect,
    "WeVisOneVLMergeBBox": WeVisOneVLMergeBBox,
    "WeVisOneVLDrawBBoxes": WeVisOneVLDrawBBoxes,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "WeVisOneVLModelLoader": "WeVisOne-VL 模型加载器",
    "WeVisOneVLDetect": "WeVisOne-VL 主节点（识别 / 定位）",
    "WeVisOneVLMergeBBox": "WeVisOne-VL 合并裁剪（BBox → 图像）",
    "WeVisOneVLDrawBBoxes": "WeVisOne-VL 画框预览",
}

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "WeVisOneVLModelLoader",
    "WeVisOneVLDetect",
    "WeVisOneVLMergeBBox",
    "WeVisOneVLDrawBBoxes",
]