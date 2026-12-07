"""PIL / torch conversions and lightweight drawing helpers.

ComfyUI passes images as ``torch.Tensor`` of shape ``[B, H, W, C]`` in the
``0..1`` range, while WeVisOne-VL works with ``PIL.Image`` objects.
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from .bbox import BBox, Instance, expand_and_clip

PALETTE: Tuple[Tuple[int, int, int], ...] = (
    (255, 92, 124),
    (47, 212, 123),
    (64, 156, 255),
    (255, 184, 48),
    (176, 92, 255),
    (0, 204, 196),
    (255, 112, 67),
    (120, 200, 80),
)

_FONT_CANDIDATES = (
    "C:/Windows/Fonts/msyh.ttc",  # Microsoft YaHei (Chinese labels)
    "C:/Windows/Fonts/msyhbd.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/System/Library/Fonts/PingFang.ttc",
)


# --------------------------------------------------------------------------- #
# ComfyUI <-> PIL
# --------------------------------------------------------------------------- #
def comfy_image_batch_to_pil(image: torch.Tensor) -> List[Image.Image]:
    """Convert a ComfyUI IMAGE batch into a list of RGB PIL images."""
    if image is None:
        raise ValueError("没有连接图像输入（IMAGE 为空）")
    if not torch.is_tensor(image):
        raise TypeError(f"图像输入必须是 torch.Tensor，收到 {type(image)!r}")

    tensor = image.detach().to("cpu", torch.float32)
    if tensor.dim() == 3:
        tensor = tensor.unsqueeze(0)
    if tensor.dim() != 4:
        raise ValueError(f"不支持的图像张量形状: {tuple(tensor.shape)}")

    if tensor.shape[-1] in (1, 3, 4):
        pass  # BHWC (ComfyUI standard)
    elif tensor.shape[1] in (1, 3, 4):
        tensor = tensor.permute(0, 2, 3, 1)  # BCHW
    else:
        raise ValueError(f"无法识别的图像通道布局: {tuple(tensor.shape)}")

    array = (tensor.clamp(0.0, 1.0).numpy() * 255.0).round().astype(np.uint8)
    images: List[Image.Image] = []
    for frame in array:
        if frame.shape[-1] == 1:
            frame = np.repeat(frame, 3, axis=-1)
        images.append(Image.fromarray(frame).convert("RGB"))
    return images


def pil_to_comfy_image(image: Image.Image) -> torch.Tensor:
    array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(array)[None]  # [1, H, W, 3]


def stack_pil_images(images: Sequence[Image.Image], pad: int = 0) -> torch.Tensor:
    """Stack images into one ComfyUI batch, padding smaller ones with black."""
    if not images:
        return torch.zeros((1, 64, 64, 3), dtype=torch.float32)
    if len(images) == 1:
        return pil_to_comfy_image(images[0])

    max_width = max(image.width for image in images)
    max_height = max(image.height for image in images)
    tensors: List[torch.Tensor] = []
    for image in images:
        canvas = image.convert("RGB")
        if canvas.width != max_width or canvas.height != max_height:
            padded = Image.new("RGB", (max_width, max_height), (pad, pad, pad))
            padded.paste(canvas, (0, 0))
            canvas = padded
        tensors.append(pil_to_comfy_image(canvas))
    return torch.cat(tensors, dim=0)


def blank_mask(height: int, width: int) -> torch.Tensor:
    """A single all-zero ``[1, H, W]`` mask for tasks that decode no masks.

    A ComfyUI ``MASK`` output must always be a tensor: ``Preview Mask`` calls
    ``mask.reshape(...)`` immediately, so ``None`` raises
    ``'NoneType' object has no attribute 'reshape'``.  A blank mask keeps the
    graph valid and previews as a black image.
    """
    return torch.zeros(
        (1, max(1, int(height)), max(1, int(width))), dtype=torch.float32
    )


def stack_mask_arrays(masks: Sequence[np.ndarray]) -> Optional[torch.Tensor]:
    """Stack ``H x W`` float masks into a ``[N, H, W]`` ComfyUI MASK tensor."""
    if not masks:
        return None
    max_height = max(int(mask.shape[0]) for mask in masks)
    max_width = max(int(mask.shape[1]) for mask in masks)
    padded: List[torch.Tensor] = []
    for mask in masks:
        array = np.asarray(mask, dtype=np.float32)
        if array.ndim == 3 and array.shape[0] == 1:
            array = array[0]
        tensor = torch.from_numpy(np.ascontiguousarray(array)).float().clamp(0.0, 1.0)
        if tensor.shape != (max_height, max_width):
            canvas = torch.zeros((max_height, max_width), dtype=torch.float32)
            canvas[: tensor.shape[0], : tensor.shape[1]] = tensor
            tensor = canvas
        padded.append(tensor)
    return torch.stack(padded, dim=0)


# --------------------------------------------------------------------------- #
# drawing
# --------------------------------------------------------------------------- #
def parse_hex_color(value: str, default: Tuple[int, int, int]) -> Tuple[int, int, int]:
    text = str(value or "").strip().lstrip("#")
    if len(text) == 3:
        text = "".join(char * 2 for char in text)
    if len(text) >= 6:
        try:
            return (int(text[0:2], 16), int(text[2:4], 16), int(text[4:6], 16))
        except ValueError:
            pass
    return default


@lru_cache(maxsize=16)
def _load_font(size: int) -> ImageFont.ImageFont:
    size = max(8, int(size))
    for candidate in _FONT_CANDIDATES:
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size)
            except OSError:
                continue
    try:  # Pillow >= 10.1
        return ImageFont.load_default(size)
    except TypeError:  # pragma: no cover - very old Pillow
        return ImageFont.load_default()


def _contrast_color(background: Tuple[int, int, int]) -> Tuple[int, int, int]:
    luminance = 0.299 * background[0] + 0.587 * background[1] + 0.114 * background[2]
    return (20, 24, 32) if luminance > 170 else (255, 255, 255)


def _draw_label(
    draw: ImageDraw.ImageDraw,
    text: str,
    x: int,
    y: int,
    color: Tuple[int, int, int],
    font: ImageFont.ImageFont,
) -> None:
    if not text:
        return
    try:
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        text_width, text_height = right - left, bottom - top
    except Exception:  # pragma: no cover - defensive
        text_width, text_height = len(text) * 8, 12
    padding = max(2, text_height // 4)
    box_x1 = max(0, x)
    box_y1 = max(0, y - text_height - 2 * padding)
    draw.rectangle(
        [box_x1, box_y1, box_x1 + text_width + 2 * padding, box_y1 + text_height + 2 * padding],
        fill=color,
    )
    draw.text(
        (box_x1 + padding, box_y1 + padding - top),
        text,
        fill=_contrast_color(color),
        font=font,
    )


def draw_annotations(
    image: Image.Image,
    boxes: Sequence[BBox] = (),
    instances: Sequence[Instance] = (),
    *,
    line_width: int = 3,
    draw_labels: bool = True,
    font_size: int = 0,
    color: str = "",
) -> Image.Image:
    """Draw boxes, polygons and points on a copy of ``image``."""
    canvas = image.convert("RGB")
    draw = ImageDraw.Draw(canvas)

    box_list = list(boxes)
    instance_list = list(instances)
    if not box_list:
        box_list = [instance.bbox for instance in instance_list if instance.bbox is not None]

    uniform_color: Optional[Tuple[int, int, int]] = None
    if str(color or "").strip():
        uniform_color = parse_hex_color(color, PALETTE[0])

    size = int(font_size) if int(font_size) > 0 else max(
        12, min(48, int(round(min(canvas.width, canvas.height) / 38)))
    )
    font = _load_font(size)
    width = max(1, int(line_width))

    for index, box in enumerate(box_list):
        color_value = uniform_color or PALETTE[index % len(PALETTE)]
        x1, y1, x2, y2 = expand_and_clip(
            box, width=canvas.width, height=canvas.height
        )
        if x2 <= x1 or y2 <= y1:
            continue
        draw.rectangle([x1, y1, x2 - 1, y2 - 1], outline=color_value, width=width)
        if draw_labels:
            _draw_label(draw, str(box.label or ""), x1, y1, color_value, font)

    for index, instance in enumerate(instance_list):
        color_value = uniform_color or PALETTE[index % len(PALETTE)]
        if instance.kind == "polygon" and instance.polygon and len(instance.polygon) >= 6:
            points = list(zip(instance.polygon[0::2], instance.polygon[1::2]))
            if len(points) >= 2:
                draw.line(points + [points[0]], fill=color_value, width=width)
        if instance.kind == "point" and instance.point is not None:
            x, y = instance.point
            radius = max(6, int(round(min(canvas.width, canvas.height) / 90)))
            draw.ellipse(
                [x - radius, y - radius, x + radius, y + radius],
                fill=color_value,
                outline=(255, 255, 255),
                width=max(2, width // 2),
            )
            if draw_labels:
                _draw_label(draw, str(instance.label or ""), int(x + radius), int(y), color_value, font)

    return canvas