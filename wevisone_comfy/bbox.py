"""Geometry objects passed between the WeVisOne-VL nodes.

All coordinates are **absolute pixels** in the image the model saw.  Keeping the
original image size on every box means a later node can rescale the boxes when
the image was resized between the detector and the cropper.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

Number = float


@dataclass
class BBox:
    """Axis-aligned box ``(x1, y1) - (x2, y2)`` with pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float
    label: str = "object"
    score: float = 1.0
    index: int = 0
    image_width: int = 0
    image_height: int = 0
    batch_index: int = 0

    # ------------------------------------------------------------------ utils
    @property
    def width(self) -> float:
        return max(0.0, float(self.x2) - float(self.x1))

    @property
    def height(self) -> float:
        return max(0.0, float(self.y2) - float(self.y1))

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> Tuple[float, float]:
        return ((float(self.x1) + float(self.x2)) / 2.0, (float(self.y1) + float(self.y2)) / 2.0)

    @property
    def xyxy(self) -> Tuple[float, float, float, float]:
        return (float(self.x1), float(self.y1), float(self.x2), float(self.y2))

    def to_list(self, rounded: bool = False) -> List[float]:
        values = [float(self.x1), float(self.y1), float(self.x2), float(self.y2)]
        if rounded:
            return [int(round(value)) for value in values]  # type: ignore[list-item]
        return values

    def to_dict(self) -> Dict[str, Any]:
        return {
            "x1": float(self.x1),
            "y1": float(self.y1),
            "x2": float(self.x2),
            "y2": float(self.y2),
            "label": self.label,
            "score": float(self.score),
            "index": int(self.index),
            "image_width": int(self.image_width),
            "image_height": int(self.image_height),
            "batch_index": int(self.batch_index),
        }

    def clipped(self, width: int, height: int) -> "BBox":
        return BBox(
            x1=max(0.0, min(float(self.x1), float(width))),
            y1=max(0.0, min(float(self.y1), float(height))),
            x2=max(0.0, min(float(self.x2), float(width))),
            y2=max(0.0, min(float(self.y2), float(height))),
            label=self.label,
            score=self.score,
            index=self.index,
            image_width=int(width),
            image_height=int(height),
            batch_index=self.batch_index,
        )

    def scaled_to(self, width: int, height: int) -> "BBox":
        """Rescale the box from its source image size to ``width x height``."""
        src_w = int(self.image_width) or int(width)
        src_h = int(self.image_height) or int(height)
        if src_w <= 0 or src_h <= 0 or (src_w == width and src_h == height):
            return BBox(
                self.x1,
                self.y1,
                self.x2,
                self.y2,
                self.label,
                self.score,
                self.index,
                int(width),
                int(height),
                self.batch_index,
            )
        scale_x = float(width) / float(src_w)
        scale_y = float(height) / float(src_h)
        return BBox(
            self.x1 * scale_x,
            self.y1 * scale_y,
            self.x2 * scale_x,
            self.y2 * scale_y,
            self.label,
            self.score,
            self.index,
            int(width),
            int(height),
            self.batch_index,
        )

    def __str__(self) -> str:  # pragma: no cover - display only
        return (
            f"{self.label} [x1={self.x1:.1f}, y1={self.y1:.1f}, "
            f"x2={self.x2:.1f}, y2={self.y2:.1f}]"
        )


@dataclass
class Instance:
    """One model prediction: a box, a point or a polygon.

    ``mask_index`` points into the ``masks`` output of the main node (only set
    for the ``segmentation`` / ``matting`` tasks).
    """

    label: str = "object"
    kind: str = "box"  # box | point | polygon
    bbox: Optional[BBox] = None
    point: Optional[Tuple[float, float]] = None
    polygon: Optional[List[float]] = None  # flat [x1, y1, x2, y2, ...]
    mask_index: Optional[int] = None
    batch_index: int = 0

    def to_dict(self) -> Dict[str, Any]:
        data: Dict[str, Any] = {
            "label": self.label,
            "kind": self.kind,
            "batch_index": int(self.batch_index),
            "mask_index": self.mask_index,
        }
        if self.bbox is not None:
            data["bbox"] = self.bbox.to_dict()
        if self.point is not None:
            data["point"] = [float(self.point[0]), float(self.point[1])]
        if self.polygon is not None:
            data["polygon"] = [float(value) for value in self.polygon]
        return data

    def __str__(self) -> str:  # pragma: no cover - display only
        if self.kind == "point" and self.point is not None:
            location = f"point ({self.point[0]:.1f}, {self.point[1]:.1f})"
        elif self.bbox is not None:
            location = str(self.bbox)
        else:
            location = "<empty>"
        extra = f" mask#{self.mask_index}" if self.mask_index is not None else ""
        return f"{self.label}: {location}{extra}"


# --------------------------------------------------------------------------- #
# box math
# --------------------------------------------------------------------------- #
def union_xyxy(boxes: Sequence[BBox]) -> Optional[Tuple[float, float, float, float]]:
    """Union of several boxes (ignores empty input)."""
    boxes = [box for box in boxes if box is not None]
    if not boxes:
        return None
    return (
        min(float(box.x1) for box in boxes),
        min(float(box.y1) for box in boxes),
        max(float(box.x2) for box in boxes),
        max(float(box.y2) for box in boxes),
    )


def expand_and_clip(
    box: Tuple[float, float, float, float] | BBox,
    *,
    left: int = 0,
    top: int = 0,
    right: int = 0,
    bottom: int = 0,
    width: int,
    height: int,
) -> Tuple[int, int, int, int]:
    """Expand a box by pixels and clip it to the image.

    Positive values grow the region, negative values shrink it.  Returns
    ``(x1, y1, x2, y2)`` with ``x2 > x1`` and ``y2 > y1``, ready for
    ``PIL.Image.crop``.
    """
    if isinstance(box, BBox):
        x1, y1, x2, y2 = box.xyxy
    else:
        x1, y1, x2, y2 = box

    x1 = math.floor(float(x1) - float(left))
    y1 = math.floor(float(y1) - float(top))
    x2 = math.ceil(float(x2) + float(right))
    y2 = math.ceil(float(y2) + float(bottom))

    width = max(1, int(width))
    height = max(1, int(height))

    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))
    x2 = max(0, min(x2, width))
    y2 = max(0, min(y2, height))

    if x2 <= x1:
        x2 = min(width, x1 + 1)
    if y2 <= y1:
        y2 = min(height, y1 + 1)
    return x1, y1, x2, y2


def select_boxes(boxes: Sequence[BBox], mode: str) -> List[BBox]:
    """Pick the boxes to merge according to ``mode``."""
    boxes = list(boxes)
    if not boxes:
        return []
    mode = (mode or "union_all").strip().lower()
    if mode == "largest":
        return [max(boxes, key=lambda item: item.area)]
    if mode == "first":
        return [boxes[0]]
    return boxes