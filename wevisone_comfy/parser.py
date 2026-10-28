"""Parse WeVisOne-VL responses into pixel-space instances.

The released checkpoint answers with Rex-Omni style tags::

    <ref>pattern</ref><box><120><340><680><820>,<700><350><940><810></box>
    <ref>cup</ref><point><512><640></point>
    <ref>person</ref><box><240><180><760><860><OBJ></box>

Coordinates are bins ``<0>`` .. ``<1000>`` and are converted to pixels as
``bin / 1000 * width`` (respectively height).  A ``<box>`` tag may contain
several comma separated shapes, the closing tag may be missing when generation
is truncated, and pixel-level tasks append ``<OBJ>`` after every box.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

from .bbox import BBox, Instance

REF_RE = re.compile(
    r"<ref>(.*?)</ref>\s*<(box|point|polygon)>(.*?)(?:</(?:box|point|polygon)>|<ref>|$)",
    re.DOTALL | re.IGNORECASE,
)
BARE_RE = re.compile(
    r"<(box|point|polygon)>(.*?)(?:</\1>|<(?:box|point|polygon)>|$)",
    re.DOTALL | re.IGNORECASE,
)
FENCE_RE = re.compile(r"```[a-zA-Z]*\s*(.*?)```", re.DOTALL)
BIN_RE = re.compile(r"<(\d{1,4})>")
SEG_RE = re.compile(r"<(?:OBJ|SEG)>", re.IGNORECASE)
COUNT_RE = re.compile(r"(?:total\s+number|数量|总数)\s*[:：]?\s*(\d+)", re.IGNORECASE)
IM_END_MARKERS = ("<|im_end|>", "<|endoftext|>")

BIN_SCALE = 1000.0


@dataclass
class ParseResult:
    text: str = ""
    instances: List[Instance] = field(default_factory=list)
    boxes: List[BBox] = field(default_factory=list)
    count: Optional[int] = None
    has_seg_tokens: bool = False


def clean_response(text: str) -> str:
    """Strip generation sentinels so parsing sees only the answer."""
    text = str(text or "")
    for marker in IM_END_MARKERS:
        text = text.split(marker, 1)[0]
    return text.strip()


def _take_mask_index(has_seg: bool, masks: Sequence, cursor: List[int]) -> Optional[int]:
    if not has_seg:
        return None
    index = cursor[0]
    cursor[0] += 1
    return index if index < len(masks) else None


def parse_response(
    text: str,
    width: int,
    height: int,
    *,
    masks: Sequence = (),
    batch_index: int = 0,
) -> ParseResult:
    """Convert a model answer into :class:`Instance` / :class:`BBox` objects.

    ``masks`` is the raw mask list returned by the engine; ``mask_index`` on an
    instance points into that list.
    """
    width = max(1, int(width))
    height = max(1, int(height))
    clean = clean_response(text)

    entries: List[Tuple[str, str, str]] = [
        (label, shape, body) for label, shape, body in REF_RE.findall(clean)
    ]
    if not entries:
        # Some OCR / free-form answers omit the <ref> tags.
        fenced = FENCE_RE.search(clean)
        body_text = fenced.group(1) if fenced else clean
        entries = [("", shape, body) for shape, body in BARE_RE.findall(body_text)]

    result = ParseResult(text=clean)
    mask_cursor = [0]

    for raw_label, raw_shape, body in entries:
        label = (raw_label or "").strip() or "object"
        kind = (raw_shape or "box").strip().lower()
        body = body or ""

        if kind == "polygon":
            for segment in body.split(","):
                values = [int(value) for value in BIN_RE.findall(segment)]
                if len(values) < 6:
                    continue
                points: List[float] = []
                for offset in range(0, len(values) - 1, 2):
                    points.append(values[offset] / BIN_SCALE * width)
                    points.append(values[offset + 1] / BIN_SCALE * height)
                xs = points[0::2]
                ys = points[1::2]
                if not xs or not ys:
                    continue
                box = BBox(
                    min(xs),
                    min(ys),
                    max(xs),
                    max(ys),
                    label=label,
                    image_width=width,
                    image_height=height,
                    batch_index=batch_index,
                )
                mask_index = _take_mask_index(bool(SEG_RE.search(segment)), masks, mask_cursor)
                instance = Instance(
                    label=label,
                    kind="polygon",
                    bbox=box,
                    polygon=points,
                    mask_index=mask_index,
                    batch_index=batch_index,
                )
                result.instances.append(instance)
                result.boxes.append(box)
            continue

        step = 2 if kind == "point" else 4
        for segment in body.split(","):
            values = [int(value) for value in BIN_RE.findall(segment)]
            has_seg = bool(SEG_RE.search(segment))
            for offset in range(0, len(values) - step + 1, step):
                chunk = values[offset : offset + step]
                if step == 2:
                    x = chunk[0] / BIN_SCALE * width
                    y = chunk[1] / BIN_SCALE * height
                    mask_index = _take_mask_index(has_seg, masks, mask_cursor)
                    result.instances.append(
                        Instance(
                            label=label,
                            kind="point",
                            point=(x, y),
                            mask_index=mask_index,
                            batch_index=batch_index,
                        )
                    )
                    continue

                x1, y1, x2, y2 = (
                    chunk[0] / BIN_SCALE * width,
                    chunk[1] / BIN_SCALE * height,
                    chunk[2] / BIN_SCALE * width,
                    chunk[3] / BIN_SCALE * height,
                )
                if x2 <= x1 or y2 <= y1:
                    continue  # degenerate prediction
                box = BBox(
                    x1,
                    y1,
                    x2,
                    y2,
                    label=label,
                    image_width=width,
                    image_height=height,
                    batch_index=batch_index,
                )
                mask_index = _take_mask_index(has_seg, masks, mask_cursor)
                result.instances.append(
                    Instance(
                        label=label,
                        kind="box",
                        bbox=box,
                        mask_index=mask_index,
                        batch_index=batch_index,
                    )
                )
                result.boxes.append(box)

    result.has_seg_tokens = mask_cursor[0] > 0

    # When the response omitted <OBJ> but the decoder still produced masks,
    # attach them to the boxes in order (same fallback as the official demo).
    if mask_cursor[0] == 0 and masks:
        for instance in result.instances:
            if instance.kind != "box" or mask_cursor[0] >= len(masks):
                continue
            instance.mask_index = mask_cursor[0]
            mask_cursor[0] += 1

    match = COUNT_RE.search(clean)
    if match:
        result.count = int(match.group(1))
    elif result.instances:
        result.count = len(result.instances)

    return result


def format_boxes(boxes: Sequence[BBox]) -> str:
    """Human readable one-line summary (used for console logging)."""
    if not boxes:
        return "<no boxes>"
    return ", ".join(str(box) for box in boxes)