# Third-party notices

This repository contains the following third-party components:

## WeVisOne-VL inference runtime

- Source: https://github.com/Tencent/WeVisOne-VL
- Commit: `9a6bcd85404505df0d05cfb5d97512ccacf35dee`
- License: Apache License 2.0
- Location: `wevisone_comfy/wevisone_vl/`
- See `wevisone_comfy/wevisone_vl/LICENSE` and
  `wevisone_comfy/wevisone_vl/NOTICE.md` for details.

Only the modules required for inference are vendored. The ComfyUI node code in
`wevisone_comfy/` (outside `wevisone_vl/`) is a separate work and is covered by
the repository root `LICENSE`.

Local modification: `wevisone_comfy/wevisone_vl/engine.py` adds an OOM-adaptive
mask-decoding batch loop (`_decode_masks_in_batches`) so matting/segmentation
with many masks no longer crashes on 16 GB cards.

## Model weights

The model checkpoints downloaded from HuggingFace
([`tencent/WeVisOne-VL-4B`](https://huggingface.co/tencent/WeVisOne-VL-4B),
[`tencent/WeVisOne-VL-2B`](https://huggingface.co/tencent/WeVisOne-VL-2B))
are distributed under the upstream WeVisOne-VL model license (Apache-2.0 unless
stated otherwise by the model card).
