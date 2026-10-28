# Third-party notice

This directory contains the inference runtime of **WeVisOne-VL**, vendored from:

- Source: https://github.com/Tencent/WeVisOne-VL
- Commit: 9a6bcd85404505df0d05cfb5d97512ccacf35dee
- Upstream license: Apache License 2.0 (see `LICENSE` in this directory)

Only the modules required by the ComfyUI nodes are included:

```
__init__.py  config.py  decoder.py  engine.py
feature_bridge.py  mask_decoder.py  msda.py  prompts.py
```

`cli.py` and `visualization.py` are intentionally omitted (they pull in demo /
visualisation dependencies that ComfyUI does not need).

The ComfyUI node code in the parent directories is a separate work and is
distributed under the repository root license.
