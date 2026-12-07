# ComfyUI-WeVisOne-VL

把 **WeVisOne-VL**（腾讯开源的统一视觉感知模型，Qwen3-VL 底座）接入 ComfyUI 的自定义节点插件。
支持识别图上图案的位置，并把图案区域裁剪出来，也支持定位、计数、OCR、分割和抠图。

插件内置了 WeVisOne-VL 官方推理代码（Apache-2.0，见 `wevisone_comfy/wevisone_vl/`），直接复用了它的：

- `wevisone_vl.engine.WeVisOneVL`（加载模型 + 推理）
- `wevisone_vl.prompts.build_prompt`（任务指令模板）
- 响应解析规则（`<ref>标签</ref><box><x1><y1><x2><y2></box>`、`<OBJ>` 掩码 token）
- `mask_decoder.pt` 像素解码器（分割 / 抠图任务）

---

## 节点一览

| 节点 | 作用 | 输入 → 输出 |
| :--- | :--- | :--- |
| **WeVisOne-VL 模型加载器** | 选择 4B / 2B 模型，加载并缓存（本地缺失可自动下载） | 参数 → `model` |
| **WeVisOne-VL 主节点（识别 / 定位）** | 核心节点：图像 + 提示词 → 目标 | `image`、`model`(可选)、`prompt` → `instances`、`bboxes`、`response`、`masks` |
| **WeVisOne-VL 合并裁剪（BBox → 图像）** | 合并多个框、按像素扩展、裁剪图像 | `image`、`bboxes` → `merged_bbox`、`cropped_image`、`x1`、`y1`、`x2`、`y2` |
| **WeVisOne-VL 画框预览** | 把框 / 点 / 多边形画到图上，方便调提示词 | `image`、`bboxes`、`instances` → `image` |

> 主节点的 `model` 是**可选**输入：不接模型加载器时，会自动按 `config.json` / 环境变量 / 自动搜索的路径加载模型。

---

## 安装

### 1. 安装依赖

在 ComfyUI 的 Python 环境里执行一次即可（torch / torchvision 由 ComfyUI 自带，不在 requirements 里）：

```bat
pip install -r requirements.txt
```

依赖包括：

- `torch`（ComfyUI 自带，不要重装）
- `transformers >= 4.57.0`（Qwen3-VL 支持）
- `accelerate`、`huggingface_hub`、`numpy`、`Pillow`（ComfyUI 环境通常已有；
  `huggingface_hub` 用于自动下载模型）

可以在 ComfyUI 的 python 环境里检查：

```bat
python -c "import transformers, accelerate; print(transformers.__version__, accelerate.__version__)"
```

> 注意：官方 demo 自带的虚拟环境与 ComfyUI 的 python 环境是分开的。
> 节点运行在 ComfyUI 自己的 python 里，所以要在 ComfyUI 环境里满足依赖。

### 2. 放到 ComfyUI 的 custom_nodes

把整个 `ComfyUI-WeVisOne-VL` 目录放进（或软链接到）任意一个 ComfyUI 的 `custom_nodes`，例如：

```bat
mklink /J "<ComfyUI>\custom_nodes\ComfyUI-WeVisOne-VL" "<path-to>\ComfyUI-WeVisOne-VL"
```

（`mklink /J` 创建目录联接，源目录更新后无需重复复制；也可以直接复制目录。）

然后重启 ComfyUI，在节点菜单的 **WeVisOne-VL** 分类下就能看到 4 个节点。

### 3. 模型路径

插件已内置 WeVisOne-VL 推理代码，**不需要**再 clone 或安装 WeVisOne-VL 源码包。
模型加载器支持两个模型：

| `model_name` | HuggingFace 仓库 | 显存参考 |
| :--- | :--- | :--- |
| `WeVisOne-VL-4B` | [tencent/WeVisOne-VL-4B](https://huggingface.co/tencent/WeVisOne-VL-4B) | 约 10GB |
| `WeVisOne-VL-2B` | [tencent/WeVisOne-VL-2B](https://huggingface.co/tencent/WeVisOne-VL-2B) | 约 5GB |

默认目录结构（`<ComfyUI>` 指当前 ComfyUI 安装目录）：

```
<ComfyUI>/models/WeVisOne/WeVisOne-VL-4B/
<ComfyUI>/models/WeVisOne/WeVisOne-VL-2B/
```

同时兼容已经存在的 `models/WeVisOne-VL/<模型名>/` 目录，插件会自动识别，无需移动。

模型加载器行为：

- `model_name`：选择 4B 或 2B；
- `model_path`：**留空即可**，自动定位 `models/WeVisOne/<模型名>`（或 `models/WeVisOne-VL/<模型名>`）；
- `auto_download`：本地找不到所选模型时，自动从 HuggingFace 下载到
  `models/WeVisOne/<模型名>`（若已存在 `WeVisOne-VL` 目录则复用它，把同类模型放在一起）。
  4B 约 9.7GB、2B 约 4.8GB，中断后再次执行会断点续传。

可选配置（复制 `config.example.json` 为 `config.json`，该文件已被 `.gitignore` 忽略）：

```json
{
  "model_name": "",
  "model_root": "",
  "model_path": "",
  "device": "auto",
  "dtype": "bfloat16",
  "keep_loaded": true,
  "auto_download": true,
  "unload_other_models": true,
  "hf_endpoint": "",
  "min_pixels": 16384,
  "max_pixels": 2073600
}
```

- `model_name`：默认选择的模型，留空 = 自动选择已安装的模型（优先 4B）。
- `model_root`：模型根目录，留空 = `<ComfyUI>/models/WeVisOne`。
- `auto_download`：本地没有所选模型时是否自动下载。
- `unload_other_models`：加载前释放 ComfyUI 其他模型（默认开启，之后需要时会自动重载）。
- `hf_endpoint`：下载源。留空 = 官方 HuggingFace；无法直连时可以在本地 `config.json`
  中设置为镜像（例如 `https://hf-mirror.com`）。
- 也可用环境变量：`WEVISONE_MODEL_ROOT`、`HF_ENDPOINT`、`HF_TOKEN`。

手动下载示例（可选）：

```bat
hf download tencent/WeVisOne-VL-2B --local-dir "<ComfyUI>\models\WeVisOne\WeVisOne-VL-2B"
```

自动搜索顺序：`config.json` → 环境变量 → `ComfyUI/models/WeVisOne` →
`ComfyUI/models/WeVisOne-VL` → `ComfyUI/models` → 插件同级目录。

---

## 快速使用：识别商品图案并裁剪

打开示例工作流 [`example_workflows/wevisone_vl_pattern_crop.json`](example_workflows/wevisone_vl_pattern_crop.json)：

```
LoadImage ──┬─→ WeVisOne-VL 主节点 ──→ bboxes ──→ WeVisOne-VL 合并裁剪 ──→ SaveImage
            │            │                 └────→ WeVisOne-VL 画框预览 ──→ PreviewImage
            └────────────┴────────────────────────────────┘
WeVisOne-VL 模型加载器 ─→ 主节点.model
```

操作步骤：

1. **LoadImage** 载入商品图。
2. **模型加载器**：`model_name` 选 `WeVisOne-VL-4B` 或 `WeVisOne-VL-2B`，`model_path` 留空，`auto_download` 开启；
   `dtype` 用 `bfloat16`，`keep_loaded` 建议开启。
3. **主节点**：
   - 想直接按描述找图案时，`task` 选 `referring`，`prompt` 写一句描述，例如：
     ```
     pattern on the t-shirt
     ```
     （也可以换成更具体的描述，例如 `logo on the bag`、`text on the package`。）
   - 想一次找多个类别时，`task` 选 `detection`，`prompt` 每行一个类别，例如：
     ```
     图案
     花纹
     logo
     floral print
     ```
   - `temperature` 保持 `0`（贪心解码，定位最稳）；
   - 其它采样参数用默认即可。
4. **合并裁剪**：`select=union_all` 合并所有框，`expand_left/right/top/bottom` 各填需要外扩的像素（默认示例是 8），输出 `cropped_image` 就是图案区域。
5. **画框预览** 接 `image` + `bboxes` + `instances`，可以直观检查框得准不准。

### 什么时候用哪个 task

| 场景 | task | prompt 写法 |
| :--- | :--- | :--- |
| 已知图案描述，例如“衣服上的图案” | `referring` | 一句话描述，如 `pattern on the t-shirt` |
| 商品上有哪些图案 / logo / 花纹 | `detection` | 每行一个类别 |
| 只要图案区域，不需要精细轮廓 | `detection` / `referring` + 合并裁剪 | 类别名或描述 |
| 要图案的精细轮廓 / Alpha | `segmentation` 或 `matting` | 类别名或描述 |
| 数图案数量 | `count_box` / `count_point` | 类别名 |
| 识别 / 定位文字 | `ocr` / `ocr_grounding` | `ocr` 不需要 prompt |
| 以某个图案为参考找相似图案 | `visual_prompt` | 需要把参考框接到 `reference_boxes` |

> 商品图案裁剪推荐先用 `referring`（例如 `pattern on the t-shirt`）或 `detection`。若结果偏少，可以把描述写得更具体（中英文都试）、适当提高 `max_new_tokens`；
> 若框太散，可以改用更明确的描述，或把 `select` 改成 `largest` 只取最大框。

---

## 主节点参数

| 参数 | 默认 | 说明 |
| :--- | :--- | :--- |
| `task` | `detection` | 与官方 checkpoint 的训练指令一致，见上表 |
| `prompt` | `图案` | `detection` 每行一个类别；`referring` 一句话；`ocr` 忽略 |
| `temperature` | `0.0` | `0` = 贪心解码；定位任务建议保持 `0` |
| `top_p` | `0.95` | nucleus 采样，仅 `temperature > 0` 时生效 |
| `top_k` | `50` | top-k 采样，仅 `temperature > 0` 时生效 |
| `max_new_tokens` | `1024` | 目标很多时可调大 |
| `repetition_penalty` | `1.05` | 官方默认值 |
| `decode_masks`（可选） | `true` | 仅 `segmentation` / `matting` 生效，解码更慢 |
| `reference_boxes`（可选） | – | `visual_prompt` 的参考框 |
| `model`（可选） | – | 不接则自动加载 |

模型加载器参数：

| 参数 | 默认 | 说明 |
| :--- | :--- | :--- |
| `model_name` | `WeVisOne-VL-4B` | 选择 4B / 2B 两个模型 |
| `model_path` | 空 | 留空自动定位 `models/WeVisOne/<模型名>`；也可手动指定目录 |
| `auto_download` | `true` | 本地缺失时自动从 HuggingFace 下载（可断点续传） |
| `device` | `auto` | `auto` 使用 ComfyUI 当前 GPU |
| `dtype` | `bfloat16` | 老显卡（不支持 bf16）改 `float16` |
| `min_pixels` / `max_pixels` | `16384` / `2073600` | 视觉编码器像素范围；越大越准越慢 |
| `attention` | `sdpa` | `flash_attention_2` 需要安装 flash-attn |
| `keep_loaded` | `true` | 关闭则每次执行后释放显存（让给其他模型） |
| `unload_other_models` | `true` | 加载前卸载 ComfyUI 已占用的模型，防止 OOM（之后会自动重载） |

---

## 数据类型

### `bboxes`（`WEVISONE_BBOXES`）

`list[BBox]`，坐标为**原图像素** `xyxy`：

```python
BBox(
    x1=120.0, y1=80.0, x2=460.0, y2=520.0,
    label="pattern", score=1.0, index=0,
    image_width=1024, image_height=1024, batch_index=0,
)
```

`BBox` 还提供 `.width`、`.height`、`.area`、`.center`、`.xyxy`、`.to_dict()`、`.to_list()`。
`image_width/height` 记录了检测时的图像尺寸，合并裁剪节点会据此在图像尺寸变化时自动等比缩放（`scale_boxes`）。
模型不输出置信度，所以 `score` 恒为 `1.0`。

### `instances`（`WEVISONE_INSTANCES`）

`list[Instance]`，每个元素包含：

```python
Instance(
    label="pattern",
    kind="box",              # box | point | polygon
    bbox=BBox(...),          # 点任务为 None
    point=None,              # 点任务为 (x, y)
    polygon=None,            # 多边形为扁平 [x1, y1, x2, y2, ...]
    mask_index=None,         # 指向 masks 输出的第几张掩码
    batch_index=0,
)
```

### `masks`（`MASK`）

ComfyUI MASK 张量，**永远不是 `None`**（`Preview Mask` 等节点会直接 `reshape`，`None` 会导致
`'NoneType' object has no attribute 'reshape'`）。

- `segmentation` / `matting` 且检测到 `<OBJ>` 时：`[N, H, W]`，`N` 为掩码数量，尺寸与原图一致；
- 其它任务，或模型没有输出 `<OBJ>`、`decode_masks=false` 时：输出一张与原图同尺寸的全 0 掩码 `[1, H, W]`，
  预览为全黑，并在控制台打印提示。

`instances[i].mask_index` 就是它在掩码 batch 中的序号（无掩码时为 `None`）。

### 合并裁剪输出

- `merged_bbox`：合并并扩展后的单个 `BBox`（`WEVISONE_BBOX`）。
- `cropped_image`：裁剪结果（不缩放，尺寸 = 框的宽高）。
- `x1/y1/x2/y2`：裁剪区域的整数像素坐标，方便接其它节点。

扩展规则：**正数向外扩展，负数向内收缩**，最终会裁剪到图像边界内。裁剪区域至少保留 1×1 像素。
批处理（batch > 1）时，各图裁剪尺寸可能不同，输出会自动补齐到最大尺寸（右下角为黑边）；
此时 `merged_bbox` 与 `x1..y2` 只对应第一张图。

---

## 显存与卸载

WeVisOne-VL 是插件自己用 HuggingFace transformers 加载的，不在 ComfyUI 的模型管理列表里。
所以插件做了三层显存管理：

1. **卸载钩子**（`comfy.model_management.unload_all_models`）：
   ComfyUI 菜单的 **Unload Models** / **Free model and node cache** 会一并释放 WeVisOne-VL，
   控制台打印 `已卸载 WeVisOne-VL 模型（1 个），释放显存。`；
2. **挤出钩子**（`comfy.model_management.free_memory`）：
   加载其它模型时，ComfyUI 会先卸载它自己缓存的模型；如果显存仍然不够，就自动卸载 WeVisOne-VL，
   打印 `自动卸载 WeVisOne-VL，下次运行会自动重新加载`，新模型不会再因为 WeVisOne 占着 9GB 而 OOM。
   只在**同一块 GPU** 上才会被挤出。
3. **自保重试**（主节点内部）：WeVisOne 推理时如果显存不足（例如 Qwen / Flux 还占着显存），
   会自动卸载 ComfyUI 的空闲模型并**重试一次**，而不是直接抛 `Allocation on device`；
   重试时会打印 `推理显存不足，先卸载 ComfyUI 其它模型再重试一次`。

另外，`segmentation` / `matting` 的掩码解码会**按显存自适应批大小**：默认一批 16 个，
OOM 时自动减半（16→8→4→2→1）并重试同一个 chunk，控制台会打印
`掩码解码显存不足，批大小 16 -> 8，重试`，正常时打印 `解码掩码：N 个（batch=...）`。
实测 900×1200 下每张掩码的 fp32 全图级联峰值约 1.3–1.8GB，16GB 卡上同时只能放 1–4 个，
所以掩码很多时会自动降批、速度变慢，但不会再直接 OOM。

前两个钩子都装好时，插件启动日志会打印
`已挂接显存管理钩子：菜单的 Unload Models / ...；加载其它模型显存不足时会自动挤出 WeVisOne-VL。`
没看到这行说明当前 ComfyUI 版本没有对应函数，可改用下面的 `keep_loaded=false`。
更新插件代码后需要**重启 ComfyUI** 才会加载钩子；重启前旧进程仍拿不到这些能力。

模型被卸载后，下次执行主节点会**自动重新加载**（实测 4B 冷启动约 25 秒）。因此：

- 修改加载器参数（模型 / dtype / `max_pixels` / attention 等）会先释放旧模型再加载新的，不会同时占两份显存；

- 想彻底避免来回重载，可以把 `keep_loaded` 保持开启，只在需要给别的模型腾地方时点 **Unload Models**；
- 显存紧张 / 多模型混用时，把 `keep_loaded` 关掉最简单：每次推理结束立即释放，代价是每次都重新加载；
- **Free model and node cache** 还会清空 ComfyUI 的节点缓存，下一次运行会全部重算；只想释放模型显存时用 **Unload Models**。

---

## 常见问题

**1. 报 `transformers` 版本过低 / 找不到 Qwen3VL**
在 ComfyUI 的 python 环境升级：`pip install -U "transformers>=4.57.0"`。升级后重启 ComfyUI。

**2. 报找不到模型 / 下载失败**

- 确认模型目录中有 `config.json`、`mask_decoder.pt`、`model.safetensors`；
- 模型加载器的 `model_path` 留空时会自动搜索 `ComfyUI/models/WeVisOne/<模型名>` 和 `ComfyUI/models/WeVisOne-VL/<模型名>`；
- 勾选 `auto_download` 可自动下载；如果 HuggingFace 连不上，在 `config.json` 设置
  `"hf_endpoint": "https://hf-mirror.com"` 或环境变量 `HF_ENDPOINT`；
- 也可以手动下载后放到上述目录（目录名必须与 `model_name` 一致，或由插件读取 `config.json` 的 `text_config.hidden_size` 自动识别 4B/2B）。

**3. 显存不足（OOM）**
4B 模型 bfloat16 约需 10GB 显存，2B 约 5GB，且 ComfyUI 里可能还有其它模型。建议：

- 换用 `model_name = WeVisOne-VL-2B`；
- 把 `unload_other_models` 设为 `true`；
- 或把 `keep_loaded` 设为 `false`，执行完立即释放；
- 插件会在其它模型显存不足时自动被挤出（见「显存与卸载」），一般不需要手动处理；
- `segmentation` / `matting` 的掩码数量多时会自动降批，只是变慢；如果单张掩码都放不下，
  减少 prompt 里的类别数量或降低 `max_pixels`；
- 或降低 `max_pixels`（例如 `1024*32*32`）；
- 与 SDXL / 视频模型同工作流时，尽量把 WeVisOne 放在它们之前执行，或分两次运行。

**4. 模型返回 `None` / 没有框**
说明模型认为图中不存在该目标。检查提示词：`detection` 用简短类别词、每行一个；`referring` 用更具体的描述（可中英文都试）。
合并裁剪节点默认 `on_empty=full_image`（无框时输出整图），也可改成 `error` 以便及时发现问题。

**5. 控制台中文乱码**
Windows 控制台编码问题，不影响功能。可在启动 ComfyUI 前执行 `chcp 65001`。

**6. 想提高小图案的检出率**
- `max_pixels` 不要设太小（默认 2073600 ≈ 2025 个视觉 token）；
- 先用 `draw boxes` 预览确认框的位置；
- 如果图案极小，可先裁出商品局部再识别，或提高输入图分辨率；
- `task=segmentation` 通常比纯检测更聚焦，但更慢。

**7. 接 `Preview Mask` 报 `'NoneType' object has no attribute 'reshape'`**
旧版本主节点在没有掩码时把 `masks` 输出成了 `None`，而 ComfyUI 的 Preview Mask 会直接对它 `reshape`。
当前版本在没有掩码时改为输出全 0 空掩码（预览全黑），不会再报这个错。若预览一直是全黑，说明本次没有解码出掩码：
确认 `task` 是 `segmentation` 或 `matting`（只有这两个任务会解码掩码），并保持 `decode_masks` 开启。

---

## 测试

仓库自带不依赖模型权重的单元测试（解析器、几何、模型路径、内置推理模块）：

```bat
python -m unittest discover -s tests -v
```

模型端到端推理需要空闲显存（4B 约 10GB，2B 约 5GB）。首次执行节点时会在控制台打印模型加载信息，便于排查路径 / 依赖问题。

---

## 许可证与第三方代码

- 本仓库节点代码：见根目录 `LICENSE`。
- `wevisone_comfy/wevisone_vl/`：来自 [Tencent/WeVisOne-VL](https://github.com/Tencent/WeVisOne-VL)，
  Apache-2.0，详见该目录下的 `LICENSE` / `NOTICE.md` 与根目录 `THIRD_PARTY_NOTICES.md`。
- 模型权重：遵循上游 WeVisOne-VL 模型许可证。

---

## 目录结构

```
ComfyUI-WeVisOne-VL/
├── __init__.py                     # ComfyUI 入口 / 节点注册
├── config.example.json             # 可选配置示例（复制为 config.json，已被 gitignore）
├── requirements.txt
├── THIRD_PARTY_NOTICES.md          # 第三方代码 / 模型许可证说明
├── wevisone_comfy/
│   ├── nodes.py                    # 4 个节点
│   ├── runtime.py                  # 模型加载、缓存、显存管理
│   ├── parser.py                   # 模型响应 → instances / bboxes
│   ├── bbox.py                     # BBox / Instance / 合并、扩展、裁剪几何
│   ├── image_utils.py              # IMAGE ↔ PIL、掩码堆叠、画框
│   ├── config.py                   # 路径自动搜索
│   └── wevisone_vl/                # 内置 WeVisOne-VL 推理代码（Apache-2.0）
│       ├── __init__.py
│       ├── engine.py
│       ├── mask_decoder.py
│       ├── msda.py
│       ├── feature_bridge.py
│       ├── decoder.py
│       ├── config.py
│       ├── prompts.py
│       ├── LICENSE
│       └── NOTICE.md
├── example_workflows/
│   └── wevisone_vl_pattern_crop.json
└── tests/
    ├── test_bbox.py
    ├── test_config.py
    ├── test_evict.py
    ├── test_mask_batch.py
    ├── test_nodes_masks.py
    ├── test_oom_retry.py
    ├── test_parser.py
    ├── test_unload.py
    └── test_vendor.py
```