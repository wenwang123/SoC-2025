# PP-DocLayoutV4 OpenVINO 模型迁移说明

本说明适用于：另一台电脑已经能够运行 [SoC-2025 的 1-1 流水线](https://github.com/wenwang123/SoC-2025/tree/main/1-1)，现在仅将 PP-DocLayoutV3 替换为 PP-DocLayoutV4，继续使用原有 OCR、公式、表格和 Word 导出模块。

## 1. 迁移包内容

本迁移包已包含模型和两个适配脚本，可以将整个 `PP-DocLayoutV4-OpenVINO/` 文件夹复制到另一台电脑，再按第 2 节分发文件。

```text
PP-DocLayoutV4-OpenVINO/
├── readme.md
├── predict_layout.py              # 版面推理适配脚本
├── doclayout_v4_order.py           # D²RO 阅读顺序算法
└── v4_openvino/
    ├── PP-DocLayoutV4.xml          # OpenVINO 模型结构
    └── PP-DocLayoutV4.bin          # OpenVINO 模型权重
```

| 文件 | 用途 |
| --- | --- |
| [v4_openvino/PP-DocLayoutV4.xml](v4_openvino/PP-DocLayoutV4.xml) | OpenVINO 模型结构 |
| [v4_openvino/PP-DocLayoutV4.bin](v4_openvino/PP-DocLayoutV4.bin) | OpenVINO 模型权重 |
| [predict_layout.py](predict_layout.py) | V4 预处理、四边形区域框及关系输出解析 |
| [doclayout_v4_order.py](doclayout_v4_order.py) | 根据关系 logits 恢复 D²RO 阅读顺序 |

两个文件必须一起复制，保留相同文件名并放在同一目录。本模型由 PP-DocLayoutV4 ONNX 固定为单批量、800 × 800 输入后转换为 OpenVINO IR，已在 OpenVINO 2025.3 CPU 环境下验证。

**只复制模型文件还不够。** 原 V3 解析器不能直接解析 V4 的四边形区域框、query index 和阅读顺序关系输出，需要同时安装包内的两个 Python 文件。

## 2. 需要迁移的文件

源路径相对于本迁移包根目录 `PP-DocLayoutV4-OpenVINO/`；目标路径相对于另一台电脑的 SoC `1-1/Code/`。

| 操作 | 包内源路径 | 目标相对路径 |
| --- | --- | --- |
| 新增模型结构 | `v4_openvino/PP-DocLayoutV4.xml` | `models_openvino/PP-DocLayoutV4_openvino/PP-DocLayoutV4.xml` |
| 新增模型权重 | `v4_openvino/PP-DocLayoutV4.bin` | `models_openvino/PP-DocLayoutV4_openvino/PP-DocLayoutV4.bin` |
| 替换版面推理脚本 | `predict_layout.py` | `third_party/paddle_runtime/ppstructure/layout/predict_layout.py` |
| 新增阅读顺序脚本 | `doclayout_v4_order.py` | `doclayout_v4_order.py` |

具体步骤：

1. 备份目标电脑原来的 `Code/model.py` 和 `Code/third_party/paddle_runtime/ppstructure/layout/predict_layout.py`。
2. 新建目标目录 `Code/models_openvino/PP-DocLayoutV4_openvino/`，将包内 `v4_openvino/` 下的 `.xml`、`.bin` 两个文件复制进去，不要再嵌套一层 `v4_openvino/`。
3. 用包根目录的 `predict_layout.py` 替换目标电脑的同名版面推理脚本。
4. 将包根目录的 `doclayout_v4_order.py` 复制到目标电脑的 `Code/` 下。
5. 按第 3、4 节修改模型路径并设置环境变量，再执行第 6 节的验证命令。

迁移所需的四个文件均已包含在本包内，不需要再从本机实验目录查找其他脚本。将迁移包复制到目标电脑只是传输步骤，还需按上述目标路径安装文件。

迁移后的目录结构应为：

```text
1-1/
└── Code/
    ├── __init__.py
    ├── model.py
    ├── test.py
    ├── doclayout_v4_order.py                         # 新增
    ├── models_openvino/
    │   ├── PP-DocLayoutV3_openvino/                 # 原模型可保留
    │   ├── PP-DocLayoutV4_openvino/                 # 新增
    │   │   ├── PP-DocLayoutV4.xml
    │   │   └── PP-DocLayoutV4.bin
    │   └── …                                       # 原有其他模型
    └── third_party/
        └── paddle_runtime/
            └── ppstructure/
                └── layout/
                    └── predict_layout.py           # 替换
```

如果目标电脑的 `Code/models_openvino` 指向独立的 `PaddleOCR-release37/models_openvino` 文件夹，可以把新增的 `PP-DocLayoutV4_openvino` 目录放入该实际模型目录；确保 `Code/model.py` 最终拼接出的 XML 路径能够访问即可。

## 3. 修改版面模型路径

在目标电脑原有的 `Code/model.py` 中找到：

```python
layout_model=models_openvino_root / "PP-DocLayoutV3_openvino" / "PP-DocLayoutV3.xml",
```

修改为：

```python
layout_model=models_openvino_root / "PP-DocLayoutV4_openvino" / "PP-DocLayoutV4.xml",
```

不必整体替换 `model.py`。如果目标电脑已使用支持 `DOCFLOW_LAYOUT_MODEL` 环境变量的版本，也可以通过该环境变量指定 V4 XML 的绝对路径；原始 SoC `model.py` 不支持该环境变量，不能仅设置环境变量而不修改代码。

**不要把 `PP-DocLayoutV4.xml` 重命名为 `PP-DocLayoutV3.xml`。** 当前适配脚本根据模型文件名中的 `pp-doclayoutv4` 选择 V4 预处理和输出解析分支。

## 4. 关闭额外切片推理

运行前设置：

```text
DOCFLOW_LAYOUT_TILE_RECALL=0
```

这与本次测试配置一致，也与原 SoC V3 默认不做额外切片的行为一致。否则当前适配脚本可能对大图额外触发多次切片推理，增加耗时，并影响整页阅读顺序元数据。

Linux / Bash：

```bash
export DOCFLOW_LAYOUT_TILE_RECALL=0
```

Windows PowerShell：

```powershell
$env:DOCFLOW_LAYOUT_TILE_RECALL = "0"
```

也可以在原启动脚本中、创建引擎前设置：

```python
import os
os.environ["DOCFLOW_LAYOUT_TILE_RECALL"] = "0"
```

## 5. 保持其他流水线内容不变

继续使用目标电脑原有的 OCR、公式、表格、字体模型及其调用代码。无需整体覆盖 `Code/`，也无需迁移本实验修改过的 `test.py`、`predict_system.py` 或 `docflow_src/docflow/planning/reflow_planner.py`。

其中实验中的 `reflow_planner.py` 包含为高密度 PPT 排版尝试调整的缩放下限，不属于 V4 模型接入所需修改。

V4 适配脚本将四边形转换为原流水线使用的轴对齐 `bbox`，并提供 `label`、`score`、`raw_label`、`model_order` 等字段。`doclayout_v4_order.py` 负责从 query index 和两组关系 logits 恢复 D²RO 阅读顺序。原有下游模块继续使用这些兼容字段；后续 DocFlow 仍会执行原有文档重排逻辑。

## 6. 验证运行

激活目标电脑原来能够运行 SoC 流水线的 Python 环境，在 `1-1/` 目录下执行原命令，例如：

```bash
python Code/test.py --input dataset/exam_paper_02.png --output test-result-v4 --formats docx --save-stages --save-debug
```

上述环境变量需在同一终端中提前设置。输入图片路径可以替换为目标电脑上的实际样本。

确认以下事项：

1. 实际加载路径指向 `PP-DocLayoutV4.xml`。原版 `test.py` 的提示文字可能仍写着 V3，应以输出的模型路径为准。
2. 没有出现 `No module named 'Code.doclayout_v4_order'`。该文件必须位于 `Code/` 下，并保留原 SoC 启动方式和包结构。
3. 输出中存在有效区域，Word 能打开，正文可编辑；有表格的页面检查是否生成原生表格。

本次验证环境为 OpenVINO 2025.3、CPU。另一台电脑如果使用不同 OpenVINO 版本，先在原环境测试能否加载模型；遇到 IR 或算子兼容错误时，再对齐至已验证版本。

## 7. 回退到 V3

保留原 V3 模型文件以及替换前的 `predict_layout.py` 备份。需要回退时，将 `model.py` 中的版面模型路径改回 V3；如需完整恢复原版代码，再恢复备份脚本。原有 OCR、公式、表格模型无需更换。
