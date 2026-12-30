# 单文档语义分割 CPU 推理

本目录提供 DeepLabV3+ MobileNetV3-Large OS16 Lite 的 PyTorch 参考实现。模型把文档和背景分成两类，摊开的双页输出为一张掩膜。运行时只需本目录、权重和输入图片。

## 运行

在本目录下操作。批处理脚本使用 Linux 的 `resource` 模块统计内存。参考环境为 Linux、Python 3.9 和 PyTorch 2.0.1，推理使用 CPU FP32。先按目标平台安装支持 CPU 的 PyTorch，再安装其余依赖。

```bash
python -m pip install -r requirements.txt
```

权重单独交付。将完整的 `best_p95_hd95.pth` 放在 `predict.py` 同级目录，或通过 `--weights` 指定路径。推理入口只接受 `DeepLabV3+-MobileNetV3-Large-OS16-Lite` 的完整检查点。加载时会校验模型标识和 513 输入尺寸，并读取 `threshold` 和 `state_dict`。

```bash
python predict.py --weights ./best_p95_hd95.pth --input-dir ./images --save-dir ./img_out --threads 2
```

将 `./images` 换成实际输入目录。脚本递归读取图片并保留子目录结构。省略路径参数时从 `../TEST_dewarp/` 读取，结果写入 `img_out/`。同一子目录下的同名图片会写入同一个 PNG 文件。

## 输出

在 [inference_config.py](inference_config.py) 中设置批处理输出。

| 用途 | OUTPUT_TYPE | MIX_TYPE | PNG 内容 |
| --- | --- | --- | --- |
| 生产对接 | `"mask"` | `1` | 原图尺寸单通道，背景 0，文档 255 |
| 可视化（默认） | `"mask"` | `0` | 原图与预测区域的叠加图 |
| 文档轮廓 | `"edge"` | 忽略 | 外轮廓 255，其他区域 0，线宽由 `EDGE_WIDTH` 控制 |

集成时可直接调用 [deeplab.py](deeplab.py)，复用同一个模型实例。

```python
from PIL import Image
from deeplab import DeeplabV3

model = DeeplabV3(mix_type=1)
with Image.open("input.jpg") as image:
    mask = model.detect_image(image, output_type="mask")
mask.save("mask.png")
```

`predict_mask(image)` 返回取值为 0 或 1 的二维 NumPy 数组。上例的 `detect_image` 返回取值为 0 或 255 的单通道 PIL 图像。

## 嵌入式移植对齐

1. 按 EXIF 方向校正后转 RGB。将长边等比例缩放到 513，宽高取整规则见 [utils/utils.py](utils/utils.py)。使用双三次插值，居中填充 RGB (128, 128, 128)，记录实际缩放尺寸与左上角偏移。
2. 像素转 FP32 并除以 255，按 RGB 顺序减均值 `(0.485, 0.456, 0.406)`，再除以标准差 `(0.229, 0.224, 0.225)`。输入形状为 `[1, 3, 513, 513]`。
3. [Lite 网络](nets/deeplab_mobile.py) 输出步长为 16，最终输出形状为 `[1, 2, 513, 513]`。对类别维做 softmax，取通道 1 的文档概率。
4. 裁去填充区，用 OpenCV 双线性插值恢复至方向校正后的原图尺寸，再应用严格大于阈值的判断。当前权重的阈值为 0.60。

批处理在输出目录写入 `inference_timing.csv` 和 `inference_timing_summary.txt`。`inference_seconds` 包含预处理、前向和所选输出模式的后处理。`total_seconds` 还包含图片读写。
