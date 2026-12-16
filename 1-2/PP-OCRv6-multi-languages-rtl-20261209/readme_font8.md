# PP-OCRv6 RTL 多语言识别 font8

## 训练目标

基于 PaddleOCR `release/3.7` 和官方 `PP-OCRv6_small_rec` 预训练权重，混合微调阿拉伯语（`ar`）、希伯来语（`he`），并增加英语、数字及 RTL 标点混排样本。保持官方 Small 识别架构，没有加入额外 RTL 网络模块。

font8 在原有数据基础上，为每种语言增加 8 个字体家族的合成样本。后续阿拉伯语定向增强版进一步补充易混字符、变音符、标点及英文／数字混排样本。

训练对象为裁切后的单行文字图片。标签采用从左到右的**视觉字符顺序**，图像保持正常方向；整页测试先检测文字区域，再识别，最后将视觉顺序转换为逻辑文本。

## 环境安装

沿用已有的 `paddleocr` 环境，不需要为本次数据和字体调整重新安装依赖。

```bash
cd /path/to/PaddleOCR-release37
conda activate paddleocr

python -c "import paddle; print(paddle.__version__); print(paddle.is_compiled_with_cuda())"
```

本次评测使用 Python 3.9.25、PaddlePaddle GPU 3.2.0。最小迁移包测试使用 OpenCV、NumPy、Pillow、PyYAML、`rapidfuzz`、系统 FriBidi 和 Pillow 的 RAQM 支持，以及支持阿拉伯语／希伯来语的 DejaVuSans.ttf 字体。

```bash
python -c "import ctypes.util; from PIL import features; print(ctypes.util.find_library('fribidi')); print(features.check_feature('raqm'))"
```

## 数据集构建

### font8（20261209）
以 `mixed2_data_20261203` 为基础单独建立 font8 数据集，保留原有合成数据和真实文本行，新增阿拉伯语、希伯来语字体样本。

```text
data/mixed2_data_font8_20261209/
├── train.txt
├── val.txt
├── dict.txt
├── dict_no_space.txt
└── images/
```

| 项目 | 数量 |
|---|---:|
| 训练样本 | 210,812 |
| 主验证样本 | 16,883 |
| 对照验证样本 | 3,400 |
| 真实行验证样本 | 160 |
| 字体验证样本 | 3,200 |
| 新增字体训练样本 | 32,000 |
| `dict_no_space.txt` 字符条目 | 244 |
| `dict.txt` 字符条目，含空格 | 245 |

主要调整：

1. 每种语言增加 8 个字体家族，每个字体生成 2,000 条训练样本，共新增 32,000 条；保留基础版本原有训练样本。
2. 新增字体样本中，普通文本占 50%，英语／数字混排占 25%，标点相关文本占 25%。
3. 保持字符表索引和主验证集不变。使用验证分区文本生成字体验证样本，每个字体 200 条，共 3,200 条，仅作补充诊断。
4. 训练图像尺寸设为 `3×48×1280`，CTC 时间步为 160，标签最长 128 个码点。

新增字体如下：

| 语言 | 新增字体家族 |
|---|---|
| 阿拉伯语 | Cairo、Tajawal、Changa、Almarai、El Messiri、Lateef、Scheherazade New、Reem Kufi |
| 希伯来语 | Assistant、Alef、David Libre、Frank Ruhl Libre、Rubik、Noto Sans Hebrew、Secular One、Suez One |

训练文件每行格式为：

```text
images/图片文件名.jpg<TAB>视觉顺序标签
```

训练使用 `dict_no_space.txt` 配合 `use_space_char: true`；最小迁移包默认读取导出模型内置的同一字符表。


### 阿拉伯语定向增强版（20261215）
保留 font8 的全部 210,812 条训练样本，增加 12,600 条阿拉伯语样本，合计 **223,412 条训练样本**。主验证集仍为 16,883 条，其他验证集和字典保持不变。

定向样本覆盖 `ب/ي`、`ن/ل`、`ت/ة`、`ش/ر`、`خ/ت`、`ذ/د`、`س/ر`、`ى/ي`、`أ/ا`、`ع/غ` 等易混字符，以及变音符、标点相邻和英文／数字混排。新样本从基础训练分区抽取文本重渲染，没有从测试图片、测试标注或测试预测抽取文本。



## 模型训练

单卡训练命令如下。重新训练时使用新的输出目录：

```bash
# font8
python tools/train.py \
  -c configs/rec/PP-OCRv6/PP-OCRv6_small_rec_mixed2_font8_20261209.yml \
  -o Global.save_model_dir=./output/mixed2_small_rec_font8_20261209
```


## 模型评估

```bash
python tools/eval.py \
  -c configs/rec/PP-OCRv6/PP-OCRv6_small_rec_mixed2_font8_20261209.yml \
  -o Global.checkpoints=./output/mixed2_small_rec_font8_20261209/best_accuracy
```


## 导出推理模型

```bash
python tools/export_model.py \
  -c configs/rec/PP-OCRv6/PP-OCRv6_small_rec_mixed2_font8_20261209.yml \
  -o Global.checkpoints=./output/mixed2_small_rec_font8_20261209/best_accuracy \
     Global.save_inference_dir=./output/mixed2_small_rec_font8_20261209/inference
```

本目录已经包含两版模型的导出结果：

```text
output/mixed2_small_rec_font8_20261209/inference/
├── inference.json
├── inference.pdiparams
└── inference.yml
```


## 最小测试迁移包

原有测试集的单模型测试使用 `rtl_test_minimal/run_test.py`。包中只包含新增测试代码和说明，官方 PaddleOCR 模块从目标电脑已有的源码目录加载。

```text
rtl_test_minimal/
├── run_test.py             # 统一测试入口
└── README.md               # 最小迁移说明
```

### 迁移需要的文件

| 内容 | 当前项目位置 | 用途 |
|---|---|---|
| 最小脚本包 | `rtl_test_minimal/` | 自定义测试入口 |
| 导出识别模型 | `output/mixed2_small_rec_font8_20261209/inference/` | 复制完整目录，包含模型图、参数和内置字典 |
| 导出检测模型 | `inference_models/PP-OCRv6_small_det_infer/` | 官方 Small 检测器 |
| 测试图片及标注 | `data/ocr_multilangue_testset_20261111/` 中的阿拉伯语、希伯来语目录 | 原图、扫描图及对应真值 |
| 字符字典 | `data/mixed2_data_font8_20261209/dict_no_space.txt` | 与导出模型内置字典一致 |


### 完整运行命令

将脚本包、模型及测试数据放到目标电脑后，激活 PaddleOCR 环境，进入目标电脑的 PaddleOCR 源码根目录。若采用本文目录布局，执行：

```bash
python rtl_test_minimal/run_test.py \
  --paddleocr-root . \
  --rec-model ./output/mixed2_small_rec_font8_20261209/inference \
  --det-model ./inference_models/PP-OCRv6_small_det_infer \
  --test-data ./data/ocr_multilangue_testset_20261111 \
  --dictionary ./data/mixed2_data_font8_20261209/dict_no_space.txt \
  --arabic-base-dir R \
  --hebrew-base-dir R \
  --output ./output/mixed2_small_rec_font8_20261209 \
  --use-gpu
```

所有路径都可以替换为目标电脑的实际位置。输出目录必须为新目录或空目录；CPU 测试去掉 `--use-gpu`，若不能自动找到字体，追加 `--font /path/to/DejaVuSans.ttf`。

上述命令一次完成：加载已导出模型 → 检测裁切 → 识别 → RTL 视觉序转逻辑序 → CER 计算 → 生成带 CER 标题的图片和 HTML → 检查输入哈希及输出链接。



## 测试数据及标注版本

### 原有测试集

- 原图：`images_and_label_1019/`。
- 扫描图：`scan_images/`。
- 语言子目录：`029_ara_阿拉伯语`、`028_heb_希伯来语`。
- **评分标注为原图目录中的原始同名 TXT，未改词序**；扫描图使用对应原图的同一份 TXT。
- 评分前使用 NFC、去 `Cf` 格式控制字符、合并空白，保留大小写、数字、标点和音标。

实际评测 168 张，其中 156 张计入主 CER：阿拉伯语 76 张、希伯来语 80 张，包含各文档的原图和扫描变体。已用于训练的 6 份文档共 12 张变体仅作诊断；`03234_59cef944a4fd41d1ac01c4729d097c7d_01` 的原图与扫描图沿用既有排除规则。

### 新增 200 张测试集

图片实际地址：

```text
/media/ww/F9998166ACFA9A6F1/FinePDFs_singlepage_ar_he_20261209/
├── arb_Arab/images/     # 阿拉伯语 100 张
└── heb_Hebr/images/     # 希伯来语 100 张
```

采用 **2026-12-15 按 PDF 坐标恢复词序后冻结的标注版本**，不是数据集原始 `texts/` 中的旧词序文本。该集合使用 NFKC、去格式控制字符、合并空白，保留大小写、标点和音标。自动恢复词序不等于人工逐字精校，其中 33 页带有定位复核标记，均保留在主测试中。四版使用完全相同的冻结标注，没有按本次模型预测修改标注。



## 已完成的测试结果

四版分别为 hecontrast（20261126）、hereallines（20261203）、font8（20261209）、阿拉伯语定向增强版（20261215）。CER 越低越好。

|    测试集   |   语言   | hecontrast | hereallines | font8      | 定向增强版 |
|------------|---------|-----------:|------------:|-----------:|----------:|
| 原有 156 张 | 阿拉伯语  | 3.92%     | 5.47%       | 4.80%       | **4.26%** |
|            | 希伯来语  | 11.98%    | 11.75%      | **11.52%**  | 11.71%    |
|            | 合计     | 10.35%    | 10.48%      | **10.16%**  | 10.21%    |
| 新增 200 张 | 阿拉伯语  | 10.76%    | 10.61%      | **10.30%**  | 10.64%    |
|            | 希伯来语  | 6.91%     | 6.61%       | 6.42%       | **6.42%** |
|            | 合计     | 8.74%     | 8.52%       | **8.27%**   | 8.43%     |

相对上一版 font8，定向增强版在原有阿拉伯语上降低 0.54 个百分点，但在新增阿拉伯语上升高 0.34 个百分点；两套集合的合计 CER 分别上升约 0.05、0.16 个百分点，尚未取得整体改善。

四版比较沿用官方 PP-OCRv6 Small 检测器及相同检测框，检测长边 960，识别参考尺寸 `3×48×320`（动态宽度），识别 batch 16，置信度阈值 0.3，不启用方向分类。阿拉伯语和希伯来语均固定 `R` 基础方向转换，纯英语／数字行不转换。



## ABBYY 识别结果对比

ABBYY 结果来自原测试集 `aby_scan_pred/`。主比较使用共同有识别结果的 78 张扫描图，其中阿拉伯语 38 张、希伯来语 40 张。`aby_original_pred/` 缺少这两种语言的结果，因此原图不参与本项比较；新增 200 张也不参与本项比较。

| 语言     | 张数       | ABBYY CER   | font8 CER  | 定向增强版 CER |
|----------|----------:|-----------:|------------:|-------------:|
| 阿拉伯语  | 38        | 17.07%      | **6.39%**  | **5.27%**    |
| 希伯来语  | 40        | 14.75%      | **11.60%** | **11.93%**   | 
| 合计     | 78        | 15.21%      | **10.54%** | **10.58%**   |

三者采用相同原始 TXT 标注及 NFC 评分口径。此表中 font8 的数值仅来自扫描图，所以与上表原图＋扫描图的合并指标不同。



## RTL 后处理及评测口径

本文整页测试统一使用固定 `R` 基础方向处理阿拉伯语和希伯来语，纯英语／数字行原样返回。最小测试命令显式指定 `--arabic-base-dir R` 和 `--hebrew-base-dir R`；方向不根据 GT 选择，不改写识别文本，也不自动补全标点。

此处阿拉伯语 `R` 设置与 `readme_rtl_v2.md` 中记录的旧版固定 `L` 设置不同，复现时以本文命令为准。已经是逻辑顺序的文本不再重复转换。

CER 为所有图片的 Levenshtein 编辑距离之和除以所有标注字符数之和，包含替换、删除和插入，不是逐图 CER 的算术平均。参考字符不按识别模型字典过滤。

本文为检测＋裁切＋识别＋RTL 转换的整页端到端 CER，会受到漏检、多栏阅读顺序、标点附着及标注误差影响。不同测试集的规范化方式已分别列明，模型改进应在相同集合、标注及推理参数下比较。
