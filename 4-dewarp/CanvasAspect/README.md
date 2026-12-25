# 前置画布：宽高比与透视视角恢复

输入原图与四角点，UVDoc 提供页面材料路径，MoGe-2 三维点沿路径量弧长并拟合展开 W/H，最后用四角点单应变换输出正视画布。输出留给后续局部形变校正。


## 单张推理

Python 3.10 环境安装 `requirements.txt`，并把另行交付的两个权重放到：

- `weights/moge-2-vits-normal.pt`
- `UVDoc/model/best_model.pkl`

在本目录运行：

```bash
python canvas_frontend.py --image /path/to/image.jpg \
  --corners-json /path/to/corners.json --output output/canvas.jpg
```

`corners.json` 例子：`[[100,100],[900,120],[880,1300],[110,1280]]`，单位为原图像素。输出同名 JSON 含 `aspect_ratio`、ROI、内参来源、单应矩阵与复核标记。外部代码可调用：

```python
canvas, result = restore_canvas(bgr, corners, uvdoc_model, moge_model,
                                camera_intrinsics=None)
```


## 验证与来源

`python test_camera_intrinsics.py` 检查内参裁剪、缩放与深度反投影。
第三方实现： [MoGe-2](https://github.com/microsoft/MoGe)、[UVDoc](https://github.com/tanguymagne/UVDoc)。MoGe 及 utils3d 的许可证保留在 `vendor` 中。
