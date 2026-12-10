# 第三方代码与数据说明

## CGCNN

本发布包的 `train_cgcnn_fixed.py`、`evaluate_cgcnn.py`、`calibration_controls.py` 等脚本使用了 CGCNN 的模型与数据处理结构。CGCNN 原始论文与实现：

- Tian Xie, Jeffrey C. Grossman. Crystal Graph Convolutional Neural Networks for an Accurate and Interpretable Prediction of Material Properties. Physical Review Letters, 2018.
- 上游实现：https://github.com/txie-93/cgcnn

本发布包不包含完整的上游 CGCNN 仓库。使用者应自行获取上游代码，并遵守其许可条款。

## 数据

JDFT2D 来自 Matbench：

- https://matbench.materialsproject.org/
- Dunn et al. Benchmarking Materials Property Prediction Methods: The Matbench Test Set and Automatminer Reference Algorithm. npj Computational Materials, 2020.

`data/matbench_jdft2d.json.gz` 仅用于复现本研究的输入转换；公开发布或再分发前请核对 Matbench / Materials Project 的数据许可。

## 其他

- CHGNet 仅用于探索性特征提取；本发布包不包含 CHGNet 模型权重。
- 本发布包不包含 CGCNN checkpoint、优化器状态或完整 runs/ 目录。
