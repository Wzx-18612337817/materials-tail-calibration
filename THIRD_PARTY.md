# 第三方代码与数据说明

## CGCNN

本发布包的 `train_cgcnn_fixed.py`、`evaluate_cgcnn.py`、`calibration_controls.py` 等脚本使用了 CGCNN 的模型与数据处理结构。CGCNN 原始论文与实现：

- Tian Xie, Jeffrey C. Grossman. Crystal Graph Convolutional Neural Networks for an Accurate and Interpretable Prediction of Material Properties. Physical Review Letters, 2018.
- 上游实现：https://github.com/txie-93/cgcnn

本包随附原实验环境所用的 CGCNN 数据处理与模型模块，位于 `scripts/cgcnn/`，保留 [Tian Xie 的上游 MIT 许可](scripts/cgcnn/LICENSE)。完整上游项目及示例见上面的原始实现链接。本包不含训练权重。

## 数据

本研究使用 Matbench 的 JDFT2D 与 phonons 任务：

- Matbench 项目：https://matbench.materialsproject.org/
- Dunn et al. Benchmarking Materials Property Prediction Methods: The Matbench Test Set and Automatminer Reference Algorithm. npj Computational Materials, 2020.

`data/matbench_jdft2d.json.gz` 与 `data/matbench_phonons.json.gz` 用于复现输入转换。数据文件的公开发布与再分发请遵守 Matbench / Materials Project 的适用许可；本仓库的 MIT License 不覆盖这些数据。

## 其他

- CHGNet 仅用于探索性特征提取；本发布包不包含 CHGNet 模型权重。
- 本发布包不包含 CGCNN checkpoint、优化器状态或完整 runs/ 目录。
- phonons group test 尚未随包分发；本包只含已评估的 stratified split 和其封存记录。
