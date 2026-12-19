# v1 评测预注册

**版本：v1.0 · 2026-11-29**

## 数据

- JDFT2D，636 条。
- 主划分：`data/splits_v1_stratified`，按 target 分位分层，outer 5 折，60/20/20。
- 敏感性划分：`data/splits_v1_group`，按 composition + atom count 分组。
- 旧 v0 test 已在 `sealed/v0_contaminated.json` 登记为 development，不用于确认性结论。

## 主终点

1. 材料级 ΔMAE（method - baseline），95% CI。
2. 全局 top-10% 目标值材料 MAE。
3. 严重欠预测材料数（error < -100）。

## 次终点

RMSE、median AE、signed bias、max abs error、calibration slope、std(pred)/std(target)。

## 选择规则

- 所有超参数只在 outer-train 的 inner CV 上选择；
- outer test 只在最后读取一次；
- 不在 test 上选择 checkpoint、alpha、tail_weight、quantile 或规则；
- 主表报告 n、点估计、95% CI、配对 Δ、改善材料比例。

## 统计

- 材料级 cluster bootstrap 10000 次；
- 配对置换检验；
- 三个主终点做 Holm 校正；
- 15/15 只作描述，不作独立显著性。

## 停止/失败规则

- 如果 top-10% MAE 的 95% CI 跨 0，不能声称尾部改善；
- 如果整体 ΔMAE CI 跨 0，不能声称整体改善；
- 如果 group 划分与 stratified 划分方向相反，必须报告不一致并降低结论强度。

## 封存

- `sealed/v1_stratified/` 与 `sealed/v1_group/` 为封存记录；
- 同一 prereg-id 只允许一次最终评估；
- 任何第二次开封必须新版本号并记录原因。
