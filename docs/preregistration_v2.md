# v2 评测预注册

**版本：v2.0 · 2026-11-30**

## 1. 目标

在独立于 v1 的划分上，用嵌套 CV 确认：

1. Huber 的整体增益是否复现；
2. Tail-aware 的尾部信号是否复现；
3. 成分分组划分下结论是否仍成立；
4. MEGNet 是否能复现方向性结果。

## 2. 数据与划分

- JDFT2D，636 条。
- 主划分：`data/splits_v2_stratified`，按 target 分层，outer 5 折，60/20/20，seed=20261201。
- 敏感性：`data/splits_v2_group`，按 composition + atom count 分组。
- v1 test 已冻结，不用于 v2 的任何选择。
- v2 test 只允许在 v2 方案冻结后由 seal evaluator 读取一次。

## 3. 嵌套 CV

outer：

```text
5 folds
```

inner：

```text
每个 outer-train 内 4 折
```

选择：

- CGCNN early-stopping epoch 由 inner CV 决定；
- Huber alpha 由 inner CV 决定；
- Tail-aware 的 threshold/tail_weight/alpha 由 inner CV 决定；
- outer test 只在最终评估时读取一次。

规模：

```text
1 个训练 seed
```

理由：先验证方法，不在 v2 同时铺 3 seeds；3 seeds 留 v3 或补充实验。

## 4. 方法

主方法：

```text
Baseline
Huber
```

探索性：

```text
Tail-aware Huber
```

MEGNet：

```text
CGCNN 流程跑通后再做 5 折 ×1 seed
```

## 5. 主终点

1. 材料级 ΔMAE（method − baseline），95% CI；
2. 全局 top-10% MAE；
3. severe underprediction（error < −100）。

## 6. 统计

- 材料级 cluster bootstrap，10000 次，seed=20261201；
- 配对方向统一为 method − comparator；
- 主终点 Holm 校正；
- 报告 Wilson CI、McNemar、直接配对 CI。

## 7. 停止/失败规则

- 整体 ΔMAE CI 跨 0：不能声称整体改善；
- top-10 CI 跨 0：不能声称尾部改善；
- group 与 stratified 方向相反：降低结论强度并报告不一致；
- Tail-aware 整体显著差于 Huber：只能写尾部 trade-off。

## 8. 封存

```text
sealed/v2_stratified/
sealed/v2_group/
```

同一 prereg-id 只允许一次最终评估。  
v2 test 不参与任何选择、调参或规则开发。

## 9. 变更控制

本文件与 v2 seal 哈希绑定。任何方法、阈值或分析变更必须新建 v2.x 版本并说明原因。
