# v4-phonons 预注册（Stage 1 基准）

**版本：v4.0-phonons · 2026-12-10**

## 目标

在 Matbench phonons（1265 条，结构输入，目标 last phdos peak，cm⁻¹）上检验：

1. Huber 末层校正是否降低整体 MAE；
2. 尾部收益是否与 JDFT2D 同向；
3. 为后续 Risk-Controlled Selective Calibration 提供 dev 面板。

本阶段不提出新方法，只做基准。

## 数据与划分

```text
dataset: matbench_phonons
n: 1265
target: last phdos peak (cm^-1)
seed: 20261215
outer: 5 folds, 60/20/20
schemes: stratified, group (composition + atom count)
```

test 只开封一次。

## 模型

```text
CGCNN encoder
baseline: 普通线性头
Huber: 标准化目标上的 Huber 头
tail: 低正则 Ridge 头
```

训练协议与 JDFT2D 一致；epoch 上限 30；1 seed 先做方向检查。

## 主终点

```text
ΔMAE_overall = MAE(Huber) − MAE(baseline)
ΔMAE_top10  = top10(Huber) − top10(baseline)
```

判定：

```text
H1：ΔMAE_overall < 0 且 95% CI 不跨 0
H2：top-10 方向与 JDFT2D 同向（描述性，不作强确认）
```

如果 H1 失败：

```text
停止“跨数据集普适校正”的叙事
改写为“校正何时失效”
```

## 次终点

```text
top-5 MAE
severe underprediction
P@32 / R@32 / Enrichment@32
```

## 禁止

```text
不使用 phonons test 调 Huber alpha
不使用 phonons test 调门控
不在 test 上选择 checkpoint
```

## 变更控制

冻结后，方法、划分、主终点不得修改。  
任何变更必须新建 v4.1 并说明原因。
