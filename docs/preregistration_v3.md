# v3 评测预注册（草案 · 条件化尾部校正 TailGate）

**版本：v3.0 · 2026-12-03（已冻结）**

**状态：已冻结。v3 test 未读取；v3 划分已生成并写入 seal。**

## 1. 目标

在独立于 v1/v2 的新划分上，确认离线筛查（`reports/screen_conditional_tail.md`）中提出的条件化尾部校正：

1. **主确认**：TailGate 在 v3 stratified 上“整体 MAE 非劣于 Huber（≤ +1%，非劣性边界 +2%）且 top-10/top-5 MAE 显著改善”；
2. **方向确认**：v3 group 划分上 top-10 方向一致；
3. **稳定性确认**：3 个 seed 的 top-10 方向一致，且整体代价不集中在单个 seed；
4. **机制确认**：收益主要来自门控“避免误伤”，而不是一个新的全局损失；报告门控比例、门控内高值召回、以及 hard/switch 对照。

**不做**：MEGNet/CHGNet 跨架构确认（留作附录/未来工作）；新架构探索；LLM 策略选择（H2 仍按原路线另行设计）。

## 1.1 v3 group 高值检查（冻结前）

```text
v3 stratified test 高值：13/10/9/13/19，总计 64
v3 group test 高值：15/12/9/13/15，总计 64
```

每折 group 高值均 ≥ 8，满足 S5 的方向性确认门槛；S5 仍只作方向，不作强确认。

## 2. 数据与划分

- JDFT2D，636 条。
- `data/splits_v3_stratified`：按 target 的 5 分位分层，outer 5 折，60/20/20，`seed = 20261210`；
- `data/splits_v3_group`：按 composition + atom count 分组，outer 5 折，`seed = 20261210`；
- test 并集 = 636、互不重叠、train/val/test 两两不交（与 v1/v2 相同约束）；
- 每个 outer 折的 train+val（508）内做 4 折 inner CV（stratified by target），inner 划分 seed = 20261210 + outer；
- **v1 test、v2 test、v2 group test 全部视为已开封，不参与 v3 任何选择**；
- v3 test 两个文件在运行前生成 `sealed/v3_stratified/`、`sealed/v3_group/` 并写入本预注册文件哈希。

## 3. 方法（冻结族）

### 3.1 训练流程（每个 outer fold、每个 seed）

```text
inner CV  : 每个 outer-train+val 内 4 折；只用 inner-val 选 CGCNN epoch
outer fit : 用 4 个 inner 的 median best_epoch 作为固定 epoch
            在 outer-train 上训练，保存 final-epoch checkpoint
            不使用 outer-val 做 early stopping
outer-val : 只用于最终报告，不参与 epoch/alpha/门控选择
```

说明：

- 这是严格嵌套版本：outer-val 不再参与模型选择；
- final-outer 训练使用 `checkpoint.pth.tar`（最后一个 epoch），不是 `model_best`；
- 头部仅在 outer-train 上拟合；`outer-val` 只读特征与评估。

```text
features: 末层输入特征（penultimate）
robust head  H_r : HuberRegressor(alpha = inner-CV 选择)
tail head    H_t : Ridge(alpha = inner-CV 选择)   # 低正则末层 = “少收缩”专家
uncertainty  û  : 3 个 seed 的 H_r 预测在 outer-val/test 材料上的标准差
```

### 3.2 推理规则（冻结）

```text
score(x) = z(ĥ_r) + 0.5 · z(û)          # z 统计量取自 inner fit 集
gate     = 1[ score ≥ quantile_{inner fit}(1 − f) ]
ŷ        = ĥ_r + gate · clip(ĥ_t − ĥ_r, −c, +c)
```

超参空间（全部由 inner CV 选择，不手工指定）：

```text
f ∈ {0.15, 0.20, 0.25}
c ∈ {25, 50, 100, ∞(hard switch)}
β ∈ {0.5, 1.0}
```

选择规则（冻结，写死在评测程序里）：

```text
在 inner OOF 上，对所有 (f, c, β) 组合：
  约束：overall MAE ≤ 1.01 × inner MAE(H_r)
  目标：min inner top-10% MAE
  选中的配置在 outer fit 上复核后，用于该 outer fold 的 val/test
```

**若没有配置满足约束**：该 outer fold 回退为“不门控”（纯 Huber），并在结果中报告回退折数。该回退也算方法的一部分。

### 3.3 对照

```text
baseline       : CGCNN 原模型
huber          : 现有 Huber 头（复现）
tail_global    : H_t 全局应用（预期整体变差，用于展示 trade-off）
tailgate_switch: 本方法 c=∞（激进）
tailgate_clip  : 本方法（推荐）
oracle_switch  : 逐材料选择 H_r/H_t（仅作上限参考，不进论文主张）
```

## 4. 主终点与判定

**主终点（stratified，材料级，3 seeds 先按材料平均）**：

1. `ΔMAE_overall = MAE(TailGate) − MAE(Huber)`；
2. `ΔMAE_top10 = top10_MAE(TailGate) − top10_MAE(Huber)`。

**成功判定（全部满足才算确认）**：

| 编号 | 判定 | 阈值 |
|---|---|---|
| S1 | 整体非劣 | 点估计 ΔMAE_overall ≤ +1%；配对 95% CI 上界 ≤ +2% |
| S2 | top-10 改善 | 点估计 ΔMAE_top10 < 0；配对 95% CI 上界 < 0 |
| S3 | top-5 方向 | 点估计 ΔMAE_top5 < 0（CI 仅报告） |
| S4 | seed 稳定 | 3 个 seed 中至少 2 个 top-10 方向为负，且 seed 平均 top-10 为负 |
| S5 | group 方向 | v3 group 的 ΔMAE_top10 < 0（1 seed 即可，只要求方向） |

**S5 功效规则（在生成划分后立即检查）**：

- 每个 group outer test 折的高值材料数（target > q90）必须 ≥ 8，才把 S5 当作方向性确认；
- 若任一折 < 8，S5 只报告方向，不写成确认性结论；
- 若 group 总高值材料 < 48，group 结果只进附录。

**失败判定**：

- S1 或 S2 失败 → 方法不成立，只能写“条件化校正的离线信号”；
- S5 失败但 S1–S4 成立 → 写“stratified 上成立、group 上方向不一致”，降低结论强度；
- 任一项 CI 跨 0 且点估计方向相反 → 不能声称对应结论。

**次终点**：top-5 MAE、severe underprediction 计数、改善材料比例、校准斜率、门控比例与门控内高值/severe 召回。

## 5. 统计

- 材料级 cluster bootstrap，B=10000，seed=20261210，percentile 95% CI；
- 配对方向统一为 method − comparator（负值更好）；
- 主终点 Holm 校正（2 个主终点）；
- 同时报告 per-seed 与 seed 平均两套结果；
- 报告逐 outer fold、逐 block（按材料主 fold）的表。

## 6. 规模与成本

```text
stratified: 5 outer × 3 seeds = 15 个 CGCNN encoder/头训练
            + 5 outer × 4 inner × 1 seed = 20 个 inner encoder/头训练
group     : 5 outer × 1 seed = 5 个 encoder + inner 同量级（方向检查可复用 stratified 的超参规则）
test      : 每个划分只读一次，ledger 记录
```

预计与 v2 的 25 个模型同量级（stratified 35 个 + group 25 个）。

## 7. 停止规则与变更控制

- 本文件冻结后，方法、超参空间、选择规则、主终点不得修改；
- v3 test 只允许由 `eval/eval_v3_sealed.py` 读取一次（`--confirm-final --prereg-id v3`）；
- 失败即报告失败；不允许根据 test 结果回改方法或再选配置；
- 任何变更必须新建 v3.1 并说明原因，重跑未开封部分；
- v2 test 与 v1 test 不得作为 v3 的选择依据，也不得在 v3 报告中作为“补充确认”。

## 8. 预期与风险（写死在预注册里，避免事后解释）

基于离线筛查：

```text
预期 ΔMAE_overall  : −1% ～ +1.5%（点估计）
预期 ΔMAE_top10    : −4% ～ −7%
预期 ΔMAE_top5     : −3% ～ −6%
预期门控比例       : 15–25%
预期 v3 group 方向 : 负（composition-group 代理上为 −6.5%）
```

已知风险：

1. dev panel 的乐观偏差（val 选择）可能让 v3 收益小于预期；
2. v2 test 曾观察到 Huber 尾部收益很大的“有利划分”，v3 可能回到 v1 式的阴性，届时 S2 可能失败；
3. 尾部头的 inner 选择若不稳定，可能使整体代价超过 +1%，需要回退机制（§3.2）保护；
4. group 划分的 test 材料在组成上孤立，CHGNet/kNN 类信号不可用；本方法只用 CGCNN 内部信号，这是优势，但仍需 S5 验证。

## 9. 与主张台账的对应

成功后新增/更新：

```text
C6  TailGate 条件化尾部校正：整体非劣 + top-10/top-5 改善
C7  Huber 的尾部收益依赖划分（维持 C4a；v3 作为新证据）
C8  group 划分方向（若 S5 通过）
```

失败后：

```text
C6 记为“离线筛查通过、确认失败”
C4a 维持“依赖划分”
```
