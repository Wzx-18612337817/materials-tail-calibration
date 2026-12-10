# v3 TailGate 封存 Test 结果

**版本：v1.0 · 2026-12-03**

## 0. 判定

```text
S1 整体非劣：失败（点估计 +1.55% > +1%）
S2 top-10 改善（vs Huber）：通过
S3 top-5 方向（vs Huber）：通过
S4 seed 稳定：无法复核（evaluator 只保存了 seed 平均预测）
S5 group 方向：未执行
```

**结论：v3 没有确认 TailGate 的方法主张。**  
S2/S3 只是“相对 Huber 的尾部回收”，但 TailGate 的尾部没有超过 baseline。

## 1. 材料级结果

| 方法 | 整体 MAE | top-10 | top-5 | severe<−100 |
|---|---:|---:|---:|---:|
| Baseline | 51.588 | 231.601 | 362.558 | 44 |
| Huber | **46.017** | 238.243 | 374.050 | 44 |
| Tail global | 49.893 | **227.751** | **360.648** | **41** |
| TailGate | 46.730 | 231.886 | 364.478 | 43 |

## 2. 主终点

### S1：整体非劣

```text
TailGate − Huber = +0.712
95% CI = [+0.137, +1.303]
相对变化 = +1.55%
```

预注册要求：

```text
点估计 ≤ +1%
95% CI 上界 ≤ +2%
```

结果：

```text
点估计失败；CI 上界通过
```

因此 S1 不能判为通过。

### S2：top-10

```text
TailGate − Huber = -6.357
95% CI = [-9.442, -3.213]
```

S2 通过。

但对比 baseline：

```text
baseline 231.601
TailGate 231.886
```

TailGate 只回收了 Huber 在 v3 上的尾部退化，**没有超过 baseline**。

### S3：top-5

```text
TailGate − Huber = -9.573
95% CI = [-13.638, -5.608]
```

S3 点估计通过。

但：

```text
baseline 362.558
TailGate 364.478
```

同样没有超过 baseline。

## 3. v3 与 v2 的差异

v3 中：

```text
Huber 的 top-10/top-5 比 baseline 更差
```

这与 v2 相反：

```text
v2 Huber top-10 明显优于 baseline
```

因此 v3 再次说明：

> Huber 的尾部效果依赖数据划分；TailGate 的“尾部收益”在 v3 只表现为修复 Huber 的尾部退化。

## 4. 不能写的内容

```text
TailGate 已确认有效
TailGate 改善了高值尾部（相对 baseline）
Huber 稳定改善尾部
S4 seed 稳定
group 方向一致
```

## 5. 限制

- evaluator 只输出 seed 平均预测，S4 无法从现有 test 产物复核；
- S5 group 未执行；
- S1 点估计失败，不能通过事后改阈值挽救；
- 本结果固定，不再重开 v3 test。

## 6. 下一步

v3 应作为失败确认记录，而不是继续调参依据。  
若继续，需要新方法或新数据，并新建 v4 预注册。
