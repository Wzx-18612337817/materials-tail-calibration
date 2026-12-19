# 稳健末层校正能否改善材料性质预测的高值尾部？

副标题为“CGCNN 在 JDFT2D 多套划分与 Matbench phonons 上的实证研究”。作者为王子轩（Zixuan Wang），单位为北京信息科技大学计算机学院。

本归档提供论文用到的五项已完成评估、开发面板、选参记录和表格核对工具。代码仓库为 [materials-tail-calibration](https://github.com/Wzx-18612337817/materials-tail-calibration)。远端版本可能与本地归档不同，请以同一份归档中的程序、协议和数据为一组核对。

## 1. 快速核对论文数字

在解压得到的 `code_release` 根目录执行下面一行。需要 Python 3.10 或更高版本，只使用标准库，通常不需要 GPU、网络或模型权重。

```bash
python scripts/verify_paper.py
```

程序以只读方式核对五套记录的测试折、材料 ID 并集、协议、封存日志、预测与指标文件的 SHA-256。它同时核对五张主表的点估计、v2 与 v3 的选参值，以及 v2 分组测试材料和分层选参材料的重叠数。若出现不一致，程序返回非零状态。末行以 `PASS` 开头表示上述核对通过。它不训练模型、不生成新预测、不重做区间估计，不调用封存评估脚本。

若使用单独分发的 ZIP，可在解压后的根目录运行 `python scripts/check_bundle.py` 核对包内文件清单。版本控制工作区可能还含未用于本文的历史文件。核对只覆盖清单中的路径。

## 2. 结果与证据范围

在 JDFT2D 的四项评估和 phonons 的分层评估中，Huber 的整体 MAE 均低于原始模型。JDFT2D 的三套方案使用同一批 636 个材料，尾部变化随划分而异。v3 中 TailGate 的整体 MAE 相对 Huber 增加 1.55%，超过 1% 的预设上限。phonons 的前 10% 组差值区间低于零，前 5% 组区间跨越零。这一外部检查只用一个训练种子。

| 论文位置 | 数字与来源 |
|---|---|
| 表 1、图 1 | [四项评估](docs/tables/table1.csv) 与 `predictions/` 下对应材料预测。v1 从三个种子的预测均值开始，v3 的文件已按种子求均值 |
| 表 2、图 2 | [v3 点估计](docs/tables/table2.csv)、[v3 原始单位配对差](docs/v3_test_results.md)、[门控记录](artifacts/v3_gate/selection.json) |
| 表 3、图 3 | [v2 折外比较](docs/tables/table3.csv)、[材料面板](screen/artifacts/panel_v2strat_oof_material.csv)、[理想选择](artifacts/oracle_v2/oracle_summary.json)、[材料分组选择器](artifacts/grouped_selector/grouped_selector.json) |
| 表 4 | [v3 候选命中](docs/tables/table4.csv)，从已保存的预测按名次汇总，属探索性分析 |
| 表 5 | [phonons 点估计](docs/tables/table5.csv)、[既有配对区间](docs/v4_phonons_stage1_paired_differences.csv) |
| 附表 A1、A2 | [外层参数](artifacts/fold_choices.csv)、[逐折 MAE](docs/tables/tableA2.csv)、[历史训练配置摘要](artifacts/archived_training_configs.csv) |
| 第 5.3、5.5 节 | [开发阶段候选](screen/artifacts/final_candidate.json) 中的 `C1_conservative` 与 `chgnet/chgnet_v2_heads/` 中的冻结特征探索 |
| 复现范围与勘误 | [评估定义、协议差异、原始汇总末位修正](docs/REPRODUCIBILITY.md) |

### v2 分组评估的解释

五个分组测试折共含 636 个不同材料。逐折核对材料 ID 后，发现其中 511 个（80.3%）也出现在同编号分层折的内层验证集中。各分组折内部的训练、验证和测试材料互不重叠。由于分组评估沿用了分层选出的训练预算和 Huber α，该结果仅用于考察划分敏感性，不能单独证明对新材料组的独立泛化。

[逐折计数与协议执行差异](docs/REPRODUCIBILITY.md)对应论文第 4.1、7 节和附录 A.2。表 1、2、5 的误差来自外层测试预测，表 4 使用外层测试预测计算筛选指标。表 3 只用于分析内层折外开发数据。验证集用于选参，未将其误差代作外层测试误差。

[选参文件格式与兼容性检查](docs/TRAINING.md)说明如何在保留原归档的前提下核对另一份 v2 参数文件。可单独运行 `python -B tests/test_v2_alpha.py` 检查新旧字段、冲突处理和文件保护。该测试只使用临时构造的 JSON 示例。

## 3. 文件结构

- `docs/` 保存预注册方案、历史结果说明及按中文终稿口径生成的表格。早期报告中的解释以终稿及勘误为准。
- `data/` 保存 Matbench 原始压缩数据、JDFT2D 标签和原子特征表。数据转换见 [数据说明](data/README.md)。
- `splits/` 保存纳入评估的分层、v2 分组及内层划分。`sealed/` 保存对应协议校验值和事件日志。v1 被中止的首次启动与 v1.1 的正式输出分开保留。
- `predictions/` 保存已评估的 v1.1、v2 分层、v2 分组、v3 分层和 phonons 分层结果。`frozen/` 保存 v1 与 v2 的既有统计。
- `screen/` 和 `artifacts/` 提供论文使用的开发数据与选择记录。`chgnet/` 只涉及冻结特征探索。
- `scripts/` 收录训练、选参与评估实现。`scripts/cgcnn/` 保留所需的上游数据与模型模块及其许可。

## 4. 重现范围

归档支持在无模型权重的环境中核对主要表格。训练环境、文件路径、按折参数及历史命令见 [训练流程说明](docs/TRAINING.md)。训练说明仅用于记录既有流程。检查论文结果无需执行其中的训练命令。

现有记录不足以重新检验 v3 的逐种子稳定性，也不能恢复 phonons 每折最终选取的超参数。未评估的 v1、v3 和 phonons 分组划分未纳入随文 ZIP，核验程序不读取这些分组。请勿用已经完成评估的测试材料调参，或覆盖原始记录。

## 5. 许可

项目代码采用 [MIT License](LICENSE)。CGCNN 模块保留[上游许可](scripts/cgcnn/LICENSE)。数据与第三方组件的来源和适用范围见 [第三方说明](THIRD_PARTY.md)。
