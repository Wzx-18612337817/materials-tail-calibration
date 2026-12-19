# v1_test_v1.1 冻结记录

本目录冻结 v1.1 seal 的一次性 test 评估结果。

## 结论

- Huber 是确认性主结果（整体 MAE）。
- Huber 未改善 top-10% 尾部。
- Tail-aware 是探索性尾部信号，不能写成已确认方法。
- v1 test 不再用于选择、调参或规则修改。

## 允许

- 对同一预测文件做描述性再分析；
- 补充 CI、比例、McNemar、P/R/E；
- 修正文档措辞。

## 禁止

- 在 v1 test 上重选方法/alpha/tail weight；
- 把 Tail-aware 写成确认性结论；
- 修改 predictions、seal、ledger。

## 文件

- `results.json`：权威统计结果
- `material_level.csv`：636 个材料级记录
- `tables/`：论文/报告表
- `manifest.json`：输入与脚本哈希
- `decision.json`：冻结决策
