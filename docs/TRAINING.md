# 训练流程与选参记录

## 阅读顺序

论文主表核对只需要在发布包根目录运行 `python scripts/verify_paper.py`。以下内容记录训练过程，供独立复现时参考。本次中文定稿没有运行训练、模型预测、参数搜索、选择器拟合或新的 bootstrap。下列命令与原始封存评估相互分离，输出均放在独立目录。

## 环境

原项目使用 Python 3.10、WSL2 Ubuntu、PyTorch 2.11.0+cu128 与 CUDA 12.8。归档环境清单列出 NumPy 1.26.4、pandas 2.3.3、SciPy 1.15.3、scikit-learn 1.7.2 和 pymatgen 2025.10.7。`requirements.txt` 是依赖范围，不能据此保证不同硬件上的逐位一致。CHGNet 探索另需相应模型与依赖，查阅已有特征预测无须安装 CHGNet。

下文是 Bash 示例。所有段落从解压后的 `code_release` 目录开始，在同一个终端按顺序使用。若只复核终稿数值，请使用上面的只读入口。

```bash
set -eu
export WORKSPACE="$PWD"
export PYTHONPATH="$WORKSPACE/scripts:$WORKSPACE"
export RUNS="$(mktemp -d "$WORKSPACE/replication.XXXXXX")"
export DATA_ROOT="$RUNS/jdft2d"
python scripts/convert_matbench_to_cgcnn.py \
  --input "$WORKSPACE/data/matbench_jdft2d.json.gz" \
  --output "$DATA_ROOT" \
  --target exfoliation_en \
  --atom-init "$WORKSPACE/data/atom_init.json"
```

使用包内既有划分。训练代码读取 `scripts/cgcnn/` 下的数据和模型模块。`calibration_controls.py` 还依赖 `scripts/weight_editor.py`。选参、训练与绘表分别保存，核对论文结果不需要转换原始数据。

## v3 内层路径和头部拟合

第 0 个训练种子的内层记录直接保存在 `inner_编号/` 下。其余两个种子使用子目录 `seed_1` 和 `seed_2`。这与 `v3_select_alphas.py` 及 `v3_select_gate.py` 查找数据的路径一致。按验证 MAE 选择内层检查点，回归头各自搜索 α ∈ {0.0001, 0.001, 0.01, 0.1, 1, 10, 100, 1000}。

```bash
for outer in 0 1 2 3 4; do
  split="$WORKSPACE/splits/splits_v3_inner/outer_$outer"
  for inner in 0 1 2 3; do
    for seed in 0 1 2; do
      dest="$RUNS/cgcnn_v3_inner/outer_$outer/inner_$inner"
      if [ "$seed" != 0 ]; then dest="$dest/seed_$seed"; fi
      python scripts/train_cgcnn_fixed.py \
        --data-root "$DATA_ROOT" --split-dir "$split" \
        --fold "$inner" --seed "$seed" --epochs 30 --no-test \
        --output-dir "$dest"
      python scripts/calibration_controls.py \
        --checkpoint "$dest/model_best.pth.tar" \
        --data-root "$DATA_ROOT" --split-dir "$split" \
        --fold "$inner" --output-dir "$dest/controls"
    done
  done
done
python scripts/eval/select_inner_epochs.py \
  --root "$RUNS/cgcnn_v3_inner" --out "$RUNS/epochs.json"
python scripts/eval/v3_select_alphas.py \
  --root "$RUNS/cgcnn_v3_inner" --out "$RUNS/alphas.json"
```

轮数预算由四个内层最佳轮数的中位数取整得到。每类 α 由 4 折 × 3 种子的 12 个最佳值取对数中位数后映射至 {0.1, 1, 10, 100, 1000}。历史选择分别见 `artifacts/v3_inner_selected_epochs.json` 与 `artifacts/v3_inner_selected_alpha_3seed.json`。复现输出可能与历史选择不同，不能覆盖原记录。

## v3 外层拟合

下方命令明确使用论文的既有参数。每行四个数字依次为外层折编号、训练轮数、Huber α 和 Ridge α。第 0 折 Ridge α 为 10，其余为 100。最终特征来自最后一轮 `checkpoint.pth.tar`。

```bash
for spec in "0 22 100 10" "1 28 100 100" "2 16 100 100" "3 13 100 100" "4 24 100 100"; do
  set -- $spec
  outer=$1
  epochs=$2
  huber=$3
  ridge=$4
  split="$WORKSPACE/splits/splits_v3_stratified"
  for seed in 0 1 2; do
    dest="$RUNS/cgcnn_v3/fold_$outer/seed_$seed"
    python scripts/train_cgcnn_fixed.py \
      --data-root "$DATA_ROOT" --split-dir "$split" \
      --fold "$outer" --seed "$seed" --epochs "$epochs" \
      --no-test --output-dir "$dest"
    python scripts/eval/v3_fit_heads.py \
      --checkpoint "$dest/checkpoint.pth.tar" \
      --data-root "$DATA_ROOT" --split-dir "$split" \
      --fold "$outer" --seed "$seed" \
      --alpha-huber "$huber" --alpha-ridge "$ridge" \
      --output-dir "$dest/heads"
  done
done
python scripts/eval/v3_select_gate.py \
  --runs "$RUNS" --split-dir "$WORKSPACE/splits/splits_v3_stratified" \
  --out "$RUNS/v3_gate"
```

门控记录中的 `score_threshold` 对应内层折外分数分位数。`artifacts/v3_gate/selection.json` 保留实际选择。查看终稿使用 `predictions/v3_test/` 中的归档预测即可。历史 `v3_sealed_eval.py` 会写入评估日志，不属于归档复核步骤。

## 其他评估

- v1 各折使用三个种子，原始模型来自外层验证误差最小的检查点，回归头在外层验证集选参。选择见 `artifacts/v1_control_choices.csv`。
- v2 先用四个内层折确定外层训练预算与 Huber α。外层训练从预算内选择验证误差最小的检查点。分组评估沿用分层预算和 α。`artifacts/archived_training_configs.csv` 同时保留预算和实际最优轮数。v2 头部控制记录采用 `artifacts/v2_inner_selected_alpha.json` 中的 `selected_alpha`。
- 选择器所需的 `screen/artifacts/panel_v2strat_oof_material.csv`、理想选择摘要及选择器输出已随包提供。`scripts/eval/grouped_selector_ceiling.py` 会重新拟合随机森林，`scripts/eval/oracle_ceiling.py` 会重新抽样。它们只是历史实现，使用只读入口即可验证既有结果。
- phonons 数据转换时使用 `data/matbench_phonons.json.gz` 与 `--target "last phdos peak"`。分层划分在 `splits/splits_v4_phonons_stratified/`。五折各使用种子 0，验证集选择检查点及 α。缺少最终逐折选择记录，归档支持对已保存预测的核对，不能保证重建全部训练细节。

历史脚本保留部分原工作环境的默认路径。独立复现时请显式指定输入、模型和输出路径。未执行的分组测试不在本文复现范围内。

