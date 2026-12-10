# 稳健末层校正 / JDFT2D 代码发布包

公开仓库：https://github.com/Wzx-18612337817/materials-tail-calibration

对应论文草稿：

```text
稳健末层校正能否改善材料性质预测的高值尾部？
——基于 CGCNN/JDFT2D 的多划分封存评估
```

本发布包只包含**代码、数据划分、冻结预测、seal/ledger 与结果表**，不包含模型 checkpoint，避免把数 GB 的训练产物放进代码仓库。

## 1. 研究结论摘要

- Huber 末层校正能在 v1/v2/v3 上稳定降低整体 MAE。
- Huber 的高值尾部收益随数据划分改变：v1 阴性、v2 阳性、v3 阴性。
- TailGate 在 v3 封存测试上未通过整体非劣性，top-10 只修复 Huber 的尾部退化，没有超过 baseline。
- 受约束 oracle 在 v2 OOF 上存在尾部空间，但按材料分组的 selector 无法用可部署特征接近该空间。

这不是一个“新方法成功”的发布包，而是一个带负结果和封存评测流程的研究归档。

## 2. 目录

```text
code_release/
├── README.md
├── requirements.txt
├── THIRD_PARTY.md
├── scripts/
│   ├── train_cgcnn_fixed.py
│   ├── calibration_controls.py
│   ├── tail_aware_controls.py
│   ├── evaluate_cgcnn.py
│   ├── convert_matbench_to_cgcnn.py
│   └── eval/
├── data/
│   ├── matbench_jdft2d.json.gz
│   ├── id_prop.csv
│   └── atom_init.json
├── splits/
│   ├── splits_v1_stratified/
│   ├── splits_v1_group/
│   ├── splits_v2_stratified/
│   ├── splits_v2_group/
│   ├── splits_v2_inner/
│   ├── splits_v3_stratified/
│   ├── splits_v3_group/
│   └── splits_v3_inner/
├── predictions/
│   ├── v1_test_v1.1/material_level.csv
│   ├── v2_test/
│   ├── v2_group_test/
│   └── v3_test/
├── frozen/
├── sealed/
├── chgnet/
└── docs/
```

## 3. 环境

推荐 Linux / WSL2，Python 3.10，PyTorch + CUDA。

```bash
conda create -n cgcnn python=3.10 -y
conda activate cgcnn
pip install -r requirements.txt
```

原始实验环境：

```text
torch 2.11.0+cu128
CUDA 12.8
pymatgen
ase
scikit-learn
WSL2 Ubuntu
NVIDIA RTX 5080 Laptop 16GB
```

CPU 也能跑，但 CGCNN 训练会明显变慢。

## 4. 准备数据

从 Matbench JDFT2D 压缩包生成 CGCNN 输入：

```bash
python scripts/convert_matbench_to_cgcnn.py \
  --input data/matbench_jdft2d.json.gz \
  --output data/jdft2d \
  --atom-init data/atom_init.json
```

生成后 `data/jdft2d/` 应包含：

```text
0.cif, 1.cif, ...
id_prop.csv
atom_init.json
```

`id_prop.csv` 是 `<cif_id>,<target>` 两列，target 为剥离能。

## 5. 关键结果

v3 封存测试（材料级）：

| 方法 | 整体 MAE | top-10 | top-5 |
|---|---:|---:|---:|
| Baseline | 51.588 | 231.601 | 362.558 |
| Huber | **46.017** | 238.243 | 374.050 |
| Tail global | 49.893 | **227.751** | **360.648** |
| TailGate | 46.730 | 231.886 | 364.478 |

主判定：

```text
TailGate − Huber 整体 = +0.712，95% CI [+0.137, +1.303]
相对 = +1.55%
预注册整体非劣要求：点估计 ≤ +1%，CI 上界 ≤ +2%
→ S1 失败
```

详细结果见：

```text
docs/v3_test_results.md
frozen/v2_test/results.json
frozen/v2_group_test/results.json
predictions/v3_test/v3_test_metrics.csv
```

## 6. 复现入口

### 6.1 生成划分

```bash
python scripts/eval/make_splits_v3.py --scheme both
python scripts/eval/make_inner_splits_v3.py
```

注意：`make_splits_v3.py` 默认路径是作者本机路径，运行前请把 `DEFAULT_SPLIT` 和输出路径改成你的项目路径。

### 6.2 训练 v3 inner

```bash
export WORKSPACE=/path/to/code_release
export DATA_ROOT=/path/to/data/jdft2d

for outer in 0 1 2 3 4; do
  for inner in 0 1 2 3; do
    for seed in 0 1 2; do
      python scripts/train_cgcnn_fixed.py \
        --data-root "$DATA_ROOT" \
        --split-dir "$WORKSPACE/splits/splits_v3_inner/outer_${outer}" \
        --fold "$inner" \
        --seed "$seed" \
        --epochs 30 \
        --no-test \
        --output-dir "runs/cgcnn_v3_inner/outer_${outer}/inner_${inner}/seed_${seed}"
    done
  done
done
```

### 6.3 训练 v3 outer

固定 epoch 由 inner 中位数决定；本实验使用：

```text
outer 0: 22
outer 1: 28
outer 2: 16
outer 3: 13
outer 4: 24
```

```bash
for spec in "0 22" "1 28" "2 16" "3 13" "4 24"; do
  set -- $spec
  outer=$1; epochs=$2
  for seed in 0 1 2; do
    python scripts/train_cgcnn_fixed.py \
      --data-root "$DATA_ROOT" \
      --split-dir "$WORKSPACE/splits/splits_v3_stratified" \
      --fold "$outer" \
      --seed "$seed" \
      --epochs "$epochs" \
      --no-test \
      --output-dir "runs/cgcnn_v3/fold_${outer}/seed_${seed}"
  done
done
```

### 6.4 拟合 Huber/Ridge 头

```bash
for outer in 0 1 2 3 4; do
  for seed in 0 1 2; do
    python scripts/eval/v3_fit_heads.py \
      --checkpoint "runs/cgcnn_v3/fold_${outer}/seed_${seed}/checkpoint.pth.tar" \
      --data-root "$DATA_ROOT" \
      --split-dir "$WORKSPACE/splits/splits_v3_stratified" \
      --fold "$outer" \
      --seed "$seed" \
      --alpha-huber 100 \
      --alpha-ridge 100 \
      --output-dir "runs/cgcnn_v3/fold_${outer}/seed_${seed}/heads"
  done
done
```

outer0 的 Ridge alpha 是 10，其余为 100；具体见论文。

### 6.5 评估

```bash
python scripts/eval/v3_sealed_eval.py \
  --split-dir "$WORKSPACE/splits/splits_v3_stratified" \
  --seal "$WORKSPACE/sealed/v3_stratified/seal.json" \
  --runs "runs/cgcnn_v3" \
  --gate "$WORKSPACE/artifacts/v3_gate/selection.json" \
  --output "runs/cgcnn_v3_test"
```

**注意：v3 test 已经开封，不能再用作盲测。**  
本发布包保留了封存预测，但不应在同一个 test 上继续调参。

## 7. 结果解释

### 可以写

```text
Huber 整体 MAE 可复现地低于 baseline
Huber 尾部收益依赖划分
TailGate 未通过 v3 整体非劣性
受约束 oracle 存在尾部空间，但材料分组 selector 学不到
```

### 不能写

```text
Huber 稳定解决尾部
TailGate 是有效新方法
TailGate 尾部优于 baseline
v1/v2/v3 是三个独立数据集
```

v1/v2/v3 使用同一批 636 个材料，只是划分不同；它们不是独立数据复现。

## 8. 数据与第三方代码

- JDFT2D 来自 Matbench；使用前请核对原始数据许可。
- CGCNN 原始实现来自 Xie & Grossman；本发布包只包含适配脚本，不包含完整上游仓库。
- 详细第三方说明见 `THIRD_PARTY.md`。

## 9. 当前状态

```text
代码：可复现
划分：完整
冻结预测：完整
模型 checkpoint：未包含
公开仓库 URL：待填
```

如果要把本包发布到 GitHub / Zenodo，建议先补：

```text
LICENSE
CITATION.cff
公开数据下载说明
仓库 URL 与 DOI
```


## License

本仓库代码采用 MIT License，见 `LICENSE`。

Matbench / JDFT2D 数据与上游 CGCNN 代码不自动适用本 LICENSE，具体见 `THIRD_PARTY.md`。
