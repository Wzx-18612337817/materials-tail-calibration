# 数据说明

本目录包含：

- `matbench_jdft2d.json.gz`：Matbench JDFT2D 原始压缩数据；
- `matbench_phonons.json.gz`：Matbench phonons 原始压缩数据；
- `id_prop.csv`：JDFT2D 的 `<cif_id>,<target>`；
- `atom_init.json`：CGCNN 原子初始化表。

生成 JDFT2D CGCNN 输入：

```bash
python ../scripts/convert_matbench_to_cgcnn.py \
  --input matbench_jdft2d.json.gz \
  --output jdft2d \
  --atom-init atom_init.json
```

生成 phonons CGCNN 输入：

```bash
python ../scripts/convert_matbench_to_cgcnn.py \
  --input matbench_phonons.json.gz \
  --output phonons \
  --target "last phdos peak" \
  --atom-init atom_init.json
```

phonons 转换后，`phonons/id_prop.csv` 可作为 `make_splits_v4_phonons.py` 的标签输入。发布包目前只含 phonons stratified split；group test 仍在 v4.1 gate 内，未随包分发。

`splits/` 中 CSV 使用 `cif_id` 与目标列对应 CGCNN 数据中的 `id_prop.csv`。

数据许可请以 Matbench / Materials Project 原始条款为准，参见 `../THIRD_PARTY.md`。
