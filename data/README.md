# 数据说明

本目录包含：

- `matbench_jdft2d.json.gz`：Matbench JDFT2D 原始压缩数据；
- `id_prop.csv`：`<cif_id>,<target>`；
- `atom_init.json`：CGCNN 原子初始化表。

生成 CGCNN 输入：

```bash
python ../scripts/convert_matbench_to_cgcnn.py \
  --input matbench_jdft2d.json.gz \
  --output jdft2d \
  --atom-init atom_init.json
```

`splits/` 中的 CSV 使用 `cif_id` 与 `exfoliation_en` 列，与 `jdft2d/id_prop.csv` 对应。

数据许可请以 Matbench / Materials Project 原始条款为准。
