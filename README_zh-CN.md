# NRIC-Net 使用说明

[English](README.md) · [完整模型配置（A0）](changedetection/configs/vssm1/building_bda_xbd_nric.yaml)

NRIC-Net 用于双时相建筑损伤评估。模型根据灾前特征估计无损状态下的灾后特征，用参照与观测之间的偏离构造证据；在建筑候选内，每个位置依据局部查询读取区域信息，输出逐像素的无损、轻微损伤、严重损伤、摧毁四级预测。以下命令均在发布目录根部执行。

## 环境

推荐 Linux x86_64、NVIDIA GPU、CUDA Toolkit 11.8（需要 `nvcc`）、兼容的 C++ 编译器和 Conda。项目脚本会在当前目录创建独立的 Python 3.11 环境，安装 PyTorch 2.2.2+cu118、torchvision 0.17.2+cu118、Triton 2.2.0，并从 [CUDA 源码](kernels/selective_scan) 编译 selective scan。

```bash
# 非默认 Toolkit 路径时，先设置：export NRIC_CUDA_HOME=/实际路径/cuda-11.8
bash project_env.sh create
bash project_env.sh check
```

后续命令中的 `bash project_python.sh` 会选用这个环境。已有相同依赖且能导入 `selective_scan_cuda_core`、`selective_scan_cuda_ndstate` 和 `selective_scan_cuda_oflex` 的 Linux 训练环境，可直接换成其中的 `python`。

## 数据准备

自行获取带建筑多边形标注的 xBD 数据。对 `train`、`test` 两个划分，每景需有四个文件：

```text
<原始目录>/<划分>/images/<场景名>_pre_disaster.png
<原始目录>/<划分>/images/<场景名>_post_disaster.png
<原始目录>/<划分>/labels/<场景名>_pre_disaster.json
<原始目录>/<划分>/labels/<场景名>_post_disaster.json
```

将 `/path/to/raw-xBD` 换成实际目录，输出到一个新目录：

```bash
bash project_python.sh tools/prepare_xbd_nric.py \
  --xbd_root /path/to/raw-xBD --out_root data/xBD --splits train test
wc -l data/xBD/train_set.txt data/xBD/test_set.txt
```

转换脚本从原有建筑多边形生成像素标签和实例编号，不需要新增人工标注。像素损伤标签中，0 为背景，1–4 依次为无损、轻微损伤、严重损伤、摧毁。每个划分包含 `images_pre/`、`images_post/`、`targets/` 和 `nter_bda_static/`，根目录有 `train_set.txt` 和 `test_set.txt`。测试集的静态实例编号用于独立评估中的实例统计，不参与预测。已按此格式整理、且两组都带静态实例文件的数据可直接使用。缺少影像或标签的场景会被跳过；复现主实验时应核对清单为 2,799 / 933 对。主实验只需 `train` 和 `test`。

## 训练、恢复与测试

**训练 A0。** 从 [ChangeMamba 的 VMamba 编码器权重表](https://github.com/ChenHongruixuan/ChangeMamba#readme) 取得 Tiny 的 ImageNet 预训练权重。自建 `pretrained_weight/` 并放入下述文件，或把参数替换为已有权重的实际路径。

```bash
CUDA_VISIBLE_DEVICES=0 bash project_python.sh changedetection/script/train_nric.py \
  --cfg changedetection/configs/vssm1/building_bda_xbd_nric.yaml \
  --encoder_pretrained_path pretrained_weight/vssm_tiny_0230_ckpt_epoch_262.pth \
  --model_param_path outputs/train --run_name nric_a0 --seed 42
```

默认读取 `data/xBD`。若保留了已有的 `xBD_mamba` 目录，可在训练命令末尾增加这四个参数，将 `/path/to/xBD_mamba` 换成自己的实际路径：

```text
--train_dataset_path /path/to/xBD_mamba/train
--train_data_list_path /path/to/xBD_mamba/train_set.txt
--test_dataset_path /path/to/xBD_mamba/test
--test_data_list_path /path/to/xBD_mamba/test_set.txt
```

A0 配置为 512 × 512 裁剪、batch size 1、100,000 次采样迭代；优化器为 AdamW，固定学习率 0.0001，权重衰减 0.005。训练和推理均采用 **0.0025** 生成建筑候选，用于限定区域交互范围。空损伤裁剪可跳过优化器更新，采样迭代数与实际参数更新次数分别记录。训练按配置的评估节点在 test 上计算 Score，保存 `outputs/train/nric_a0/best_model.pth`；`last.pth` 用于恢复训练。

**恢复同一次训练。** 使用原配置和相同的 seed；使用自定义数据位置时，一并传入原路径。

```bash
CUDA_VISIBLE_DEVICES=0 bash project_python.sh changedetection/script/train_nric.py \
  --cfg changedetection/configs/vssm1/building_bda_xbd_nric.yaml \
  --resume_training_path outputs/train/nric_a0/last.pth --seed 42
```

**独立测试。** 这里需要的是完整 NRIC-Net 权重，不是训练初始化所用的 Tiny 编码器权重。每次评估使用新的或空的输出目录。

```bash
CUDA_VISIBLE_DEVICES=0 bash project_python.sh changedetection/script/test_nric.py \
  --checkpoint outputs/train/nric_a0/best_model.pth \
  --test_dataset_path data/xBD/test --test_data_list_path data/xBD/test_set.txt \
  --output_dir outputs/test/nric_a0 --device cuda
```

默认从 checkpoint 读取训练配置；如果只有纯权重字典，额外传 `--cfg` 指定对应模型的 YAML。评估逐对输入完整场景。总体指标见 `report.json` 的 `pred`；同文件还有参数量、推理耗时、吞吐率及显存统计。逐场景和逐事件指标分别写入 `scene_metrics.csv`、`event_metrics.csv`。总体 Score 为定位 F1 的 0.3 倍加四级损伤 F1 调和平均的 0.7 倍，按全体场景累计混淆计数后计算；JSON 中得分为 0–1 比例。评估其他带标签事件时，使用相同转换脚本生成相应划分及清单，替换两项测试路径即可。

## 消融配置与自检

配置位于 [changedetection/configs/vssm1](changedetection/configs/vssm1)，下表仅列 `building_bda_xbd_nric` 之后的文件名后缀。所有 NRIC 配置使用同一候选阈值。

| 配置 | 文件后缀 | 对照内容 |
|---|---|---|
| A0 / A1–A3 | 无后缀 / `_a1` 至 `_a3` | 正常状态转移与区域上下文的组合 |
| C1 / C2 | `_c1`、`_c2` | 均值聚合、参数量相近的局部运算 |
| N 系列 | `_n1` 至 `_n4` | 逐位置证据构造和参照形式 |
| R 系列 | `_r1_fixed`、`_r2_window` | 候选内固定分区、规则窗口 |
| E 系列 | `_e_query_only`、`_e_kv_only` | 仅查询端或仅区域键值端接入参照证据；均保留最终局部融合中的证据 |

单个变体可直接替换训练命令的 `--cfg` 并另取 `--run_name`。下面的命令预览两组证据接入实验，移除 `--dry_run` 后才会依次启动训练：

```bash
bash project_python.sh changedetection/script/run_nric_experiments.py \
  --mode ablations --iters 100000 --experiments E_QUERY_ONLY E_KV_ONLY --device 0 --dry_run
```

不下载 xBD 或权重也可以用合成样例检查代码。第一条覆盖数据读取、区域交互、评分及训练恢复，使用合成骨干；第二条单独检查证据接入和梯度。

```bash
bash project_python.sh tools/check_nric_release.py
bash project_python.sh changedetection/tests/test_nric_evidence_routing.py
```

第三方实现归属见 [THIRD_PARTY.md](THIRD_PARTY.md)，许可见 [LICENSE](LICENSE) 和 [licenses](licenses)。
