# NRIC-Net

[中文使用说明](README_zh-CN.md) · [Full model configuration](changedetection/configs/vssm1/building_bda_xbd_nric.yaml)

**Normal-Reference-Guided Instance Context Network** estimates building damage from paired pre- and post-disaster optical images. It predicts how a building would appear under normal conditions in feature space, then uses the observed deviation to query regions inside a predicted building candidate. The model outputs a building localization map and a pixel-level damage map (no damage, minor, major, destroyed).

## 1. Environment

Run the commands below from the repository root on Linux x86_64. The reference setup uses an NVIDIA GPU, CUDA Toolkit 11.8 (including `nvcc`), a compatible C++ compiler and Conda. The installer creates a local Python 3.11 environment with PyTorch 2.2.2+cu118 and compiles the bundled selective-scan extensions.

```bash
# Set NRIC_CUDA_HOME first if the Toolkit is not at /usr/local/cuda-11.8.
bash project_env.sh create
bash project_env.sh check
```

Use `bash project_python.sh` for the commands below. If using an existing Linux environment with the same stack and compiled extensions, use that environment's `python` instead.

## 2. Prepare xBD

Obtain the xBD imagery and polygon annotations separately; the [xView2 baseline](https://github.com/DIUx-xView/xView2_baseline) documents the challenge. The converter expects this layout for both `train` and `test`:

```text
<raw-xBD>/<split>/images/<scene>_pre_disaster.png
<raw-xBD>/<split>/images/<scene>_post_disaster.png
<raw-xBD>/<split>/labels/<scene>_pre_disaster.json
<raw-xBD>/<split>/labels/<scene>_post_disaster.json
```

```bash
bash project_python.sh tools/prepare_xbd_nric.py \
  --xbd_root /path/to/raw-xBD --out_root data/xBD --splits train test
wc -l data/xBD/train_set.txt data/xBD/test_set.txt
```

Use a fresh output directory. The converter skips incomplete pairs; the paper's main split contains 2,799 training pairs and 933 test pairs. It creates paired images, pixel targets and static building IDs (`nter_bda_static`) derived from the supplied polygons. Keep the instance files for **both** splits: training uses them for supervision and standalone testing uses them for diagnostics. They are not inputs to the model's prediction.

## 3. Train NRIC-Net

The command below trains NRIC-Net with the [full model configuration](changedetection/configs/vssm1/building_bda_xbd_nric.yaml). Download the **VMamba-Tiny ImageNet encoder** listed in the [ChangeMamba weight table](https://github.com/ChenHongruixuan/ChangeMamba#readme). Place `vssm_tiny_0230_ckpt_epoch_262.pth` in `pretrained_weight/` (create the directory first), or change the path below. No weights are included.

```bash
CUDA_VISIBLE_DEVICES=0 bash project_python.sh changedetection/script/train_nric.py \
  --cfg changedetection/configs/vssm1/building_bda_xbd_nric.yaml \
  --encoder_pretrained_path pretrained_weight/vssm_tiny_0230_ckpt_epoch_262.pth \
  --model_param_path outputs/train --run_name nric_net
```

The training settings are 512 × 512 paired crops, batch size 1, 100,000 sampled iterations, AdamW, fixed learning rate 0.0001 and weight decay 0.005. Both training and inference use a candidate probability threshold of **0.0025**. The threshold determines where region interactions are computed; it does not threshold the final damage classes. Training evaluates full scenes from the supplied test split at configured milestones and saves `best_model.pth` by Score. To resume an interrupted run, point to `last.pth` in the original run directory:

```bash
CUDA_VISIBLE_DEVICES=0 bash project_python.sh changedetection/script/train_nric.py \
  --cfg changedetection/configs/vssm1/building_bda_xbd_nric.yaml \
  --resume_training_path outputs/train/nric_net/last.pth
```

## 4. Evaluate NRIC-Net

Use a **full NRIC-Net checkpoint**, not the ImageNet encoder. Use a new or empty output directory for each evaluation.

```bash
CUDA_VISIBLE_DEVICES=0 bash project_python.sh changedetection/script/test_nric.py \
  --checkpoint outputs/train/nric_net/best_model.pth \
  --test_dataset_path data/xBD/test --test_data_list_path data/xBD/test_set.txt \
  --output_dir outputs/test/nric_net --device cuda
```

Testing uses the configuration stored in the checkpoint. For a weights-only checkpoint without a stored configuration, pass `--cfg` with its matching YAML. `report.json` contains overall and per-event scores, localization and per-class F1, parameter counts, timing and memory statistics. `scene_metrics.csv` and `event_metrics.csv` provide breakdowns. **Score = 0.3 × localization F1 + 0.7 × damage F1**, where damage F1 is the harmonic mean over the four damage grades. Pooled scores are computed from accumulated confusion counts, not the mean of scene scores.

## 5. Optional: reproduce the ablations

In the paper, **A0** denotes the full NRIC-Net model trained above. To reproduce the module ablations, use the same training command, replace `--cfg`, and choose a separate `--run_name` for each variant:

- [A1](changedetection/configs/vssm1/building_bda_xbd_nric_a1.yaml) uses the pre-event feature directly as the reference and retains within-candidate region interaction.
- [A2](changedetection/configs/vssm1/building_bda_xbd_nric_a2.yaml) retains the learned reference and uses local features only for correction.
- [A3](changedetection/configs/vssm1/building_bda_xbd_nric_a3.yaml) uses the pre-event feature directly as the reference and uses local features only for correction.

The [Chinese guide](README_zh-CN.md) lists the other available configurations. For example, the following command previews the two evidence-routing runs. Remove `--dry_run` to start them:

```bash
bash project_python.sh changedetection/script/run_nric_experiments.py \
  --mode ablations --iters 100000 --experiments E_QUERY_ONLY E_KV_ONLY --device 0 --dry_run
```

## 6. Installation checks

The following checks use temporary synthetic inputs and do not require xBD or downloaded checkpoints:

```bash
bash project_python.sh tools/check_nric_release.py
bash project_python.sh changedetection/tests/test_nric_evidence_routing.py
```

## Implementation and attribution

- [Model](changedetection/models/NRICNet.py) · [normal reference and region interaction](changedetection/models/instance_regions_nric.py) · [proposal extraction](changedetection/models/proposals_nric.py)
- [Dataset reader](changedetection/datasets/building_damage_assessment_nric.py) · [training task](changedetection/tasks/nric.py) · [scoring protocol](changedetection/evaluation/mambabda_protocol.py)
- The project retains the [project license](LICENSE) and [third-party notices](THIRD_PARTY.md) for ChangeMamba, VMamba, selective scan and Lovász-Softmax. Dataset and checkpoint redistribution are outside this source release.
