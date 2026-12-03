# Third-party code

The project retains the source project's [Apache-2.0 license](LICENSE). The source-level notices and licenses below remain applicable to the corresponding components.

| Component | Origin and notice |
|---|---|
| Bitemporal state-space decoder, localization branch, training utilities | [ChangeMamba](https://github.com/ChenHongruixuan/ChangeMamba). The NRIC-specific model, normal-reference/region interaction, task and evaluation paths build on this implementation. |
| Visual state-space backbone and scan utilities | [VMamba](https://github.com/MzeroMiko/VMamba); [MIT license](licenses/VMamba-MIT.txt). |
| CUDA selective scan | [Mamba](https://github.com/state-spaces/mamba) (Albert Gu and Tri Dao; [upstream Apache-2.0 license](https://github.com/state-spaces/mamba/blob/main/LICENSE)), with VMamba adaptations. Original source headers are retained under [kernels/selective_scan](kernels/selective_scan). The NVIDIA notice and redistribution terms are reproduced in [uninitialized_copy.cuh](kernels/selective_scan/csrc/selective_scan/uninitialized_copy.cuh). |
| Lovász-Softmax | [Maxim Berman, ESAT-PSI KU Leuven](https://github.com/bermanmaxim/LovaszSoftmax), 2018; [MIT license](licenses/LovaszSoftmax-MIT.txt). See [lovasz_loss.py](changedetection/utils_func/lovasz_loss.py). |

xBD imagery, annotations, ImageNet encoder weights and trained NRIC-Net checkpoints are not distributed with this repository.
