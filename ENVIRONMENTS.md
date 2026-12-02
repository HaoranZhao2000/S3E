# Tested environments

| Runtime | Operating system | CPU and RAM | Accelerator | Software |
| --- | --- | --- | --- | --- |
| L40S compute node | RHEL 9.8 | 2 x Intel Xeon Platinum 8562Y+, 64 physical cores, 1.0 TiB RAM | NVIDIA L40S, 46,068 MiB; driver 570.211.01 | Python 3.10, CUDA 12.4.1, PyTorch 2.6.0, torchvision 0.21.0, transformers 5.4.0, accelerate 1.14.0, datasets 5.0.0 |
| A6000 host | Ubuntu 22.04.5 LTS | AMD Ryzen Threadripper PRO 5955WX, 16 cores/32 threads, 125 GiB RAM | RTX A6000, 49,140 MiB; driver 535.309.01; CUDA driver capability 12.2 | Python 3.10, PyTorch 2.5.1, transformers 4.57.1, accelerate 1.12.0, datasets 3.6.0 |

All full model runs used one GPU and bfloat16 model weights. The release
requirements use the newer Qwen environment for a single installation; model
adapters and pipeline scripts are identical across the completed environments.
CPU-only analysis scripts do not require CUDA.
