#!/usr/bin/env bash
set -euo pipefail

# Run inside the Python 3.10 environment described in README.md.
python -m pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
python -m pip install "numpy<2" "opencv-python<4.12" timm==0.9.16 thop==0.1.1.post2209072238 \
  rgbt==1.0.1 PyYAML easydict cython pandas tqdm pycocotools jpeg4py tensorboard tensorboardX \
  matplotlib scipy lmdb colorama visdom wandb tikzplotlib
