#!/bin/bash
# scenes=("031" "002")
export TORCH_CUDA_ARCH_LIST="8.6;8.9"
# Set CUDA_HOME to the conda environment with proper targets structure
nvcc_path=$(dirname $(dirname $(which nvcc)))
export PATH=$PATH:/home/zhao/miniconda3/envs/street_gs/nvvm/bin
export CUDA_HOME=/home/zhao/miniconda3/envs/street_gs/targets/x86_64-linux
export CUDA_PATH=$CUDA_HOME
export CUDA_ROOT=$CUDA_HOME

echo "CUDA_HOME set to: $CUDA_HOME"
scenes=("002")
for scene in "${scenes[@]}"; do
    /home/zhao/miniconda3/envs/street_gs/bin/python train.py --config configs/example/waymo_train_$scene.yaml
done
