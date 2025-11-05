#!/bin/bash
# scenes=("031" "002")
export TORCH_CUDA_ARCH_LIST="8.6"
# Set CUDA_HOME to the conda environment directory containing nvcc
nvcc_path=$(dirname $(dirname $(which nvcc)))
export CUDA_HOME=$nvcc_path
export CUDA_PATH=$CUDA_HOME
export CUDA_ROOT=$CUDA_HOME
# Add CUDA include path for headers
export CPATH=$CUDA_HOME/targets/x86_64-linux/include:$CPATH
export LIBRARY_PATH=$CUDA_HOME/targets/x86_64-linux/lib:$LIBRARY_PATH
export LD_LIBRARY_PATH=$CUDA_HOME/targets/x86_64-linux/lib:$LD_LIBRARY_PATH
export PATH=$CUDA_HOME/bin:$PATH

echo "CUDA_HOME set to: $CUDA_HOME"
scenes=("026")
# scenes=("031")
for scene in "${scenes[@]}"; do
    CUDA_VISIBLE_DEVICES=0 CUDA_LAUNCH_BLOCKING=1 /home/zhao/miniconda3/envs/street_gaussians/bin/python train.py --config configs/experiments_nusc/nusc_val_$scene.yaml
done
