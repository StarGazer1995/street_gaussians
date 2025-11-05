
#!/bin/bash
# scenes=("031" "002")
export TORCH_CUDA_ARCH_LIST="8.6;8.9"
# Set CUDA_HOME to the conda environment with proper targets structure
nvcc_path=$(dirname $(dirname $(which nvcc)))
export PATH=$PATH:/home/zhao/miniconda3/envs/street_gs/nvvm/bin
export CUDA_HOME=/home/zhao/miniconda3/envs/street_gs/targets/x86_64-linux
export CUDA_PATH=$CUDA_HOME
export CUDA_ROOT=$CUDA_HOME
# python make_ply.py --config configs/example/waymo_train_031.yaml viewer.frame_id 10 mode evaluate
python make_ply.py --config configs/experiments_nusc/nusc_val_026.yaml viewer.frame_id 10 mode evaluate