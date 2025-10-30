set -e 
set -o pipefail
env_name=${1:-$(basename $(pwd))}
echo "env_name: $env_name"
source ~/miniconda3/bin/activate
conda create -n $env_name python=3.10 -y
conda activate $env_name
conda install -c conda-forge gcc=11.1.0 gxx=11.1.0 ninja cmake cython -y
conda install nvidia/label/cuda-11.7.0::cuda-toolkit -y
pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 torchaudio==0.13.1 --extra-index-url https://download.pytorch.org/whl/cu117


# 设置CUDA环境变量 - 使用正确的conda环境路径
export PATH=$PATH:/home/zhao/miniconda3/envs/$env_name/nvvm/bin:/home/zhao/miniconda3/envs/$env_name/bin
export CUDA_HOME=/home/zhao/miniconda3/envs/$env_name
export CUDA_PATH=$CUDA_HOME
export CUDA_ROOT=$CUDA_HOME

# 添加CUDA头文件和库文件路径
export CPPFLAGS="-I$CUDA_HOME/targets/x86_64-linux/include -I$CUDA_HOME/include" 
export CXXFLAGS="-I$CUDA_HOME/targets/x86_64-linux/include -I$CUDA_HOME/include"
export LDFLAGS="-L$CUDA_HOME/targets/x86_64-linux/lib64 -L$CUDA_HOME/lib64"
export LD_LIBRARY_PATH="$CUDA_HOME/targets/x86_64-linux/lib64:$CUDA_HOME/lib64:$LD_LIBRARY_PATH"

# 设置编译器环境变量
export CC=$(which gcc)
export CXX=$(which g++)
export NVCC=$CUDA_HOME/bin/nvcc

# 设置CUDA架构和编译选项 - 针对mmcv-full编译优化
export TORCH_CUDA_ARCH_LIST="8.6"
export CUDA_ARCH="8.6"
export FORCE_CUDA="1"
export MAX_JOBS=4

# 设置MMCV编译选项
export MMCV_WITH_OPS=1
export MMCV_WITH_CUDA=1

# 确保pip不使用构建隔离
export PIP_NO_BUILD_ISOLATION=1

# 验证CUDA环境设置
echo "CUDA_HOME: $CUDA_HOME"
echo "NVCC version:"
$NVCC --version || echo "NVCC not found, but continuing..."
echo "TORCH_CUDA_ARCH_LIST: $TORCH_CUDA_ARCH_LIST"

# # 安装mmcv-full时使用更详细的选项
pip install numpy==1.24.1
pip install mmcv-full==1.7.1 -f https://download.openmmlab.com/mmcv/dist/cu117/torch1.13.0/index.html --no-build-isolation
pip install mmdet==2.28.2 pandas --no-build-isolation
pip install -r requirement.txt --extra-index-url https://download.pytorch.org/whl/cu117 --no-build-isolation --compile

pip install flash-attn==2.3.2 --no-build-isolation -v
pip install projects/mmdet3d_plugin/ops --no-build-isolation -v
pushd projects/mmdet3d_plugin/ops
python setup.py build_ext install
popd

cp /usr/include/crypt.h /home/zhao/miniconda3/envs/$env_name/include/
cp /usr/include/crypt.h ~/miniconda3/envs/$env_name/targets/x86_64-linux/include/



pushd ../mmdetection3d
pip install .
popd
