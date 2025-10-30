set -e 
set -o pipefail
source ~/miniconda3/bin/activate
conda create -n street_gs python=3.8 -y
conda activate street_gs
conda install -c conda-forge gcc=11.1.0 gxx=11.1.0 ninja cmake -y
conda install nvidia/label/cuda-11.8.0::cuda-toolkit
conda install pytorch==1.13.1 torchvision==0.14.1 torchaudio==0.13.1 pytorch-cuda=11.7 -c pytorch -c nvidia
cp /usr/include/crypt.h /home/zhao/miniconda3/envs/street_gs/include/
cp /usr/include/crypt.h ~/miniconda3/envs/street_gs/targets/x86_64-linux/include/

