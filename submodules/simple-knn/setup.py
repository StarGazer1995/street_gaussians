#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

from setuptools import setup
from torch.utils.cpp_extension import CUDAExtension, BuildExtension
import os

cxx_compiler_flags = []

if os.name == 'nt':
    cxx_compiler_flags.append("/wd4624")
# Set CUDA architectures for RTX 4080 SUPER compatibility
os.environ['TORCH_CUDA_ARCH_LIST'] = '8.6'

# Get conda environment path for CUDA headers and libraries
conda_prefix = os.environ.get('CONDA_PREFIX', '')
cuda_include_path = os.path.join(conda_prefix, 'targets', 'x86_64-linux', 'include')
cuda_lib_path = os.path.join(conda_prefix, 'targets', 'x86_64-linux', 'lib')
cuda_stubs_path = os.path.join(cuda_lib_path, 'stubs')

setup(
    name="simple_knn",
    ext_modules=[
        CUDAExtension(
            name="simple_knn._C",
            sources=[
            "spatial.cu", 
            "simple_knn.cu",
            "ext.cpp"],
            extra_compile_args={"nvcc": [], "cxx": cxx_compiler_flags},
            include_dirs=[cuda_include_path],
            library_dirs=[cuda_lib_path, cuda_stubs_path, os.path.join(conda_prefix, 'lib')],
            libraries=["cudart"],
            extra_link_args=["-Wl,-rpath," + os.path.join(conda_prefix, 'lib')],
            )
        ],
    cmdclass={
        'build_ext': BuildExtension
    }
)
