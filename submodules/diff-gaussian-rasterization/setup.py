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
import torch

# Set CUDA architectures compatible with PyTorch 1.13.1
os.environ['TORCH_CUDA_ARCH_LIST'] = '8.6'

# Get conda environment path for CUDA headers and libraries
conda_prefix = os.environ.get('CONDA_PREFIX', '')
cuda_include_path = os.path.join(conda_prefix, 'targets', 'x86_64-linux', 'include')
cuda_lib_path = os.path.join(conda_prefix, 'targets', 'x86_64-linux', 'lib')
cuda_stubs_path = os.path.join(cuda_lib_path, 'stubs')

setup(
    name="diff_gaussian_rasterization",
    packages=['diff_gaussian_rasterization'],
    ext_modules=[
        CUDAExtension(
            name="diff_gaussian_rasterization._C",
            sources=[
            "cuda_rasterizer/rasterizer_impl.cu",
            "cuda_rasterizer/forward.cu",
            "cuda_rasterizer/backward.cu",
            "rasterize_points.cu",
            "ext.cpp"],
            include_dirs=[cuda_include_path],
            library_dirs=[cuda_lib_path, cuda_stubs_path, os.path.join(conda_prefix, 'lib')],
            libraries=["cudart"],
            extra_link_args=["-Wl,-rpath," + os.path.join(conda_prefix, 'lib')],
            # extra_compile_args={"nvcc": ["-I" + os.path.join(os.path.dirname(os.path.abspath(__file__)), "third_party/glm/")]})
            extra_compile_args={"nvcc": [
                "-Xcompiler", "-fno-gnu-unique",
                "-I" + os.path.join(os.path.dirname(os.path.abspath(__file__)), "third_party/glm/"),
            ]})
        ],
    cmdclass={
        'build_ext': BuildExtension
    }
)
