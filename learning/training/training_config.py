# Copyright (c) 2023, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.


import os,sys
from dataclasses import dataclass, field
from typing import List, Optional, Tuple,Union
import numpy as np
import omegaconf
import torch


@dataclass
class TrainingConfig(omegaconf.dictconfig.DictConfig):
    """
    用于整体训练流程的通用配置（如数据处理、网络结构、训练超参数等）
    """
    input_resize: tuple = (160, 160)
    normalize_xyz:Optional[bool] = True
    use_mask:Optional[bool] = False
    crop_ratio:Optional[float] = None
    split_objects_across_gpus: bool = True # 多 GPU 时是否拆分物体
    max_num_key: Optional[int] = None # 最大关键帧数量（数据过滤）
    use_normal:bool = False # 是否使用法线图作为输入
    n_view:int = 1 # 每个训练样本使用的视角数
    zfar:float = np.inf # 相机的远裁剪面（OpenGL 渲染用）
    c_in:int = 6 # 输入通道数，例如 RGB+Depth=4，RGB+Normal=6
    train_num_pair:Optional[int] = None # 每个样本中使用多少图像对
    make_pair_online:Optional[bool] = False # 是否动态构建图像对
    render_backend:Optional[str] = 'nvdiffrast' # 使用哪种渲染器

    # Run management
    run_id: Optional[str] = None
    exp_name:Optional[str] = None
    resume_run_id: Optional[str] = None
    save_dir: Optional[str] = None
    batch_size: int = 64
    epoch_size: int = 115200
    val_size: int = 1280
    n_epochs: int = 25
    save_epoch_interval: int = 100
    n_dataloader_workers: int = 20 # 数据加载和渲染线程数
    n_rendering_workers: int = 1
    gradient_max_norm:float = np.inf # 梯度裁剪和每 epoch 限制步数
    max_step_per_epoch: Optional[int] = 25000

    # Network
    use_BN:bool = True
    loss_type:Optional[str] = 'pairwise_valid'

    # Optimizer
    optimizer: str = "adam"
    weight_decay: float = 0.0
    clip_grad_norm: float = np.inf # 梯度裁剪上限
    lr: float = 0.0001
    warmup_step: int = -1   # -1 means disable
    n_epochs_warmup: int = 1

    # Visualization
    vis_interval: Optional[int] = 1000

    debug: Optional[bool] = None



@dataclass
class TrainRefinerConfig:
    """
    用于精化网络（Refiner）的专属配置，可能是姿态 refinement、精细对齐阶段使用
    """
    # Datasets
    input_resize: tuple = (160, 160)  #(W,H)
    crop_ratio:Optional[float] = None
    max_num_key: Optional[int] = None
    use_normal:bool = False
    use_mask:Optional[bool] = False
    normal_uint8:bool = False
    normalize_xyz:Optional[bool] = True
    trans_normalizer:Optional[list] = None
    rot_normalizer:Optional[float] = None
    c_in:int = 6
    n_view:int = 1
    zfar:float = np.inf
    trans_rep:str = 'tracknet'  # tracknet/deepim 平移表示方式
    rot_rep:Optional[str] = 'axis_angle'  # 6d/axis_angle 旋转表示方式
    save_dir: Optional[str] = None

    # Run management
    run_id: Optional[str] = None
    exp_name:Optional[str] = None
    batch_size: int = 64
    use_BN:bool = True
    optimizer: str = "adam"
    weight_decay: float = 0.0
    clip_grad_norm: float = np.inf
    lr: float = 0.0001
    warmup_step: int = -1
    loss_type:str = 'l2'   # l1/l2/add

    vis_interval: Optional[int] = 1000
    debug: Optional[bool] = None


