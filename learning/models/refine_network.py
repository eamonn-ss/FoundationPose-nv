# Copyright (c) 2023, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.


import os,sys
import numpy as np
code_dir = os.path.dirname(os.path.realpath(__file__))
sys.path.append(code_dir)
sys.path.append(f'{code_dir}/../../../../')
from Utils import *
import torch.nn.functional as F
import torch
import torch.nn as nn
import cv2
from functools import partial
from network_modules import *
from Utils import *
"""
用于姿态精细回归的深度神经网络
一个基于卷积 + Transformer 的姿态回归网络，
用于从两个输入图像（如 A=目标图像，B=参考图像）中提取特征，
并预测物体的 旋转和平移（rot 和 trans）
"""


class RefineNet(nn.Module):
  def __init__(self, cfg=None, c_in=4, n_view=1):
    super().__init__()
    self.cfg = cfg
    if self.cfg.use_BN:
      norm_layer = nn.BatchNorm2d
      norm_layer1d = nn.BatchNorm1d
    else:
      norm_layer = None
      norm_layer1d = None
    """
    输入：图像（A 和 B），形状为 (B, C, H, W)
    输出：中间特征，通道数为 128，H/W 降采样了两次。
    作用是将图像特征编码为中层语义表示。
    """
    self.encodeA = nn.Sequential(
      ConvBNReLU(C_in=c_in,C_out=64,kernel_size=7,stride=2, norm_layer=norm_layer),
      ConvBNReLU(C_in=64,C_out=128,kernel_size=3,stride=2, norm_layer=norm_layer),
      ResnetBasicBlock(128,128,bias=True, norm_layer=norm_layer),
      ResnetBasicBlock(128,128,bias=True, norm_layer=norm_layer),
    )
    """
    图像融合编码器 encodeAB
    输入是 A 和 B 的编码结果拼接后通道为 256
    输出通道变为 512，进一步融合上下文
    """
    self.encodeAB = nn.Sequential(
      ResnetBasicBlock(256,256,bias=True, norm_layer=norm_layer),
      ResnetBasicBlock(256,256,bias=True, norm_layer=norm_layer),
      ConvBNReLU(256,512,kernel_size=3,stride=2, norm_layer=norm_layer),
      ResnetBasicBlock(512,512,bias=True, norm_layer=norm_layer),
      ResnetBasicBlock(512,512,bias=True, norm_layer=norm_layer),
    )

    embed_dim = 512
    num_heads = 4
    # 把 CNN 的 2D 特征展平成序列后，通过正余弦编码注入位置信息，供 Transformer 使用。
    self.pos_embed = PositionalEmbedding(d_model=embed_dim, max_len=400)
    # trans_head：用来预测平移向量（3维）
    self.trans_head = nn.Sequential(
      nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, dim_feedforward=512, batch_first=True),
		  nn.Linear(512, 3),
    )

    if self.cfg['rot_rep']=='axis_angle': # 3维旋转向量
      rot_out_dim = 3
    elif self.cfg['rot_rep']=='6d': # 用于连续 SO(3) 表示
      rot_out_dim = 6
    else:
      raise RuntimeError
    # rot_head：用来预测旋转向量（3维或6维）
    self.rot_head = nn.Sequential(
      nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, dim_feedforward=512, batch_first=True),
		  nn.Linear(512, rot_out_dim),
    )


  def forward(self, A, B):
    """
    @A: (B,C,H,W)
    """
    bs = len(A)
    output = {}

    x = torch.cat([A,B], dim=0) # 拼接 batch 维度 → (2B, C, H, W)
    x = self.encodeA(x) # 提取特征 → (2B, 128, H', W')
    a = x[:bs]
    b = x[bs:]

    ab = torch.cat((a,b),1).contiguous()  # 拼接通道 → (B, 256, H', W')
    ab = self.encodeAB(ab)  #(B,C,H,W) # 再次编码 → (B, 512, H'', W'')

    ab = self.pos_embed(ab.reshape(bs, ab.shape[1], -1).permute(0,2,1)) # → (B, N, C)

    output['trans'] = self.trans_head(ab).mean(dim=1)
    output['rot'] = self.rot_head(ab).mean(dim=1)

    return output
