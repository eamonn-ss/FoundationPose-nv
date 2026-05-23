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
from functools import partial
import torch.nn.functional as F
import torch
import torch.nn as nn
import cv2
from network_modules import *
from Utils import *

"""
给定一组图像对（如当前帧图像 A 与多个参考帧图像 B），为每个图像对 打分 score_logit，以衡量配对的质量、置信度或相关性。
ScoreNetMultiPair 是一个多图像对评估网络，使用 CNN 提取图像对特征，再用自注意力和交叉注意力做聚合，最终对每个图像对输出一个得分。
"""


class ScoreNetMultiPair(nn.Module):
  def __init__(self, cfg=None, c_in=4):
    super().__init__()
    self.cfg = cfg
    if self.cfg.use_BN:
      norm_layer = nn.BatchNorm2d
    else:
      norm_layer = None

    self.encoderA = nn.Sequential(
      ConvBNReLU(C_in=c_in,C_out=64,kernel_size=7,stride=2, norm_layer=norm_layer),
      ConvBNReLU(C_in=64,C_out=128,kernel_size=3,stride=2, norm_layer=norm_layer),
      ResnetBasicBlock(128,128,bias=True, norm_layer=norm_layer),
      ResnetBasicBlock(128,128,bias=True, norm_layer=norm_layer),
    )

    self.encoderAB = nn.Sequential(
      ResnetBasicBlock(256,256,bias=True, norm_layer=norm_layer),
      ResnetBasicBlock(256,256,bias=True, norm_layer=norm_layer),
      ConvBNReLU(256,512,kernel_size=3,stride=2, norm_layer=norm_layer),
      ResnetBasicBlock(512,512,bias=True, norm_layer=norm_layer),
      ResnetBasicBlock(512,512,bias=True, norm_layer=norm_layer),
    )

    embed_dim = 512
    num_heads = 4
    # 作用在单对 AB 图像融合特征内部
    self.att = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, bias=True, batch_first=True) 
    # 作用在多对之间（L 个参考图）
    self.att_cross = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, bias=True, batch_first=True)
    # 为 transformer 输入加位置编码
    self.pos_embed = PositionalEmbedding(d_model=embed_dim, max_len=400)
    # 每对图像 → 一个 score（最终输出）
    self.linear = nn.Linear(embed_dim, 1)


  def extract_feat(self, A, B):
    """
    @A: (B*L,C,H,W) L is num of pairs，特征提取函数
    拼接输入 → 编码 → 拼接特征图

    使用 self.att 做一次注意力增强（单对 AB 内部）

    输出每对图像的全局特征 → shape = (B*L, C)
    """
    bs = A.shape[0]  # B*L

    x = torch.cat([A,B], dim=0)
    x = self.encoderA(x)
    a = x[:bs]
    b = x[bs:]
    ab = torch.cat((a,b), dim=1)
    ab = self.encoderAB(ab)
    ab = self.pos_embed(ab.reshape(bs, ab.shape[1], -1).permute(0,2,1))
    ab, _ = self.att(ab, ab, ab)
    return ab.mean(dim=1).reshape(bs,-1)


  def forward(self, A, B, L):
    """
    @A: (B*L,C,H,W) L is num of pairs
    @L: num of pairs
    提取所有 (A, B) 对的特征 → (B*L, C)

    reshape 为 (B, L, C)：每个样本对应 L 个对

    做交叉注意力（跨图像对）
    """
    output = {}
    bs = A.shape[0]//L
    feats = self.extract_feat(A, B)   #(B*L, C)
    x = feats.reshape(bs,L,-1)
    x, _ = self.att_cross(x, x, x)
    # 经过 Linear 层输出每对的打分
    output['score_logit'] = self.linear(x).reshape(bs,L)  # (B,L)

    return output
#   {
#   'score_logit': 形状为 (B, L)
# }
# 表示每个样本对应 L 个图像对的匹配打分，用于排序、选最优、加权等。
