# Copyright (c) 2023, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.


import os,sys
from dataclasses import dataclass
from typing import Iterator, List, Optional, Set, Union
import numpy as np
import torch
code_dir = os.path.dirname(os.path.realpath(__file__))
sys.path.append(f'{code_dir}/../../../../')
from Utils import *


@dataclass
class PoseData:
    """
    rgb: (h, w, 3) uint8
    depth: (bsz, h, w) float32
    bbox: (4, ) int
    K: (3, 3) float32

    成员名	类型	含义说明
    rgbA	np.ndarray (H,W,3)	A 视角下的 RGB 图像（可多视角）
    rgbB	np.ndarray (H,W,3)	B 视角下的 RGB 图像
    depthA	np.ndarray (H,W)	A 视角下的深度图（单位：米）
    depthB	np.ndarray (H,W)	B 视角下的深度图
    maskA	np.ndarray (H,W)	A 图中的物体 mask
    maskB	np.ndarray (H,W)	B 图中的物体 mask
    normalA	np.ndarray (H,W,3)	A 图的法线图（如果有）
    normalB	np.ndarray (H,W,3)	B 图的法线图
    xyz_mapA	np.ndarray (H,W,3)	A 图的点云图（depthA → xyz）
    xyz_mapB	np.ndarray (H,W,3)	B 图的点云图
    poseA	np.ndarray (4,4)	A 图相机在物体坐标系下的位姿
    poseB	np.ndarray (4,4)	B 图相机在物体坐标系下的位姿
    K	np.ndarray (3,3)	相机内参矩阵
    mesh_diameter	float	物体直径（用于归一化）
    tf_to_crop	np.ndarray (3,3)	裁剪用的仿射变换（原图→crop）
    crop_mask	np.ndarray	用于裁剪/可视化的区域掩码
    target	float or int	可选的目标值，例如用于排序或 supervision
    model_pts	np.ndarray (N,3)	3D 模型点（用于渲染或对齐）
    model_scale	np.ndarray or float	模型缩放因子（可选）
    label	int or str	类别标签（物体 ID）
    object_data	any	可选附加数据结构（模型缓存等）
    """
    rgb: np.ndarray = None
    bbox: np.ndarray = None
    K: np.ndarray = None
    depth: Optional[np.ndarray] = None
    object_data = None
    mesh_diameter: float = None
    rgbA: np.ndarray = None
    rgbB: np.ndarray = None
    depthA: np.ndarray = None
    depthB: np.ndarray = None
    maskA = None
    maskB = None
    poseA: np.ndarray = None   #(4,4)
    target: float = None

    def __init__(self, rgbA=None, rgbB=None, depthA=None, depthB=None, maskA=None, maskB=None, normalA=None, normalB=None, xyz_mapA=None, xyz_mapB=None, poseA=None, poseB=None, K=None, target=None, mesh_diameter=None, tf_to_crop=None, crop_mask=None, model_pts=None, label=None, model_scale=None):
      self.rgbA = rgbA      #(H,W,3) or (H,W*n_view,3) when multiview
      self.rgbB = rgbB
      self.depthA = depthA
      self.depthB = depthB
      self.poseA = poseA
      self.poseB = poseB
      self.maskA = maskA
      self.maskB = maskB
      self.crop_mask = crop_mask
      self.normalA = normalA
      self.normalB = normalB
      self.xyz_mapA = xyz_mapA
      self.xyz_mapB = xyz_mapB
      self.target = target
      self.K = K
      self.mesh_diameter = mesh_diameter
      self.tf_to_crop = tf_to_crop
      self.model_pts = model_pts
      self.label = label
      self.model_scale = model_scale


@dataclass
class BatchPoseData:
    """
    rgbs: (bsz, 3, h, w) torch tensor uint8
    depths: (bsz, h, w) float32
    bboxes: (bsz, 4) int
    K: (bsz, 3, 3) float32
    """

    rgbs: torch.Tensor = None
    object_datas = None
    bboxes: torch.Tensor = None
    K: torch.Tensor = None
    depths: Optional[torch.Tensor] = None
    rgbAs = None
    rgbBs = None
    depthAs = None
    depthBs = None
    normalAs = None
    normalBs = None
    poseA = None  #(B,4,4)
    poseB = None
    targets = None  # Score targets, torch tensor (B)

    def __init__(self, rgbAs=None, rgbBs=None, depthAs=None, depthBs=None, normalAs=None, normalBs=None, maskAs=None, maskBs=None, poseA=None, poseB=None, xyz_mapAs=None, xyz_mapBs=None, tf_to_crops=None, Ks=None, crop_masks=None, model_pts=None, mesh_diameters=None, labels=None):
        self.rgbAs = rgbAs
        self.rgbBs = rgbBs
        self.depthAs = depthAs
        self.depthBs = depthBs
        self.normalAs = normalAs
        self.normalBs = normalBs
        self.poseA = poseA
        self.poseB = poseB
        self.maskAs = maskAs
        self.maskBs = maskBs
        self.xyz_mapAs = xyz_mapAs
        self.xyz_mapBs = xyz_mapBs
        self.tf_to_crops = tf_to_crops
        self.crop_masks = crop_masks
        self.Ks = Ks
        self.model_pts = model_pts
        self.mesh_diameters = mesh_diameters
        self.labels = labels


    def pin_memory(self) -> "BatchPoseData":
        """
        调用 PyTorch 的 pin_memory() 函数

        将张量固定在主内存中，提升 dataloader → GPU 的拷贝速度

        通常在 DataLoader(..., pin_memory=True) 配合使用
        """
        # 遍历类的所有属性名（如 'rgbAs', 'depthAs', 'poseA' 等）
        for k in self.__dict__:
            # 避免访问空字段，防止错误
            if self.__dict__[k] is not None:
              try:
                """
                pin_memory() 是 PyTorch 张量的方法，表示将其放入固定内存区

                如果该字段不是张量（如 list、int、str），就会触发异常，跳过即可
                """
                self.__dict__[k] = self.__dict__[k].pin_memory()
              except Exception as e:
                pass
        return self

    def cuda(self):
        for k in self.__dict__:
            if self.__dict__[k] is not None:
              try:
                self.__dict__[k] = self.__dict__[k].cuda()
              except:
                pass
        return self

    def select_by_indices(self, ids):
      """
      用于从 batch 中选出某些样本，比如：

      hard negative mining

      top-k 筛选

      valid 数据筛选
      """
      out = BatchPoseData() # 准备一个空的容器对象，用于保存挑选出的子样本（子 batch）
      for k in self.__dict__: # 遍历当前对象（self）中所有字段名，比如 rgbAs, depthAs, poseA, Ks, 等等
        if self.__dict__[k] is not None:
          """
          self.__dict__[k] 取出原 batch 的字段张量（或 list）

          ids 是一个 LongTensor，例如 tensor([0, 3, 4]) 表示要保留的 sample 索引

          .to(...device) 是为了确保索引和数据在 同一个设备上（避免跨设备错误）

          然后 [...] 执行索引操作，得到子集

          赋值到新的 batch 对象 out 中
          """
          out.__dict__[k] = self.__dict__[k][ids.to(self.__dict__[k].device)]
      return out

