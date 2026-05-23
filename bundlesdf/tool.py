# Copyright (c) 2023, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.


import joblib,json,gzip,pickle
from sklearn.cluster import DBSCAN
import shutil,re,imageio,pdb,os,sys
from Utils import *
import pandas as pd


def find_biggest_cluster(pts, eps=0.06, min_samples=1):
  """
  输入：
  pts：N × 3 的点云（numpy.ndarray）

  eps：DBSCAN 半径参数，表示“多远的点算是邻居”

  min_samples：每个簇最小包含的点数（为 1 表示允许非常稀疏的簇）

  输出：
  pts_cluster：最大簇的点

  keep_mask：对应的点在原始点云中的筛选掩码
  """
  # 对所有点运行 DBSCAN（Density-Based Spatial Clustering of Applications with Noise）聚类算法

  # n_jobs=-1 表示用所有 CPU 并行加速

  # 每个点会被赋予一个 label（属于哪个簇）

  # 噪声点（离群点）会被标为 -1
  dbscan = DBSCAN(eps=eps,min_samples=min_samples,n_jobs=-1)
  dbscan.fit(pts)
  # np.unique(..., return_counts=True) 得到所有簇的编号（ids）和各自的点数（cnts）

  # argsort()[-1] 表示找到最大值的索引，即点数最多的簇

  # 得到 best_id：最大簇的标签
  ids, cnts = np.unique(dbscan.labels_, return_counts=True)
  best_id = ids[cnts.argsort()[-1]]
  # 构造 mask 并筛选该簇
  # keep_mask 是一个布尔数组，指示哪些点属于最大簇

  # pts_cluster 就是最大簇的实际点坐标（提纯后的点云）
  keep_mask = dbscan.labels_==best_id
  pts_cluster = pts[keep_mask]
  return pts_cluster, keep_mask


def compute_translation_scales(pts,max_dim=2,cluster=True, eps=0.06, min_samples=1):
  """
  计算一个平移向量和平移因子，把一个点云归一化到以原点为中心、最大边长约为 2（即范围在 [-1, 1]）的立方体中，便于后续神经网络训练。
  输入：
  pts	原始点云，(N, 3) 数组
  max_dim	最终归一化后的边界大小（通常设置为 2）
  cluster	是否先做聚类，只保留最大簇
  eps, min_samples	DBSCAN 聚类参数，用于剔除离群点
  返回：
  translation_cvcam	将点云质心平移到原点的平移向量
  sc_factor	缩放比例，使点云整体落在 [-1, 1] 范围内
  keep_mask	原始点云中哪些点被保留（最大簇）
  """
  # 可选：聚类清洗点云
  if cluster:
    pts, keep_mask = find_biggest_cluster(pts, eps, min_samples)
  else:
    keep_mask = np.ones((len(pts)), dtype=bool)
  # 获取三维包围盒信息
  max_xyz = pts.max(axis=0)
  min_xyz = pts.min(axis=0)
  center = (max_xyz+min_xyz)/2
  # 计算缩放比例
  # (max_xyz - min_xyz).max()：取出最大边长

  # max_dim / 最大边长：缩放因子，让最长边变成 max_dim（默认是 2）

  # *0.9：留一点 margin，避免边界压死，常见 trick
  sc_factor = max_dim/(max_xyz-min_xyz).max()   #Normalize to [-1,1]
  sc_factor *= 0.9
  #计算平移向量,平移向量是将点云质心平移到原点
  translation_cvcam = -center
  return translation_cvcam, sc_factor, keep_mask


def compute_scene_bounds_worker(color_file,K,glcam_in_world,use_mask,rgb=None,depth=None,mask=None):
  """
  用于处理一帧图像数据，并将其转换为三维点云。对单帧 RGB-D 图像进行深度反投影、掩码过滤、点云清洗、坐标变换，输出当前帧在世界坐标系下的点云和颜色。
  输入：
  color_file	当前帧 RGB 图像路径（用于自动推导对应的 depth/mask 文件）
  K	相机内参矩阵 (3×3)
  glcam_in_world	当前帧相机在世界坐标系下的位姿（OpenGL坐标系）
  use_mask	是否启用掩码进行区域裁剪
  rgb, depth, mask	可选，直接传入图像数据（代替从文件中读取）
  输出：
  返回这帧有效点云的 3D 坐标（N×3）和颜色（N×3）

  会被主函数 compute_scene_bounds() 收集、合并、构建全局场景点云
  """
  #  加载图像数据（如果没提供）
  if rgb is None:
    depth_file = color_file.replace('images','depth_filtered')
    mask_file = color_file.replace('images','masks')
    rgb = np.array(Image.open(color_file))[...,:3]
    depth = cv2.imread(depth_file,-1)/1e3 # 读取深度图（单位是 mm，除以 1000 转为米）
  xyz_map = depth2xyzmap(depth,K) # 使用相机内参 K 把每个像素的 (u,v,depth) 转换成 3D 坐标 (x,y,z),得到一个 shape 为 (H,W,3) 的三维坐标映射
  # 构建有效点掩码
  # 筛选出深度值合法的像素（大于 10cm）
  # 如果启用 use_mask，则只保留掩码中 mask > 0 的像素（属于目标物体）
  valid = depth>=0.1
  if use_mask:
    if mask is None:
      mask = cv2.imread(mask_file,-1)
    valid = valid & (mask>0)
  # 提取有效点云和颜色,将有效区域的 3D 点提取出来,同时提取对应 RGB 像素颜色,如果没有任何有效点，直接跳过该帧
  pts = xyz_map[valid].reshape(-1,3)
  if len(pts)==0:
    return None
  colors = rgb[valid].reshape(-1,3)
  # 转为 Open3D 点云，体素降采样 + 去离群点
  pcd = toOpen3dCloud(pts,colors) # 转为 Open3D 格式的点云对象
  pcd = pcd.voxel_down_sample(0.01) # 使用 1cm 的体素网格进行降采样
  pcd, ind = pcd.remove_statistical_outlier(nb_neighbors=30,std_ratio=2.0) # 使用统计滤波去除离群点（离周围太远的点）
  # 坐标变换：从相机坐标系 → 世界坐标系，当前帧是以 OpenCV 相机坐标系 表示的，要转换到 世界坐标系，需要先用 glcam_in_cvcam 转为 OpenGL 坐标系，再用 glcam_in_world 放到世界中，最终 pcd 是这帧点云在世界坐标系下的位置
  cam_in_world = glcam_in_world@glcam_in_cvcam
  pcd.transform(cam_in_world)
  return np.asarray(pcd.points).copy(), np.asarray(pcd.colors).copy()


def compute_scene_bounds(color_files,glcam_in_worlds,K,use_mask=True,base_dir=None,rgbs=None,depths=None,masks=None,cluster=True, translation_cvcam=None, sc_factor=None, eps=0.06, min_samples=1):
  """
  根据多帧 RGB-D 图像、相机姿态和掩码，构建整合后的点云，并计算一个标准化的坐标变换（平移 + 缩放），使整个场景落在 [-1, 1] 的单位立方体中，方便神经网络训练。
  color_files	每帧 RGB 文件路径（可选）
  rgbs, depths, masks	直接传入内存中的图像、深度图、掩码（用于加速）
  glcam_in_worlds	每帧相机的 OpenGL 坐标系下的 4×4 位姿
  K	相机内参矩阵
  use_mask	是否只使用掩码区域
  base_dir	保存中间文件的位置
  cluster	是否进行聚类剔除离群点
  translation_cvcam, sc_factor	如果外部已知坐标归一化参数，可传入直接用
  eps, min_samples	聚类参数，传给 DBSCAN 用于提取最大连通簇
  """
  assert color_files is None or rgbs is None

  if base_dir is None:
    base_dir = os.path.dirname(color_files[0])+'/../'

  args = []
  if rgbs is not None:
    for i in range(len(rgbs)):
      args.append((None,K,glcam_in_worlds[i],use_mask,rgbs[i],depths[i],masks[i]))
  else:
    for i in range(len(color_files)):
      args.append((color_files[i],K,glcam_in_worlds[i],use_mask))

  logging.info(f"compute_scene_bounds_worker start")
  # 每帧输出 (points, colors)，汇总后合并为一个大点云 pcd_all
  ret = joblib.Parallel(n_jobs=10, prefer="threads")(joblib.delayed(compute_scene_bounds_worker)(*arg) for arg in args)
  logging.info(f"compute_scene_bounds_worker done")

  pcd_all = None
  for r in ret:
    if r is None:
      continue
    if pcd_all is None:
      pcd_all = toOpen3dCloud(r[0],r[1])
    else:
      pcd_all += toOpen3dCloud(r[0],r[1])
  pcd = pcd_all.voxel_down_sample(eps/5) # 使用 voxel 网格降采样，减小点云密度，加快后续处理

  logging.info(f"merge pcd")

  o3d.io.write_point_cloud(f'{base_dir}/naive_fusion.ply',pcd) # 写出未归一化点云（可视化用）
  pts = np.asarray(pcd.points).copy()

  def make_tf(translation_cvcam, sc_factor):
    """
    构建归一化变换矩阵,先平移（将质心移动到原点）, 再缩放（将范围缩放为[-1, 1]）
    """
    tf = np.eye(4)
    tf[:3,3] = translation_cvcam
    tf1 = np.eye(4)
    tf1[:3,:3] *= sc_factor
    tf = tf1@tf
    return tf
  """
  通过 DBSCAN 聚类选出最大簇，再以其为基准：

  translation_cvcam：使点云中心归一化到 (0,0,0)

  sc_factor：使整个点云大小缩放到 ~[-1, 1] 范围
  """
  if translation_cvcam is None:
    translation_cvcam, sc_factor, keep_mask = compute_translation_scales(pts, cluster=cluster, eps=eps, min_samples=min_samples)
    tf = make_tf(translation_cvcam, sc_factor)
  else:
    tf = make_tf(translation_cvcam, sc_factor)
    tmp = copy.deepcopy(pcd)
    tmp.transform(tf)
    tmp_pts = np.asarray(tmp.points)
    keep_mask = (np.abs(tmp_pts)<1).all(axis=-1)

  logging.info(f"compute_translation_scales done")
  # 保存清洗后的点云和归一化参数
  pcd = toOpen3dCloud(pts[keep_mask],np.asarray(pcd.colors)[keep_mask])
  o3d.io.write_point_cloud(f"{base_dir}/naive_fusion_biggest_cluster.ply",pcd)
  pcd_real_scale = copy.deepcopy(pcd)
  print(f'translation_cvcam={translation_cvcam}, sc_factor={sc_factor}')
  with open(f'{base_dir}/normalization.yml','w') as ff:
    tmp = {
      'translation_cvcam':translation_cvcam.tolist(),
      'sc_factor':float(sc_factor),
    }
    yaml.dump(tmp,ff)

  pcd.transform(tf)
  return sc_factor, translation_cvcam, pcd_real_scale, pcd


