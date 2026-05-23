# Copyright (c) 2023, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.


from Utils import *
from datareader import *
import itertools
from learning.training.predict_score import *
from learning.training.predict_pose_refine import *
import yaml


class FoundationPose:
  """
  初始化属性：
  model_pts 和 model_normals：3D 模型的顶点和法线数据。
  self.symmetry_tfs：对称性变换矩阵，用于处理具有对称性的物体。
  self.mesh：3D 网格模型。
  self.diameter：网格的直径，通过 compute_mesh_diameter() 方法计算。
  self.vox_size：体素大小，用于下采样。
  self.pts 和 self.normals：通过体素网格过滤（voxel grid filtering）下采样后的点和法线数据。
  self.glctx：GPU 上下文，用于光栅化（rasterization）和渲染。
  self.scorer 和 self.refiner：用于评估和优化姿态的模型。

  主要方法：
  reset_object()：

  重置对象，处理网格并计算其直径、体素大小，并初始化各种内部属性。
  网格通过减去质心来居中，点云通过体素网格下采样。
  get_tf_to_centered_mesh()：

  返回一个将网格平移到原点的变换矩阵。
  to_device()：

  将所有相关的张量和模型（包括网格、对称性变换和模型权重）移动到指定的设备（例如 GPU）。
  如果定义了 glctx，也会将其移动到指定设备。
  make_rotation_grid()：

  生成一组 3D 相机姿态，采样不同的视角，以便估计物体的姿态。
  生成的视角通过聚类（clustering）来优化，确保覆盖整个物体的不同视点。
  generate_random_pose_hypo()：

  通过旋转网格和估计物体的平移，生成随机的姿态假设。
  guess_translation()：

  根据深度图和掩码估计物体在场景中的位置（平移）。它通过深度信息来计算物体的中心位置。
  register()：

  计算给定场景点的初始姿态并通过随机姿态假设进行精细化。
  该方法还涉及到通过评分和精细化来优化姿态估计，并返回最佳姿态。
  compute_add_err_to_gt_pose()：

  计算与真实姿态（Ground Truth）之间的误差，通常使用 ADD（Average Distance of Points）来评估估计的姿态。
  track_one()：

  在后续帧中跟踪物体的姿态，通过深度图和 RGB 图像，以及之前的姿态估计进行精细化。
  """
  def __init__(self, model_pts, model_normals, symmetry_tfs=None, mesh=None, scorer:ScorePredictor=None, refiner:PoseRefinePredictor=None, glctx=None, debug=0, debug_dir='/home/bowen/debug/novel_pose_debug/'):
    self.gt_pose = None # 初始化地面真实姿态（ground truth pose）
    self.ignore_normal_flip = True # 设置为 True，意味着在进行计算时，可能会忽略法向量的翻转问题
    self.debug = debug # debug 控制调试级别
    self.debug_dir = debug_dir
    os.makedirs(debug_dir, exist_ok=True)

    self.reset_object(model_pts, model_normals, symmetry_tfs=symmetry_tfs, mesh=mesh) # 调用 reset_object 方法初始化网格对象（mesh）并进行相关处理（比如计算模型的直径、体素大小等）。
    self.make_rotation_grid(min_n_views=40, inplane_step=60) # 创建一个旋转网格，用于生成不同视角的相机视图。这个网格用于后续的姿态估计。

    self.glctx = glctx # 设置 OpenGL 上下文，glctx 是用于图形渲染和光栅化的 GPU 上下文（可能是一个自定义类或模块，用于渲染）

    if scorer is not None:
      self.scorer = scorer # 计算姿态评分的预测器
    else:
      self.scorer = ScorePredictor()

    if refiner is not None:
      self.refiner = refiner # 精细化姿态的预测器
    else:
      self.refiner = PoseRefinePredictor()

    self.pose_last = None   # Used for tracking; per the centered mesh 用于存储之前的姿态。这个变量主要用于追踪物体在多个帧中的姿态。


  def reset_object(self, model_pts, model_normals, symmetry_tfs=None, mesh=None):
    # 获取网格的最大和最小顶点坐标。通过这两个值，后面计算网格的中心
    max_xyz = mesh.vertices.max(axis=0)
    min_xyz = mesh.vertices.min(axis=0)
    # 计算网格的中心点（即模型的质心），通过取最大和最小坐标的平均值。
    self.model_center = (min_xyz+max_xyz)/2
    if mesh is not None:
      self.mesh_ori = mesh.copy()
      mesh = mesh.copy()
      mesh.vertices = mesh.vertices - self.model_center.reshape(1,3) # 将网格的所有顶点平移，使得模型的中心对齐到原点（(0, 0, 0)）。

    model_pts = mesh.vertices
    self.diameter = compute_mesh_diameter(model_pts=mesh.vertices, n_sample=10000) # 计算网格的直径。compute_mesh_diameter 函数根据网格的顶点数据计算物体的最大尺寸。
    self.vox_size = max(self.diameter/20.0, 0.003) # 设置体素大小。体素大小是网格下采样时使用的单位尺寸。此值是基于网格的直径和最小体素大小 0.003 来确定的。
    logging.info(f'self.diameter:{self.diameter}, vox_size:{self.vox_size}')
    #dist_bin 是距离的二进制分辨率，设置为体素大小的一半。
    #angle_bin 设置为 20 度，用于角度分辨率，通常用于角度离散化。
    self.dist_bin = self.vox_size/2
    self.angle_bin = 20  # Deg
    pcd = toOpen3dCloud(model_pts, normals=model_normals) # 将网格的顶点和法线转换为点云对象。toOpen3dCloud 是一个将顶点和法线数据转换为 Open3D 点云格式的函数。
    pcd = pcd.voxel_down_sample(self.vox_size) # 对点云进行体素下采样。根据体素大小，减少点云中的点数量，从而提高计算效率。
    # 获取下采样后的点云的最大和最小坐标，作为点云的边界。
    self.max_xyz = np.asarray(pcd.points).max(axis=0)
    self.min_xyz = np.asarray(pcd.points).min(axis=0)
    # 将点云的点和法线转换为 PyTorch 张量，并将其移动到 GPU 上。法线被归一化。
    self.pts = torch.tensor(np.asarray(pcd.points), dtype=torch.float32, device='cuda')
    self.normals = F.normalize(torch.tensor(np.asarray(pcd.normals), dtype=torch.float32, device='cuda'), dim=-1)
    logging.info(f'self.pts:{self.pts.shape}')
    self.mesh_path = None
    self.mesh = mesh
    # 将网格导出为 .obj 文件并保存路径到 self.mesh_path。然后，通过 make_mesh_tensors 函数将网格数据转换为张量。
    if self.mesh is not None:
      self.mesh_path = f'/tmp/{uuid.uuid4()}.obj'
      self.mesh.export(self.mesh_path)
    self.mesh_tensors = make_mesh_tensors(self.mesh)
    # 设置对称性变换（如果有）。默认情况下，初始化为单位矩阵，表示没有对称性变换。
    if symmetry_tfs is None:
      self.symmetry_tfs = torch.eye(4).float().cuda()[None]
    else:
      self.symmetry_tfs = torch.as_tensor(symmetry_tfs, device='cuda', dtype=torch.float)

    logging.info("reset done")



  def get_tf_to_centered_mesh(self):
    """
    返回一个 4x4 的 变换矩阵，将物体从其原始位置变换到以其质心为中心的坐标系
    """
    tf_to_center = torch.eye(4, dtype=torch.float, device='cuda') # 单位矩阵在三维变换中表示 不进行任何旋转或缩放，即它是一个初始的恒等矩阵。
    """
    tf_to_center[:3,3]：这是矩阵的最后一列中的前三个元素。单位矩阵的最后一列通常是平移向量（translation vector）。这里通过修改最后一列来设定平移操作。
    self.model_center：这是网格的质心坐标（model_center），即网格的中心位置。它通常是通过计算网格的最大和最小顶点坐标来得到的。
    -torch.as_tensor(self.model_center, device='cuda', dtype=torch.float)：将 self.model_center 转换为张量，并将其平移方向取反。
    这样做的目的是将物体从当前的位置平移到原点（即将物体居中）。这里的负号是因为我们要将物体的质心移到原点。
    """
    tf_to_center[:3,3] = -torch.as_tensor(self.model_center, device='cuda', dtype=torch.float)
    return tf_to_center


  def to_device(self, s='cuda:0'):
    """
    目的是将该类的所有相关属性（特别是张量和模型）迁移到指定的设备上（如 GPU）。默认情况下，设备是 cuda:0，即第一张 GPU。

    self.__dict__：这是 Python 中一个特殊的字典，包含了类实例的所有属性（例如：self.model_pts, self.mesh, self.glctx 等）。
    for k in self.__dict__：遍历所有属性（包括张量和子模块）。
    torch.is_tensor(self.__dict__[k])：如果属性是一个张量（torch.Tensor）。
    isinstance(self.__dict__[k], nn.Module)：如果属性是一个 nn.Module（即 PyTorch 中的模型，例如 self.refiner 和 self.scorer）。
    如果属性是张量或模型，则将该属性迁移到设备 s 上：
    self.__dict__[k] = self.__dict__[k].to(s) 将属性迁移到指定设备。
    logging.info 用于输出日志，告知属性 k 已经迁移到设备 s。

    self.mesh_tensors 是包含网格相关张量的字典，遍历这个字典，并将其中的张量迁移到设备 s。
    如果 self.refiner 存在（即已初始化），则将其模型迁移到设备 s 上。
    如果 self.scorer 存在（即已初始化），则将其模型迁移到设备 s 上。
    如果 self.glctx 存在（即 GPU 上下文已初始化），则使用 dr.RasterizeCudaContext(s) 将其迁移到设备 s 上。dr 可能是一个自定义模块，用于渲染和光栅化操作。
    """
    for k in self.__dict__:
      self.__dict__[k] = self.__dict__[k]
      if torch.is_tensor(self.__dict__[k]) or isinstance(self.__dict__[k], nn.Module):
        logging.info(f"Moving {k} to device {s}")
        self.__dict__[k] = self.__dict__[k].to(s)
    for k in self.mesh_tensors:
      logging.info(f"Moving {k} to device {s}")
      self.mesh_tensors[k] = self.mesh_tensors[k].to(s)
    if self.refiner is not None:
      self.refiner.model.to(s)
    if self.scorer is not None:
      self.scorer.model.to(s)
    if self.glctx is not None:
      self.glctx = dr.RasterizeCudaContext(s)



  def make_rotation_grid(self, min_n_views=40, inplane_step=60):
    """
    用于生成一组相机姿态（即不同的相机视角），这些姿态将用于姿态估计任务。代码基于球面取样（通过 icosphere）和旋转矩阵生成不同的相机视角，并对这些视角进行聚类。
    于生成一组 相机视角（即不同的相机姿态），这些视角围绕 3D 模型均匀分布。它首先通过 icosphere 采样生成初始视角，然后对每个视角进行平面内旋转，生成更多视角。
    之后，通过聚类技术优化视角集合，去除冗余视角。最终，生成的视角（相机变换矩阵）被转换为 PyTorch 张量并存储在 self.rot_grid 中，供后续姿态估计使用。
    min_n_views=40：min_n_views 是最小视角数量，表示需要采样的视角数。
    inplane_step=60：inplane_step 是每次旋转的角度步长，用于控制相机平面内的旋转。
    """
    cam_in_obs = sample_views_icosphere(n_views=min_n_views) # 返回一个 3D 相机视角的集合，通常是通过从一个 icosphere（正二十面体） 的顶点上采样得到的。每个视角对应于一个相机的位置，通常是围绕 3D 模型的球形分布。
    logging.info(f'cam_in_obs:{cam_in_obs.shape}') # 记录采样的视角数量，
    rot_grid = [] # 存储所有生成的相机变换矩阵
    # 外部循环遍历所有采样的相机视角 cam_in_obs
    # 内部循环为每个相机视角生成不同的平面内旋转（即绕着相机轴的旋转）。
    # np.arange(0, 360, inplane_step) 创建一个从 0 到 360 度的角度数组，步长为 inplane_step，然后使用 np.deg2rad 将角度转换为弧度。
    for i in range(len(cam_in_obs)):
      for inplane_rot in np.deg2rad(np.arange(0, 360, inplane_step)):
        cam_in_ob = cam_in_obs[i] # 选择当前的相机位置。
        R_inplane = euler_matrix(0,0,inplane_rot) # 生成一个 欧拉旋转矩阵，它表示绕 Z 轴的旋转。 返回的是绕 Z 轴旋转 inplane_rot 弧度的矩阵。
        cam_in_ob = cam_in_ob@R_inplane # 将当前相机位置与平面内旋转矩阵 R_inplane 结合，得到新的相机视角。
        ob_in_cam = np.linalg.inv(cam_in_ob) #计算该变换矩阵的逆矩阵，这意味着将场景中的物体从当前相机视角变换到世界坐标系（或者从物体坐标系变换到相机坐标系）。
        rot_grid.append(ob_in_cam) # 将计算出的变换矩阵（即相机的姿态）添加到 rot_grid 列表中。

    rot_grid = np.asarray(rot_grid) # 将 rot_grid 列表转换为 NumPy 数组
    logging.info(f"rot_grid:{rot_grid.shape}") # 记录生成的旋转网格的形状（即相机视角的数量）。
    # 它的作用是对生成的相机视角进行聚类，减少冗余的视角。具体功能和算法实现可能是在 C++ 中实现的，用于优化计算。30 和 99999 是聚类参数，可能与每个簇中的视角数量和最大聚类数目有关。
    # 聚类后的 rot_grid 可能会减少相机视角的数量，但仍保留具有代表性的视角。
    rot_grid = mycpp.cluster_poses(30, 99999, rot_grid, self.symmetry_tfs.data.cpu().numpy())
    rot_grid = np.asarray(rot_grid)
    logging.info(f"after cluster, rot_grid:{rot_grid.shape}")
    self.rot_grid = torch.as_tensor(rot_grid, device='cuda', dtype=torch.float) # 记录最终生成的旋转网格张量的形状。
    logging.info(f"self.rot_grid: {self.rot_grid.shape}")


  def generate_random_pose_hypo(self, K, rgb, depth, mask, scene_pts=None):
    '''
    @scene_pts: torch tensor (N,3)
    K：相机的内参矩阵，通常是一个 3x3 的矩阵，包含焦距和主点位置等信息。
    rgb：输入的彩色图像，通常是一个 [H, W, 3] 的张量，表示图像的高、宽和 RGB 颜色通道。
    depth：输入的深度图像，通常是一个与 RGB 图像大小相同的单通道图像，表示每个像素的深度（即距离相机的距离）。
    mask：输入的掩码图像，通常是一个二值图像，用于标记哪些区域是有效的物体区域。
    scene_pts（可选参数）：3D 场景点的张量，形状为 (N, 3)，表示场景中 N 个点的三维坐标。
    '''
    ob_in_cams = self.rot_grid.clone() # 创建 self.rot_grid 的一个副本，并将其赋值给 ob_in_cams。这会保存所有相机姿态的副本，以便对其进行修改。
    # 这个方法估计物体的平移（位置）。它根据输入的深度图像、掩码和相机的内参矩阵估计物体在三维空间中的位置。
    # depth：深度图像，用于提供物体的距离信息。
    # mask：掩码图像，用于指定哪些区域属于物体（有效区域）。
    # K：相机内参矩阵，用于将 2D 像素坐标转换为 3D 世界坐标。
    # guess_translation 方法返回的是物体的 平移，即物体在三维空间中的位置向量。
    center = self.guess_translation(depth=depth, mask=mask, K=K)
    # 将 center 更新到所有相机变换矩阵的平移部分，意味着每个相机视角都将物体的平移定位到计算得到的位置。
    ob_in_cams[:,:3,3] = torch.tensor(center, device='cuda', dtype=torch.float).reshape(1,3)
    return ob_in_cams # 返回更新后的 ob_in_cams，它包含了多个相机视角的变换矩阵，并且这些变换矩阵的平移部分已经根据物体的估计平移进行更新。


  def guess_translation(self, depth, mask, K):
    """
    通过深度图像（depth）、掩码图像（mask）和相机的内参矩阵（K），估计物体在场景中的 平移（位置）。
    """
    # np.where(mask > 0)：这个函数返回掩码图像中所有非零值的索引，即物体所在区域的像素位置。
    # vs 是所有非零像素的垂直坐标（行坐标）。
    # us 是所有非零像素的水平坐标（列坐标）。
    vs,us = np.where(mask>0)
    #如果 us 的长度为 0，表示掩码图像中没有有效区域（即物体区域完全缺失），这时返回一个零向量 [0, 0, 0]。表示掩码图像没有任何有效区域。
    if len(us)==0:
      logging.info(f'mask is all zero')
      return np.zeros((3))
    """
    uc 和 vc：计算掩码区域的中心坐标。
    us.min() 和 us.max() 分别是掩码区域中水平坐标的最小值和最大值，(us.min() + us.max()) / 2.0 计算水平中心。
    vs.min() 和 vs.max() 分别是垂直坐标的最小值和最大值，(vs.min() + vs.max()) / 2.0 计算垂直中心。
    这两个值 (uc, vc) 即为掩码区域的几何中心。
    """
    uc = (us.min()+us.max())/2.0
    vc = (vs.min()+vs.max())/2.0
    """
    mask.astype(bool) & (depth >= 0.001)：创建一个有效像素的掩码 valid，要求掩码像素值为 1 且深度值大于等于 0.001（即排除无效或零深度的像素）。
    if not valid.any()：如果没有有效的像素（即没有满足条件的深度值），则返回零向量 [0, 0, 0]。
    logging.info(f"valid is empty")：记录日志，表示没有有效的深度数据。
    """
    valid = mask.astype(bool) & (depth>=0.001)
    if not valid.any():
      logging.info(f"valid is empty")
      return np.zeros((3))

    zc = np.median(depth[valid]) # 计算有效像素的深度值的中位数。中位数用于获取物体的平均深度，避免受极端值的影响。
    """
    np.linalg.inv(K)：计算相机内参矩阵 K 的逆矩阵。相机内参矩阵通常用于将 2D 像素坐标转换为 3D 空间坐标。
    np.asarray([uc, vc, 1]).reshape(3, 1)：将像素坐标 uc, vc 和一个 1 组成一个齐次坐标向量 [uc, vc, 1]，并转换为列向量。
    (np.linalg.inv(K) @ np.asarray([uc, vc, 1]).reshape(3, 1))：将像素坐标转换为相机坐标系中的 3D 点（假设深度为 1）。
    * zc：将该 3D 点的深度（zc）乘上，得到物体在世界坐标系中的实际 3D 坐标。
    """
    center = (np.linalg.inv(K)@np.asarray([uc,vc,1]).reshape(3,1))*zc

    """
    if self.debug >= 2：如果调试级别大于等于 2，则进行调试输出。
    toOpen3dCloud(center.reshape(1, 3))：将估计的物体中心点转换为点云格式。
    o3d.io.write_point_cloud(f'{self.debug_dir}/init_center.ply', pcd)：将物体中心点保存为 .ply 文件，用于可视化调试。
    """
    if self.debug>=2:
      pcd = toOpen3dCloud(center.reshape(1,3))
      o3d.io.write_point_cloud(f'{self.debug_dir}/init_center.ply', pcd)

    return center.reshape(3) # 返回估计的物体中心点 center，并将其转换为 1D 向量（形状为 (3,)）
 

  def register(self, K, rgb, depth, ob_mask, ob_id=None, glctx=None, iteration=5):
    '''Copmute pose from given pts to self.pcd
    @pts: (N,3) np array, downsampled scene points
    K：相机的内参矩阵（3x3），用于将像素坐标转换为3D坐标。
    rgb：彩色图像，形状通常为 (H, W, 3)，用于为深度图提供颜色信息。
    depth：深度图像，形状通常为 (H, W)，表示每个像素的深度（即距离相机的距离）。
    ob_mask：掩码图像，表示物体区域。有效区域值为 1，背景为 0。
    ob_id：物体的 ID（可选）。
    glctx：GPU 上下文，通常用于图形渲染。
    iteration=5：优化迭代次数，控制优化的精度。
    '''
    set_seed(0)
    logging.info('Welcome')

    if self.glctx is None:
      if glctx is None:
        self.glctx = dr.RasterizeCudaContext() # 一个自定义的 GPU 上下文，用于加速图形渲染和计算。
        # self.glctx = dr.RasterizeGLContext()
      else:
        self.glctx = glctx
    # 对深度图像进行处理，分别是 腐蚀 和 双边滤波。腐蚀操作去除噪声，双边滤波用于平滑深度图，同时保留边缘信息。
    depth = erode_depth(depth, radius=2, device='cuda')
    depth = bilateral_filter_depth(depth, radius=2, device='cuda')

    if self.debug>=2:
      """
      如果调试级别大于等于 2：
      depth2xyzmap()：将深度图像转换为 3D 空间中的点云（XYZ 坐标）。
      toOpen3dCloud()：将点云转换为 Open3D 格式。
      保存点云和掩码图像以供调试使用。
      """
      xyz_map = depth2xyzmap(depth, K)
      valid = xyz_map[...,2]>=0.001
      pcd = toOpen3dCloud(xyz_map[valid], rgb[valid])
      o3d.io.write_point_cloud(f'{self.debug_dir}/scene_raw.ply',pcd)
      cv2.imwrite(f'{self.debug_dir}/ob_mask.png', (ob_mask*255.0).clip(0,255))

    normal_map = None
    valid = (depth>=0.001) & (ob_mask>0)
    if valid.sum()<4:
      """
      计算有效的像素区域：要求深度值大于 0.001，且掩码区域为有效（非零）。
      如果有效像素数小于 4，返回一个默认的单位矩阵作为姿态，并使用 guess_translation 方法估计物体的平移。
      """
      logging.info(f'valid too small, return')
      pose = np.eye(4)
      pose[:3,3] = self.guess_translation(depth=depth, mask=ob_mask, K=K)
      return pose

    if self.debug>=2:
      """
      如果调试级别大于等于 2：
      保存处理后的 RGB 图像和深度图像。
      重新生成有效点云并保存为 .ply 文件进行可视化。
      """
      imageio.imwrite(f'{self.debug_dir}/color.png', rgb)
      cv2.imwrite(f'{self.debug_dir}/depth.png', (depth*1000).astype(np.uint16))
      valid = xyz_map[...,2]>=0.001
      pcd = toOpen3dCloud(xyz_map[valid], rgb[valid])
      o3d.io.write_point_cloud(f'{self.debug_dir}/scene_complete.ply',pcd)
    #获取图像的高度（H）和宽度（W）。
    #设置相机内参矩阵 K 和物体掩码 ob_mask
    self.H, self.W = depth.shape[:2]
    self.K = K
    self.ob_id = ob_id
    self.ob_mask = ob_mask
    """
    生成一组 随机姿态假设，并根据掩码和深度估计物体的平移。
    使用 guess_translation 方法估计物体的平移（位置）。
    将生成的随机姿态转换为 PyTorch 张量，并将其平移部分更新为估计的平移。
    """
    poses = self.generate_random_pose_hypo(K=K, rgb=rgb, depth=depth, mask=ob_mask, scene_pts=None)
    poses = poses.data.cpu().numpy()
    logging.info(f'poses:{poses.shape}')
    center = self.guess_translation(depth=depth, mask=ob_mask, K=K)

    poses = torch.as_tensor(poses, device='cuda', dtype=torch.float)
    poses[:,:3,3] = torch.as_tensor(center.reshape(1,3), device='cuda')
    # 计算姿态估计与地面真实姿态（GT）之间的误差（ADD，平均点距离）。
    add_errs = self.compute_add_err_to_gt_pose(poses)
    logging.info(f"after viewpoint, add_errs min:{add_errs.min()}")
    #使用 姿态精细化模型（refiner） 对生成的姿态进行优化，以提高其准确性。
    xyz_map = depth2xyzmap(depth, K)
    poses, vis = self.refiner.predict(mesh=self.mesh, mesh_tensors=self.mesh_tensors, rgb=rgb, depth=depth, K=K, ob_in_cams=poses.data.cpu().numpy(), normal_map=normal_map, xyz_map=xyz_map, glctx=self.glctx, mesh_diameter=self.diameter, iteration=iteration, get_vis=self.debug>=2)
    if vis is not None:
      imageio.imwrite(f'{self.debug_dir}/vis_refiner.png', vis)
    #使用 评分模型（scorer） 对每个姿态进行评分，以评估其与实际场景的匹配度。
    scores, vis = self.scorer.predict(mesh=self.mesh, rgb=rgb, depth=depth, K=K, ob_in_cams=poses.data.cpu().numpy(), normal_map=normal_map, mesh_tensors=self.mesh_tensors, glctx=self.glctx, mesh_diameter=self.diameter, get_vis=self.debug>=2)
    if vis is not None:
      imageio.imwrite(f'{self.debug_dir}/vis_score.png', vis)
        # 重新计算精细化后姿态的 ADD 误差，记录最终的误差。
    add_errs = self.compute_add_err_to_gt_pose(poses)
    logging.info(f"final, add_errs min:{add_errs.min()}")

    # 按照评分对姿态进行排序，选择最佳的姿态。
    ids = torch.as_tensor(scores).argsort(descending=True)
    logging.info(f'sort ids:{ids}')
    scores = scores[ids]
    poses = poses[ids]

    logging.info(f'sorted scores:{scores}')

    #选择排序后的最佳姿态，并将其与 get_tf_to_centered_mesh() 返回的变换矩阵相乘，得到最终的最佳姿态。
    best_pose = poses[0]@self.get_tf_to_centered_mesh()
    self.pose_last = poses[0]
    self.best_id = ids[0]

    self.poses = poses
    self.scores = scores

    return best_pose.data.cpu().numpy()


  def compute_add_err_to_gt_pose(self, poses):
    '''
    @poses: wrt. the centered mesh
    计算姿态估计的 ADD（Average Distance of Points）误差，并返回一个与给定姿态（poses）对应的误差值。
    poses：该参数是一个 3D 姿态的张量，形状为 (N, 4, 4)，表示 N 个姿态矩阵。这些姿态矩阵是相对于 居中网格（centered mesh）的变换矩阵。

    每个 pose 是一个 4x4 的变换矩阵，描述了物体的 旋转 和 平移。
    torch.ones(len(poses), device='cuda', dtype=torch.float)：这个部分会返回一个形状为 (len(poses),) 的张量，张量的每个元素都是 -1.0，并且张量被分配到 GPU 上（device='cuda'）。每个姿态的误差值都会初始化为 -1.0。

    -torch.ones(len(poses))：用 -1 填充误差张量。通常情况下，姿态的 ADD（Average Distance of Points）误差 是用来衡量估计的姿态与真实姿态之间的差异，但在这段代码中，似乎是简单地返回了一个固定的误差值（-1），没有进行实际的误差计算。
    方法功能：
    该方法的返回值是一个与给定姿态数量相等的张量，并且每个元素都为 -1.0。这个值可能在后续的代码中被用作占位符或初始化值。
    ADD（Average Distance of Points）误差用于评估一个 3D 姿态的准确性。它计算了估计姿态下物体表面所有点的平均距离与真实姿态的点之间的距离。但目前这段代码的实现只是简单地返回了固定的负值，可能是一个占位符，实际的误差计算应该在其他地方实现。

    '''
    return -torch.ones(len(poses), device='cuda', dtype=torch.float)


  def track_one(self, rgb, depth, K, iteration, extra={}):
    """
    用于在 后续帧 中 跟踪物体的姿态。它根据前一帧的姿态 self.pose_last 来更新物体的姿态，并通过深度图像、RGB 图像和相机内参矩阵来优化当前的姿态估计。
    rgb：当前帧的彩色图像。
    depth：当前帧的深度图像。
    K：相机的内参矩阵，通常是一个 3x3 的矩阵，包含焦距和主点信息。
    iteration：优化迭代次数，用于姿态精细化过程。
    extra：一个可选字典，用于保存额外的信息（如可视化结果）。
    """
    # self.pose_last：如果 pose_last 为 None，意味着没有初始化的姿态（即尚未进行过姿态注册）。此时，抛出一个异常提示必须先进行姿态初始化（register）。
    if self.pose_last is None:
      logging.info("Please init pose by register first")
      raise RuntimeError
    logging.info("Welcome")
    #     depth = torch.as_tensor(depth, device='cuda', dtype=torch.float)：将 depth 转换为 PyTorch 张量，并将其移动到 GPU 上。
    # erode_depth(depth, radius=2, device='cuda')：对深度图像进行腐蚀处理，去除噪声。
    # bilateral_filter_depth(depth, radius=2, device='cuda')：对深度图像应用双边滤波，平滑深度值，同时保留边缘。
    # 记录日志，表示深度图像处理完成。
    depth = torch.as_tensor(depth, device='cuda', dtype=torch.float)
    depth = erode_depth(depth, radius=2, device='cuda')
    depth = bilateral_filter_depth(depth, radius=2, device='cuda')
    logging.info("depth processing done")
#     depth2xyzmap_batch(depth[None], K[None], zfar=np.inf)：将深度图像转换为 3D 空间中的点云（XYZ 坐标）。depth[None] 和 K[None] 是将深度图像和相机内参矩阵扩展为批次维度（即使它们只包含一个元素）。
# zfar=np.inf 是深度图像的最大深度值（此处为无限大），表示计算的最大深度。
    xyz_map = depth2xyzmap_batch(depth[None], torch.as_tensor(K, dtype=torch.float, device='cuda')[None], zfar=np.inf)[0]
#     self.refiner.predict(...)：使用 姿态精细化模型（refiner） 预测当前帧的姿态。传入的参数包括：
    # mesh 和 mesh_tensors：网格数据和网格的张量表示。
    # rgb 和 depth：当前帧的彩色图像和深度图像。
    # K：相机内参矩阵。
    # ob_in_cams=self.pose_last.reshape(1, 4, 4).data.cpu().numpy()：前一帧的姿态，作为当前帧姿态的初始化值。
    # normal_map=None：法线图（此处没有提供）。
    # xyz_map：通过深度图生成的 3D 点云。
    # mesh_diameter=self.diameter：网格的直径，可能用于尺度调整。
    # glctx=self.glctx：图形渲染上下文。
    # iteration=iteration：优化迭代次数，用于精细化过程。
    # get_vis=self.debug >= 2：如果调试级别大于等于 2，则返回可视化结果。
    # pose, vis：返回的姿态和可视化结果（如果启用了调试）。
    pose, vis = self.refiner.predict(mesh=self.mesh, mesh_tensors=self.mesh_tensors, rgb=rgb, depth=depth, K=K, ob_in_cams=self.pose_last.reshape(1,4,4).data.cpu().numpy(), normal_map=None, xyz_map=xyz_map, mesh_diameter=self.diameter, glctx=self.glctx, iteration=iteration, get_vis=self.debug>=2)
    logging.info("pose done")
    if self.debug>=2:
      extra['vis'] = vis
    self.pose_last = pose #将当前帧的姿态 pose 存储为 pose_last，用于下一帧的姿态跟踪。
#     pose @ self.get_tf_to_centered_mesh()：将精细化后的姿态 pose 与 居中变换矩阵 get_tf_to_centered_mesh() 相乘，得到相对于物体中心的最终姿态。
# .data.cpu().numpy().reshape(4, 4)：将结果从 GPU 转移到 CPU，然后转换为 NumPy 数组并调整为 4x4 形状。
    return (pose@self.get_tf_to_centered_mesh()).data.cpu().numpy().reshape(4,4)
  


