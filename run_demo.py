# Copyright (c) 2023, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.


from estimater import *
from datareader import *
import argparse
import torch



if __name__=='__main__':
  parser = argparse.ArgumentParser()
  code_dir = os.path.dirname(os.path.realpath(__file__))
  """
  --mesh_file：三维物体的纹理网格文件（默认为 kinect_driller_seq/mesh/textured_mesh.obj）。
  --test_scene_dir：测试场景的目录路径。
  --est_refine_iter：姿态估计优化的迭代次数。
  --track_refine_iter：物体追踪优化的迭代次数。
  --debug：调试级别，控制是否启用不同级别的可视化。
  --debug_dir：调试结果的保存目录。
  """
  parser.add_argument('--mesh_file', type=str, default=f'{code_dir}/demo_data/mustard0/mesh/textured_simple.obj')
  parser.add_argument('--test_scene_dir', type=str, default=f'{code_dir}/demo_data/mustard0')
  parser.add_argument('--est_refine_iter', type=int, default=5)
  parser.add_argument('--track_refine_iter', type=int, default=2)
  parser.add_argument('--debug', type=int, default=1)
  parser.add_argument('--debug_dir', type=str, default=f'{code_dir}/debug')
  args = parser.parse_args()
  torch.cuda.empty_cache() # 清空 CUDA 内存缓存

  set_logging_format() # 设置日志格式
  set_seed(0) # 设置随机种子

  mesh = trimesh.load(args.mesh_file) # 加载 3D 网格数据

  debug = args.debug
  debug_dir = args.debug_dir
  os.system(f'rm -rf {debug_dir}/* && mkdir -p {debug_dir}/track_vis {debug_dir}/ob_in_cam')

  to_origin, extents = trimesh.bounds.oriented_bounds(mesh) # 计算网格的边界框
  bbox = np.stack([-extents/2, extents/2], axis=0).reshape(2,3)
  # 初始化估计器与追踪器
  scorer = ScorePredictor() # scorer 是一个评分预测器，用于评估姿态的质量
  refiner = PoseRefinePredictor() # refiner 是一个姿态优化器，旨在细化初步估计的姿态。
  glctx = dr.RasterizeCudaContext() # 初始化渲染上下文
  est = FoundationPose(model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh, scorer=scorer, refiner=refiner, debug_dir=debug_dir, debug=debug, glctx=glctx) # 创建一个姿态估计器实例
  logging.info("estimator initialization done")

  reader = YcbineoatReader(video_dir=args.test_scene_dir, shorter_side=None, zfar=np.inf) # 创建一个姿态估计器实例

  # 物体姿态估计
  # 遍历视频中的每一帧
  for i in range(len(reader.color_files)):
    logging.info(f'i:{i}')
    color = reader.get_color(i)
    depth = reader.get_depth(i)
    # 在第一次读取图像时（i == 0），根据图像中的物体掩码进行初步的物体注册，调用 est.register() 方法
    if i==0:
      mask = reader.get_mask(0).astype(bool) #  获取第一帧的物体掩码，并将其转换为布尔类型。
      pose = est.register(K=reader.K, rgb=color, depth=depth, ob_mask=mask, iteration=args.est_refine_iter) # 使用 est.register() 方法估计物体的初步姿态。这个方法需要输入彩色图像、深度图像、物体掩码、相机内参 K 和迭代次数。

      # debug>=3则会对估计结果进行可视化，输出网格的变换结果，并生成一个点云文件。
      if debug>=3:
        m = mesh.copy() #  复制网格对象
        m.apply_transform(pose) #  根据估计的姿态变换网格，apply_transform是trimesh 内部实现
        m.export(f'{debug_dir}/model_tf.obj') # 导出变换后的网格为 .obj 文件
        xyz_map = depth2xyzmap(depth, reader.K) # 将深度图转换为三维空间中的点云
        valid = depth>=0.001 # 创建有效点云的掩码，筛选出距离大于 0.001 的点。
        pcd = toOpen3dCloud(xyz_map[valid], color[valid]) # 创建点云对象
        o3d.io.write_point_cloud(f'{debug_dir}/scene_complete.ply', pcd) # 将点云保存为 .ply 文件。
    else:
      # 对于之后的帧，调用 est.track_one() 方法进行物体的追踪。利用之前的估计结果进行追踪，更新物体的姿态。
      pose = est.track_one(rgb=color, depth=depth, K=reader.K, iteration=args.track_refine_iter) # 使用上一帧的估计结果进行追踪，更新物体的姿态。

    os.makedirs(f'{debug_dir}/ob_in_cam', exist_ok=True)
    np.savetxt(f'{debug_dir}/ob_in_cam/{reader.id_strs[i]}.txt', pose.reshape(4,4)) #  将物体姿态保存为 .txt 文件。每一帧的姿态是一个 4x4 的矩阵，描述了物体的位置和旋转。

    # debug >= 1 时，会在图像上绘制物体的 3D 位置框和坐标轴，并通过 OpenCV 显示。
    if debug>=1:
      center_pose = pose@np.linalg.inv(to_origin) # 将物体姿态转化为相对于原点的姿态
      vis = draw_posed_3d_box(reader.K, img=color, ob_in_cam=center_pose, bbox=bbox) # 在图像上绘制物体的 3D 边界框
      vis = draw_xyz_axis(color, ob_in_cam=center_pose, scale=0.1, K=reader.K, thickness=3, transparency=0, is_input_rgb=True) #  在图像上绘制物体的 3D 坐标轴
      cv2.imshow('1', vis[...,::-1]) # 使用 OpenCV 显示图像（vis 为带有边界框和坐标轴的图像）
      cv2.waitKey(1)

    # debug >= 2 时，会保存每帧的调试图像。
    if debug>=2:
      os.makedirs(f'{debug_dir}/track_vis', exist_ok=True)
      imageio.imwrite(f'{debug_dir}/track_vis/{reader.id_strs[i]}.png', vis) # 将可视化结果保存为图像文件（.png 格式）。

