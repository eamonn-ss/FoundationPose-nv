# import trimesh

# # 加载 mesh
# mesh = trimesh.load('/home/ss/git/FoundationPose/demo_data/mustard0/mesh/textured_simple.obj')

# # 获取顶点坐标列表
# vertices = mesh.vertices  # shape: (N, 3)

# # 假设我们选中第 123 个顶点，
# grasp_point = vertices[123]
# print("抓取点坐标（模型坐标系）:", grasp_point)

# # 可视化：放一个小球在这个点上
# marker = trimesh.creation.icosphere(radius=0.005)
# marker.visual.face_colors = [255, 0, 0, 255]
# marker.apply_translation(grasp_point)

# scene = trimesh.Scene()
# scene.add_geometry(mesh)
# scene.add_geometry(marker)
# scene.show()
import open3d as o3d
import numpy as np

# 加载 mesh
mesh = o3d.io.read_triangle_mesh("/home/ss/git/FoundationPose/demo_data/mustard0/mesh/textured_simple.obj")
mesh.compute_vertex_normals()

# 👇 注意使用 VisualizerWithEditing，传入 window_name（可选）
vis = o3d.visualization.VisualizerWithEditing()
vis.create_window(window_name="点击选点后按 Q 退出")
vis.add_geometry(mesh)

print("👉 请点击模型上的点（它会选中最靠近的顶点），然后按 Q 键退出。")

vis.run()               # 开始交互
vis.destroy_window()    # 销毁窗口

# 获取用户选中的点索引
picked = vis.get_picked_points()
print("你选中的点索引：", picked)

# 打印坐标
vertices = np.asarray(mesh.vertices)
for i in picked:
    print(f"点 #{i} 的坐标是：{vertices[i]}")

