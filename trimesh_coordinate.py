"""
trimesh 中，加载的网格的坐标系通常是 右手坐标系（Right-Handed Coordinate System）
右手坐标系：

X轴：向右（Right）

Y轴：向上（Up）

Z轴：向前（Out of the screen，遵循右手定则）。

坐标原点：通常位于网格的几何中心（mesh.centroid）或包围盒的中心，具体取决于原始建模软件导出的数据。


Trimesh 加载的网格坐标系是“模型本地坐标系（model local space），模型本地坐标系，也叫“局部坐标系”或“物体坐标系”，是指：
模型在建模时自己定义的坐标系统，它和世界无关，也没有绝对方向。
Trimesh 加载的 .obj、.ply、.stl 等网格文件，读取的是模型文件中直接定义的顶点坐标（vertices）。
这些坐标是建模工具（如 Blender、CAD 软件）中定义的本地坐标系，不带单位，也没有姿态信息。
返回的顶点坐标是相对于模型自身的局部原点（local origin）的。

没有世界坐标系（World Frame）概念，Trimesh 本身不绑定某个外部世界坐标系，它：

只知道当前 mesh.vertices 是三维空间中某一组点；

没有摄像头、重力方向、地面等定义；

你需要手动施加变换矩阵（apply_transform()）来把它转换到其他坐标系。

"""
# import trimesh
# import numpy as np

# # 加载 mesh
# mesh = trimesh.load('/home/ss/git/FoundationPose/demo_data/mustard0/mesh/textured_simple.obj')

# # 获取几何中心
# center = mesh.centroid

# # 创建一个小球标记中心点

# sphere = trimesh.creation.icosphere(radius=0.005)  # 你可以调节半径
# sphere.apply_translation(center)  # 将小球移动到中心位置

# # 创建一个场景，把 mesh 和小球一起加进去
# scene = trimesh.Scene()
# scene.add_geometry(mesh)
# scene.add_geometry(sphere)

# # 展示场景
# scene.show()
# import trimesh
# import numpy as np

# # 加载 mesh
# mesh = trimesh.load('/home/ss/git/FoundationPose/demo_data/mustard0/mesh/textured_simple.obj')

# # 设置 mesh 为半透明（RGBA：255, 255, 255, 100），其中 alpha=100 控制透明度
# mesh.visual = mesh.visual.to_color()
# mesh.visual.face_colors = [255, 255, 255, 100]
# mesh.apply_translation(-mesh.centroid)

# # 获取几何中心并创建小球表示
# center = mesh.centroid
# sphere = trimesh.creation.icosphere(radius=0.001)
# sphere.visual.face_colors = [255, 0, 0, 255]  # 红色，不透明
# sphere.visual.face_colors = [255, 255, 255, 255] 
# sphere.apply_translation(center)

# # 创建场景并添加 mesh 和小球
# scene = trimesh.Scene()
# scene.add_geometry(mesh)
# scene.add_geometry(sphere)
# # 返回 True，说明原点 [0,0,0] 是一个顶点。否则不是
# print(np.any(np.all(np.isclose(mesh.vertices, [0,0,0]), axis=1)))

# # 显示
# scene.show()
# import trimesh
# import numpy as np

# # 1. 加载原始 mesh
# mesh_raw = trimesh.load('/home/ss/git/FoundationPose/demo_data/mustard0/mesh/textured_simple.obj')

# # 2. 创建原始 mesh 的副本，并对齐到原点
# mesh_aligned = mesh_raw.copy()
# mesh_aligned.apply_translation(-mesh_raw.centroid)

# # 3. 设置透明度
# mesh_raw.visual = mesh_raw.visual.to_color()
# mesh_raw.visual.face_colors = [255, 255, 255, 80]       # 原始 mesh 更透明

# mesh_aligned.visual = mesh_aligned.visual.to_color()
# mesh_aligned.visual.face_colors = [0, 255, 0, 180]       # 对齐后的 mesh 用绿色半透明显示

# # 4. 创建小球表示原始中心（红色）
# raw_center = mesh_raw.centroid
# sphere_raw = trimesh.creation.icosphere(radius=0.005)
# sphere_raw.visual.face_colors = [255, 0, 0, 255]
# sphere_raw.apply_translation(raw_center)

# # 5. 创建小球表示对齐后的中心（白色，应该在原点）
# aligned_center = mesh_aligned.centroid  # 应该是 [0,0,0]
# sphere_aligned = trimesh.creation.icosphere(radius=0.005)
# sphere_aligned.visual.face_colors = [255, 255, 255, 255]
# sphere_aligned.apply_translation(aligned_center)

# # 6. 场景组合
# scene = trimesh.Scene()
# scene.add_geometry(mesh_raw, node_name="Raw Mesh")
# scene.add_geometry(mesh_aligned, node_name="Aligned Mesh")
# scene.add_geometry(sphere_raw, node_name="Raw Center")
# scene.add_geometry(sphere_aligned, node_name="Aligned Center")

# # 7. 检查原点是否为顶点
# print("原点是否在 mesh 中为顶点：", np.any(np.all(np.isclose(mesh_aligned.vertices, [0, 0, 0]), axis=1)))

# # 8. 显示
# scene.show()

# import trimesh
# import numpy as np

# # 1. 加载网格
# mesh = trimesh.load('/home/ss/git/FoundationPose/demo_data/mustard0/mesh/textured_simple.obj')

# # 2. 检查网格数据
# print("Mesh info:")
# print("  Vertices:", len(mesh.vertices))
# print("  Faces:", len(mesh.faces))
# print("  Bounds:", mesh.bounds)
# print("  Extents:", mesh.extents)

# # 3. 调整网格位置和尺寸（可选）
# mesh.apply_translation(-mesh.centroid)  # 移动到原点
# mesh.apply_scale(1.0 / mesh.extents.max())  # 归一化尺寸

# # 4. 创建坐标系标记（动态大小）
# axis_size = max(mesh.extents) * 0.5
# axis = trimesh.creation.axis(origin_size=axis_size)

# # 5. 设置网格颜色（可选）
# mesh.visual.face_colors = [200, 200, 200, 255]  # 灰色

# # 6. 可视化
# scene = trimesh.Scene([mesh, axis])
# scene.show()

# import trimesh
# import numpy as np
# import trimesh.bounds

# # 1. 加载 mesh 模型（替换为你的模型路径）
# mesh = trimesh.load('/home/ss/git/FoundationPose/demo_data/mustard0/mesh/textured_simple.obj')

# to_origin,extents = trimesh.bounds.oriented_bounds(mesh)

# # 2. 可选：设置透明度，让原点更容易看见
# mesh.visual = mesh.visual.to_color()
# mesh.visual.face_colors = [200, 200, 200, 100]  # 半透明灰

# # 3. 创建红色小球表示模型本地坐标系的原点
# origin_marker = trimesh.creation.icosphere(radius=0.005)
# origin_marker.visual.face_colors = [255, 0, 0, 255]  # 红色
# origin_marker.apply_translation([0, 0, 0])  # 明确放在原点

# boxes_marker = trimesh.creation.icosphere(radius=0.005)
# boxes_marker.visual.face_colors = [255, 66, 89, 255]  # 红色
# boxes_marker.apply_translation(extents)  # 明确放在原点

# # 4. 创建坐标轴表示模型的本地坐标方向
# axes = trimesh.creation.axis(origin_size=0.01)

# # 5. 创建场景，加入 mesh、小球、坐标轴
# scene = trimesh.Scene()
# scene.add_geometry(mesh, node_name='mesh')
# scene.add_geometry(origin_marker, node_name='origin_marker')
# scene.add_geometry(axes, node_name='local_axes')

# # 6. 检查原点是否在顶点中
# has_origin_vertex = np.any(np.all(np.isclose(mesh.vertices, [0, 0, 0]), axis=1))
# print("是否有顶点正好在原点？", has_origin_vertex)


# # 7. 显示场景
# scene.show()
"""

"""
# import trimesh
# import numpy as np
# import trimesh.bounds

# # 1. 加载 mesh 模型
# mesh = trimesh.load('/home/ss/git/FoundationPose/demo_data/mustard0/mesh/textured_simple.obj')

# # 2. 获取 OBB 变换（将 mesh 对齐到 OBB 中心） 和 尺寸（长宽高）
# to_origin, extents = trimesh.bounds.oriented_bounds(mesh)

# # 3. 设置透明度（更容易看到坐标点）
# mesh.visual = mesh.visual.to_color()
# mesh.visual.face_colors = [200, 200, 200, 100]

# # 4. 小球表示世界坐标系的原点
# origin_marker = trimesh.creation.icosphere(radius=0.005)
# origin_marker.visual.face_colors = [255, 0, 0, 255]  # 红色
# origin_marker.apply_translation([0, 0, 0])

# # 5. 还原 OBB 中心点（to_origin 的逆变换平移部分）
# obb_center_world = np.linalg.inv(to_origin)[:3, 3]

# obb_center_marker = trimesh.creation.icosphere(radius=0.005)
# obb_center_marker.visual.face_colors = [66, 135, 245, 255]  # 蓝色
# obb_center_marker.apply_translation(obb_center_world)

# # 6. 创建坐标轴
# axes = trimesh.creation.axis(origin_size=0.01)

# # 7. 创建场景并加入元素
# """
# Scene 是一个世界坐标系（World Coordinate System）
# 当你向 scene.add_geometry(...) 中添加任意几何体（比如 mesh、marker），你是在告诉 Trimesh：“把这个物体放到世界坐标系的哪个位置”。
# """
# scene = trimesh.Scene()
# scene.add_geometry(mesh, node_name='mesh')
# """
# 是说：“把这个球放在世界坐标系的原点 [0,0,0]”
# 并不是“跟随模型的原点”，它是一个绝对位置。
# """
# scene.add_geometry(origin_marker, node_name='origin_marker')              # 世界坐标系原点

# scene.add_geometry(obb_center_marker, node_name='obb_center_marker')      # OBB中心
# scene.add_geometry(axes, node_name='local_axes')

# # 8. 打印信息
# print("对齐后模型的 OBB 尺寸（LWH）：", extents)
# has_origin_vertex = np.any(np.all(np.isclose(mesh.vertices, [0, 0, 0]), axis=1))
# print("是否有顶点正好在原点？", has_origin_vertex)

# # 9. 显示
# scene.show()

# import trimesh
# import numpy as np

# # 加载原始模型
# mesh = trimesh.load('/home/ss/git/FoundationPose/demo_data/mustard0/mesh/textured_simple.obj')
# # mesh.show()
# # 获取 OBB 对齐变换矩阵和尺寸
# to_origin, extents = trimesh.bounds.oriented_bounds(mesh)

# # 创建对齐后的模型副本
# mesh_aligned = mesh.copy()
# mesh_aligned.apply_transform(to_origin)

# # 创建坐标轴表示 OBB 的主轴方向（把坐标轴放在原始 OBB 中心）
# obb_axes = trimesh.creation.axis(origin_size=0.03)
# obb_center = np.linalg.inv(to_origin)[:3, 3]  # OBB 的中心在原始世界坐标中的位置
# obb_axes.apply_translation(obb_center)       # 把坐标轴移动到 OBB 中心

# # 设置两种模型不同的透明度颜色以便区分
# # mesh.visual = mesh.visual.to_color()
# # mesh.visual.face_colors = [0, 255, 0, 100]       # 原始模型：绿色半透明

# mesh_aligned.visual = mesh_aligned.visual.to_color()
# mesh_aligned.visual.face_colors = [255, 0, 0, 200]  # 对齐模型：红色稍亮

# # 添加一个红色球体表示 OBB 中心位置
# center_marker = trimesh.creation.icosphere(radius=0.005)
# center_marker.visual.face_colors = [255, 0, 0, 255]
# center_marker.apply_translation(obb_center)

# # 构建场景并添加所有元素
# scene = trimesh.Scene()
# scene.add_geometry(mesh, node_name='original_mesh')
# scene.add_geometry(mesh_aligned, node_name='aligned_mesh')
# scene.add_geometry(obb_axes, node_name='obb_axes')
# scene.add_geometry(center_marker, node_name='obb_center_marker')

# # 显示场景
# scene.show()
# import trimesh
# import numpy as np

# # 加载原始模型
# mesh = trimesh.load('/home/ss/git/FoundationPose/demo_data/mustard0/mesh/textured_simple.obj')

# # 获取 OBB 对齐变换矩阵和尺寸
# to_origin, extents = trimesh.bounds.oriented_bounds(mesh)

# # 创建对齐后的模型副本
# mesh_aligned = mesh.copy()
# mesh_aligned.apply_transform(to_origin)

# # 创建坐标轴表示 OBB 的主轴方向（把坐标轴放在原始 OBB 中心）
# # obb_axes = trimesh.creation.axis(origin_size=0.03)
# # obb_center = np.linalg.inv(to_origin)[:3, 3]  # OBB 的中心在原始世界坐标中的位置
# # obb_axes.apply_translation(obb_center)       # 把坐标轴移动到 OBB 中心

# # 设置两种模型不同的透明度颜色以便区分
# # mesh.visual = mesh.visual.to_color()
# # mesh.visual.face_colors = [0, 255, 0, 100]       # 原始模型：绿色半透明

# # mesh_aligned.visual = mesh_aligned.visual.to_color()
# # mesh_aligned.visual.face_colors = [255, 0, 0, 200]  # 对齐模型：红色稍亮

# # 添加一个红色球体表示 OBB 中心位置
# # center_marker = trimesh.creation.icosphere(radius=0.005)
# # center_marker.visual.face_colors = [255, 0, 0, 255]
# # center_marker.apply_translation(obb_center)

# # 构建场景并添加所有元素
# scene = trimesh.Scene()
# scene.add_geometry(mesh, node_name='original_mesh')
# scene.add_geometry(mesh_aligned, node_name='aligned_mesh')
# # scene.add_geometry(obb_axes, node_name='obb_axes')
# # scene.add_geometry(center_marker, node_name='obb_center_marker')

# # 显示场景
# scene.show()

# import trimesh
# import numpy as np

# # 加载原始模型
# mesh = trimesh.load('/home/ss/git/FoundationPose/demo_data/mustard0/mesh/textured_simple.obj')

# # 获取 OBB 对齐变换矩阵和尺寸
# to_origin, extents = trimesh.bounds.oriented_bounds(mesh)

# # 创建对齐后的模型副本
# mesh_aligned = mesh.copy()
# mesh_aligned.apply_transform(to_origin)

# # 设置可视化颜色以区分
# mesh.visual = mesh.visual.to_color()
# mesh.visual.face_colors = [0, 255, 0, 100]  # 原始：绿色半透明
# mesh_aligned.visual = mesh_aligned.visual.to_color()
# mesh_aligned.visual.face_colors = [255, 0, 0, 180]  # 对齐后：红色

# # 创建场景并添加两个模型
# scene = trimesh.Scene()
# scene.add_geometry(mesh, node_name='original_mesh')
# scene.add_geometry(mesh_aligned, node_name='aligned_mesh')

# # 最后再显示！
# scene.show()
# import trimesh
# import numpy as np

# # 1. 加载 mesh 模型
# mesh = trimesh.load('/home/ss/git/FoundationPose/demo_data/mustard0/mesh/textured_simple.obj')

# # 2. 获取 OBB 对齐变换和尺寸
# to_origin, extents = trimesh.bounds.oriented_bounds(mesh)

# # 3. 复制对齐后的 mesh
# mesh_aligned = mesh.copy()
# mesh_aligned.apply_transform(to_origin)

# # 4. 获取 OBB 中心位置（在原始模型坐标系下的位置）
# obb_center = np.linalg.inv(to_origin)[:3, 3]

# # 5. 设置 mesh 可视化颜色
# mesh.visual = mesh.visual.to_color()
# mesh.visual.face_colors = [0, 255, 0, 100]        # 原始 mesh 绿色半透明
# mesh_aligned.visual = mesh_aligned.visual.to_color()
# mesh_aligned.visual.face_colors = [255, 0, 0, 180]  # 对齐后 mesh 红色稍亮

# # 6. 创建 OBB 坐标轴（放在 OBB 中心 + 方向与 OBB 主轴对齐）
# obb_axes = trimesh.creation.axis(origin_size=0.03)
# obb_axes.apply_transform(np.linalg.inv(to_origin))  # 把坐标轴从原点 → OBB 中心，方向 → OBB 主轴

# # 7. 创建 世界坐标轴（直接放在 Scene 原点）
# world_axes = trimesh.creation.axis(origin_size=0.03)
# # 不用 transform，默认就在 [0, 0, 0]

# # 8. 红色小球标记 OBB 中心位置
# center_marker = trimesh.creation.icosphere(radius=0.005)
# center_marker.visual.face_colors = [255, 0, 0, 255]
# center_marker.apply_translation(obb_center)

# # 9. 创建 OBB 辅助框
# obb_box = trimesh.creation.box(extents=extents)
# obb_box.apply_transform(np.linalg.inv(to_origin))  # 放回 mesh 原始坐标
# obb_box.visual.face_colors = [0, 0, 255, 50]  # 半透明蓝框

# # 10. 构建场景并添加所有元素
# scene = trimesh.Scene()
# scene.add_geometry(mesh, node_name='original_mesh')
# scene.add_geometry(mesh_aligned, node_name='aligned_mesh')
# scene.add_geometry(obb_box, node_name='obb_box')
# scene.add_geometry(obb_axes, node_name='obb_axes')        # ✅ OBB 坐标轴
# scene.add_geometry(world_axes, node_name='world_axes')    # ✅ 世界坐标轴
# scene.add_geometry(center_marker, node_name='obb_center')

# # 11. 显示
# scene.show()
# import trimesh
# import numpy as np

# # 1. 加载 mesh 模型
# mesh = trimesh.load('/home/ss/git/FoundationPose/demo_data/mustard0/mesh/textured_simple.obj')

# # 2. 获取 OBB 对齐变换和尺寸
# to_origin, extents = trimesh.bounds.oriented_bounds(mesh)

# # 3. 创建对齐后的 mesh 副本
# mesh_aligned = mesh.copy()
# mesh_aligned.apply_transform(to_origin)

# # 4. 获取 OBB 中心点（在原始坐标系中的位置）
# obb_center = np.linalg.inv(to_origin)[:3, 3]

# # 5. 设置 mesh 的颜色以便区分
# mesh.visual = mesh.visual.to_color()
# mesh.visual.face_colors = [0, 255, 0, 100]        # 原始 mesh：绿色半透明
# mesh_aligned.visual = mesh_aligned.visual.to_color()
# mesh_aligned.visual.face_colors = [255, 0, 0, 180]  # 对齐后 mesh：红色

# # 6. 创建世界坐标轴（Scene 原点，默认颜色：X红、Y绿、Z蓝）
# world_axes = trimesh.creation.axis(origin_size=0.03)

# # 7. 创建 OBB 坐标轴（颜色改为 X=橙，Y=紫，Z=青蓝）
# obb_axes = trimesh.creation.axis(origin_size=0.03)
# obb_axes_color = np.array([
#     [255, 165,   0, 255],  # X轴 橙色
#     [128,   0, 128, 255],  # Y轴 紫色
#     [  0, 255, 255, 255]   # Z轴 青蓝
# ])
# obb_axes.visual.face_colors[0:2] = obb_axes_color[0]  # X
# obb_axes.visual.face_colors[2:4] = obb_axes_color[1]  # Y
# obb_axes.visual.face_colors[4:6] = obb_axes_color[2]  # Z
# obb_axes.apply_transform(np.linalg.inv(to_origin))    # 放在 OBB 中心，并朝向主轴方向

# # 8. 红色小球标记 OBB 中心位置
# center_marker = trimesh.creation.icosphere(radius=0.005)
# center_marker.visual.face_colors = [255, 0, 0, 255]
# center_marker.apply_translation(obb_center)

# # 9. 创建 OBB 辅助框
# obb_box = trimesh.creation.box(extents=extents)
# obb_box.apply_transform(np.linalg.inv(to_origin))  # 放到原始 mesh 的 OBB 位置
# obb_box.visual.face_colors = [0, 0, 255, 50]  # 半透明蓝色

# # 10. 构建场景并添加所有几何体
# scene = trimesh.Scene()
# scene.add_geometry(mesh, node_name='original_mesh')
# scene.add_geometry(mesh_aligned, node_name='aligned_mesh')
# scene.add_geometry(world_axes, node_name='world_axes')     # 世界坐标轴
# scene.add_geometry(obb_axes, node_name='obb_axes')         # OBB 坐标轴
# scene.add_geometry(center_marker, node_name='obb_center')  # OBB 中心球
# scene.add_geometry(obb_box, node_name='obb_box')           # OBB 辅助框

# # 11. 显示场景
# scene.show()
# import trimesh
# import numpy as np

# def create_colored_axis(origin=np.zeros(3), directions=None, length=0.08, radius=0.002):
#     """
#     创建自定义颜色的坐标轴（X=橙, Y=紫, Z=青蓝），每个轴是单独的圆柱体。
#     """
#     if directions is None:
#         directions = np.eye(3)  # 每列是单位方向向量

#     colors = np.array([
#         [255, 165,   0, 255],  # X - 橙色
#         [128,   0, 128, 255],  # Y - 紫色
#         [  0, 255, 255, 255]   # Z - 青蓝
#     ])

#     axes = []
#     for i in range(3):
#         dir_vec = directions[:, i]
#         cyl = trimesh.creation.cylinder(radius=radius, height=length, sections=20)
#         cyl.apply_translation([0, 0, length / 2])  # 底部对齐原点
#         T_align = trimesh.geometry.align_vectors([0, 0, 1], dir_vec)
#         cyl.apply_transform(T_align)
#         cyl.apply_translation(origin)

#         # ✅ 正确设置每个面的颜色（修复颜色失效问题）
#         cyl.visual.face_colors = np.tile(colors[i], (len(cyl.faces), 1))
#         axes.append(cyl)

#     return axes

# # 1. 加载 mesh 模型
# mesh = trimesh.load('/home/ss/git/FoundationPose/demo_data/mustard0/mesh/textured_simple.obj')

# # 2. 获取 OBB 变换矩阵和尺寸
# to_origin, extents = trimesh.bounds.oriented_bounds(mesh)

# # 3. 创建对齐后的 mesh 副本
# mesh_aligned = mesh.copy()
# mesh_aligned.apply_transform(to_origin)

# # 4. 设置颜色
# mesh.visual = mesh.visual.to_color()
# mesh.visual.face_colors = [0, 255, 0, 100]         # 原始模型绿色透明
# mesh_aligned.visual = mesh_aligned.visual.to_color()
# mesh_aligned.visual.face_colors = [255, 0, 0, 180]  # 对齐后模型红色

# # 5. 获取 OBB 中心和方向矩阵（列向量）
# obb_center = np.linalg.inv(to_origin)[:3, 3]
# obb_rotation = np.linalg.inv(to_origin)[:3, :3]     # 3x3，列为主轴

# # 6. 创建 OBB 主轴坐标轴（橙紫青）
# obb_axes = create_colored_axis(origin=obb_center, directions=obb_rotation)

# # 7. 创建 Scene 世界坐标轴（默认红绿蓝）
# world_axes = trimesh.creation.axis(origin_size=0.03)

# # 8. OBB 中心标记（红球）
# center_marker = trimesh.creation.icosphere(radius=0.005)
# center_marker.visual.face_colors = [255, 0, 0, 255]
# center_marker.apply_translation(obb_center)

# # 9. OBB 包围盒（蓝色框）
# obb_box = trimesh.creation.box(extents=extents)
# obb_box.apply_transform(np.linalg.inv(to_origin))  # 放回原始坐标
# obb_box.visual.face_colors = [0, 0, 255, 50]

# # 10. 创建 Scene，加入所有几何体
# scene = trimesh.Scene()
# scene.add_geometry(mesh, node_name='original_mesh')
# scene.add_geometry(mesh_aligned, node_name='aligned_mesh')
# scene.add_geometry(obb_box, node_name='obb_box')
# scene.add_geometry(world_axes, node_name='world_axes')
# scene.add_geometry(center_marker, node_name='obb_center')

# # ✅ 添加修正颜色后的 OBB 三根主轴
# for i, axis in enumerate(obb_axes):
#     scene.add_geometry(axis, node_name=f'obb_axis_{i}')

# # 11. 显示
# scene.show()
import trimesh
import numpy as np

def create_colored_axis(origin=np.zeros(3), directions=None, length=0.08, radius=0.002):
    """
    创建颜色各异的自定义坐标轴。
    """
    if directions is None:
        directions = np.eye(3)

    colors = np.array([
        [255, 165,   0, 255],  # X - 橙色
        [128,   0, 128, 255],  # Y - 紫色
        [  0, 255, 255, 255]   # Z - 青蓝
    ])

    axes = []
    for i in range(3):
        dir_vec = directions[:, i]
        cyl = trimesh.creation.cylinder(radius=radius, height=length, sections=20)
        cyl.apply_translation([0, 0, length / 2])
        T_align = trimesh.geometry.align_vectors([0, 0, 1], dir_vec)
        cyl.apply_transform(T_align)
        cyl.apply_translation(origin)
        cyl.visual.face_colors = np.tile(colors[i], (len(cyl.faces), 1))
        axes.append(cyl)

    return axes

# 1. 加载模型
mesh = trimesh.load('/home/ss/git/FoundationPose/demo_data/mustard0/mesh/textured_simple.obj')

# 2. 获取 OBB 信息
to_origin, extents = trimesh.bounds.oriented_bounds(mesh)

# 3. 复制对齐模型
mesh_aligned = mesh.copy()
mesh_aligned.apply_transform(to_origin)

# 4. 设置颜色
mesh.visual = mesh.visual.to_color()
mesh.visual.face_colors = [0, 255, 0, 100]
mesh_aligned.visual.face_colors = [255, 0, 0, 180]

# 5. OBB 中心 & 主轴方向
obb_center = np.linalg.inv(to_origin)[:3, 3]
obb_rotation = np.linalg.inv(to_origin)[:3, :3]

# 6. 创建 OBB 坐标轴（橙紫青）
obb_axes = create_colored_axis(origin=obb_center, directions=obb_rotation)

# 7. 世界坐标轴（红绿蓝）
world_axes = trimesh.creation.axis(origin_size=0.03)

# 8. OBB 中心红球
center_marker = trimesh.creation.icosphere(radius=0.005)
center_marker.visual.face_colors = [255, 0, 0, 255]
center_marker.apply_translation(obb_center)

# 9. OBB 边界框
obb_box = trimesh.creation.box(extents=extents)
obb_box.apply_transform(np.linalg.inv(to_origin))
obb_box.visual.face_colors = [0, 0, 255, 50]

# 10. 计算边界盒两个角点（局部 → 世界）
min_corner = -extents / 2
max_corner =  extents / 2
min_corner_world = trimesh.transform_points([min_corner], np.linalg.inv(to_origin))[0]
max_corner_world = trimesh.transform_points([max_corner], np.linalg.inv(to_origin))[0]

# 11. 创建球体标记最小/最大点
min_marker = trimesh.creation.icosphere(radius=0.004)
min_marker.visual.face_colors = [0, 0, 255, 255]     # 蓝色
min_marker.apply_translation(min_corner_world)

max_marker = trimesh.creation.icosphere(radius=0.004)
max_marker.visual.face_colors = [255, 255, 0, 255]   # 黄色
max_marker.apply_translation(max_corner_world)

# 12. 可选：连接线（对角线）
line = trimesh.load_path(np.array([min_corner_world, max_corner_world]))
line.colors = np.array([[255, 255, 255, 255]])  # 白色线

# 13. 构建场景
scene = trimesh.Scene()
scene.add_geometry(mesh, node_name='original_mesh')
scene.add_geometry(mesh_aligned, node_name='aligned_mesh')
scene.add_geometry(world_axes, node_name='world_axes')
scene.add_geometry(obb_box, node_name='obb_box')
scene.add_geometry(center_marker, node_name='obb_center')
scene.add_geometry(min_marker, node_name='obb_min')
scene.add_geometry(max_marker, node_name='obb_max')
scene.add_geometry(line, node_name='obb_diagonal_line')

for i, axis in enumerate(obb_axes):
    scene.add_geometry(axis, node_name=f'obb_axis_{i}')

# 14. 显示
scene.show()
