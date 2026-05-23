# trimesh 是一个 Python 库，专门用于处理三维网格（例如 .obj、.stl、.ply 等格式的文件）。它提供了一些方便的工具，可以用来加载、分析、修改、渲染和保存三维模型。
"""
加载与保存三维模型：

可以读取常见的三维模型文件格式，如 .obj、.stl、.ply 等。
支持将三维网格模型保存为不同格式。
几何处理：

提供网格的几何分析功能，如计算边界框、计算表面积、体积等。
可以对三维网格进行变换（例如平移、旋转、缩放等）。
网格操作：

支持各种网格操作，如合并网格、分割网格、裁剪网格、网格简化等。
提供网格的法向量计算、点云到网格的转换、三维网格的重建等操作。
碰撞检测：

提供简单的碰撞检测功能，可以检测两个网格是否相交或碰撞。
可视化与渲染：

支持三维模型的可视化，可以将模型渲染并显示在窗口中。
可以通过 trimesh.Scene() 创建场景，并渲染多个网格的组合。
物理计算：

提供物理相关计算，如质心、质量、惯性矩等。

extents和 mesh 顶点单位一致（一般是米、毫米、厘米、或无单位的像素，取决于你模型来源）
# """
# import trimesh
# import numpy as np
# # 加载一个3D网格文件
# # mesh = trimesh.load('path_to_mesh.obj')
# mesh = trimesh.load('/home/ss/git/FoundationPose/demo_data/mustard0/mesh/textured_simple.obj')
# # 显示网格的基本信息
# """
# vertices.shape=(10983, 3)：

# 这个属性表示网格模型的顶点数据。这些顶点构成了网格的几何结构
# 10983 表示该网格有 10,983 个顶点。
# 3 表示每个顶点包含 3 个值，分别对应于顶点的 3D 坐标（x, y, z）。
# faces.shape=(15728, 3)：

# 这个属性表示网格的面数据。
# 15728 表示该网格有 15,728 个三角形面（每个面由 3 个顶点构成）。
# 每个面由 3 个顶点索引定义，通常是通过数组中索引的方式连接到相应的顶点。
# name='textured_simple.obj'：

# 这部分指定了该网格模型的名称，表示加载的文件是 textured_simple.obj。
# """
# print(mesh)
# # 用于判断一个三维网格（mesh）是否是“封闭”的属性或方法
# """
# 如果返回 True：说明这个网格是 封闭的（即每条边都恰好被两个面共享），这意味着它可以用于计算体积、进行布尔运算、3D 打印等操作。

# 如果返回 False：说明网格存在“洞”或非流形部分，无法正确表示一个封闭的三维物体。
# """
# print(mesh.is_watertight)
# print("Euler Number:", mesh.euler_number)

# mesh.show()
# # 获取网格的边界框
# bbox = mesh.bounding_box
# # print("Bounding Box:", bbox)
# # print(dir(bbox)) # dir() 函数可以列出对象的所有属性和方法。
# """
# trimesh.bounds.oriented_bounds(mesh)：

# 该函数计算网格（mesh）的定向边界框，并返回两个值：
# to_origin：是一个 4x4 的变换矩阵（Transformation Matrix），将网格从其当前坐标系变换到以边界框为中心的坐标系。
# extents：是一个包含边界框的三个维度（宽度、深度和高度）的数组，表示边界框的大小。
# to_origin：

# to_origin 是一个 4x4 的 仿射变换矩阵，它将网格从原始坐标系变换到新的坐标系（即使得定向边界框的中心对齐到原点）。可以通过这个矩阵将网格变换到定向边界框的坐标系中，从而简化后续的计算（如碰撞检测、物体定位等）。
# extents：

# extents 是一个包含 3 个元素的数组，表示定向边界框的 尺寸，即边界框在 X、Y 和 Z 轴上的长度。这些值可以帮助你了解物体的大小范围。
# """
# to_origin, extents = trimesh.bounds.oriented_bounds(mesh)

# bbox = np.stack([-extents/2, extents/2], axis=0).reshape(2,3)


# # 获取网格的顶点坐标
# model_pts = mesh.vertices
# print("Model points (vertices):")
# print(model_pts)

# # 获取网格的顶点法向量
# model_normals = mesh.vertex_normals
# print("Model normals:")
# print(model_normals)

# # 可视化网格
# mesh.show()

# # 保存网格为其他格式
# mesh.export('output_mesh.ply')
# import trimesh
# import numpy as np

# # 加载模型
# mesh = trimesh.load("/home/ss/git/FoundationPose/demo_data/mustard0/mesh/textured_simple.obj")

# # 计算有向包围盒
# to_origin, extents = trimesh.bounds.oriented_bounds(mesh)
# print(to_origin)
# print(extents)
# # 创建一个 centered 的 box（单位方向）
# box = trimesh.creation.box(extents=extents)

# # 把 box 从原点变换回 OBB 的位置（逆矩阵）
# obb_transform = np.linalg.inv(to_origin)
# box.apply_transform(obb_transform)

# # 联合显示
# scene = trimesh.Scene([mesh, box])
# scene.show()
"""
AABB 是总是“横平竖直”的：即使你的模型是斜的，它也只能用水平/垂直的盒子去包住，会浪费很多空间。
OBB 会顺着物体的方向去旋转自己，使得体积最小、边贴得更紧。
OBB 是能顺着物体方向旋转的“智能”盒子，比传统固定方向的 AABB 更贴合模型实际形状，是很多 3D 应用中的高阶几何工具。

"""
# import trimesh
# import numpy as np

# # 加载模型
# mesh = trimesh.load("/home/ss/git/FoundationPose/demo_data/mustard0/mesh/textured_simple.obj")  # 可替换为 .ply、.stl 等

# # 获取 OBB（有向包围盒），计算一个网格对象 mesh 的 最小有向包围盒（Oriented Bounding Box，OBB） 的函数。
# """
# to_origin（4×4 仿射变换矩阵）
# 这是一个表示坐标变换的矩阵，意思是：

# 把 OBB 中心点变换到原点，并对齐坐标轴。

# 这个矩阵是从 OBB 的坐标系 → 世界坐标系 的 逆变换。

# 你也可以把它理解为：

# OBB 的位置 + 方向 + 尺寸信息的压缩表示；

# 如果你创建一个以 (0, 0, 0) 为中心、对齐坐标轴的 box，只要把它用 inv(to_origin) 变换回去，就能完美包住原始 mesh。
# """
# to_origin, extents = trimesh.bounds.oriented_bounds(mesh)

# # 创建一个 box，其中心在原点，边长为 extents
# obb_box = trimesh.creation.box(extents=extents)

# # 将 box 应用逆变换，放回模型实际位置
# obb_transform = np.linalg.inv(to_origin)
# obb_box.apply_transform(obb_transform)

# # 设置 OBB 外观（可选：颜色/透明度）
# obb_box.visual.face_colors = [255, 0, 0, 80]  # 红色 + 透明（RGBA）

# # 创建场景并添加 mesh 和 obb
# scene = trimesh.Scene()
# scene.add_geometry(mesh)
# scene.add_geometry(obb_box)

# # 显示
# scene.show()

# import trimesh
# import numpy as np

# # 加载 mesh
# mesh = trimesh.load("/home/ss/git/FoundationPose/demo_data/mustard0/mesh/textured_simple.obj")

# # 获取 OBB 的变换矩阵和尺寸
# to_origin, extents = trimesh.bounds.oriented_bounds(mesh)

# # 在原点构建一个 box（单位方向）
# box = trimesh.creation.box(extents=extents)
# print(box)
# # 应用逆矩阵，放到 OBB 的实际位置
# obb_transform = np.linalg.inv(to_origin)
# box.apply_transform(obb_transform)

# # 获取 box 的 12 条边（每条边两个点）
# edges = box.edges_unique
# vertices = box.vertices

# # 构造线段：每条边为一个 Path3D 对象
# lines = []
# for edge in edges:
#     line = trimesh.load_path(vertices[edge])
#     lines.append(line)

# # 创建场景
# # scene = trimesh.Scene([mesh] + lines)
# scene = trimesh.Scene(lines)
# scene.show()
import trimesh
import numpy as np

# 加载模型
mesh = trimesh.load("/home/ss/git/FoundationPose/demo_data/mustard0/mesh/textured_simple.obj")
print(f"mesh:{mesh.bounds}")
# 获取 OBB 变换和尺寸
to_origin, extents = trimesh.bounds.oriented_bounds(mesh)
print(extents)
# obb_transform = np.linalg.inv(to_origin)

# 获取 OBB 中心点（就是 to_origin 的平移部分的反方向）
obb_center = -to_origin[:3, 3]

# 创建 OBB 包围盒
box = trimesh.creation.box(extents=extents)
# box.apply_transform(obb_transform)
box.visual.face_colors = [255, 0, 0, 40]  # 红色透明

# 可视化中心点（一个小球）
center_sphere = trimesh.creation.icosphere(radius=0.01)
center_sphere.apply_translation(obb_center)
center_sphere.visual.face_colors = [0, 0, 255, 255]  # 蓝色小球

# 可视化 OBB 自身的坐标系（X红 Y绿 Z蓝）
def create_axis_lines(origin, axes, length=0.1):
    lines = []
    colors = [[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]]  # RGB
    for i in range(3):
        line = trimesh.load_path(np.array([
            origin,
            origin + axes[:, i] * length
        ]))
        line.colors = np.tile(colors[i], (len(line.entities), 1))
        lines.append(line)
    return lines

# OBB 坐标轴方向是 obb_transform 的前三列
# axes = obb_transform[:3, :3]
# axis_lines = create_axis_lines(obb_center, axes)

# 构建场景
# scene = trimesh.Scene([mesh, box, center_sphere] + axis_lines)
# 添加世界坐标轴（以世界原点为起点，方向固定）
# world_origin = np.array([0, 0, 0])
# world_axes = create_axis_lines(world_origin, np.eye(3), length=0.1)
# 世界坐标轴的起点
custom_world_origin = np.array([0.0, 0.0, 0.0])  # 👉 你可以改成任何值

# 自定义颜色（灰色系）
world_axis_colors = [
    [100, 100, 100, 255],  # X - 深灰
    [150, 150, 150, 255],  # Y - 中灰
    [200, 200, 200, 255],  # Z - 浅灰
]

# 使用 create_axis_lines 自定义颜色
def create_axis_lines(origin, axes, length=0.1, colors=None):
    lines = []
    default_colors = [[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]]  # RGB
    for i in range(3):
        line = trimesh.load_path(np.array([
            origin,
            origin + axes[:, i] * length
        ]))
        # 用传入颜色，否则用默认RGB
        color = colors[i] if colors is not None else default_colors[i]
        line.colors = np.tile(color, (len(line.entities), 1))
        lines.append(line)
    return lines

# 生成世界坐标轴（颜色+原点都改了）
world_axes = create_axis_lines(custom_world_origin, np.eye(3), length=0.1, colors=world_axis_colors)


# def create_center_lines(center, axes, extents):
#     lines = []
#     colors = [[28, 28, 28, 255], [28, 28, 28, 255], [28, 28, 28, 255]]  # RGB
#     for i in range(3):
#         direction = axes[:, i]
#         length = extents[i]
#         start = center - direction * length / 2
#         end = center + direction * length / 2
#         line = trimesh.load_path(np.array([start, end]))
#         line.colors = np.tile(colors[i], (len(line.entities), 1))
#         lines.append(line)
#     return lines
def create_geometry_center_lines(center, axes, extents):
    """
    Create 3 center lines along the OBB's length, width, and height,
    passing through the OBB center and extending to each end along the OBB axes.
    """
    lines = []
    colors = [[28, 28, 28, 255],  # X方向（长度）
              [28, 28, 28, 255],  # Y方向（宽度）
              [28, 28, 28, 255]]  # Z方向（高度）

    for i in range(3):
        direction = axes[:, i]                     # OBB 某方向单位向量
        length = extents[i]                        # 对应方向长度
        start = center - direction * length / 2
        end = center + direction * length / 2

        line = trimesh.load_path(np.array([start, end]))
        line.colors = np.tile(colors[i], (len(line.entities), 1))
        lines.append(line)

    return lines
# 构造 OBB 中心轴线（穿过盒子的 X/Y/Z）
# obb_center_lines = create_center_lines(obb_center, obb_transform[:3, :3], extents)
# obb_center_lines = create_geometry_center_lines(obb_center, obb_transform[:3, :3], extents)
scene = trimesh.Scene([mesh, box, center_sphere] )
scene.show()
