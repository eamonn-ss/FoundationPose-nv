import cv2
import numpy as np

# 创建一个黑色画布
canvas = np.zeros((400, 400, 3), dtype=np.uint8)

# 定义一个三角形轮廓
contour = np.array([[100, 100], [300, 100], [200, 300]], dtype=np.int32)

# 绘制轮廓线
cv2.polylines(canvas, [contour], isClosed=True, color=(255, 255, 255), thickness=2)

# 鼠标点击事件处理函数
def mouse_callback(event, x, y, flags, param):
    global canvas  # 使用全局canvas变量
    if event == cv2.EVENT_LBUTTONDOWN:
        # 克隆原始图像，以便每次点击重新绘制
        temp_img = canvas.copy()

        # 判断点与多边形关系
        dist = cv2.pointPolygonTest(contour, (x, y), False)

        # 根据关系选择颜色
        if dist > 0:
            color = (0, 255, 0)      # 内部：绿色
        elif dist == 0:
            color = (0, 255, 255)    # 边界：黄色
        else:
            color = (0, 0, 255)      # 外部：红色

        # 画出点击点
        cv2.circle(temp_img, (x, y), 5, color, -1)
        cv2.imshow("Polygon Test", temp_img)

# 显示窗口并设置鼠标回调
cv2.imshow("Polygon Test", canvas)
cv2.setMouseCallback("Polygon Test", mouse_callback)

cv2.waitKey(0)
cv2.destroyAllWindows()
