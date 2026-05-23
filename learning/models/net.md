# 结构图

## score_net

```te
(A1,B1), (A2,B2), ..., (A_L, B_L)    ← B*L 张图像对
    │
  CNN 特征提取
    ↓
  拼接 A+B → (B*L, 256, H, W)
    ↓
  编码器 AB → 512 通道特征图
    ↓
  展平为序列 + 位置编码
    ↓
  self-attention（每对内）
    ↓
  mean pooling → (B*L, C)
    ↓
  reshape → (B, L, C)
    ↓
  cross-attention（每个样本的 L 对）
    ↓
  Linear → 每对得分 (B, L)
```