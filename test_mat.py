import scipy.io as sio
import numpy as np
import matplotlib.pyplot as plt

# 1. 读取数据
mat_path = "/mnt/synology/ruihao.li/AMD/Farsiu_Ophthalmology_2013_AMD_Subject_1008.mat"
data = sio.loadmat(mat_path)

images = data['images']          # (512, 1000, 100)
layerMaps = data['layerMaps']    # (100, 1000, 3)

# 2. 我们选取标注最完整的切片 45 进行测试
z = 45
print(f"正在读取切片 {z}，并对 NaN 边缘进行自动插值补全...")

img = images[:, :, z]            # 2D 图像 (512, 1000)
boundaries = layerMaps[z, :, :]  # 3条分界线 (1000, 3)

# 3. 对 3 条边界分别进行插值补全
boundaries_interp = np.zeros_like(boundaries)
for i in range(3):
    line = boundaries[:, i]
    # 找到所有非 NaN（医生标了）的列索引及对应的 Y 轴坐标
    valid_idx = np.where(~np.isnan(line))[0]
    valid_vals = line[valid_idx]
    
    # 线性插值补全整整 1000 列
    x_all = np.arange(1000)
    boundaries_interp[:, i] = np.interp(x_all, valid_idx, valid_vals)

# 4. 根据插值后的边界生成 Mask
mask = np.zeros_like(img, dtype=np.uint8)
for x in range(1000):
    # 四舍五入，并确保坐标不超出图像高度边界 [0, 511]
    y0 = max(0, min(511, int(round(boundaries_interp[x, 0]))))  # ILM
    y1 = max(0, min(511, int(round(boundaries_interp[x, 1]))))  # IS/OS
    y2 = max(0, min(511, int(round(boundaries_interp[x, 2]))))  # RPE
    
    # 标签 1：内层视网膜
    mask[y0:y1, x] = 1
    # 标签 2：外层视网膜
    mask[y1:y2, x] = 2

# 5. 绘图保存对比
plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.imshow(img, cmap='gray')
plt.title(f"Original OCT (Slice {z})")

plt.subplot(1, 2, 2)
plt.imshow(mask, cmap='jet', vmin=0, vmax=2)
plt.title("Interpolated Mask (1: Inner, 2: Outer)")

plt.savefig("check_mask.png")
print("测试图片 check_mask.png 已生成")