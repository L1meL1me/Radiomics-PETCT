import os
import SimpleITK as sitk
import numpy as np
import matplotlib.pyplot as plt
import random

def main():
    # 1. 定义相关的 3D NIfTI 路径 (Dataset003 终极版)
    raw_images_dir = "/mnt/synology/ruihao.li/nnUNet_raw/Dataset003_MyCT/imagesTr"
    predict_labels_dir = "/mnt/synology/ruihao.li/nnUNet_results/Dataset003_MyCT/nnUNetTrainer__nnUNetPlans__2d/fold_0/validation"
    
    # 2. 自动从 validation 目录下抽一个存在的 NIfTI 3D 预测文件
    valid_cases = [f.replace(".nii.gz", "") for f in os.listdir(predict_labels_dir) if f.endswith(".nii.gz")]
    if len(valid_cases) > 0:
        case_id = random.choice(valid_cases)  # 自动
        img_path = os.path.join(raw_images_dir, f"{case_id}_0000.nii.gz")
        pred_path = os.path.join(predict_labels_dir, f"{case_id}.nii.gz")
    else:
        print("找不到任何 3D NIfTI 预测结果，请确认路径是否正确。")
        return

    print(f"正在读取 3D 图像与预测卷: {case_id}")
    
    # 3. 使用 SimpleITK 读取 3D 图像卷与 3D 预测卷
    img_volume = sitk.ReadImage(img_path)
    pred_volume = sitk.ReadImage(pred_path)
    
    # 转换为 numpy 数组 (Shape 顺序为: [Z轴层数, Y轴高, X轴宽])
    img_arr = sitk.GetArrayFromImage(img_volume)
    pred_arr = sitk.GetArrayFromImage(pred_volume)
    
    print(f" -> 图像卷维度: {img_arr.shape} | 预测卷维度: {pred_arr.shape}")
    
    # 4. 自动寻找一个包含病灶 (预测值等于 1) 的 2D 切片层进行可视化
    z_indices = np.where(pred_arr == 1)[0]
    
    if len(z_indices) > 0:
        # 自动取所有包含病灶的切片里，最中间的那一层
        z_idx = z_indices[len(z_indices) // 2]
        print(f" 🟢 检测到病灶！自动定位到包含病灶的第 {z_idx} 层切片进行可视化。")
    else:
        # 如果这例患者确实全图没有病灶，默认取中间物理切片
        z_idx = img_arr.shape[0] // 2
        print(f" ⚪️ 该病例未检测到任何病灶，默认选择中间第 {z_idx} 层切片。")
        
    img_slice = img_arr[z_idx, :, :]
    pred_slice = pred_arr[z_idx, :, :]
    
    # 5. 绘制 3D-to-2D 对比图
    plt.figure(figsize=(12, 6))
    
    # 左图：原始 3D CT 切片
    plt.subplot(1, 2, 1)
    plt.imshow(img_slice, cmap='gray')
    plt.title(f"Original CT (Slice {z_idx})")
    plt.axis('off')
    
    # 右图：预测分割结果 (0背景为蓝色，1病灶显示为红色)
    plt.subplot(1, 2, 2)
    plt.imshow(pred_slice, cmap='jet', vmin=0, vmax=1)
    plt.title("U-Net Predicted Lesion")
    plt.axis('off')
    
    # 保存结果
    output_png = "my_ct_result_1000.png"
    plt.savefig(output_png, bbox_inches='tight', dpi=150)
    print(f"\n3D-to-2D 对比图已成功保存为: {output_png}！您可以在 VS Code 左侧列表里双击打开查看。")

if __name__ == "__main__":
    main()