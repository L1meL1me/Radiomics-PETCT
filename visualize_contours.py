import os
import SimpleITK as sitk
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D  # 🌟 代理图例工具
import random

def main():
    # 1. 路径定义
    raw_images_dir = "/mnt/synology/ruihao.li/nnUNet_raw/Dataset004_CTPET/imagesTr"
    raw_labels_dir = "/mnt/synology/ruihao.li/nnUNet_raw/Dataset004_CTPET/labelsTr"
    predict_labels_dir = "/mnt/synology/ruihao.li/nnUNet_results/Dataset004_CTPET/nnUNetTrainer_500epochs__nnUNetPlans__2d/fold_0/validation"
    
    output_dir = "/mnt/synology/ruihao.li/ctpet_contours_visualizations"
    os.makedirs(output_dir, exist_ok=True)
    
    # 2. 自动从验证集里获取所有病例
    valid_cases = [f.replace(".nii.gz", "") for f in os.listdir(predict_labels_dir) if f.endswith(".nii.gz")]
    
    # 🌟 核心修改：一次性随机抽取 10 个不重复的病例
    num_samples = min(10, len(valid_cases))
    if num_samples > 0:
        selected_cases = random.sample(valid_cases, num_samples)
        print(f"🎯 成功从验证集中随机抽取 {num_samples} 个病例进行批量可视化...")
    else:
        print("找不到任何 3D 预测结果。")
        return

    # 🌟 核心修改：使用循环开始批量处理
    for idx, case_id in enumerate(selected_cases, start=1):
        print(f"[{idx}/{num_samples}] 正在读取并绘制轮廓线对比图: {case_id}")
        
        ct_path = os.path.join(raw_images_dir, f"{case_id}_0000.nii.gz")  # CT
        pet_path = os.path.join(raw_images_dir, f"{case_id}_0001.nii.gz") # PET
        lbl_path = os.path.join(raw_labels_dir, f"{case_id}.nii.gz")       # GT Label
        pred_path = os.path.join(predict_labels_dir, f"{case_id}.nii.gz")  # Pred
        
        # 3. 读取 3D 数据并转为 numpy
        ct_volume = sitk.ReadImage(ct_path)
        pet_volume = sitk.ReadImage(pet_path)
        lbl_volume = sitk.ReadImage(lbl_path)
        pred_volume = sitk.ReadImage(pred_path)
        
        ct_arr = sitk.GetArrayFromImage(ct_volume)
        pet_arr = sitk.GetArrayFromImage(pet_volume)
        lbl_arr = sitk.GetArrayFromImage(lbl_volume)
        pred_arr = sitk.GetArrayFromImage(pred_volume)
        
        # 4. 定位包含病灶的 2D 切片层
        z_indices = np.where((pred_arr == 1) | (lbl_arr == 1))[0]
        if len(z_indices) > 0:
            # 挑选病灶正中间的那一层切片，最具代表性
            z_idx = z_indices[len(z_indices) // 2]
        else:
            z_idx = ct_arr.shape[0] // 2
            print(f"   ⚪️ 病例 {case_id} 未检测到任何病灶，默认选择中间第 {z_idx} 层。")
            
        ct_slice = ct_arr[z_idx, :, :]
        pet_slice = pet_arr[z_idx, :, :]
        lbl_slice = lbl_arr[z_idx, :, :]
        pred_slice = pred_arr[z_idx, :, :]
        
        # ✨ 优化：加入标准纵隔/软组织窗宽窗位调整 (WW=400, WL=40 -> 范围 -160 到 240)
        ct_slice = np.clip(ct_slice, -160, 240)
        
        # 5. 绘制并排双背景对比图
        fig, axes = plt.subplots(1, 2, figsize=(16, 8), facecolor='#f5f5f5')
        
        # A. 左图：解剖 CT 为底图，绘制轮廓线
        # 使用 origin='lower' 防止人体结构上下倒置
        axes[0].imshow(ct_slice, cmap='gray', origin='lower')
        
        # 绘制 Ground Truth 轮廓线 (亮绿色实线)
        if np.sum(lbl_slice) > 0:
            axes[0].contour(lbl_slice, levels=[0.5], colors=['#00FF00'], linewidths=[2], origin='lower')
            
        # 绘制 U-Net Predicted 轮廓线 (红色虚线)
        if np.sum(pred_slice) > 0:
            axes[0].contour(pred_slice, levels=[0.5], colors=['#FF0000'], linewidths=[2], linestyles='dashed', origin='lower')
            
        axes[0].set_title(f"Anatomical CT Background (Slice {z_idx})", fontsize=14, fontweight='bold', pad=10)
        axes[0].axis('off')
        
        # 🌟 代理图例（CT图）
        legend_elements_ct = [
            Line2D([0], [0], color='#00FF00', lw=2, label='Ground Truth (Doctor)'),
            Line2D([0], [0], color='#FF0000', lw=2, linestyle='--', label='U-Net Predicted')
        ]
        axes[0].legend(handles=legend_elements_ct, loc='upper right', frameon=True, facecolor='white', framealpha=0.9, fontsize=10)
        
        # B. 右图：代谢 PET 为底图，绘制轮廓线
        axes[1].imshow(pet_slice, cmap='hot', origin='lower')
        
        # 绘制 Ground Truth 轮廓线 (亮绿色实线)
        if np.sum(lbl_slice) > 0:
            axes[1].contour(lbl_slice, levels=[0.5], colors=['#00FF00'], linewidths=[1.5], origin='lower')
            
        # 绘制 U-Net Predicted 轮廓线 (亮蓝色 'cyan' 虚线)
        if np.sum(pred_slice) > 0:
            axes[1].contour(pred_slice, levels=[0.5], colors=['#00FFFF'], linewidths=[1.5], linestyles='dashed', origin='lower')
            
        axes[1].set_title(f"Metabolic PET Background (SUV, Slice {z_idx})", fontsize=14, fontweight='bold', pad=10)
        axes[1].axis('off')
        
        # 🌟 代理图例（PET图）
        legend_elements_pet = [
            Line2D([0], [0], color='#00FF00', lw=1.5, label='Ground Truth (Doctor)'),
            Line2D([0], [0], color='#00FFFF', lw=1.5, linestyle='--', label='U-Net Predicted')
        ]
        axes[1].legend(handles=legend_elements_pet, loc='upper right', frameon=True, facecolor='white', framealpha=0.9, fontsize=10)
        
        plt.suptitle(f"Multi-Modality Segmentation Analysis: Case {case_id}", fontsize=16, fontweight='bold', y=0.95)
        
        # 6. 保存单张图（文件名动态包含 case_id）
        output_name = f"{case_id}_contour_slice_{z_idx}.png"
        output_path = os.path.join(output_dir, output_name)
        plt.savefig(output_path, bbox_inches='tight', dpi=200, facecolor=fig.get_facecolor())
        plt.close(fig)
        
    print(f"\n🎉 10个随机病例的学术级对比图已全部成功存入文件夹！")
    print(f"📂 批量图片存放目录: {output_dir}")

if __name__ == "__main__":
    main()