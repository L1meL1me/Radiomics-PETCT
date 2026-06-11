import os
import scipy.io as sio
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

def main():
    # 1. 定义相关的路径
    raw_images_dir = "/mnt/synology/ruihao.li/nnUNet_raw/Dataset002_RetinaOCT/imagesTr"
    predict_labels_dir = "/mnt/synology/ruihao.li/nnUNet_results/Dataset002_RetinaOCT/nnUNetTrainer__nnUNetPlans__2d/fold_0/validation"
    
    # 2. 我们挑选一个具体的测试病例（这里以 AMD Subject 1085 slice62 为例，您也可以换成 validation 目录下存在的任何其他病例名）
    case_id = "AMD_Subject_1085_slice62"
    
    img_path = os.path.join(raw_images_dir, f"{case_id}_0000.png")
    pred_path = os.path.join(predict_labels_dir, f"{case_id}.png")
    
    # 检查文件是否存在
    if not os.path.exists(img_path) or not os.path.exists(pred_path):
        # 如果刚才选的病例不巧没在这个折的验证集里，我们自动从 validation 目录下抽一个存在的
        valid_cases = [f.replace(".png", "") for f in os.listdir(predict_labels_dir) if f.endswith(".png")]
        if len(valid_cases) > 0:
            case_id = valid_cases[0]  # 自动拿第一个
            img_path = os.path.join(raw_images_dir, f"{case_id}_0000.png")
            pred_path = os.path.join(predict_labels_dir, f"{case_id}.png")
        else:
            print("找不到任何预测结果，请检查路径是否正确。")
            return

    print(f"正在可视化病例: {case_id}")
    
    # 3. 读取原始图像和预测的 Mask
    img = np.array(Image.open(img_path))
    pred = np.array(Image.open(pred_path)) # 值为 0, 1, 2
    
    # 4. 绘图对比
    plt.figure(figsize=(12, 6))
    
    # 左图：原始 OCT
    plt.subplot(1, 2, 1)
    plt.imshow(img, cmap='gray')
    plt.title("Original OCT B-scan")
    plt.axis('off')
    
    # 右图：模型预测的图层分割结果（背景为黑色，内层为浅绿，外层为深红色）
    plt.subplot(1, 2, 2)
    plt.imshow(pred, cmap='jet', vmin=0, vmax=2)
    plt.title("U-Net Predicted Segmentation")
    plt.axis('off')
    
    # 保存结果
    output_png = "my_unet_result.png"
    plt.savefig(output_png, bbox_inches='tight', dpi=150)
    print(f"\n对比图已保存为: {output_png}！您可以在 VS Code 左侧列表里双击打开查看。")

if __name__ == "__main__":
    main()