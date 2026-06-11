import os
import json
import scipy.io as sio
import numpy as np
from PIL import Image

def interpolate_boundaries(boundaries):
    """一维线性插值，自动画满 1000 像素宽度的 3 条边界线"""
    boundaries_interp = np.zeros_like(boundaries)
    for i in range(3):
        line = boundaries[:, i]
        valid_idx = np.where(~np.isnan(line))[0]
        valid_vals = line[valid_idx]
        
        # 线性插值
        x_all = np.arange(1000)
        boundaries_interp[:, i] = np.interp(x_all, valid_idx, valid_vals)
    return boundaries_interp

def main():
    # 1. 定义输入路径和 nnU-Net raw 根目录
    input_base_dir = "/mnt/synology/ruihao.li/KLEIN"
    
    # 优先从环境变量获取 nnUNet_raw 路径，获取失败则使用默认路径
    nnunet_raw_path = os.environ.get('nnUNet_raw')
    if not nnunet_raw_path:
        nnunet_raw_path = "/mnt/synology/ruihao.li/nnUNet_raw"
        
    dataset_name = "Dataset002_RetinaOCT"
    
    # 定义输出的目标 imagesTr 和 labelsTr 目录
    images_tr_dir = os.path.join(nnunet_raw_path, dataset_name, "imagesTr")
    labels_tr_dir = os.path.join(nnunet_raw_path, dataset_name, "labelsTr")
    
    os.makedirs(images_tr_dir, exist_ok=True)
    os.makedirs(labels_tr_dir, exist_ok=True)
    
    print(f"数据输出目标路径:\n - 图像: {images_tr_dir}\n - 标签: {labels_tr_dir}\n")

    # 2. 遍历输入文件夹 (只处理 AMD 和 Control 两个主要文件夹)
    categories = ["AMD", "Control"]
    total_extracted_slices = 0
    
    for cat in categories:
        cat_dir = os.path.join(input_base_dir, cat)
        if not os.path.exists(cat_dir):
            print(f"警告：找不到文件夹 {cat_dir}，跳过。")
            continue
            
        print(f"正在处理文件夹: {cat}...")
        
        # 寻找目录下所有的 .mat 文件
        mat_files = [f for f in os.listdir(cat_dir) if f.endswith('.mat')]
        
        for mat_file in mat_files:
            mat_path = os.path.join(cat_dir, mat_file)
            
            # 从文件名解析出患者唯一的 ID（如 AMD_Subject_1008）
            # 示例文件名: Farsiu_Ophthalmology_2013_AMD_Subject_1008.mat
            subject_id = mat_file.replace("Farsiu_Ophthalmology_2013_", "").replace(".mat", "")
            
            # 读取 .mat 数据
            try:
                data = sio.loadmat(mat_path)
            except Exception as e:
                print(f"读取文件失败: {mat_path}, 错误: {e}")
                continue
                
            images = data['images']          # (512, 1000, 100)
            layerMaps = data['layerMaps']    # (100, 1000, 3)
            
            # 遍历每个患者的 100 张切片
            for z in range(layerMaps.shape[0]):
                slice_data = layerMaps[z, :, :]
                valid_points_count = np.sum(~np.isnan(slice_data))
                
                # 质量阈值：只有有效标注点 >= 1500（即至少有一半以上的区域被标注）的切片才会被保留
                if valid_points_count >= 1500:
                    img = images[:, :, z]  # 2D 图像
                    
                    # 进行插值补全
                    boundaries_interp = interpolate_boundaries(slice_data)
                    
                    # 生成掩膜 (Mask)
                    mask = np.zeros_like(img, dtype=np.uint8)
                    for x in range(1000):
                        y0 = max(0, min(511, int(round(boundaries_interp[x, 0]))))  # ILM
                        y1 = max(0, min(511, int(round(boundaries_interp[x, 1]))))  # IS/OS
                        y2 = max(0, min(511, int(round(boundaries_interp[x, 2]))))  # RPE
                        
                        mask[y0:y1, x] = 1  # 标签 1：内层视网膜
                        mask[y1:y2, x] = 2  # 标签 2：外层视网膜
                        
                    # 定义 nnU-Net 标准命名
                    # 案例 ID: 如 AMD_Subject_1008_slice45
                    case_id = f"{subject_id}_slice{z}"
                    
                    # nnU-Net 要求图像名必须带有 _0000 的4位通道后缀 (即使是单模态)
                    img_output_name = f"{case_id}_0000.png"
                    # 标签图像名不能带通道后缀
                    lbl_output_name = f"{case_id}.png"
                    
                    # 5. 强制以单通道灰度图格式保存 (Mode: L)
                    img_pil = Image.fromarray(img.astype(np.uint8), mode='L')
                    lbl_pil = Image.fromarray(mask.astype(np.uint8), mode='L')
                    
                    img_pil.save(os.path.join(images_tr_dir, img_output_name))
                    lbl_pil.save(os.path.join(labels_tr_dir, lbl_output_name))
                    
                    total_extracted_slices += 1

    print(f"\n数据集生成完毕！共提取出 {total_extracted_slices} 张 2D 标注图像与标签。")

    # 3. 自动生成 dataset.json 描述文件
    dataset_json = {
        "channel_names": {
            "0": "OCT"
        },
        "labels": {
            "background": 0,
            "inner_retina": 1,
            "outer_retina": 2
        },
        "numTraining": total_extracted_slices,
        "file_ending": ".png",
        "overwrite_image_reader_writer": "PILIO"  # 强制使用 PILIO 读取
    }
    
    json_output_path = os.path.join(nnunet_raw_path, dataset_name, "dataset.json")
    with open(json_output_path, 'w', encoding='utf-8') as f:
        json.dump(dataset_json, f, indent=4)
        
    print(f"成功生成对应的描述文件: {json_output_path}")

if __name__ == "__main__":
    main() 