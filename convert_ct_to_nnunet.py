import os
import json
import shutil

def find_nii_file(folder_path, possible_names):
    """在多层嵌套文件夹中递归寻找指定名称的 .nii.gz 文件 (大小写不敏感模糊匹配)"""
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            # 转换为全小写进行安全匹配
            file_lower = file.lower()
            if file.endswith(".nii.gz") and any(p.lower() in file_lower for p in possible_names):
                return os.path.join(root, file)
    return None

def main():
    # 1. 定义您在 NAS 上的原始输入路径
    ct_base_dir = "/mnt/synology/ruihao.li/CT"
    seg_base_dir = "/mnt/synology/ruihao.li/SEG"
    
    # 2. 定义 nnU-Net 目标 raw 路径
    nnunet_raw_path = os.environ.get('nnUNet_raw')
    if not nnunet_raw_path:
        nnunet_raw_path = "/mnt/synology/ruihao.li/nnUNet_raw"
        
    dataset_name = "Dataset003_MyCT"
    
    images_tr_dir = os.path.join(nnunet_raw_path, dataset_name, "imagesTr")
    labels_tr_dir = os.path.join(nnunet_raw_path, dataset_name, "labelsTr")
    
    os.makedirs(images_tr_dir, exist_ok=True)
    os.makedirs(labels_tr_dir, exist_ok=True)
    
    print(f"标准 3D NIfTI 目录创建成功。输出路径:\n - 图像: {images_tr_dir}\n - 标签: {labels_tr_dir}\n")

    # 3. 获取所有患者 ID (即 PETCT_xxx 文件夹名)
    subjects = [d for d in os.listdir(ct_base_dir) if d.startswith("PETCT_")]
    print(f"检测到 CT 目录下共有 {len(subjects)} 个患者文件夹。开始递归匹配与配对迁移...")

    success_count = 0
    
    for sub in subjects:
        # 对应患者的 CT 和 SEG 原始子目录
        sub_ct_path = os.path.join(ct_base_dir, sub)
        sub_seg_path = os.path.join(seg_base_dir, sub)
        
        # 递归寻找 CT 图像 (支持包含 body_ct 或 ct 的文件名)
        ct_file = find_nii_file(sub_ct_path, ["body_ct", "ct"])
        # 递归寻找 SEG 标签 (支持您的 body_seg 以及常见的 seg, mask, label)
        seg_file = find_nii_file(sub_seg_path, ["body_seg", "seg", "mask", "label"])
        
        # 只有当 CT 和 SEG 都找到时，才进行配对拷贝
        if ct_file and seg_file:
            case_id = sub
            
            # nnU-Net v2 的 3D NIfTI 命名规范：图像带 _0000 模态后缀，标签不带
            target_img_name = f"{case_id}_0000.nii.gz"
            target_lbl_name = f"{case_id}.nii.gz"
            
            # 拷贝并重命名到 nnUNet_raw 目录下
            shutil.copy(ct_file, os.path.join(images_tr_dir, target_img_name))
            shutil.copy(seg_file, os.path.join(labels_tr_dir, target_lbl_name))
            success_count += 1
            print(f" -> [成功配对] {case_id} \n    图像: {os.path.basename(ct_file)} -> {target_img_name}\n    标签: {os.path.basename(seg_file)} -> {target_lbl_name}")
        else:
            print(f" ❌ [匹配失败] {sub} (CT存在: {ct_file is not None}, SEG存在: {seg_file is not None})")

    print(f"\n匹配转换结束！共成功配对并导入 {success_count} / {len(subjects)} 个 3D 病例。")

    # 4. 自动生成符合官方 3D NIfTI 规范的 dataset.json
    dataset_json = {
        "channel_names": {
            "0": "CT"
        },
        "labels": {
            "background": 0,
            "lesion": 1            # 默认设置为 1 (代表病灶/感兴趣区)
        },
        "numTraining": success_count,
        "file_ending": ".nii.gz"   # 3D 格式后缀
    }
    
    json_output_path = os.path.join(nnunet_raw_path, dataset_name, "dataset.json")
    with open(json_output_path, 'w', encoding='utf-8') as f:
        json.dump(dataset_json, f, indent=4)
        
    print(f"\n[成功] 描述文件已成功写入: {json_output_path}")

if __name__ == "__main__":
    main()