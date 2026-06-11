import os
import json
import shutil
import SimpleITK as sitk
import numpy as np
from multiprocessing import Pool

def find_nii_file(folder_path, possible_names):
    """递归寻找 .nii.gz 文件 (大小写不敏感)"""
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            file_lower = file.lower()
            if file.endswith(".nii.gz") and any(p.lower() in file_lower for p in possible_names):
                return os.path.join(root, file)
    return None

def process_single_subject(args):
    """单例并行处理函数"""
    sub, ct_base_dir, pet_base_dir, seg_base_dir, images_tr_dir, labels_tr_dir = args
    try:
        sub_ct_path = os.path.join(ct_base_dir, sub)
        sub_pet_path = os.path.join(pet_base_dir, sub)
        sub_seg_path = os.path.join(seg_base_dir, sub)
        
        ct_file = find_nii_file(sub_ct_path, ["body_ct", "ct"])
        pet_file = find_nii_file(sub_pet_path, ["body_suv", "suv", "pet"])  # 自动匹配 body_suv
        seg_file = find_nii_file(sub_seg_path, ["body_seg", "seg", "mask", "label"])
        
        if ct_file and pet_file and seg_file:
            case_id = sub
            
            # 双模态命名规范
            target_ct_name = f"{case_id}_0000.nii.gz"  # 通道 0: CT
            target_pet_name = f"{case_id}_0001.nii.gz" # 通道 1: PET
            target_lbl_name = f"{case_id}.nii.gz"
            
            # 1. 拷贝图像
            shutil.copy(ct_file, os.path.join(images_tr_dir, target_ct_name))
            shutil.copy(pet_file, os.path.join(images_tr_dir, target_pet_name))
            
            # 2. 读取、内存修复并保存标签
            lbl_img = sitk.ReadImage(seg_file)
            lbl_data = sitk.GetArrayFromImage(lbl_img)
            fixed_lbl_data = (lbl_data > 0).astype(np.uint8)
            
            fixed_lbl_img = sitk.GetImageFromArray(fixed_lbl_data)
            fixed_lbl_img.CopyInformation(lbl_img)
            
            sitk.WriteImage(fixed_lbl_img, os.path.join(labels_tr_dir, target_lbl_name))
            return True, case_id
        else:
            return False, sub
    except Exception as e:
        print(f" ❌ [严重错误] 病例 {sub} 处理失败: {e}")
        return False, sub

def main():
    ct_base_dir = "/mnt/synology/ruihao.li/CT"
    pet_base_dir = "/mnt/synology/ruihao.li/PET"
    seg_base_dir = "/mnt/synology/ruihao.li/SEG"
    
    nnunet_raw_path = os.environ.get('nnUNet_raw')
    if not nnunet_raw_path:
        nnunet_raw_path = "/mnt/synology/ruihao.li/nnUNet_raw"
        
    dataset_name = "Dataset004_CTPET"
    
    images_tr_dir = os.path.join(nnunet_raw_path, dataset_name, "imagesTr")
    labels_tr_dir = os.path.join(nnunet_raw_path, dataset_name, "labelsTr")
    
    # 如果之前运行过，我们先清空目标文件夹，防止数据混乱
    if os.path.exists(images_tr_dir):
        shutil.rmtree(images_tr_dir)
    if os.path.exists(labels_tr_dir):
        shutil.rmtree(labels_tr_dir)
        
    os.makedirs(images_tr_dir, exist_ok=True)
    os.makedirs(labels_tr_dir, exist_ok=True)
    
    subjects = [d for d in os.listdir(ct_base_dir) if d.startswith("PETCT_")]
    print(f"检测到共 {len(subjects)} 个患者。")
    print("🚀 开始启动【16进程】并行匹配、极速拷贝与在线标签修复...")

    # 包装多进程参数
    tasks = [(sub, ct_base_dir, pet_base_dir, seg_base_dir, images_tr_dir, labels_tr_dir) for sub in subjects]
    
    # 启用 16 个核心同时并发读写
    num_workers = 16
    with Pool(processes=num_workers) as pool:
        results = pool.map(process_single_subject, tasks)
        
    # 结果统计
    success_subjects = [r[1] for r in results if r[0] is True]
    failed_subjects = [r[1] for r in results if r[0] is False]
    success_count = len(success_subjects)
    
    print("\n" + "="*50)
    print("🎉 并行匹配与数据导入全部结束！")
    print(f" - 成功配对并导入的双模态病例数: {success_count} 个")
    if len(failed_subjects) > 0:
        print(f" - ❌ 配对失败的病例数: {len(failed_subjects)} 个")
    print("="*50)

    # 3. 写入双模态 dataset.json
    dataset_json = {
        "channel_names": {
            "0": "CT",
            "1": "PET"
        },
        "labels": {
            "background": 0,
            "lesion": 1
        },
        "numTraining": success_count,
        "file_ending": ".nii.gz"
    }
    
    json_path = os.path.join(nnunet_raw_path, dataset_name, "dataset.json")
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(dataset_json, f, indent=4)
        
    print(f"[成功] 双模态描述文件已写入: {json_path}")

if __name__ == "__main__":
    main()