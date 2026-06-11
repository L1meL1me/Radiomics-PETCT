import os
import json
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold

def main():
    # 1. 自动检测表格文件（支持 csv 和 xlsx 格式）
    csv_path = "/mnt/synology/ruihao.li/Clinical-Metadata-FDG-PET_CT-Lesions.csv"
    xlsx_path = "/mnt/synology/ruihao.li/metadata.xlsx"
    
    if os.path.exists(csv_path):
        target_path = csv_path
    elif os.path.exists(xlsx_path):
        target_path = xlsx_path
    else:
        print(" 错误：在 /mnt/synology/ruihao.li/ 目录下既没有找到 metadata.csv 也没有找到 metadata.xlsx")
        print(" 请确认您的表格已经上传、命名正确，且放到了指定的 /mnt/synology/ruihao.li/ 路径下！")
        return
        
    preprocessed_dir = "/mnt/synology/ruihao.li/nnUNet_preprocessed/Dataset004_CTPET"
    
    # 2. 读取表格
    print(f"正在读取表格文件: {target_path}")
    if target_path.endswith(".xlsx"):
        df = pd.read_excel(target_path)
    else:
        df = pd.read_csv(target_path)
        
    # 3. 数据清洗与去重（每个 Subject ID 仅保留一条诊断信息）
    df_clean = df[['Subject ID', 'diagnosis']].dropna().drop_duplicates(subset=['Subject ID'])
    
    # 4. 过滤：只保留当前磁盘上【图像与标签】真正双向成功配对存在的病例
    raw_dataset_dir = "/mnt/synology/ruihao.li/nnUNet_raw/Dataset004_CTPET"
    raw_images_dir = os.path.join(raw_dataset_dir, "imagesTr")
    raw_labels_dir = os.path.join(raw_dataset_dir, "labelsTr")
    
    if not os.path.exists(raw_images_dir) or not os.path.exists(raw_labels_dir):
        print(f" ❌ 错误：未找到 imagesTr 或 labelsTr 文件夹，请确认路径：{raw_dataset_dir}")
        return

    # 从图像文件夹提取现有的 Subject ID（剥离 _0000 和 _0001 的 4 位模态后缀）
    existing_images = set()
    for f in os.listdir(raw_images_dir):
        if f.endswith(".nii.gz"):
            # 兼容带有四位模态后缀的文件（如 PETCT_xxx_0000.nii.gz -> PETCT_xxx）
            sub_id = f[:-12] if f[-12:-7].replace('_', '').isdigit() else f.replace(".nii.gz", "")
            existing_images.add(sub_id)
            
    # 从标签文件夹提取现有的 Subject ID（标签通常没有 _0000 后缀，直接去 .nii.gz）
    existing_labels = set()
    for f in os.listdir(raw_labels_dir):
        if f.endswith(".nii.gz"):
            sub_id = f.replace(".nii.gz", "")
            existing_labels.add(sub_id)
            
    # 取图像和标签的交集，确保训练时不会因为“有图无标签”或“有标签无图”而崩溃
    valid_disk_subjects = existing_images.intersection(existing_labels)
    
    df_filtered = df_clean[df_clean['Subject ID'].isin(valid_disk_subjects)].reset_index(drop=True)
    
    print(f" -> 表格中去重后总病例数: {len(df_clean)}")
    print(f" -> 磁盘中【图像与标签完美配对】的 3D CTPET 病例数: {len(df_filtered)}")
    
    if len(df_filtered) == 0:
        print(" ❌ 错误：表格中的 Subject ID 与磁盘中的文件名无法匹配！")
        print(f" 示例：表格 ID 为 '{df_clean['Subject ID'].iloc[0]}', 磁盘图像 ID 为 {list(existing_images)[:1]}")
        return
    
    # 5. 进行 5 折分层抽样 (Stratified K-Fold)
    X = df_filtered['Subject ID'].values
    y = df_filtered['diagnosis'].values
    
    # 平滑处理
    class_counts = df_filtered['diagnosis'].value_counts()
    rare_classes = class_counts[class_counts < 5].index
    if len(rare_classes) > 0:
        print(f" -> 提示：检测到以下稀有类样本数不足 5 例 {list(rare_classes)}，系统已自动归为 'rare' 类别以确保分层成功。")
        y_stratify = df_filtered['diagnosis'].replace(rare_classes, "rare").values
    else:
        y_stratify = y
        
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=12345)
    splits = []
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y_stratify)):
        train_subjects = list(X[train_idx])
        val_subjects = list(X[val_idx])
        
        train_y_counts = pd.Series(y[train_idx]).value_counts(normalize=True).to_dict()
        val_y_counts = pd.Series(y[val_idx]).value_counts(normalize=True).to_dict()
        
        print(f"\n--- [验证] Fold {fold} 各病症比例对齐 ---")
        print(f" 训练集: {len(train_subjects)} 人 | 验证集: {len(val_subjects)} 人")
        for k in list(train_y_counts.keys()):
            print(f"  - {k}: 训练集占比 {train_y_counts[k]*100:.1f}% | 验证集占比 {val_y_counts.get(k, 0)*100:.1f}%")
            
        splits.append({
            "train": train_subjects,
            "val": val_subjects
        })
        
    # 6. 将分层抽样结果写入 nnU-Net 指定的 splits_final.json
    output_path = os.path.join(preprocessed_dir, "splits_final.json")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(splits, f, indent=4)
        
    print(f"\n🎉 [成功] 分层抽样结果已成功写入 nnU-Net 预处理目录！")
    print(f"路径: {output_path}")

if __name__ == "__main__":
    main()