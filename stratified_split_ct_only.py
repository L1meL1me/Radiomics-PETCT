import os
import json
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold

def main():
    # 1. 自动检测您的表格文件
    csv_path = "/mnt/synology/ruihao.li/Clinical-Metadata-FDG-PET_CT-Lesions.csv"
    xlsx_path = "/mnt/synology/ruihao.li/metadata.xlsx"
    
    if os.path.exists(csv_path):
        target_path = csv_path
    elif os.path.exists(xlsx_path):
        target_path = xlsx_path
    else:
        print(" ❌ 错误：未找到表格文件。")
        return
        
    # 🌟 指向 Dataset003_MyCT 的预处理目录
    preprocessed_dir = "/mnt/synology/ruihao.li/nnUNet_preprocessed/Dataset003_MyCT"
    
    # 2. 读取表格
    print(f"正在读取表格文件: {target_path}")
    if target_path.endswith(".xlsx"):
        df = pd.read_excel(target_path)
    else:
        df = pd.read_csv(target_path)
        
    df_clean = df[['Subject ID', 'diagnosis']].dropna().drop_duplicates(subset=['Subject ID'])
    
    # 3. 过滤：只保留 Dataset003 里实际成功配对存在的病例
    raw_images_dir = "/mnt/synology/ruihao.li/nnUNet_raw/Dataset003_MyCT/imagesTr"
    existing_subjects = set()
    for f in os.listdir(raw_images_dir):
        if f.endswith(".nii.gz"):
            # 提取病例 ID
            sub_id = f.replace("_0000.nii.gz", "")
            existing_subjects.add(sub_id)
            
    df_filtered = df_clean[df_clean['Subject ID'].isin(existing_subjects)].reset_index(drop=True)
    
    print(f" -> 磁盘中 Dataset003 存在的 3D CT 病例数: {len(df_filtered)}")
    
    # 4. 5折分层抽样
    X = df_filtered['Subject ID'].values
    y = df_filtered['diagnosis'].values
    
    class_counts = df_filtered['diagnosis'].value_counts()
    rare_classes = class_counts[class_counts < 5].index
    if len(rare_classes) > 0:
        y_stratify = df_filtered['diagnosis'].replace(rare_classes, "rare").values
    else:
        y_stratify = y
        
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=12345) # 🌟 锁死完全相同的随机种子 12345
    splits = []
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y_stratify)):
        train_subjects = list(X[train_idx])
        val_subjects = list(X[val_idx])
        
        train_y_counts = pd.Series(y[train_idx]).value_counts(normalize=True).to_dict()
        val_y_counts = pd.Series(y[val_idx]).value_counts(normalize=True).to_dict()
        
        print(f"\n--- [验证] Dataset003 Fold {fold} 各病症比例对齐 ---")
        print(f" 训练集: {len(train_subjects)} 人 | 验证集: {len(val_subjects)} 人")
        for k in list(train_y_counts.keys()):
            print(f"  - {k}: 训练集 {train_y_counts[k]*100:.1f}% | 验证集 {val_y_counts.get(k, 0)*100:.1f}%")
            
        splits.append({
            "train": train_subjects,
            "val": val_subjects
        })
        
    # 5. 强行覆盖写入 Dataset003 的 splits_final.json 
    output_path = os.path.join(preprocessed_dir, "splits_final.json")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(splits, f, indent=4)
        
    print(f"\n🎉 [成功] 纯 CT 的分层抽样结果已成功写入 Dataset003 预处理目录！")

if __name__ == "__main__":
    main()