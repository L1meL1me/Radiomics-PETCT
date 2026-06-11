import os
import SimpleITK as sitk
import numpy as np
from multiprocessing import Pool

def fix_single_label(args):
    """单例处理函数（多进程子进程调用）"""
    file, labels_dir = args
    path = os.path.join(labels_dir, file)
    try:
        # 读取 3D 标签
        img = sitk.ReadImage(path)
        data = sitk.GetArrayFromImage(img)
        unique_vals = np.unique(data)
        
        # 检验数值并修复
        if 255 in unique_vals or any(v > 1 for v in unique_vals):
            new_data = (data > 0).astype(np.uint8)
            new_img = sitk.GetImageFromArray(new_data)
            new_img.CopyInformation(img)
            sitk.WriteImage(new_img, path)
            return f"🟢 [成功修复] {file} | 原始值: {unique_vals} => [0 1]"
        else:
            return f"⚪️ [无需修复] {file} | 值已为: {unique_vals}"
    except Exception as e:
        return f"❌ [修复失败] {file} | 错误: {e}"

def main():
    labels_dir = "/mnt/synology/ruihao.li/nnUNet_raw/Dataset003_MyCT/labelsTr"
    
    if not os.path.exists(labels_dir):
        print(f"错误：找不到标签目录 {labels_dir}")
        return
        
    files = [f for f in os.listdir(labels_dir) if f.endswith(".nii.gz")]
    print(f"检测到共 {len(files)} 个 3D 标签文件。")
    print(f"🚀 开始启动【16进程】多核并行检查与修复，请耐心等待...")

    # 包装任务参数
    tasks = [(file, labels_dir) for file in files]
    
    # 启用 16 个 CPU 核心同时读写和解压
    num_workers = 16
    
    with Pool(processes=num_workers) as pool:
        # 并行执行，并获取返回结果
        results = pool.map(fix_single_label, tasks)
    
    # 汇总打印结果统计
    fixed_count = sum(1 for r in results if "成功修复" in r)
    unnecessary_count = sum(1 for r in results if "无需修复" in r)
    failed_count = sum(1 for r in results if "修复失败" in r)
    
    print("\n" + "="*50)
    print("🎉 并行检查与修复全部结束！")
    print(f" - 成功修复（[0 255] -> [0 1]）: {fixed_count} 个")
    print(f" - 无需修复（原本就是 [0 1]）: {unnecessary_count} 个")
    if failed_count > 0:
        print(f" - ❌ 发生错误的异常文件: {failed_count} 个")
    print("="*50)

if __name__ == "__main__":
    main()