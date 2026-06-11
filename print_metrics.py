import json
import os
import numpy as np

def load_summary(path):
    """读取并解析指定路径的 summary.json"""
    if not os.path.exists(path):
        return None
    try:
        with open(path, 'r') as f:
            data = json.load(f)
        case_dices = []
        for case_entry in data.get('metric_per_case', []):
            case_id = case_entry.get('reference_file', '').split('/')[-1].replace('.nii.gz', '')
            metrics = case_entry.get('metrics', {})
            lesion_metrics = metrics.get('1', {}) # "1" 代表病灶层
            dice = lesion_metrics.get('Dice', float('nan'))  # 默认为 nan
            case_dices.append((case_id, dice))
        return case_dices
    except Exception as e:
        print(f"解析 {path} 失败: {e}")
        return None

def main():
    path_ct = "/mnt/synology/ruihao.li/nnUNet_results/Dataset003_MyCT/nnUNetTrainer_500epochs__nnUNetPlans__2d/fold_0/validation/summary.json"
    path_ctpet = "/mnt/synology/ruihao.li/nnUNet_results/Dataset004_CTPET/nnUNetTrainer_500epochs__nnUNetPlans__2d/fold_0/validation/summary.json"
    
    res_ct = load_summary(path_ct)
    res_ctpet = load_summary(path_ctpet)
    
    print("\n" + "=" * 80)
    print("      Dataset003 vs Dataset004 No NAN")
    print("=" * 80)
    
    if res_ct and res_ctpet:
        #过滤掉 nan 值，只在有病灶的患者身上计算平均指标
        dices_ct_clean = [d[1] for d in res_ct if not np.isnan(d[1])]
        dices_ctpet_clean = [d[1] for d in res_ctpet if not np.isnan(d[1])]
        
        #统计模型“完美识别”的健康人数量 (Dice 为 nan 代表完全没有误判)
        correct_neg_ct = sum(1 for d in res_ct if np.isnan(d[1]))
        correct_neg_ctpet = sum(1 for d in res_ctpet if np.isnan(d[1]))
        
        total_neg_cases = 85 # 180人中大约有 85 个正常人 (47.2%)
        
        mean_ct, mean_ctpet = np.mean(dices_ct_clean), np.mean(dices_ctpet_clean)
        median_ct, median_ctpet = np.median(dices_ct_clean), np.median(dices_ctpet_clean)
        std_ct, std_ctpet = np.std(dices_ct_clean), np.std(dices_ctpet_clean)
        
        print(f"{'评估指标 (Metric)':<30} | {'纯 CT 单模态 (Dataset003)':<24} | {'CT+PET 双模态 (Dataset004)':<24}")
        print("-" * 80)
        print(f"{'验证集患者总数 (Total Cases)':<30} | {len(res_ct):<24} | {len(res_ctpet):<24}")
        print(f"{'完美识别的健康人数 (True Negatives)':<30} | {correct_neg_ct:<24} | {correct_neg_ctpet:<24}")
        print(f"{'病灶平均 Dice (Mean Dice)':<30} | {mean_ct*100:22.2f}% | {mean_ctpet*100:22.2f}%")
        print(f"{'病灶中位数 Dice (Median Dice)':<30} | {median_ct*100:22.2f}% | {median_ctpet*100:22.2f}%")
        print(f"{'病灶标准差 (Std Dev)':<30} | {std_ct*100:22.2f}% | {std_ctpet*100:22.2f}%")
        print("-" * 80)
        print(f"Mean Dice提升： {((mean_ctpet - mean_ct)*100):.2f}% ！")
    else:
        print("未完全检测到两个数据集的结果，打印已存在的：")
        if res_ct:
            dices_ct_clean = [d[1] for d in res_ct if not np.isnan(d[1])]
            print(f"纯 CT (Dataset003) 平均 Dice (已过滤NaN): {np.mean(dices_ct_clean)*100:.2f}%")
        if res_ctpet:
            dices_ctpet_clean = [d[1] for d in res_ctpet if not np.isnan(d[1])]
            print(f"双模态 (Dataset004) 平均 Dice (已过滤NaN): {np.mean(dices_ctpet_clean)*100:.2f}%")
            
    if res_ctpet:
        print("\n" + "=" * 80)
        valid_res_ctpet = [d for d in res_ctpet if not np.isnan(d[1])]
        valid_res_ctpet.sort(key=lambda x: x[1], reverse=True)
        
        print("Dataset004 (双模态) 病灶分割表现最佳的前 5 个病例:")
        for i in range(min(5, len(valid_res_ctpet))):
            print(f"  {i+1}. {valid_res_ctpet[i][0]} | Dice: {valid_res_ctpet[i][1]*100:.2f}%")
        print("-" * 80)
        print("Dataset004 (双模态) 病灶分割表现最差的前 5 个病例:")
        for i in range(1, min(6, len(valid_res_ctpet))+1):
            print(f"  {i}. {valid_res_ctpet[-i][0]} | Dice: {valid_res_ctpet[-i][1]*100:.2f}%")
        print("=" * 80)

if __name__ == "__main__":
    main()