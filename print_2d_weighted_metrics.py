import os
import json
import SimpleITK as sitk
import numpy as np
from multiprocessing import Pool

def calculate_patient_2d_dice(args):
    """
    计算单个患者的平均 2D Dice
    采用全局面积加权法：Dice = (2 * 总交集) / (总真实面积 + 总预测面积)
    """
    case_id, raw_labels_dir, predict_labels_dir = args
    lbl_path = os.path.join(raw_labels_dir, f"{case_id}.nii.gz")
    pred_path = os.path.join(predict_labels_dir, f"{case_id}.nii.gz")
    
    try:
        lbl_img = sitk.ReadImage(lbl_path)
        pred_img = sitk.ReadImage(pred_path)
        
        lbl_arr = sitk.GetArrayFromImage(lbl_img)
        pred_arr = sitk.GetArrayFromImage(pred_img)
        
        # 确保标签二值化 (0 或 1)
        lbl_arr = (lbl_arr > 0).astype(np.uint8)
        pred_arr = (pred_arr > 0).astype(np.uint8)
        
        total_intersection = 0
        total_lbl_area = 0
        total_pred_area = 0
        has_pos_slice = False

        # 沿着 Z 轴（切片轴）遍历
        for i in range(lbl_arr.shape[0]):
            sub_lbl = lbl_arr[i]
            sub_pred = pred_arr[i]
            
            sum_lbl = np.sum(sub_lbl)
            sum_pred = np.sum(sub_pred)
            
            # 记录该患者是否包含原本有病灶的切片
            if sum_lbl > 0:
                has_pos_slice = True
                
            # 过滤掉原本无病灶且模型预测也全黑的完美阴性切片，不参与面积累加
            if sum_lbl == 0 and sum_pred == 0:
                continue
                
            # 累加交集和各自的面积
            total_intersection += np.sum(sub_lbl & sub_pred)
            total_lbl_area += sum_lbl
            total_pred_area += sum_pred

        # 计算该患者最终的加权 2D Dice
        denominator = total_lbl_area + total_pred_area
        if denominator == 0:
            # 说明患者所有切片都是完美真阴性（无病灶且预测全黑）
            return case_id, 1.0, "NEGATIVE_PERFECT"
        else:
            dice = (2.0 * total_intersection) / denominator
            if not has_pos_slice:
                # 临床阴性病人，但模型产生了误诊（假阳性）
                return case_id, dice, "NEGATIVE_FP"
            else:
                # 常规阳性病人
                return case_id, dice, "POSITIVE"

    except Exception as e:
        return case_id, None, f"ERROR: {str(e)}"

def run_evaluation(dataset_id, trainer_folder):
    """多进程评估核心逻辑"""
    raw_labels_dir = f"/mnt/synology/ruihao.li/nnUNet_raw/{dataset_id}/labelsTr"
    predict_labels_dir = f"/mnt/synology/ruihao.li/nnUNet_results/{dataset_id}/{trainer_folder}/fold_0/validation"
    splits_json_path = f"/mnt/synology/ruihao.li/nnUNet_preprocessed/{dataset_id}/splits_final.json"
    fold = 0
    num_workers = 16

    if not os.path.exists(predict_labels_dir) or not os.path.exists(splits_json_path):
        return None

    with open(splits_json_path, 'r') as f:
        splits = json.load(f)
    val_cases = splits[fold]['val']

    tasks = [(case_id, raw_labels_dir, predict_labels_dir) for case_id in val_cases]
    with Pool(num_workers) as pool:
        results = pool.map(calculate_patient_2d_dice, tasks)

    valid_dices = []
    perfect_negatives = 0
    fp_negatives = 0
    errors = 0

    for case_id, dice, status in results:
        if dice is None:
            errors += 1
            continue
        valid_dices.append(dice)
        if status == "NEGATIVE_PERFECT":
            perfect_negatives += 1
        elif status == "NEGATIVE_FP":
            fp_negatives += 1

    final_mean_dice = np.mean(valid_dices) if valid_dices else 0.0

    return {
        "total_cases": len(val_cases),
        "success": len(valid_dices),
        "errors": errors,
        "perfect_neg": perfect_negatives,
        "fp_neg": fp_negatives,
        "mean_dice": final_mean_dice
    }

def print_report(title, report):
    """打印指定数据集的统计报告"""
    if not report:
        print(f"\n{title} 数据未就绪或未找到。")
        return
    print("\n" + "="*40)
    print(title)
    print("="*40)
    print(f"总评估病例数: {report['total_cases']}")
    print(f"成功计算数:   {report['success']}")
    print(f"失败病例数:   {report['errors']}")
    print(f"其中完美真阴性病例数 (Dice=1.0): {report['perfect_neg']}")
    print(f"其中包含假阳性误诊的阴性病例数:  {report['fp_neg']}")
    print("-"*40)
    print(f"最终平均 2D Dice: {report['mean_dice'] * 100:.2f}%")
    print("="*40)

def main():
    dataset_3 = "Dataset003_MyCT"
    dataset_4 = "Dataset004_CTPET"
    trainer_folder = "nnUNetTrainer_500epochs__nnUNetPlans__2d"
    
    report_ct = run_evaluation(dataset_3, trainer_folder)
    report_ctpet = run_evaluation(dataset_4, trainer_folder)
    
    print_report("评估报告 - 纯 CT 单模态 (Dataset003)", report_ct)
    print_report("评估报告 - CT+PET 双模态 (Dataset004)", report_ctpet)

if __name__ == "__main__":
    main()