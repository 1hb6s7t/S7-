import csv  
from pathlib import Path  
import numpy as np


def get_time(file_path, time_use_list):
    """从 op_summary*.csv 读取 Task Duration(us)"""
    with open(file_path, 'r', encoding='utf-8') as file:  
        reader = csv.DictReader(file)
        for row in reader:  
            time_use = row['Task Duration(us)']
            # 直接读取微秒值，不再乘以 1e6
            time_use_list.append(float(time_use))


def get_avg_from_statistic(file_path):
    """从 op_statistic*.csv 读取平均耗时作为校验"""
    with open(file_path, 'r', encoding='utf-8') as file:
        reader = csv.DictReader(file)
        for row in reader:
            if row.get('OP Type') == 'SegmentReduceGrad':
                return float(row.get('Avg Time(us)', 0))
    return 0


def find_min_time():
    time_use_list = []
    directory = Path('./')
    
    # 从 op_summary*.csv 读取详细耗时
    for file in directory.rglob('op_summary*.csv'):  
        get_time(file, time_use_list)
    
    # 计算平均值（取第 20-40 次的稳定结果）
    avg_time = 0
    if len(time_use_list) > 0:
        if len(time_use_list) >= 40:
            avg_time = np.average(time_use_list[20:40])
        else:
            avg_time = np.average(time_use_list)
    
    # 输出微秒值（保留 3 位小数）
    print(f"{avg_time:.3f}")
    
    # 可选：从 op_statistic*.csv 获取交叉校验
    for file in directory.rglob('op_statistic*.csv'):
        stat_avg = get_avg_from_statistic(file)
        if stat_avg > 0:
            print(f"[op_statistic avg] {stat_avg:.3f} us")
            break


if __name__ == '__main__':
    find_min_time()
