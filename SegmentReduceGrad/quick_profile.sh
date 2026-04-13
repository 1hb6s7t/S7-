#!/bin/bash
# 快速性能分析脚本
# 用法: bash quick_profile.sh <case_name>
# 例如: bash quick_profile.sh sim_case4_large_sum

export LD_LIBRARY_PATH=$ASCEND_OPP_PATH/vendors/customize/op_api/lib/:$LD_LIBRARY_PATH

if [ -z "$1" ]; then
    echo "用法: bash quick_profile.sh <case_name>"
    echo ""
    echo "可用的测试用例:"
    python3 profile_benchmark.py list
    exit 1
fi

CASE_NAME=$1

echo "=========================================="
echo "快速性能分析: $CASE_NAME"
echo "=========================================="

# 清除旧数据
rm -rf PROF*

# 运行 profiling
echo "[INFO] 开始 profiling..."
timeout 300 msprof --application="python3 profile_benchmark.py $CASE_NAME"

if [ $? -eq 124 ]; then
    echo "[ERROR] 测试超时!"
    exit 1
fi

# 导出数据
echo "[INFO] 导出性能数据..."
for prof_dir in PROF*; do
    if [ -d "$prof_dir" ]; then
        msprof --export=on --output=$prof_dir 2>/dev/null
        msprof --export=summary --output=$prof_dir 2>/dev/null
    fi
done

# 分析结果
echo ""
echo "=========================================="
echo "性能分析结果"
echo "=========================================="

python3 << 'EOF'
import csv
from pathlib import Path
import numpy as np

print("\n[详细任务耗时]")
print("-" * 60)

all_times = []
for file in sorted(Path('.').rglob('op_summary*.csv')):
    print(f"\n文件: {file}")
    with open(file, 'r') as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            try:
                task_duration = float(row.get('Task Duration(us)', 0))
                op_name = row.get('Op Name', 'Unknown')
                all_times.append(task_duration)
                print(f"  Task {i}: {task_duration:.3f} us - {op_name}")
            except Exception as e:
                pass

if all_times:
    print("\n" + "=" * 60)
    print("[统计信息]")
    print(f"  任务数量: {len(all_times)}")
    print(f"  总耗时: {sum(all_times):.3f} us")
    print(f"  平均耗时: {np.mean(all_times):.3f} us")
    print(f"  最小耗时: {min(all_times):.3f} us")
    print(f"  最大耗时: {max(all_times):.3f} us")
    print(f"  中位数: {np.median(all_times):.3f} us")
    
    # 去除预热后的平均值
    if len(all_times) > 5:
        warm_times = all_times[2:-2]
        print(f"  去预热后平均: {np.mean(warm_times):.3f} us")
else:
    print("未找到性能数据")

# 检查是否有更详细的数据
print("\n[查找更详细的性能数据]")
for file in sorted(Path('.').rglob('task_time*.csv')):
    print(f"\n文件: {file}")
    try:
        with open(file, 'r') as f:
            reader = csv.DictReader(f)
            for i, row in enumerate(reader):
                if i >= 5:  # 只显示前5条
                    print("  ...")
                    break
                print(f"  {row}")
    except Exception as e:
        print(f"  读取错误: {e}")
EOF

echo ""
echo "=========================================="
echo "分析完成"
echo "=========================================="
