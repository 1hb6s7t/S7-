#!/bin/bash
# SegmentReduceGrad 性能基准测试脚本
# 使用 msprof 收集各种测试场景的性能数据

export LD_LIBRARY_PATH=$ASCEND_OPP_PATH/vendors/customize/op_api/lib/:$LD_LIBRARY_PATH

# 测试用例列表
CASES=(
    "sim_case1"
    "sim_case2_mean"
    "sim_case3_max"
    "sim_case4_large_sum"
    "sim_case4_large_prod"
    "sim_case4_axis1"
    "sim_case4_offsets"
    "sim_case4_many_segments"
    "sim_case4_huge"
    "sim_case4_large_max"
    "sim_case5_min"
    "test_float32"
    "test_3d"
    "test_single_element"
    "test_huge_segment"
    "test_inner1"
    "case4_guess_a"
    "case4_guess_b"
    "case4_guess_c"
    "case4_guess_d"
)

# 结果汇总文件
RESULT_FILE="benchmark_results.csv"
echo "Case,Description,Time(us),Status" > $RESULT_FILE

# 获取单个测试的耗时
get_time() {
    local time_use=0
    for file in $(find . -name "op_summary*.csv" 2>/dev/null); do
        while IFS=',' read -r col1 col2 col3 col4 col5 col6 col7 col8 col9 col10 col11 col12; do
            if [[ "$col11" =~ ^[0-9]+\.?[0-9]*$ ]]; then
                time_us=$(echo "$col11 * 1000000" | bc 2>/dev/null || echo "0")
                time_use=$(echo "$time_use + $time_us" | bc 2>/dev/null || echo "$time_use")
            fi
        done < <(tail -n +2 "$file")
    done
    echo "${time_use%.*}"
}

echo "=========================================="
echo "SegmentReduceGrad 性能基准测试"
echo "=========================================="

# 检查是否指定了特定测试
if [ -n "$1" ]; then
    if [ "$1" == "all" ]; then
        echo "运行所有测试..."
    else
        CASES=("$1")
        echo "运行单个测试: $1"
    fi
fi

for case_name in "${CASES[@]}"; do
    echo ""
    echo "=========================================="
    echo "Testing: $case_name"
    echo "=========================================="
    
    # 清除上次的 profiling 数据
    rm -rf PROF*
    
    # 运行 profiling
    timeout 300 msprof --application="python3 profile_benchmark.py $case_name" 2>&1
    
    if [ $? -eq 124 ]; then
        echo "$case_name timed out!"
        echo "$case_name,TIMEOUT,-1,FAIL" >> $RESULT_FILE
        continue
    fi
    
    # 导出性能数据
    for prof_dir in PROF*; do
        if [ -d "$prof_dir" ]; then
            msprof --export=on --output=$prof_dir 2>/dev/null
        fi
    done
    
    # 获取耗时
    time_use=$(python3 -c "
import csv
from pathlib import Path
import numpy as np

time_list = []
for file in Path('.').rglob('op_summary*.csv'):
    with open(file, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                t = float(row.get('Task Duration(us)', 0))
                time_list.append(t)
            except:
                pass

if time_list:
    # 取中间值避免预热影响
    if len(time_list) > 5:
        time_list = time_list[2:-2]
    print(int(np.mean(time_list) * 1000))
else:
    print(0)
" 2>/dev/null || echo "0")
    
    echo "Time: ${time_use}ns ($(echo "scale=3; $time_use/1000000" | bc)ms)"
    
    # 检查结果
    if grep -q "verify result pass" /tmp/test_output.txt 2>/dev/null; then
        status="PASS"
    elif grep -q "verify result failed" /tmp/test_output.txt 2>/dev/null; then
        status="FAIL"
    else
        status="UNKNOWN"
    fi
    
    echo "$case_name,$time_use,$status" >> $RESULT_FILE
done

echo ""
echo "=========================================="
echo "测试完成，结果保存在 $RESULT_FILE"
echo "=========================================="
cat $RESULT_FILE
