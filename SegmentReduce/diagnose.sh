#!/bin/bash
# SegmentReduce 算子诊断脚本
# 用于检查 kernel 编译为什么没有被触发

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "=========================================="
echo "SegmentReduce Kernel 编译诊断"
echo "=========================================="

# 检查 ini 文件
INI_FILE="build_out/autogen/aic-ascend910b-ops-info.ini"
if [ ! -f "$INI_FILE" ]; then
    echo "[ERROR] ini 文件不存在: $INI_FILE"
    echo "请先运行 ./debug_build.sh"
    exit 1
fi

echo ""
echo "[STEP 1] 检查 ini 文件内容..."
echo "文件路径: $INI_FILE"
cat "$INI_FILE"

echo ""
echo "[STEP 2] 测试 ascendc_get_op_name.py 脚本..."
echo "执行命令: python3 cmake/util/ascendc_get_op_name.py --ini-file=$INI_FILE"
OP_NAMES=$(python3 cmake/util/ascendc_get_op_name.py --ini-file="$INI_FILE" 2>&1) || true
echo "输出结果: '$OP_NAMES'"

if [ -z "$OP_NAMES" ]; then
    echo "[ERROR] ascendc_get_op_name.py 没有返回任何输出!"
    echo ""
    echo "尝试调试 Python 脚本..."
    python3 -c "
import configparser
op_config = configparser.ConfigParser()
op_config.read('$INI_FILE')
print('Sections:', op_config.sections())
for section in op_config.sections():
    print(f'Section [{section}]:')
    for key, value in op_config.items(section):
        print(f'  {key} = {value}')
    try:
        opfile = op_config.get(section, 'opFile.value')
        print(f'  opFile.value = {opfile}')
    except Exception as e:
        print(f'  [ERROR] Cannot get opFile.value: {e}')
"
else
    echo "[OK] 脚本输出正常"
fi

echo ""
echo "[STEP 3] 检查 kernel 源文件..."
if [ -f "op_kernel/segment_reduce.cpp" ]; then
    echo "[OK] op_kernel/segment_reduce.cpp 存在"
    echo "文件大小: $(wc -l op_kernel/segment_reduce.cpp | awk '{print $1}') 行"
else
    echo "[ERROR] op_kernel/segment_reduce.cpp 不存在!"
fi

echo ""
echo "[STEP 4] 检查 CMake 变量..."
echo "查看 CMake 缓存中的相关变量..."
if [ -f "build_out/CMakeCache.txt" ]; then
    echo "ENABLE_BINARY_PACKAGE: $(grep 'ENABLE_BINARY_PACKAGE' build_out/CMakeCache.txt | head -1)"
    echo "ENABLE_SOURCE_PACKAGE: $(grep 'ENABLE_SOURCE_PACKAGE' build_out/CMakeCache.txt | head -1)"
    echo "ASCEND_COMPUTE_UNIT: $(grep 'ASCEND_COMPUTE_UNIT' build_out/CMakeCache.txt | head -1)"
fi

echo ""
echo "[STEP 5] 检查 op_kernel 构建目标..."
if [ -f "build_out/op_kernel/Makefile" ]; then
    echo "可用的构建目标:"
    grep -E "^[a-zA-Z_]+:" build_out/op_kernel/Makefile | head -20 || echo "无法解析 Makefile"
else
    echo "[WARN] op_kernel/Makefile 不存在"
fi

echo ""
echo "[STEP 6] 手动尝试编译 kernel..."
echo "如果上面步骤都正常，可能需要手动调用 ascendc_compile_kernel.py"

# 解析 OP_NAMES
if [ -n "$OP_NAMES" ]; then
    echo ""
    echo "解析后的算子信息:"
    echo "$OP_NAMES" | while IFS='-' read -r op_type op_file; do
        if [ -n "$op_type" ] && [ -n "$op_file" ]; then
            echo "  op_type: $op_type"
            echo "  op_file: $op_file"
            echo "  源文件: op_kernel/${op_file}.cpp"
        fi
    done
fi

echo ""
echo "=========================================="
echo "诊断完成"
echo "=========================================="
