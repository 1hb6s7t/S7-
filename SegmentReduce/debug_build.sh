#!/bin/bash
# SegmentReduce 算子调试构建脚本
# 
# 使用方法：
#   ./debug_build.sh
#
# 该脚本会显示详细的编译日志，帮助定位问题

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "=========================================="
echo "SegmentReduce 算子调试构建"
echo "=========================================="

# 检查环境
if [ -z "$ASCEND_CANN_PACKAGE_PATH" ]; then
    if [ -d "/home/ma-user/Ascend/ascend-toolkit/latest" ]; then
        export ASCEND_CANN_PACKAGE_PATH="/home/ma-user/Ascend/ascend-toolkit/latest"
    elif [ -d "/usr/local/Ascend/ascend-toolkit/latest" ]; then
        export ASCEND_CANN_PACKAGE_PATH="/usr/local/Ascend/ascend-toolkit/latest"
    else
        echo "[ERROR] ASCEND_CANN_PACKAGE_PATH not set"
        exit 1
    fi
fi
echo "[INFO] ASCEND_CANN_PACKAGE_PATH: $ASCEND_CANN_PACKAGE_PATH"

# 清理旧的构建文件
echo ""
echo "[STEP 1] 清理旧的构建文件..."
rm -rf build_out

# 配置 CMake
echo ""
echo "[STEP 2] 配置 CMake..."
cmake --preset default

# 显示生成的 autogen 文件
echo ""
echo "[STEP 3] 检查 autogen 目录..."
if [ -d "build_out/autogen" ]; then
    echo "autogen 目录内容:"
    ls -la build_out/autogen/
    echo ""
    if [ -f "build_out/autogen/aic-ascend910b-ops-info.ini" ]; then
        echo "aic-ascend910b-ops-info.ini 内容:"
        cat build_out/autogen/aic-ascend910b-ops-info.ini
    fi
else
    echo "[WARN] autogen 目录不存在"
fi

# 编译 (详细输出)
echo ""
echo "[STEP 4] 编译 (VERBOSE=1)..."
cmake --build build_out -j$(nproc) -- VERBOSE=1 2>&1 | tee build.log

# 检查 kernel 编译结果
echo ""
echo "[STEP 5] 检查 kernel 编译结果..."
if [ -d "build_out/op_kernel/binary" ]; then
    echo "binary 目录内容:"
    find build_out/op_kernel/binary -type f -name "*.o" -o -name "*.json" | head -20
else
    echo "[WARN] binary 目录不存在"
    echo "请检查 build.log 中的错误信息"
fi

# 检查 ops info
echo ""
echo "[STEP 6] 检查 ops info 配置..."
if [ -f "build_out/op_kernel/tbe/op_info_cfg/ai_core/ascend910b/aic-ascend910b-ops-info.json" ]; then
    echo "aic-ascend910b-ops-info.json 内容:"
    cat build_out/op_kernel/tbe/op_info_cfg/ai_core/ascend910b/aic-ascend910b-ops-info.json
else
    echo "[WARN] ops-info.json 不存在"
fi

echo ""
echo "=========================================="
echo "调试构建完成"
echo "详细日志保存在: build.log"
echo "=========================================="
