#!/bin/bash
# Mode 算子完整重新编译和部署脚本
# 用于修改 mode.cpp 后的完全重新编译

set -e  # 遇到错误立即退出

echo "=========================================="
echo "Mode 算子 - 完整重新编译和部署"
echo "=========================================="
echo ""

# ============================================
# 1. 进入工作目录
# ============================================
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
cd "$SCRIPT_DIR"
echo "[1/7] 当前工作目录: $(pwd)"
echo ""

# ============================================
# 2. 完全清理旧的编译文件和配置
# ============================================
echo "[2/7] 清理所有旧的编译文件和配置..."
rm -rf build_out
rm -rf host_native_tiling
rm -rf CMakeCache.txt
rm -rf CMakeFiles
rm -rf cmake_install.cmake
rm -rf Makefile
find . -name "*.o" -type f -delete 2>/dev/null || true
find . -name "*.a" -type f -delete 2>/dev/null || true
find . -name "*.so" -type f -delete 2>/dev/null || true
echo "  ✓ 清理完成"
echo ""

# ============================================
# 3. 检查环境变量
# ============================================
echo "[3/7] 检查环境变量..."
if [ -z "$ASCEND_HOME_PATH" ]; then 
    if [ -d "/usr/local/Ascend/ascend-toolkit/latest" ]; then
        export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
    elif [ -d "/home/ma-user/Ascend/ascend-toolkit/latest" ]; then
        export ASCEND_HOME_PATH=/home/ma-user/Ascend/ascend-toolkit/latest
    else
        echo "[ERROR] ASCEND_HOME_PATH not set and cannot find default path"
        exit 1
    fi
fi
echo "  ✓ ASCEND_HOME_PATH: $ASCEND_HOME_PATH"
echo ""

# ============================================
# 4. 重新编译（包含 kernel 二进制）
# ============================================
echo "[4/7] 开始重新编译算子..."
echo "  这可能需要几分钟时间..."
bash build.sh
if [ $? -ne 0 ]; then
    echo "[ERROR] 编译失败！"
    exit 1
fi
echo "  ✓ 编译完成"
echo ""

# ============================================
# 5. 进入 build_out 目录
# ============================================
cd build_out
echo "[5/7] 进入 build_out 目录"
echo ""

# ============================================
# 6. 执行 make install（安装文件到 packages 目录）
# ============================================
echo "[6/7] 安装文件到 packages 目录..."
make install
if [ $? -ne 0 ]; then
    echo "[ERROR] make install 失败！"
    exit 1
fi
echo "  ✓ 安装完成"
echo ""

# ============================================
# 7. 确保脚本有执行权限并生成 .run 文件
# ============================================
echo "[7/7] 生成 .run 安装包..."
chmod +x ../cmake/util/*.sh 2>/dev/null || true
chmod +x ../cmake/util/makeself/*.sh 2>/dev/null || true

# 生成 .run 文件
cpack
if [ $? -ne 0 ]; then
    echo "[ERROR] cpack 失败！"
    exit 1
fi

# 验证 .run 文件
if ls *.run 1> /dev/null 2>&1; then
    echo ""
    echo "=========================================="
    echo "[SUCCESS] .run 文件生成成功！"
    echo "=========================================="
    ls -lh *.run
    echo ""
    echo "生成的 .run 文件路径:"
    echo "  $(pwd)/$(ls *.run | head -1)"
    echo ""
else
    echo "[ERROR] .run 文件生成失败！"
    exit 1
fi

# ============================================
# 8. 返回上级目录
# ============================================
cd ..

echo ""
echo "=========================================="
echo "编译和部署完成！"
echo "=========================================="
echo ""
echo "下一步操作："
echo "  1. 安装算子: ./build_out/custom_opp_*.run"
echo "  2. 本地测试: bash run.sh 1"
echo "  3. 打包提交: bash zip_op.sh"
echo ""

