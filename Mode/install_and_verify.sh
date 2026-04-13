#!/bin/bash
# Mode 算子安装和验证脚本

set -e

echo "=========================================="
echo "Mode 算子安装和验证"
echo "=========================================="

cd /home/ma-user/work/Mode

# 1. 设置环境变量
export LD_LIBRARY_PATH=$ASCEND_OPP_PATH/vendors/customize/op_api/lib/:$LD_LIBRARY_PATH

# 2. 检查 .run 文件是否已安装
echo ""
echo ">>> 1. 检查 .run 文件安装 <<<"
if [ -f "build_out/custom_opp_*.run" ]; then
    echo "找到 .run 文件，正在安装..."
    ./build_out/custom_opp_*.run
    echo "[PASS] .run 文件安装完成"
else
    echo "[WARNING] 未找到 .run 文件，跳过安装"
fi

# 3. 生成 .whl 文件
echo ""
echo ">>> 2. 生成 .whl 文件 <<<"
if [ -d "dist" ] && [ -n "$(ls dist/custom_ops*.whl 2>/dev/null)" ]; then
    echo "已存在 .whl 文件，跳过生成"
else
    echo "正在生成 .whl 文件..."
    python3 setup.py build bdist_wheel
    if [ $? -ne 0 ]; then
        echo "[ERROR] .whl 文件生成失败！"
        exit 1
    fi
    echo "[PASS] .whl 文件生成成功"
fi

# 4. 安装 .whl 文件
echo ""
echo ">>> 3. 安装 .whl 文件 <<<"
whl_file=$(ls dist/custom_ops*.whl 2>/dev/null | head -1)
if [ -z "$whl_file" ] || [ ! -f "$whl_file" ]; then
    echo "[ERROR] 未找到 .whl 文件！"
    exit 1
fi

echo "安装: $whl_file"
pip3 install "$whl_file" --force-reinstall --no-deps
if [ $? -ne 0 ]; then
    echo "[ERROR] .whl 文件安装失败！"
    exit 1
fi
echo "[PASS] .whl 文件安装成功"

# 5. 验证安装
echo ""
echo ">>> 4. 验证安装 <<<"
python3 verify_installation.py
if [ $? -ne 0 ]; then
    echo "[ERROR] 安装验证失败！"
    exit 1
fi

echo ""
echo "=========================================="
echo "[SUCCESS] Mode 算子安装和验证完成！"
echo "=========================================="

