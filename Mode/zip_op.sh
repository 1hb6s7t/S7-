#!/bin/bash
# Mode 算子打包脚本
# 用法: bash zip_op.sh

op_name="Mode"

# 获取脚本所在目录
script_dir=$(dirname "$(realpath "$0")")
cd "$script_dir"

echo "开始打包 ${op_name} 算子..."

# 清理旧的打包文件
rm -rf ${op_name}_zip ${op_name}.zip

# 创建打包目录
mkdir -p ${op_name}_zip

# 复制 op_host 目录（只复制需要的文件）
mkdir -p ${op_name}_zip/op_host
cp op_host/CMakeLists.txt ${op_name}_zip/op_host/
cp op_host/mode.cpp ${op_name}_zip/op_host/
cp op_host/mode_tiling.h ${op_name}_zip/op_host/

# 复制 op_kernel 目录（只复制需要的文件）
mkdir -p ${op_name}_zip/op_kernel
cp op_kernel/CMakeLists.txt ${op_name}_zip/op_kernel/
cp op_kernel/mode.cpp ${op_name}_zip/op_kernel/

# 复制 .run 安装包
if ls build_out/custom_*.run 1> /dev/null 2>&1; then
    cp build_out/custom_*.run ${op_name}_zip/
    echo "已复制 .run 安装包"
else
    echo "[警告] 未找到 .run 文件，请先执行 bash build.sh 编译"
fi

# 打包文件
zip -r ${op_name}.zip ${op_name}_zip

# 清理临时目录
rm -rf ${op_name}_zip

echo ""
echo "=========================================="
echo "打包完成！"
echo "生成文件: ${script_dir}/${op_name}.zip"
echo ""
echo "压缩包内容结构:"
echo "${op_name}_zip/"
echo "├── custom_opp_*.run"
echo "├── op_host/"
echo "│   ├── CMakeLists.txt"
echo "│   ├── mode.cpp"
echo "│   └── mode_tiling.h"
echo "└── op_kernel/"
echo "    ├── CMakeLists.txt"
echo "    └── mode.cpp"
echo "=========================================="