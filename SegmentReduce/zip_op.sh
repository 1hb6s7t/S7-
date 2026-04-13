#!/bin/bash
# SegmentReduce 算子打包脚本
# 
# 将算子打包成可提交的 zip 格式

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# 获取 .run 文件
RUN_FILE=$(ls build_out/custom_opp_*.run 2>/dev/null | head -1)

if [ -z "$RUN_FILE" ]; then
    echo "[ERROR] No .run file found. Please build first."
    echo "Run: ./build.sh"
    exit 1
fi

# 创建打包目录（按提交规范）
PACK_DIR="SegmentReduce_zip"
rm -rf "$PACK_DIR"
mkdir -p "$PACK_DIR/SegmentReduce/op_host"
mkdir -p "$PACK_DIR/SegmentReduce/op_kernel"

# 复制必要文件
echo "[INFO] Copying files..."

# 复制 .run 文件
cp "$RUN_FILE" "$PACK_DIR/SegmentReduce/"

# 仅保留 op_host/op_kernel 与必须文件（符合文件结构.md）
cp op_host/segment_reduce.cpp "$PACK_DIR/SegmentReduce/op_host/"
cp op_host/segment_reduce_tiling.h "$PACK_DIR/SegmentReduce/op_host/"
cp op_host/CMakeLists.txt "$PACK_DIR/SegmentReduce/op_host/"

cp op_kernel/segment_reduce.cpp "$PACK_DIR/SegmentReduce/op_kernel/"
cp op_kernel/CMakeLists.txt "$PACK_DIR/SegmentReduce/op_kernel/"

# 打包
echo "[INFO] Creating zip file..."
cd "$PACK_DIR"
zip -r "../SegmentReduce.zip" SegmentReduce/
cd ..

# 清理临时目录
rm -rf "$PACK_DIR"

echo "[INFO] Package created: SegmentReduce.zip"
echo "[INFO] Contents:"
unzip -l SegmentReduce.zip
