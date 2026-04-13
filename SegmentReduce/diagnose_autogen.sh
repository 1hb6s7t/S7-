#!/bin/bash
# 诊断 autogen 生成问题的脚本

echo "=========================================="
echo "SegmentReduce autogen 诊断"
echo "=========================================="

AUTOGEN_DIR="build_out/autogen"

# 检查 autogen 目录
if [ ! -d "$AUTOGEN_DIR" ]; then
    echo "[ERROR] $AUTOGEN_DIR 目录不存在"
    echo "请先运行 ./build.sh 生成 autogen 文件"
    exit 1
fi

echo ""
echo "[1] autogen 目录内容："
ls -la "$AUTOGEN_DIR/"

echo ""
echo "[2] aclnn_segment_reduce.cpp 前 100 行："
if [ -f "$AUTOGEN_DIR/aclnn_segment_reduce.cpp" ]; then
    head -100 "$AUTOGEN_DIR/aclnn_segment_reduce.cpp"
else
    echo "[ERROR] aclnn_segment_reduce.cpp 不存在"
fi

echo ""
echo "[3] 搜索 socSupportInfo 相关定义："
grep -n "socSupportInfo\|OpSocSupportInfo" "$AUTOGEN_DIR/aclnn_segment_reduce.cpp" 2>/dev/null || echo "未找到"

echo ""
echo "[4] 搜索其他可能包含 socSupportInfo 的文件："
grep -l "socSupportInfo" "$AUTOGEN_DIR/"* 2>/dev/null || echo "未找到"

echo ""
echo "[5] op_proto.cc 中的 AddConfig 相关内容："
if [ -f "$AUTOGEN_DIR/op_proto.cc" ]; then
    grep -n "AddConfig\|socSupport\|910b" "$AUTOGEN_DIR/op_proto.cc" 2>/dev/null | head -20
else
    echo "[ERROR] op_proto.cc 不存在"
fi

echo ""
echo "[6] CANN 版本信息："
if [ -n "$ASCEND_CANN_PACKAGE_PATH" ]; then
    echo "ASCEND_CANN_PACKAGE_PATH=$ASCEND_CANN_PACKAGE_PATH"
    cat "$ASCEND_CANN_PACKAGE_PATH/version.info" 2>/dev/null || echo "无法读取版本信息"
else
    echo "ASCEND_CANN_PACKAGE_PATH 未设置"
fi

echo ""
echo "=========================================="
echo "诊断完成，请将以上输出发送给开发人员"
echo "=========================================="
