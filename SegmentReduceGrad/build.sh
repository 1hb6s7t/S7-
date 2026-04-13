#!/bin/bash
# SegmentReduceGrad 算子编译脚本
# 功能：清理旧文件 -> 编译算子 -> 安装算子

set -e

echo "=========================================="
echo "SegmentReduceGrad 算子编译安装脚本"
echo "=========================================="

# 设置环境变量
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

echo "[INFO] Using ASCEND_HOME_PATH: $ASCEND_HOME_PATH"
script_path=$(realpath $(dirname $0))
cd "$script_path"

BUILD_DIR="build_out"
HOST_NATIVE_DIR="host_native_tiling"

# 如果 cmake/util 目录不存在，从 SegmentReduce 复制
if [ ! -d "$script_path/cmake/util" ]; then
    echo "[INFO] Copying cmake/util from SegmentReduce..."
    if [ -d "$script_path/../SegmentReduce/cmake/util" ]; then
        cp -r "$script_path/../SegmentReduce/cmake/util" "$script_path/cmake/"
    else
        echo "[ERROR] cmake/util directory not found. Please copy from another operator project."
        exit 1
    fi
fi

# 给所有脚本文件添加执行权限
find "$script_path/cmake/util" -name "*.sh" -type f -exec chmod +x {} \; 2>/dev/null || true

# ==========================================
# 步骤1: 清理所有旧的编译文件
# ==========================================
echo ""
echo "[STEP 1/3] 清理旧的编译文件..."
rm -rf build_out
rm -rf dist
rm -rf build
rm -rf *.egg-info
rm -rf __pycache__
rm -rf extension/__pycache__
rm -rf PROF*
rm -rf host_native_tiling
echo "[INFO] 清理完成"

# ==========================================
# 步骤2: 编译算子
# ==========================================
echo ""
echo "[STEP 2/3] 编译算子..."
mkdir -p build_out

# 解析 CMakePresets.json
opts=$(python3 $script_path/cmake/util/preset_parse.py $script_path/CMakePresets.json 2>/dev/null)
if [ $? -ne 0 ]; then
    opts="-DASCEND_CANN_PACKAGE_PATH=$ASCEND_HOME_PATH -DASCEND_COMPUTE_UNIT=ascend910b"
fi

ENABLE_CROSS="-DENABLE_CROSS_COMPILE=True"
ENABLE_BINARY="-DENABLE_BINARY_PACKAGE=True"
ENABLE_LIBRARY="-DASCEND_PACK_SHARED_LIBRARY=True"
cmake_version=$(cmake --version | grep "cmake version" | awk '{print $3}')

target=package
if [ "$1"x != ""x ]; then target=$1; fi
if [[ $opts =~ $ENABLE_LIBRARY ]]; then target=install; fi

if [[ $opts =~ $ENABLE_CROSS ]] && [[ $opts =~ $ENABLE_BINARY ]]
then
    if [ "$cmake_version" \< "3.19.0" ] ; then
        cmake -S . -B "$BUILD_DIR" $opts -DENABLE_CROSS_COMPILE=0
    else
        cmake -S . -B "$BUILD_DIR" --preset=default -DENABLE_CROSS_COMPILE=0
    fi
    cmake --build "$BUILD_DIR" --target cust_optiling
    mkdir $BUILD_DIR/$HOST_NATIVE_DIR
    cp $(find $BUILD_DIR -name "libcust_opmaster_rt2.0.so") $BUILD_DIR/$HOST_NATIVE_DIR
    cp -r $BUILD_DIR/$HOST_NATIVE_DIR .
    rm -rf $BUILD_DIR/*
    mv $HOST_NATIVE_DIR $BUILD_DIR
    host_native_tiling_lib=$(realpath $(find $BUILD_DIR -type f -name "libcust_opmaster_rt2.0.so"))
    if [ "$cmake_version" \< "3.19.0" ] ; then
        cmake -S . -B "$BUILD_DIR" $opts -DHOST_NATIVE_TILING_LIB=$host_native_tiling_lib
    else
        cmake -S . -B "$BUILD_DIR" --preset=default -DHOST_NATIVE_TILING_LIB=$host_native_tiling_lib
    fi
    cmake --build "$BUILD_DIR" --target binary -j$(nproc)
    cmake --build "$BUILD_DIR" --target $target -j$(nproc)
else
    if [ "$cmake_version" \< "3.19.0" ] ; then
        cmake -S . -B "$BUILD_DIR" $opts
    else
        cmake -S . -B "$BUILD_DIR" --preset=default
    fi
    cmake --build "$BUILD_DIR" --target binary -j$(nproc)
    cmake --build "$BUILD_DIR" --target $target -j$(nproc)
fi

# 检查编译结果
if [ ! -f build_out/custom_opp_*.run ]; then
    echo "[ERROR] 编译失败，未生成 .run 文件"
    exit 1
fi
echo "[INFO] 编译成功: $(ls build_out/custom_opp_*.run)"

# ==========================================
# 步骤3: 安装算子
# ==========================================
echo ""
echo "[STEP 3/3] 安装算子..."

# 安装 .run 包
RUN_FILE=$(ls build_out/custom_opp_*.run 2>/dev/null | head -1)
if [ -n "$RUN_FILE" ]; then
    echo "[INFO] 安装算子包: $RUN_FILE"
    bash "$RUN_FILE" --quiet || bash "$RUN_FILE"
    echo "[INFO] 算子包安装完成"
fi

# 生成并安装 Python wheel (如果有 setup.py)
if [ -f "setup.py" ]; then
    echo "[INFO] 生成 Python wheel..."
    python3 setup.py build bdist_wheel
    WHL_FILE=$(ls dist/custom_ops*.whl 2>/dev/null | head -1)
    if [ -n "$WHL_FILE" ]; then
        echo "[INFO] 安装 Python wheel: $WHL_FILE"
        pip3 install "$WHL_FILE" --force-reinstall
        echo "[INFO] Python wheel 安装完成"
    fi
fi

echo ""
echo "=========================================="
echo "[SUCCESS] SegmentReduceGrad 算子编译安装完成！"
echo "=========================================="
