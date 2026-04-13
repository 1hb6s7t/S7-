# SegmentReduce 算子测试说明

## Windows 编码，Linux 测试流程

由于算子开发是在 Windows 上进行，而测试是在 Linux（昇腾设备）上运行，以下是完整的测试流程。

## 目录结构

```
SegmentReduce/
├── CMakeLists.txt              # 主 CMake 配置
├── CMakePresets.json           # CMake 预设配置
├── build.sh                    # 构建脚本
├── zip_op.sh                   # 打包脚本
├── run.sh                      # 测试运行脚本
├── setup.py                    # Python wheel 构建配置
├── test_op.py                  # 基础测试脚本
├── test_comprehensive.py       # 全面测试脚本
├── test_fuzz_mean.py           # mean 黑盒失败定位 fuzz 脚本（自动保存复现用例）
├── get_time.py                 # 性能计时脚本
├── cmake/                      # CMake 辅助文件
├── common/                     # 公共头文件
│   └── pytorch_npu_helper.hpp
├── extension/                  # PyTorch 扩展接口
│   └── custom_op.cpp
├── op_host/                    # Host 端代码
│   ├── CMakeLists.txt
│   ├── segment_reduce.cpp
│   └── segment_reduce_tiling.h
├── op_kernel/                  # Kernel 端代码
│   ├── CMakeLists.txt
│   └── segment_reduce.cpp
└── scripts/                    # 安装脚本
    ├── install.sh
    ├── upgrade.sh
    └── help.info
```

## 在 Linux 上测试的步骤

### 1. 上传代码到 Linux 服务器

将 SegmentReduce 目录上传到 Linux 服务器。可以使用 scp、rsync 或其他文件传输工具：

```bash
scp -r SegmentReduce/ user@server:/path/to/workspace/
```

### 2. 设置环境变量

确保 CANN 环境已正确配置：

```bash
# 设置 CANN 路径（根据实际安装路径调整）
export ASCEND_CANN_PACKAGE_PATH=/home/ma-user/Ascend/ascend-toolkit/latest
source $ASCEND_CANN_PACKAGE_PATH/bin/setenv.bash

# 设置 OPP 路径
export ASCEND_OPP_PATH=$ASCEND_CANN_PACKAGE_PATH/opp
```

### 3. 构建算子

```bash
cd SegmentReduce
chmod +x build.sh
./build.sh
```

构建成功后，会生成 `build_out/custom_opp_*.run` 文件。

### 4. 安装算子

```bash
./build.sh install

# 设置库路径
export LD_LIBRARY_PATH=$ASCEND_OPP_PATH/vendors/customize/op_api/lib/:$LD_LIBRARY_PATH
```

### 5. 构建并安装 Python wheel

```bash
./build.sh wheel
./build.sh install-wheel
```

或者使用以下命令一步完成：

```bash
python3 setup.py build bdist_wheel
pip3 install dist/custom_ops*.whl --force-reinstall
```

### 6. 运行测试

基础测试：
```bash
# 运行单个测试用例
bash run.sh 1

# 或直接运行 Python 脚本
python3 test_op.py 1
```

全面测试：
```bash
python3 test_comprehensive.py --verbose
```

快速测试：
```bash
python3 test_comprehensive.py --quick
```

#### mean 黑盒失败定位（推荐）

当官方只给出 “Case2: Run failed!” 这种黑盒结果时，优先用 fuzz 脚本在本地 NPU 上搜索并保存最小失败样例：

```bash
python3 test_fuzz_mean.py --iters 500 --seed 0 --save-failed
```

脚本会在首次失败时停止，并在 `failed_fuzz_cases/` 下保存 `.pt`（包含 data/lengths/offsets/initial/golden 等，可直接复现）。

### 7. 性能测试

使用 msprof 进行性能分析：

```bash
rm -rf PROF*
msprof --application="python3 test_op.py 1"
python3 get_time.py
```

> 说明：`extension/custom_op.cpp` 默认只执行 1 次算子调用，避免把调用方计时放大。
> 如需在 C++ 内部循环，可设置环境变量：
>
> ```bash
> export SEGMENT_REDUCE_INNER_ROUNDS=50
> ```

## 提交打包

构建完成后，使用打包脚本生成提交文件：

```bash
./zip_op.sh
```

这将生成 `SegmentReduce.zip` 文件，包含：
- custom_opp_*.run（编译后的算子包）
- op_host/（Host 端源代码）
- op_kernel/（Kernel 端源代码）

## 常见问题

### 1. 找不到 custom_ops_lib

确保已正确安装 Python wheel：
```bash
pip3 install dist/custom_ops*.whl --force-reinstall
```

### 2. 编译错误

检查 CANN 环境是否正确配置：
```bash
echo $ASCEND_CANN_PACKAGE_PATH
which ccec_compiler
```

### 3. 运行时错误

确保已设置正确的库路径：
```bash
export LD_LIBRARY_PATH=$ASCEND_OPP_PATH/vendors/customize/op_api/lib/:$LD_LIBRARY_PATH
```

### 4. 精度不通过

检查测试用例的容差设置，对于 fp16 类型的累加操作（sum, mean, prod），需要更大的容差。

## 算子支持的功能

- **数据类型**：float16, float32
- **Reduce 类型**：sum, mean, max, min, prod
- **输入方式**：lengths 或 offsets
- **维度支持**：1D, 2D, 多维张量
- **Axis 支持**：支持负数索引

## 参考文档

- PyTorch segment_reduce: https://pytorch.org/docs/stable/generated/torch.segment_reduce.html
- Ascend C 开发手册
- Ascend C API 参考
