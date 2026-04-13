/**
 * SegmentReduce 算子 Kernel 实现
 * 
 * 完全对齐 PyTorch segment_reduce 的实现逻辑
 * 参考: pytorch/aten/src/ATen/native/SegmentReduce.cpp
 */

#include "kernel_operator.h"

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 1;
constexpr uint32_t BLOCK_SIZE = 32;

// Reduce 类型枚举（与 PyTorch ReductionType 对应）
constexpr int32_t REDUCE_SUM = 0;
constexpr int32_t REDUCE_MEAN = 1;
constexpr int32_t REDUCE_MAX = 2;
constexpr int32_t REDUCE_MIN = 3;
constexpr int32_t REDUCE_PROD = 4;

// 累加类型：Ascend C 不允许 half/bfloat16 直接运算，必须用 float 累加
// 注意：这与 PyTorch 行为有差异（PyTorch 在原类型累加），可能导致精度差异
template <typename T>
struct AccType {
    typedef T type;
};

template <>
struct AccType<half> {
    typedef float type;
};

template <>
struct AccType<bfloat16_t> {
    typedef float type;
};

// BF16 <-> Float 位转换函数（绕过编译器不支持的直接类型转换）
__aicore__ inline float BF16ToFloat(bfloat16_t val) {
    // BF16 是 float32 的高 16 位
    union { uint16_t u16; bfloat16_t bf; } src;
    union { uint32_t u32; float f; } dst;
    src.bf = val;
    dst.u32 = static_cast<uint32_t>(src.u16) << 16;
    return dst.f;
}

__aicore__ inline bfloat16_t FloatToBF16(float val) {
    // 使用四舍五入（round to nearest）
    union { float f; uint32_t u32; } src;
    union { uint16_t u16; bfloat16_t bf; } dst;
    src.f = val;
    // 添加 0x7FFF 以实现四舍五入（低16位的一半）
    // 这比简单截断更接近 PyTorch 的行为
    uint32_t rounded = src.u32 + 0x7FFF;
    dst.u16 = static_cast<uint16_t>(rounded >> 16);
    return dst.bf;
}

// 通用类型转换辅助函数
template <typename SrcT, typename DstT>
__aicore__ inline DstT ConvertTo(SrcT val) {
    return static_cast<DstT>(val);
}

// 特化：bfloat16_t -> float（bf16 需要位操作）
template <>
__aicore__ inline float ConvertTo<bfloat16_t, float>(bfloat16_t val) {
    return BF16ToFloat(val);
}

// 特化：float -> bfloat16_t（bf16 需要位操作）
template <>
__aicore__ inline bfloat16_t ConvertTo<float, bfloat16_t>(float val) {
    return FloatToBF16(val);
}

// 特化：half -> float（使用标准转换）
template <>
__aicore__ inline float ConvertTo<half, float>(half val) {
    return static_cast<float>(val);
}

// 特化：float -> half（使用标准转换）
template <>
__aicore__ inline half ConvertTo<float, half>(float val) {
    return static_cast<half>(val);
}

// 特化：float -> float（恒等）
template <>
__aicore__ inline float ConvertTo<float, float>(float val) {
    return val;
}

// 特化：half -> half（恒等）
template <>
__aicore__ inline half ConvertTo<half, half>(half val) {
    return val;
}

// 特化：bfloat16_t -> bfloat16_t（恒等）
template <>
__aicore__ inline bfloat16_t ConvertTo<bfloat16_t, bfloat16_t>(bfloat16_t val) {
    return val;
}

// IEEE 754 特殊值生成
__aicore__ inline float MakeNaN() {
    union { uint32_t u; float f; } x;
    x.u = 0x7FC00000U;  // quiet NaN
    return x.f;
}

__aicore__ inline float MakePosInf() {
    union { uint32_t u; float f; } x;
    x.u = 0x7F800000U;  // +Inf
    return x.f;
}

__aicore__ inline float MakeNegInf() {
    union { uint32_t u; float f; } x;
    x.u = 0xFF800000U;  // -Inf
    return x.f;
}

/**
 * KernelSegmentReduce: 主处理类
 * 严格按照 PyTorch 的索引计算方式实现
 */
template<typename T, typename IndexT>
class KernelSegmentReduce {
public:
    __aicore__ inline KernelSegmentReduce() {}
    
    __aicore__ inline void Init(GM_ADDR data, GM_ADDR lengths, GM_ADDR offsets, GM_ADDR initial,
                                GM_ADDR output, GM_ADDR workspace,
                                uint32_t totalDataNum, uint32_t segmentCount,
                                uint32_t axisSize, int32_t reduceType,
                                uint32_t outerNum, uint32_t innerNum,
                                uint32_t bigNum, uint32_t bigLength, uint32_t smallLength,
                                bool useLengths, uint32_t lengthsStride, uint32_t offsetsStride,
                                bool hasInitial, TPipe* pipeIn) {
        this->segmentCount = segmentCount;
        this->axisSize = axisSize;
        this->reduceType = reduceType;
        this->outerNum = outerNum;
        this->innerNum = innerNum;
        this->useLengths = useLengths;
        this->lengthsStride = lengthsStride;
        this->offsetsStride = offsetsStride;
        this->hasInitial = hasInitial;
        
        // 计算当前核心的任务范围
        uint32_t coreDataNum;
        uint32_t coreOffset;
        if (GetBlockIdx() < bigNum) {
            coreDataNum = bigLength;
            coreOffset = bigLength * GetBlockIdx();
        } else {
            coreDataNum = smallLength;
            coreOffset = bigLength * bigNum + smallLength * (GetBlockIdx() - bigNum);
        }
        
        this->loopCount = coreDataNum;
        this->startOffset = coreOffset;
        
        // 设置全局内存指针
        dataGm.SetGlobalBuffer((__gm__ T*)data);
        outputGm.SetGlobalBuffer((__gm__ T*)output);
        
        // lengths/offsets 支持 int32/int64（通过 TilingKey 分发到不同 IndexT）
        if (useLengths && lengths != nullptr) {
            lengthsGm.SetGlobalBuffer((__gm__ IndexT*)lengths);
        }
        if (!useLengths && offsets != nullptr) {
            offsetsGm.SetGlobalBuffer((__gm__ IndexT*)offsets);
        }
        
        // 处理 initial
        if (hasInitial && initial != nullptr) {
            // initial 固定使用 float32（与赛题规范一致）
            initialGm.SetGlobalBuffer((__gm__ float*)initial);
            initialScalar = ConvertTo<float, AT>(initialGm.GetValue(0));
            initialProvided = true;
        } else {
            initialScalar = GetDefaultInitialValue();
            initialProvided = false;
        }
        
        // 初始化输出队列
        if (this->loopCount > 0) {
            pipeIn->InitBuffer(outQueue, BUFFER_NUM, BLOCK_SIZE);
        }
    }
    
    __aicore__ inline void Process() {
        for (uint32_t i = 0; i < this->loopCount; i++) {
            Compute(i);
            CopyOut(i);
        }
    }

private:
    typedef typename AccType<T>::type AT;

    __aicore__ inline AT GetDefaultInitialValue() {
        if (reduceType == REDUCE_SUM || reduceType == REDUCE_MEAN) {
            return ConvertTo<float, AT>(0.0f);
        } else if (reduceType == REDUCE_MAX) {
            return ConvertTo<float, AT>(MakeNegInf());
        } else if (reduceType == REDUCE_MIN) {
            return ConvertTo<float, AT>(MakePosInf());
        } else if (reduceType == REDUCE_PROD) {
            return ConvertTo<float, AT>(1.0f);
        }
        return ConvertTo<float, AT>(0.0f);
    }

    __aicore__ inline bool IsNaN(AT x) {
        return !(x == x);
    }
    
    __aicore__ inline AT ApplyReduce(AT accumulated, AT value) {
        if (reduceType == REDUCE_SUM || reduceType == REDUCE_MEAN) {
            return accumulated + value;
        } else if (reduceType == REDUCE_MAX) {
            // PyTorch: NaN 优先传播
            if (IsNaN(value)) return value;
            if (IsNaN(accumulated)) return accumulated;
            return (value > accumulated) ? value : accumulated;
        } else if (reduceType == REDUCE_MIN) {
            if (IsNaN(value)) return value;
            if (IsNaN(accumulated)) return accumulated;
            return (value < accumulated) ? value : accumulated;
        } else if (reduceType == REDUCE_PROD) {
            return accumulated * value;
        }
        return accumulated;
    }
    
    // 使用 segmentLength 计算 mean（对齐 PyTorch: initial_value / segment_length）
    __aicore__ inline AT FinalizeReduce(AT accumulated, int64_t segmentLength) {
        if (reduceType == REDUCE_MEAN) {
            if (segmentLength == 0 && !initialProvided) {
                return ConvertTo<float, AT>(MakeNaN());
            } else if (segmentLength > 0 && !IsNaN(accumulated)) {
                return accumulated / ConvertTo<float, AT>(static_cast<float>(segmentLength));
            }
        }
        return accumulated;
    }
    
    __aicore__ inline void Compute(uint32_t progress) {
        LocalTensor<T> outLocal = outQueue.AllocTensor<T>();
        
        // 计算当前输出元素的多维索引
        // PyTorch 布局: output[outer_idx][dim_idx][inner_idx]
        uint32_t outputIdx = startOffset + progress;
        
        uint32_t outerIdx, segIdx, innerIdx;
        if (segmentCount == 0) {
            // 没有段，直接返回默认值
            AT result = initialProvided ? initialScalar : GetDefaultInitialValue();
            if (reduceType == REDUCE_MEAN && !initialProvided) {
                result = ConvertTo<float, AT>(MakeNaN());
            }
            T outVal = ConvertTo<AT, T>(result);
            outLocal.SetValue(0, outVal);
            outQueue.EnQue<T>(outLocal);
            return;
        }
        
        // 计算三维索引（对齐 PyTorch 的 outer_idx, dim_idx, inner_idx）
        if (innerNum <= 1) {
            // axis 是最后一维或 innerNum==1
            outerIdx = outputIdx / segmentCount;
            segIdx = outputIdx % segmentCount;
            innerIdx = 0;
        } else {
            outerIdx = outputIdx / (segmentCount * innerNum);
            uint32_t rem = outputIdx % (segmentCount * innerNum);
            segIdx = rem / innerNum;
            innerIdx = rem % innerNum;
        }
        
        // 防御性检查：确保索引在有效范围内
        if (outerIdx >= outerNum) {
            outerIdx = outerNum > 0 ? outerNum - 1 : 0;
        }
        if (segIdx >= segmentCount) {
            segIdx = segmentCount > 0 ? segmentCount - 1 : 0;
        }
        if (innerIdx >= innerNum && innerNum > 0) {
            innerIdx = innerNum - 1;
        }
        
        // 获取段的起始和长度
        int64_t segmentStart = 0;
        int64_t segmentLength = 0;
        
        if (useLengths) {
            // lengths 模式：累加前面段的长度
            uint32_t lengthsBase = (lengthsStride == 0) ? 0 : (outerIdx * lengthsStride);
            
            // 计算 segment_start = sum(lengths[0:segIdx])
            for (uint32_t s = 0; s < segIdx && s < segmentCount; s++) {
                int64_t len = static_cast<int64_t>(lengthsGm.GetValue(lengthsBase + s));
                if (len > 0) {
                    segmentStart += len;
                }
                // 防止无限累加
                if (segmentStart >= static_cast<int64_t>(axisSize)) {
                    segmentStart = static_cast<int64_t>(axisSize);
                    break;
                }
            }
            
            // 获取当前段长度
            int64_t len = static_cast<int64_t>(lengthsGm.GetValue(lengthsBase + segIdx));
            segmentLength = (len > 0) ? len : 0;
        } else {
            // offsets 模式：直接读取起止位置
            uint32_t offsetsBase = (offsetsStride == 0) ? 0 : (outerIdx * offsetsStride);
            
            int64_t start = static_cast<int64_t>(offsetsGm.GetValue(offsetsBase + segIdx));
            int64_t end = static_cast<int64_t>(offsetsGm.GetValue(offsetsBase + segIdx + 1));
            
            // 边界保护（PyTorch 对 unsafe=false 的检查）
            if (start < 0) start = 0;
            if (end < start) end = start;
            if (start > static_cast<int64_t>(axisSize)) start = static_cast<int64_t>(axisSize);
            if (end > static_cast<int64_t>(axisSize)) end = static_cast<int64_t>(axisSize);
            
            segmentStart = start;
            segmentLength = end - start;
        }
        
        // 最终边界检查
        if (segmentStart < 0) segmentStart = 0;
        if (segmentStart > static_cast<int64_t>(axisSize)) segmentStart = static_cast<int64_t>(axisSize);
        if (segmentLength < 0) segmentLength = 0;
        if (segmentStart + segmentLength > static_cast<int64_t>(axisSize)) {
            segmentLength = static_cast<int64_t>(axisSize) - segmentStart;
        }
        
        // ===== Step 1: 初始化结果 =====
        AT result;
        if (initialProvided) {
            result = initialScalar;
        } else if (reduceType == REDUCE_MAX) {
            result = ConvertTo<float, AT>(MakeNegInf());
        } else if (reduceType == REDUCE_MIN) {
            result = ConvertTo<float, AT>(MakePosInf());
        } else if (reduceType == REDUCE_SUM || reduceType == REDUCE_MEAN) {
            result = ConvertTo<float, AT>(0.0f);
        } else if (reduceType == REDUCE_PROD) {
            result = ConvertTo<float, AT>(1.0f);
        } else {
            result = ConvertTo<float, AT>(0.0f);
        }
        
        // ===== Step 2: 执行归约 =====
        // PyTorch 索引公式:
        // data_index = outer_idx * data_stride_axis * data_size_axis + j * data_stride_axis + inner_idx
        // 对于连续张量: data_stride_axis = innerNum, data_size_axis = axisSize
        // => data_index = outer_idx * innerNum * axisSize + j * innerNum + inner_idx
        
        if (segmentLength > 0 && axisSize > 0) {
            for (int64_t j = segmentStart; j < segmentStart + segmentLength; j++) {
                // 计算数据索引（完全对齐 PyTorch）
                int64_t dataIndex;
                if (innerNum <= 1) {
                    dataIndex = static_cast<int64_t>(outerIdx) * static_cast<int64_t>(axisSize) + j;
                } else {
                    dataIndex = static_cast<int64_t>(outerIdx) * static_cast<int64_t>(innerNum) * static_cast<int64_t>(axisSize) 
                              + j * static_cast<int64_t>(innerNum) 
                              + static_cast<int64_t>(innerIdx);
                }
                
                T rawVal = dataGm.GetValue(static_cast<uint32_t>(dataIndex));
                AT val = ConvertTo<T, AT>(rawVal);
                result = ApplyReduce(result, val);
                
                // 模拟 PyTorch 的累加精度：每次累加后转回原类型再转回累加类型
                // 对于 half/bfloat16，这会引入中间舍入误差，与 PyTorch 行为一致
                // 对于 float32，ConvertTo<float,float> 是恒等操作，无性能影响
                T tempT = ConvertTo<AT, T>(result);
                result = ConvertTo<T, AT>(tempT);
            }
        }
        
        // ===== Step 3: 完成归约 =====
        // 使用 segmentLength 计算 mean（对齐 PyTorch）
        result = FinalizeReduce(result, segmentLength);
        
        T outVal = ConvertTo<AT, T>(result);
        outLocal.SetValue(0, outVal);
        outQueue.EnQue<T>(outLocal);
    }
    
    __aicore__ inline void CopyOut(uint32_t progress) {
        LocalTensor<T> outLocal = outQueue.DeQue<T>();
        uint32_t gmOffset = startOffset + progress;
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
        DataCopyPad(outputGm[gmOffset], outLocal, copyParams);
        outQueue.FreeTensor(outLocal);
    }

private:
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueue;
    GlobalTensor<T> dataGm;
    GlobalTensor<IndexT> lengthsGm;
    GlobalTensor<IndexT> offsetsGm;
    GlobalTensor<float> initialGm;
    GlobalTensor<T> outputGm;
    
    uint32_t segmentCount;
    uint32_t axisSize;
    int32_t reduceType;
    uint32_t outerNum;
    uint32_t innerNum;
    uint32_t loopCount;
    uint32_t startOffset;
    bool useLengths;
    uint32_t lengthsStride;
    uint32_t offsetsStride;
    bool hasInitial;
    bool initialProvided;
    AT initialScalar;
};

/**
 * Kernel 入口函数
 * TilingKey=1: int32 lengths/offsets
 * TilingKey=2: int64 lengths/offsets（兼容 PyTorch 默认）
 */
extern "C" __global__ __aicore__ void segment_reduce(
    GM_ADDR data, GM_ADDR lengths, GM_ADDR indices, GM_ADDR offsets, GM_ADDR initial,
    GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling) {
    
    GET_TILING_DATA(tiling_data, tiling);
    TPipe pipe;
    
    if (TILING_KEY_IS(1)) {
        // int32 lengths/offsets
        KernelSegmentReduce<DTYPE_DATA, int32_t> op;
        op.Init(data, lengths, offsets, initial, output, workspace,
                tiling_data.totalDataNum, tiling_data.segmentCount,
                tiling_data.axisSize, tiling_data.reduceType,
                tiling_data.outerNum, tiling_data.innerNum,
                tiling_data.bigNum, tiling_data.bigLength, tiling_data.smallLength,
                tiling_data.useLengths, tiling_data.lengthsStride, tiling_data.offsetsStride,
                tiling_data.hasInitial, &pipe);
        op.Process();
    } else if (TILING_KEY_IS(2)) {
        // int64 lengths/offsets
        KernelSegmentReduce<DTYPE_DATA, int64_t> op;
        op.Init(data, lengths, offsets, initial, output, workspace,
                tiling_data.totalDataNum, tiling_data.segmentCount,
                tiling_data.axisSize, tiling_data.reduceType,
                tiling_data.outerNum, tiling_data.innerNum,
                tiling_data.bigNum, tiling_data.bigLength, tiling_data.smallLength,
                tiling_data.useLengths, tiling_data.lengthsStride, tiling_data.offsetsStride,
                tiling_data.hasInitial, &pipe);
        op.Process();
    }
}
