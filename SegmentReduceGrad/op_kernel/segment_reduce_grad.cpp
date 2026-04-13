/**
 * SegmentReduceGrad 算子 Kernel 实现 - 极致性能优化版本 v4
 * 
 * 功能：实现 segment_reduce 的反向传播
 * 参考：PyTorch _segment_reduce_cpu_lengths_backward_kernel1
 * 
 * 核心优化策略：
 * 1. axis=0 + SUM/MEAN 快速路径：按 segment 遍历，每 segment 加载一次 grad 行，
 *    然后对 segment 内所有行批量写回（row-level DataCopyPad）
 * 2. 预缓存 lengths/offsets 到 UB（前缀和格式）
 * 3. innerNum==1 时使用 Duplicate + DataCopyPad 批量填充
 */

#include "kernel_operator.h"

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr uint32_t BLOCK_SIZE = 32;
constexpr uint32_t MAX_UB_SIZE = 192 * 1024;
constexpr uint32_t LENGTHS_CACHE_SIZE = 4096;
constexpr uint32_t MIN_BATCH_SIZE = 1;  // 总是尝试批量写入
constexpr uint32_t MAX_FILL_BUF_SIZE = 32 * 1024;  // 32KB 批量填充缓冲区
constexpr uint32_t MAX_TILE_BUF_SIZE = 16 * 1024;  // 16KB 分块缓冲区（MAX/MIN/PROD 路径）

// Reduce 类型枚举
constexpr int32_t REDUCE_SUM = 0;
constexpr int32_t REDUCE_MEAN = 1;
constexpr int32_t REDUCE_MAX = 2;
constexpr int32_t REDUCE_MIN = 3;
constexpr int32_t REDUCE_PROD = 4;

// 累加类型定义
template <typename T>
struct AccType { typedef T type; };

template <>
struct AccType<half> { typedef float type; };

template <>
struct AccType<bfloat16_t> { typedef float type; };

// BF16 <-> Float 位转换函数
__aicore__ inline float BF16ToFloat(bfloat16_t val) {
    union { uint16_t u16; bfloat16_t bf; } src;
    union { uint32_t u32; float f; } dst;
    src.bf = val;
    dst.u32 = static_cast<uint32_t>(src.u16) << 16;
    return dst.f;
}

__aicore__ inline bfloat16_t FloatToBF16(float val) {
    union { float f; uint32_t u32; } src;
    union { uint16_t u16; bfloat16_t bf; } dst;
    src.f = val;
    uint32_t rounded = src.u32 + 0x7FFF;
    dst.u16 = static_cast<uint16_t>(rounded >> 16);
    return dst.bf;
}

// 通用类型转换
template <typename SrcT, typename DstT>
__aicore__ inline DstT ConvertTo(SrcT val) { return static_cast<DstT>(val); }

template <>
__aicore__ inline float ConvertTo<bfloat16_t, float>(bfloat16_t val) { return BF16ToFloat(val); }

template <>
__aicore__ inline bfloat16_t ConvertTo<float, bfloat16_t>(float val) { return FloatToBF16(val); }

template <>
__aicore__ inline float ConvertTo<half, float>(half val) { return static_cast<float>(val); }

template <>
__aicore__ inline half ConvertTo<float, half>(float val) { return static_cast<half>(val); }

template <>
__aicore__ inline float ConvertTo<float, float>(float val) { return val; }

// NaN 检测
template <typename T>
__aicore__ inline bool IsNaN(T x) { return !(x == x); }

// 32 字节对齐
__aicore__ inline uint32_t AlignUp32(uint32_t x) { return (x + 31) / 32 * 32; }

template <typename T>
__aicore__ inline uint32_t AlignUpElements(uint32_t count) {
    uint32_t elementsPerBlock = BLOCK_SIZE / sizeof(T);
    if (elementsPerBlock == 0) elementsPerBlock = 1;
    return (count + elementsPerBlock - 1) / elementsPerBlock * elementsPerBlock;
}

/**
 * KernelSegmentReduceGrad: 极致性能优化版本
 */
template<typename T>
class KernelSegmentReduceGrad {
public:
    __aicore__ inline KernelSegmentReduceGrad() {}
    
    __aicore__ inline void Init(GM_ADDR grad, GM_ADDR output, GM_ADDR data,
                                GM_ADDR lengths, GM_ADDR offsets, GM_ADDR initial,
                                GM_ADDR grad_output, GM_ADDR workspace,
                                uint32_t totalOutputNum, uint32_t totalDataNum,
                                uint32_t segmentCount, uint32_t axisSize,
                                int32_t reduceType, uint32_t outerNum, uint32_t innerNum,
                                uint32_t bigNum, uint32_t bigLength, uint32_t smallLength,
                                bool useLengths, uint32_t lengthsStride, uint32_t offsetsStride,
                                bool hasInitial, uint32_t maxSegmentLen, TPipe* pipeIn) {
        this->segmentCount = segmentCount;
        this->axisSize = axisSize;
        this->reduceType = reduceType;
        this->outerNum = outerNum;
        this->innerNum = innerNum;
        this->useLengths = useLengths;
        this->lengthsStride = lengthsStride;
        this->offsetsStride = offsetsStride;
        this->hasInitial = hasInitial;
        this->totalDataNum = totalDataNum;
        this->maxSegmentLen = maxSegmentLen;
        this->pipe = pipeIn;
        
        // 计算当前核心处理范围
        uint32_t coreDataNum, coreOffset;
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
        gradGm.SetGlobalBuffer((__gm__ T*)grad);
        outputGm.SetGlobalBuffer((__gm__ T*)output);
        dataGm.SetGlobalBuffer((__gm__ T*)data);
        gradOutputGm.SetGlobalBuffer((__gm__ T*)grad_output);
        
        if (useLengths && lengths != nullptr) {
            lengthsGm.SetGlobalBuffer((__gm__ int32_t*)lengths);
        }
        if (!useLengths && offsets != nullptr) {
            offsetsGm.SetGlobalBuffer((__gm__ int32_t*)offsets);
        }
        
        if (hasInitial && initial != nullptr) {
            initialGm.SetGlobalBuffer((__gm__ T*)initial);
            T initRaw = initialGm.GetValue(0);
            initialScalar = ConvertTo<T, AT>(initRaw);
        } else {
            initialScalar = static_cast<AT>(1);
        }
        
        // 初始化 lengths 缓存
        this->lengthsCacheValid = false;
        this->cachedOuterIdx = 0xFFFFFFFF;
        this->cachedTotalLen = 0;
        
        uint32_t cacheCount = segmentCount;
        if (!useLengths) cacheCount = segmentCount + 1;
        if (cacheCount > LENGTHS_CACHE_SIZE) cacheCount = LENGTHS_CACHE_SIZE;
        this->lengthsCacheCount = cacheCount;
        
        if (this->loopCount > 0 && cacheCount > 0) {
            uint32_t cacheBytes = AlignUp32(cacheCount * sizeof(int32_t));
            if (cacheBytes < BLOCK_SIZE) cacheBytes = BLOCK_SIZE;
            pipe->InitBuffer(lengthsCacheBuf, cacheBytes);
        }
        
        // 判断是否可以走 axis=0 快速路径
        // 条件：outerNum==1 && innerNum>1 && (SUM || MEAN)
        this->useAxis0FastPath = (outerNum == 1 && innerNum > 1 && 
                                   (reduceType == REDUCE_SUM || reduceType == REDUCE_MEAN));
        
        // 判断是否可以走 innerNum=1 快速路径
        // 条件：innerNum==1 && (SUM || MEAN) - 数据沿 axis 连续
        this->useInner1FastPath = (innerNum == 1 && 
                                    (reduceType == REDUCE_SUM || reduceType == REDUCE_MEAN));
        
        // 判断是否可以走 innerNum=1 的 MAX/MIN 快速路径
        this->useInner1MaxMinFast = (innerNum == 1 && 
                                      (reduceType == REDUCE_MAX || reduceType == REDUCE_MIN));
        
        // 判断是否可以走 innerNum=1 的 PROD 快速路径
        this->useInner1ProdFast = (innerNum == 1 && reduceType == REDUCE_PROD);
        
        // 初始化行缓冲区（用于 axis=0 快速路径）
        if (this->useAxis0FastPath && this->loopCount > 0) {
            uint32_t rowBufSize = AlignUp32(innerNum * sizeof(T));
            if (rowBufSize < BLOCK_SIZE) rowBufSize = BLOCK_SIZE;
            pipe->InitBuffer(rowBuf, rowBufSize);
            this->rowBufLen = innerNum;
        } else {
            this->rowBufLen = 0;
        }
        
        // innerNum==1 批量填充缓冲区（扩大到 32KB 以支持大 segment）
        this->canUseBatchWrite = (innerNum == 1);
        if (this->canUseBatchWrite && this->loopCount > 0 && maxSegmentLen > 0) {
            uint32_t fillBufBytes = AlignUp32(maxSegmentLen * sizeof(T));
            if (fillBufBytes < BLOCK_SIZE) fillBufBytes = BLOCK_SIZE;
            if (fillBufBytes > MAX_FILL_BUF_SIZE) fillBufBytes = MAX_FILL_BUF_SIZE;
            this->fillBufSize = fillBufBytes / sizeof(T);
            pipe->InitBuffer(fillBuf, fillBufBytes);
        } else {
            this->fillBufSize = 0;
        }
        
        // innerNum==1 MAX/MIN/PROD 分块缓冲区
        // tileBuf: 用于从 GM 加载 data
        // outBuf: 用于生成 grad_output 后写回 GM
        if ((this->useInner1MaxMinFast || this->useInner1ProdFast) && 
            this->loopCount > 0 && maxSegmentLen > 0) {
            uint32_t tileBufBytes = AlignUp32(maxSegmentLen * sizeof(T));
            if (tileBufBytes < BLOCK_SIZE) tileBufBytes = BLOCK_SIZE;
            if (tileBufBytes > MAX_TILE_BUF_SIZE) tileBufBytes = MAX_TILE_BUF_SIZE;
            this->tileBufSize = tileBufBytes / sizeof(T);
            pipe->InitBuffer(tileBuf, tileBufBytes);
            pipe->InitBuffer(outBuf, tileBufBytes);
        } else {
            this->tileBufSize = 0;
        }
    }
    
    __aicore__ inline void Process() {
        if (useAxis0FastPath) {
            // axis=0 快速路径：按 segment 遍历，每 segment 加载一行 grad
            ProcessAxis0Fast();
        } else if (useInner1FastPath) {
            // innerNum=1 快速路径（SUM/MEAN）：数据沿 axis 连续，批量填充
            ProcessInner1Fast();
        } else if (useInner1MaxMinFast) {
            // innerNum=1 快速路径（MAX/MIN）：UB 分块处理
            ProcessInner1MaxMinFast();
        } else if (useInner1ProdFast) {
            // innerNum=1 快速路径（PROD）：O(N) 算法
            ProcessInner1ProdFast();
        } else {
            // 通用路径：按 output 元素遍历
            for (uint32_t i = 0; i < this->loopCount; i++) {
                ProcessOneOutput(i);
            }
        }
    }

private:
    typedef typename AccType<T>::type AT;

    /**
     * innerNum=1 快速路径处理
     * 
     * 核心优化：
     * - innerNum=1 时，grad_output 沿 axis 维度连续
     * - 对于 SUM/MEAN，同一 segment 内所有元素 grad 相同
     * - 使用预填充的缓冲区批量写回整个 segment
     */
    __aicore__ inline void ProcessInner1Fast() {
        // innerNum=1 时，任务按 (outerIdx, segIdx) 分配
        // loopCount = 需要处理的 segment 数量
        
        if (fillBufSize == 0) {
            // 无批量缓冲区，回退到通用路径
            for (uint32_t i = 0; i < this->loopCount; i++) {
                ProcessOneOutput(i);
            }
            return;
        }
        
        LocalTensor<T> fillLocal = fillBuf.Get<T>();
        
        for (uint32_t i = 0; i < loopCount; i++) {
            uint32_t outputIdx = startOffset + i;
            
            // 计算 outerIdx 和 segIdx
            uint32_t outerIdx = outputIdx / segmentCount;
            uint32_t segIdx = outputIdx % segmentCount;
            
            if (outerIdx >= outerNum || segIdx >= segmentCount) continue;
            
            // 获取 segment 范围
            int64_t segStart = 0, segLen = 0;
            GetSegmentRange(outerIdx, segIdx, segStart, segLen);
            
            if (segLen <= 0) continue;
            if (segStart + segLen > static_cast<int64_t>(axisSize)) {
                segLen = static_cast<int64_t>(axisSize) - segStart;
            }
            if (segLen <= 0) continue;
            
            // 获取 grad 值
            int64_t gradIdx = static_cast<int64_t>(outerIdx) * segmentCount + segIdx;
            T gradRaw = gradGm.GetValue(static_cast<uint32_t>(gradIdx));
            AT gradVal = ConvertTo<T, AT>(gradRaw);
            
            // 计算输出 grad 值
            T outVal;
            if (reduceType == REDUCE_MEAN) {
                AT meanGrad = gradVal / static_cast<AT>(static_cast<int32_t>(segLen));
                outVal = ConvertTo<AT, T>(meanGrad);
            } else {
                outVal = ConvertTo<AT, T>(gradVal);
            }
            
            // 计算 GM 起始地址（innerNum=1，数据连续）
            int64_t gmOffset = static_cast<int64_t>(outerIdx) * axisSize + segStart;
            
            // 预填充缓冲区
            uint32_t maxAlignedLen = AlignUpElements<T>(fillBufSize);
            Duplicate(fillLocal, outVal, maxAlignedLen);
            PipeBarrier<PIPE_V>();
            
            // 批量写回
            int64_t remaining = segLen;
            int64_t currentOffset = gmOffset;
            constexpr uint32_t WRITE_BATCH = 8;
            uint32_t writeCount = 0;
            
            while (remaining > 0) {
                uint32_t writeLen = static_cast<uint32_t>(remaining);
                if (writeLen > fillBufSize) writeLen = fillBufSize;
                
                DataCopyExtParams copyParams{1, static_cast<uint32_t>(writeLen * sizeof(T)), 0, 0, 0};
                DataCopyPad(gradOutputGm[static_cast<uint32_t>(currentOffset)], fillLocal, copyParams);
                
                remaining -= writeLen;
                currentOffset += writeLen;
                writeCount++;
                
                if (writeCount >= WRITE_BATCH || remaining <= 0) {
                    PipeBarrier<PIPE_MTE3>();
                    writeCount = 0;
                }
            }
        }
    }
    
    /**
     * innerNum=1 MAX/MIN 快速路径处理
     * 
     * 核心优化：
     * - 使用 UB 分块加载 data，避免逐元素 GM 读取
     * - Pass1：统计匹配数（NaN 或等于 output）
     * - Pass2：生成输出块写回（匹配位置写 grad/count，其他写 0）
     * - 批量 DataCopyPad 减少 GM 访问次数
     */
    __aicore__ inline void ProcessInner1MaxMinFast() {
        if (tileBufSize == 0) {
            // 无分块缓冲区，回退到通用路径
            for (uint32_t i = 0; i < this->loopCount; i++) {
                ProcessOneOutput(i);
            }
            return;
        }
        
        LocalTensor<T> tileLocal = tileBuf.Get<T>();
        LocalTensor<T> outLocal = outBuf.Get<T>();
        
        for (uint32_t i = 0; i < loopCount; i++) {
            uint32_t outputIdx = startOffset + i;
            
            uint32_t outerIdx = outputIdx / segmentCount;
            uint32_t segIdx = outputIdx % segmentCount;
            
            if (outerIdx >= outerNum || segIdx >= segmentCount) continue;
            
            // 获取 segment 范围
            int64_t segStart = 0, segLen = 0;
            GetSegmentRange(outerIdx, segIdx, segStart, segLen);
            
            if (segLen <= 0) continue;
            if (segStart + segLen > static_cast<int64_t>(axisSize)) {
                segLen = static_cast<int64_t>(axisSize) - segStart;
            }
            if (segLen <= 0) continue;
            
            // 获取 grad 和 output 值
            int64_t gradIdx = static_cast<int64_t>(outerIdx) * segmentCount + segIdx;
            T gradRaw = gradGm.GetValue(static_cast<uint32_t>(gradIdx));
            T outputRaw = outputGm.GetValue(static_cast<uint32_t>(gradIdx));
            AT gradVal = ConvertTo<T, AT>(gradRaw);
            AT outputVal = ConvertTo<T, AT>(outputRaw);
            
            // GM 起始地址（innerNum=1，数据连续）
            int64_t gmBase = static_cast<int64_t>(outerIdx) * axisSize + segStart;
            
            // ============ Pass 1: 统计匹配数 ============
            int32_t matchCount = 0;
            int64_t remaining = segLen;
            int64_t currentOffset = 0;
            
            while (remaining > 0) {
                uint32_t tileLen = static_cast<uint32_t>(remaining);
                if (tileLen > tileBufSize) tileLen = tileBufSize;
                
                // 加载 data 到 UB
                DataCopyExtParams loadParams{1, static_cast<uint32_t>(tileLen * sizeof(T)), 0, 0, 0};
                DataCopyPadExtParams<T> padParams{false, 0, 0, static_cast<T>(0)};
                DataCopyPad(tileLocal, dataGm[static_cast<uint32_t>(gmBase + currentOffset)], loadParams, padParams);
                PipeBarrier<PIPE_MTE2>();
                
                // 统计匹配数（在 UB 中进行）
                for (uint32_t j = 0; j < tileLen; j++) {
                    T dataRaw = tileLocal.GetValue(j);
                    AT dataVal = ConvertTo<T, AT>(dataRaw);
                    if (IsNaN(dataVal) || dataVal == outputVal) {
                        matchCount++;
                    }
                }
                
                remaining -= tileLen;
                currentOffset += tileLen;
            }
            
            if (matchCount == 0) matchCount = 1;  // 防止除以 0
            
            // 计算平均梯度
            AT avgGrad = gradVal / static_cast<AT>(matchCount);
            T avgGradT = ConvertTo<AT, T>(avgGrad);
            T zeroT = static_cast<T>(0);
            
            // ============ Pass 2: 生成输出并写回 ============
            remaining = segLen;
            currentOffset = 0;
            
            while (remaining > 0) {
                uint32_t tileLen = static_cast<uint32_t>(remaining);
                if (tileLen > tileBufSize) tileLen = tileBufSize;
                uint32_t alignedLen = AlignUpElements<T>(tileLen);
                
                // 先用 Duplicate 将输出缓冲区填充为 0
                Duplicate(outLocal, zeroT, alignedLen);
                PipeBarrier<PIPE_V>();
                
                // 加载 data 到 UB
                DataCopyExtParams loadParams{1, static_cast<uint32_t>(tileLen * sizeof(T)), 0, 0, 0};
                DataCopyPadExtParams<T> padParams{false, 0, 0, static_cast<T>(0)};
                DataCopyPad(tileLocal, dataGm[static_cast<uint32_t>(gmBase + currentOffset)], loadParams, padParams);
                PipeBarrier<PIPE_MTE2>();
                
                // 生成输出：匹配位置写 avgGrad，其他保持 0
                for (uint32_t j = 0; j < tileLen; j++) {
                    T dataRaw = tileLocal.GetValue(j);
                    AT dataVal = ConvertTo<T, AT>(dataRaw);
                    if (IsNaN(dataVal) || dataVal == outputVal) {
                        outLocal.SetValue(j, avgGradT);
                    }
                }
                
                // 批量写回 GM
                DataCopyExtParams storeParams{1, static_cast<uint32_t>(tileLen * sizeof(T)), 0, 0, 0};
                DataCopyPad(gradOutputGm[static_cast<uint32_t>(gmBase + currentOffset)], outLocal, storeParams);
                PipeBarrier<PIPE_MTE3>();
                
                remaining -= tileLen;
                currentOffset += tileLen;
            }
        }
    }
    
    /**
     * innerNum=1 PROD 快速路径处理（O(N) 算法）
     * 
     * 核心优化：
     * - 避免 O(N²) 的双重循环
     * - Pass1：统计 zero/NaN 数量，计算非零非NaN乘积
     * - Pass2：按规则写回
     *   - 多于1个零：全部输出0
     *   - 恰好1个零：零位置输出 grad * 非零乘积，其他为0
     *   - 无零：输出 grad * output / data
     */
    __aicore__ inline void ProcessInner1ProdFast() {
        if (tileBufSize == 0) {
            // 无分块缓冲区，回退到通用路径
            for (uint32_t i = 0; i < this->loopCount; i++) {
                ProcessOneOutput(i);
            }
            return;
        }
        
        LocalTensor<T> tileLocal = tileBuf.Get<T>();
        LocalTensor<T> outLocal = outBuf.Get<T>();
        
        for (uint32_t i = 0; i < loopCount; i++) {
            uint32_t outputIdx = startOffset + i;
            
            uint32_t outerIdx = outputIdx / segmentCount;
            uint32_t segIdx = outputIdx % segmentCount;
            
            if (outerIdx >= outerNum || segIdx >= segmentCount) continue;
            
            // 获取 segment 范围
            int64_t segStart = 0, segLen = 0;
            GetSegmentRange(outerIdx, segIdx, segStart, segLen);
            
            if (segLen <= 0) continue;
            if (segStart + segLen > static_cast<int64_t>(axisSize)) {
                segLen = static_cast<int64_t>(axisSize) - segStart;
            }
            if (segLen <= 0) continue;
            
            // 获取 grad 和 output 值
            int64_t gradIdx = static_cast<int64_t>(outerIdx) * segmentCount + segIdx;
            T gradRaw = gradGm.GetValue(static_cast<uint32_t>(gradIdx));
            T outputRaw = outputGm.GetValue(static_cast<uint32_t>(gradIdx));
            AT gradVal = ConvertTo<T, AT>(gradRaw);
            AT outputVal = ConvertTo<T, AT>(outputRaw);
            
            // GM 起始地址（innerNum=1，数据连续）
            int64_t gmBase = static_cast<int64_t>(outerIdx) * axisSize + segStart;
            
            // ============ Pass 1: 统计 zero/NaN，计算非零非NaN乘积 ============
            int32_t zeroCount = 0;
            int64_t zeroLocalOffset = -1;  // 记录第一个零在 segment 内的相对位置
            AT prodNonZeroNonNaN = hasInitial ? initialScalar : static_cast<AT>(1);
            
            int64_t remaining = segLen;
            int64_t currentOffset = 0;
            
            while (remaining > 0) {
                uint32_t tileLen = static_cast<uint32_t>(remaining);
                if (tileLen > tileBufSize) tileLen = tileBufSize;
                
                // 加载 data 到 UB
                DataCopyExtParams loadParams{1, static_cast<uint32_t>(tileLen * sizeof(T)), 0, 0, 0};
                DataCopyPadExtParams<T> padParams{false, 0, 0, static_cast<T>(0)};
                DataCopyPad(tileLocal, dataGm[static_cast<uint32_t>(gmBase + currentOffset)], loadParams, padParams);
                PipeBarrier<PIPE_MTE2>();
                
                // 统计 zero/NaN，计算乘积
                for (uint32_t j = 0; j < tileLen; j++) {
                    T dataRaw = tileLocal.GetValue(j);
                    AT dataVal = ConvertTo<T, AT>(dataRaw);
                    
                    if (IsNaN(dataVal)) {
                        // NaN 视为特殊情况，不参与乘积（梯度为 NaN）
                        // PyTorch 行为：NaN 参与时梯度也为 NaN
                    } else if (dataVal == static_cast<AT>(0)) {
                        if (zeroCount == 0) {
                            zeroLocalOffset = currentOffset + j;
                        }
                        zeroCount++;
                    } else {
                        prodNonZeroNonNaN = prodNonZeroNonNaN * dataVal;
                    }
                }
                
                remaining -= tileLen;
                currentOffset += tileLen;
            }
            
            // ============ Pass 2: 生成输出并写回 ============
            T zeroT = static_cast<T>(0);
            AT gradTimesOutput = gradVal * outputVal;
            
            remaining = segLen;
            currentOffset = 0;
            
            while (remaining > 0) {
                uint32_t tileLen = static_cast<uint32_t>(remaining);
                if (tileLen > tileBufSize) tileLen = tileBufSize;
                uint32_t alignedLen = AlignUpElements<T>(tileLen);
                
                if (zeroCount > 1) {
                    // 多于1个零：全部输出0
                    Duplicate(outLocal, zeroT, alignedLen);
                    PipeBarrier<PIPE_V>();
                } else if (zeroCount == 1) {
                    // 恰好1个零：先填充0
                    Duplicate(outLocal, zeroT, alignedLen);
                    PipeBarrier<PIPE_V>();
                    
                    // 检查当前块是否包含零位置
                    if (zeroLocalOffset >= currentOffset && zeroLocalOffset < currentOffset + tileLen) {
                        uint32_t localZeroIdx = static_cast<uint32_t>(zeroLocalOffset - currentOffset);
                        AT gradResult = gradVal * prodNonZeroNonNaN;
                        outLocal.SetValue(localZeroIdx, ConvertTo<AT, T>(gradResult));
                    }
                } else {
                    // 没有零：使用 grad * output / data
                    // 需要重新加载 data
                    DataCopyExtParams loadParams{1, static_cast<uint32_t>(tileLen * sizeof(T)), 0, 0, 0};
                    DataCopyPadExtParams<T> padParams{false, 0, 0, static_cast<T>(0)};
                    DataCopyPad(tileLocal, dataGm[static_cast<uint32_t>(gmBase + currentOffset)], loadParams, padParams);
                    PipeBarrier<PIPE_MTE2>();
                    
                    // 逐元素计算 grad * output / data
                    for (uint32_t j = 0; j < tileLen; j++) {
                        T dataRaw = tileLocal.GetValue(j);
                        AT dataVal = ConvertTo<T, AT>(dataRaw);
                        
                        AT gradResult;
                        if (IsNaN(dataVal)) {
                            // NaN 的梯度需要特殊处理，参考 PyTorch 行为
                            gradResult = gradTimesOutput / dataVal;  // 产生 NaN
                        } else {
                            gradResult = gradTimesOutput / dataVal;
                        }
                        outLocal.SetValue(j, ConvertTo<AT, T>(gradResult));
                    }
                }
                
                // 批量写回 GM
                DataCopyExtParams storeParams{1, static_cast<uint32_t>(tileLen * sizeof(T)), 0, 0, 0};
                DataCopyPad(gradOutputGm[static_cast<uint32_t>(gmBase + currentOffset)], outLocal, storeParams);
                PipeBarrier<PIPE_MTE3>();
                
                remaining -= tileLen;
                currentOffset += tileLen;
            }
        }
    }
    
    /**
     * axis=0 快速路径处理
     * 
     * 核心优化：
     * - 按 segment 遍历（而非按 output 元素）
     * - 每个 segment 只加载一次 grad 行
     * - 批量行写回：多次 DataCopyPad 后统一 PipeBarrier，减少栅栏开销
     */
    __aicore__ inline void ProcessAxis0Fast() {
        // 对于 axis=0，outerNum=1，任务按 segment 分配
        // startOffset 和 loopCount 表示当前核处理的 segment 范围
        
        LocalTensor<T> rowLocal = rowBuf.Get<T>();
        uint32_t innerAligned = AlignUpElements<T>(innerNum);
        
        // 预缓存 lengths/offsets
        CacheLengths(0);
        
        // 批量写回参数：每 WRITE_BATCH 行同步一次
        constexpr uint32_t WRITE_BATCH = 16;
        
        for (uint32_t i = 0; i < loopCount; i++) {
            uint32_t segIdx = startOffset + i;
            if (segIdx >= segmentCount) break;
            
            // 获取 segment 范围
            int64_t segStart = 0, segLen = 0;
            GetSegmentRangeCached(segIdx, segStart, segLen);
            
            if (segLen <= 0) continue;
            if (segStart + segLen > static_cast<int64_t>(axisSize)) {
                segLen = static_cast<int64_t>(axisSize) - segStart;
            }
            if (segLen <= 0) continue;
            
            // 加载 grad[segIdx, :] 到 UB
            uint32_t gradRowOffset = segIdx * innerNum;
            LoadRow(rowLocal, gradRowOffset, innerNum, innerAligned);
            
            // 如果是 MEAN，在 UB 中做标量除法
            if (reduceType == REDUCE_MEAN) {
                ScaleRow(rowLocal, innerAligned, static_cast<AT>(1) / static_cast<AT>(static_cast<int32_t>(segLen)));
            }
            
            // 批量写回 segment 内所有行
            WriteRowsBatch(rowLocal, static_cast<uint32_t>(segStart), static_cast<uint32_t>(segLen), WRITE_BATCH);
        }
    }
    
    /**
     * 批量写回多行（减少 PipeBarrier 次数）
     * @param src UB 中的源行数据
     * @param segStart segment 的起始 axis 索引
     * @param segLen segment 内的行数
     * @param batchSize 每批次写回的行数
     */
    __aicore__ inline void WriteRowsBatch(LocalTensor<T>& src, uint32_t segStart, uint32_t segLen, uint32_t batchSize) {
        if (segLen == 0) return;
        
        uint32_t rowBytes = innerNum * sizeof(T);
        
        if (innerNum >= 8) {
            // 批量写回：每 batchSize 行同步一次
            uint32_t remaining = segLen;
            uint32_t currentIdx = segStart;
            
            while (remaining > 0) {
                uint32_t batchCount = (remaining > batchSize) ? batchSize : remaining;
                
                // 发出 batchCount 个 DataCopyPad 指令
                for (uint32_t j = 0; j < batchCount; j++) {
                    uint32_t axisIdx = currentIdx + j;
                    uint32_t gmOffset = axisIdx * innerNum;
                    DataCopyExtParams params{1, rowBytes, 0, 0, 0};
                    DataCopyPad(gradOutputGm[gmOffset], src, params);
                }
                
                // 批次结束后统一同步
                PipeBarrier<PIPE_MTE3>();
                
                remaining -= batchCount;
                currentIdx += batchCount;
            }
        } else {
            // 小长度：逐行逐元素写回
            for (uint32_t j = 0; j < segLen; j++) {
                uint32_t axisIdx = segStart + j;
                uint32_t gmOffset = axisIdx * innerNum;
                for (uint32_t k = 0; k < innerNum; k++) {
                    gradOutputGm.SetValue(gmOffset + k, src.GetValue(k));
                }
            }
        }
    }
    
    /**
     * 加载一行到 UB
     */
    __aicore__ inline void LoadRow(LocalTensor<T>& dst, uint32_t gmOffset, 
                                    uint32_t len, uint32_t alignedLen) {
        if (len >= 8) {
            // 使用 DataCopyPad 处理非对齐
            DataCopyExtParams params{1, static_cast<uint32_t>(len * sizeof(T)), 0, 0, 0};
            DataCopyPadExtParams<T> padParams{false, 0, 0, static_cast<T>(0)};
            DataCopyPad(dst, gradGm[gmOffset], params, padParams);
            PipeBarrier<PIPE_MTE2>();
        } else {
            // 小长度逐元素加载
            for (uint32_t i = 0; i < len; i++) {
                dst.SetValue(i, gradGm.GetValue(gmOffset + i));
            }
            for (uint32_t i = len; i < alignedLen; i++) {
                dst.SetValue(i, static_cast<T>(0));
            }
        }
    }
    
    /**
     * 对 UB 中的行做标量缩放（用于 MEAN）
     * 优化：对 float/half 使用向量化 Muls
     */
    __aicore__ inline void ScaleRow(LocalTensor<T>& row, uint32_t alignedLen, AT scale) {
        ScaleRowImpl(row, alignedLen, scale);
    }
    
private:
    // float 类型：使用 Muls 向量化
    __aicore__ inline void ScaleRowImpl(LocalTensor<float>& row, uint32_t alignedLen, float scale) {
        Muls(row, row, scale, alignedLen);
        PipeBarrier<PIPE_V>();
    }
    
    // half 类型：使用 Muls 向量化
    __aicore__ inline void ScaleRowImpl(LocalTensor<half>& row, uint32_t alignedLen, float scale) {
        half scaleHalf = static_cast<half>(scale);
        Muls(row, row, scaleHalf, alignedLen);
        PipeBarrier<PIPE_V>();
    }
    
    // bfloat16_t 类型：Muls 不支持，使用逐元素循环
    __aicore__ inline void ScaleRowImpl(LocalTensor<bfloat16_t>& row, uint32_t alignedLen, float scale) {
        for (uint32_t i = 0; i < innerNum; i++) {
            bfloat16_t val = row.GetValue(i);
            float fval = BF16ToFloat(val);
            fval = fval * scale;
            row.SetValue(i, FloatToBF16(fval));
    }
    }
    
public:
    
    /**
     * 将 UB 中的行写回 GM
     */
    __aicore__ inline void WriteRow(LocalTensor<T>& src, uint32_t gmOffset, uint32_t len) {
        if (len >= 8) {
            // 使用 DataCopyPad 批量写回
            DataCopyExtParams params{1, static_cast<uint32_t>(len * sizeof(T)), 0, 0, 0};
            DataCopyPad(gradOutputGm[gmOffset], src, params);
            PipeBarrier<PIPE_MTE3>();
        } else {
            // 小长度逐元素写回
            for (uint32_t i = 0; i < len; i++) {
                gradOutputGm.SetValue(gmOffset + i, src.GetValue(i));
            }
        }
    }
    
    /**
     * 缓存 lengths/offsets 到 UB（前缀和格式）
     */
    __aicore__ inline void CacheLengths(uint32_t outerIdx) {
        if (lengthsCacheValid && cachedOuterIdx == outerIdx) return;
        if (lengthsCacheCount == 0) { lengthsCacheValid = false; return; }
        
        LocalTensor<int32_t> cacheLocal = lengthsCacheBuf.Get<int32_t>();
        
        if (useLengths) {
            uint32_t lengthsBase = (lengthsStride == 0) ? 0 : (outerIdx * lengthsStride);
            uint32_t count = lengthsCacheCount;
            if (count > segmentCount) count = segmentCount;
            
            int32_t offset = 0;
            for (uint32_t i = 0; i < count; i++) {
                int32_t len = lengthsGm.GetValue(lengthsBase + i);
                cacheLocal.SetValue(i, offset);
                if (len > 0) offset += len;
            }
            if (count < lengthsCacheCount) cacheLocal.SetValue(count, offset);
            cachedTotalLen = offset;
        } else {
            uint32_t offsetsBase = (offsetsStride == 0) ? 0 : (outerIdx * offsetsStride);
            uint32_t copyCount = lengthsCacheCount;
            if (copyCount > segmentCount + 1) copyCount = segmentCount + 1;
            uint32_t alignedCount = AlignUpElements<int32_t>(copyCount);
            DataCopy(cacheLocal, offsetsGm[offsetsBase], alignedCount);
            PipeBarrier<PIPE_MTE2>();
        }
        
        lengthsCacheValid = true;
        cachedOuterIdx = outerIdx;
    }
    
    /**
     * 从缓存获取 segment 范围（仅用于 axis=0 快速路径，outerIdx=0）
     */
    __aicore__ inline void GetSegmentRangeCached(uint32_t segIdx, int64_t& segStart, int64_t& segLen) {
        LocalTensor<int32_t> cacheLocal = lengthsCacheBuf.Get<int32_t>();
        segStart = 0; segLen = 0;
        
        if (useLengths) {
            if (segIdx < lengthsCacheCount) {
                segStart = static_cast<int64_t>(cacheLocal.GetValue(segIdx));
                if (segIdx + 1 < lengthsCacheCount) {
                    segLen = static_cast<int64_t>(cacheLocal.GetValue(segIdx + 1)) - segStart;
                } else {
                    segLen = static_cast<int64_t>(cachedTotalLen) - segStart;
                }
            }
        } else {
            if (segIdx + 1 < lengthsCacheCount) {
                int64_t start = static_cast<int64_t>(cacheLocal.GetValue(segIdx));
                int64_t end = static_cast<int64_t>(cacheLocal.GetValue(segIdx + 1));
                if (start < 0) start = 0;
                if (end < start) end = start;
                if (start > static_cast<int64_t>(axisSize)) start = static_cast<int64_t>(axisSize);
                if (end > static_cast<int64_t>(axisSize)) end = static_cast<int64_t>(axisSize);
                segStart = start;
                segLen = end - start;
            }
        }
        if (segLen < 0) segLen = 0;
    }
    
    /**
     * 从缓存获取 segment 范围（通用版本）
     */
    __aicore__ inline void GetSegmentRange(uint32_t outerIdx, uint32_t segIdx,
                                            int64_t& segStart, int64_t& segLen) {
        CacheLengths(outerIdx);
        LocalTensor<int32_t> cacheLocal = lengthsCacheBuf.Get<int32_t>();
        segStart = 0; segLen = 0;
        
        if (useLengths) {
            if (segIdx < lengthsCacheCount) {
                segStart = static_cast<int64_t>(cacheLocal.GetValue(segIdx));
                if (segIdx + 1 < lengthsCacheCount) {
                    segLen = static_cast<int64_t>(cacheLocal.GetValue(segIdx + 1)) - segStart;
                } else {
                    segLen = static_cast<int64_t>(cachedTotalLen) - segStart;
                }
            } else {
                uint32_t lengthsBase = (lengthsStride == 0) ? 0 : (outerIdx * lengthsStride);
                for (uint32_t s = 0; s < segIdx && s < segmentCount; s++) {
                    int64_t len = static_cast<int64_t>(lengthsGm.GetValue(lengthsBase + s));
                    if (len > 0) segStart += len;
                }
                int64_t len = static_cast<int64_t>(lengthsGm.GetValue(lengthsBase + segIdx));
                segLen = (len > 0) ? len : 0;
        }
        } else {
            if (segIdx + 1 < lengthsCacheCount) {
                int64_t start = static_cast<int64_t>(cacheLocal.GetValue(segIdx));
                int64_t end = static_cast<int64_t>(cacheLocal.GetValue(segIdx + 1));
                if (start < 0) start = 0;
                if (end < start) end = start;
                if (start > static_cast<int64_t>(axisSize)) start = static_cast<int64_t>(axisSize);
                if (end > static_cast<int64_t>(axisSize)) end = static_cast<int64_t>(axisSize);
                segStart = start;
                segLen = end - start;
            } else {
                uint32_t offsetsBase = (offsetsStride == 0) ? 0 : (outerIdx * offsetsStride);
                int64_t start = static_cast<int64_t>(offsetsGm.GetValue(offsetsBase + segIdx));
                int64_t end = static_cast<int64_t>(offsetsGm.GetValue(offsetsBase + segIdx + 1));
                if (start < 0) start = 0;
                if (end < start) end = start;
                if (start > static_cast<int64_t>(axisSize)) start = static_cast<int64_t>(axisSize);
                if (end > static_cast<int64_t>(axisSize)) end = static_cast<int64_t>(axisSize);
                segStart = start;
                segLen = end - start;
            }
        }
        if (segLen < 0) segLen = 0;
    }

    /**
     * 通用路径：处理一个 output 元素
     */
    __aicore__ inline void ProcessOneOutput(uint32_t progress) {
        uint32_t outputIdx = startOffset + progress;
        
        uint32_t outerIdx, segIdx, innerIdx;
        if (innerNum <= 1) {
            outerIdx = outputIdx / segmentCount;
            segIdx = outputIdx % segmentCount;
            innerIdx = 0;
        } else {
            outerIdx = outputIdx / (segmentCount * innerNum);
            uint32_t rem = outputIdx % (segmentCount * innerNum);
            segIdx = rem / innerNum;
            innerIdx = rem % innerNum;
        }
        
        if (outerIdx >= outerNum || segIdx >= segmentCount) return;
        if (innerIdx >= innerNum && innerNum > 0) innerIdx = innerNum - 1;
        
        int64_t segStart = 0, segLen = 0;
        GetSegmentRange(outerIdx, segIdx, segStart, segLen);
        
        if (segLen <= 0) return;
        if (segStart + segLen > static_cast<int64_t>(axisSize)) {
            segLen = static_cast<int64_t>(axisSize) - segStart;
        }
        if (segLen <= 0) return;
        
        int64_t gradOutputIdx = GetOutputIndex(outerIdx, segIdx, innerIdx);
            T gradRaw = gradGm.GetValue(static_cast<uint32_t>(gradOutputIdx));
            T outputRaw = outputGm.GetValue(static_cast<uint32_t>(gradOutputIdx));
            AT gradVal = ConvertTo<T, AT>(gradRaw);
            AT outputVal = ConvertTo<T, AT>(outputRaw);
            
        if (reduceType == REDUCE_SUM) {
            T outVal = ConvertTo<AT, T>(gradVal);
            FillSegmentGradBatch(outerIdx, innerIdx, segStart, segLen, outVal);
        } else if (reduceType == REDUCE_MEAN) {
            AT meanGrad = gradVal / static_cast<AT>(static_cast<int32_t>(segLen));
            T outVal = ConvertTo<AT, T>(meanGrad);
            FillSegmentGradBatch(outerIdx, innerIdx, segStart, segLen, outVal);
        } else if (reduceType == REDUCE_MAX || reduceType == REDUCE_MIN) {
            ComputeMaxMinGrad(outerIdx, innerIdx, segStart, segLen, gradVal, outputVal);
        } else if (reduceType == REDUCE_PROD) {
            ComputeProdGrad(outerIdx, innerIdx, segStart, segLen, gradVal, outputVal);
        }
    }
    
    __aicore__ inline int64_t GetOutputIndex(uint32_t outerIdx, uint32_t segIdx, uint32_t innerIdx) {
        if (innerNum <= 1) {
            return static_cast<int64_t>(outerIdx) * segmentCount + segIdx;
        }
        return static_cast<int64_t>(outerIdx) * segmentCount * innerNum + segIdx * innerNum + innerIdx;
    }
    
    __aicore__ inline int64_t GetDataIndex(uint32_t outerIdx, uint32_t axisIdx, uint32_t innerIdx) {
        if (innerNum <= 1) {
            return static_cast<int64_t>(outerIdx) * axisSize + axisIdx;
        }
        return static_cast<int64_t>(outerIdx) * axisSize * innerNum + axisIdx * innerNum + innerIdx;
    }
    
    /**
     * SUM/MEAN: 批量填充（innerNum==1 优化路径）
     * 优化：一次 Duplicate 填充缓冲区，多次 DataCopyPad 后统一 PipeBarrier
     */
    __aicore__ inline void FillSegmentGradBatch(uint32_t outerIdx, uint32_t innerIdx,
                                                 int64_t segStart, int64_t segLen, T gradVal) {
        int64_t gmOffset = GetDataIndex(outerIdx, static_cast<uint32_t>(segStart), innerIdx);
        
        if (canUseBatchWrite && segLen >= MIN_BATCH_SIZE && fillBufSize > 0) {
            LocalTensor<T> fillLocal = fillBuf.Get<T>();
            
            // 预先填充整个缓冲区（只需一次 Duplicate）
            uint32_t maxAlignedLen = AlignUpElements<T>(fillBufSize);
            Duplicate(fillLocal, gradVal, maxAlignedLen);
            PipeBarrier<PIPE_V>();
            
            int64_t remaining = segLen;
            int64_t currentOffset = gmOffset;
            
            // 批量写入参数
            constexpr uint32_t WRITE_BATCH = 8;  // 每批次发出的 DataCopyPad 数量
            uint32_t writeCount = 0;
            
            while (remaining > 0) {
                uint32_t writeLen = static_cast<uint32_t>(remaining);
                if (writeLen > fillBufSize) writeLen = fillBufSize;
                
                DataCopyExtParams copyParams{1, static_cast<uint32_t>(writeLen * sizeof(T)), 0, 0, 0};
                DataCopyPad(gradOutputGm[static_cast<uint32_t>(currentOffset)], fillLocal, copyParams);
                
                remaining -= writeLen;
                currentOffset += writeLen;
                writeCount++;
                
                // 每 WRITE_BATCH 次写入后同步一次，或者最后一次同步
                if (writeCount >= WRITE_BATCH || remaining <= 0) {
                    PipeBarrier<PIPE_MTE3>();
                    writeCount = 0;
                }
            }
        } else {
            // 逐元素写入（小 segment 或非连续内存）
            for (int64_t j = 0; j < segLen; j++) {
                int64_t dataIdx = GetDataIndex(outerIdx, static_cast<uint32_t>(segStart + j), innerIdx);
                if (dataIdx >= 0 && dataIdx < static_cast<int64_t>(totalDataNum)) {
                    gradOutputGm.SetValue(static_cast<uint32_t>(dataIdx), gradVal);
                }
            }
        }
    }
    
    __aicore__ inline void ComputeMaxMinGrad(uint32_t outerIdx, uint32_t innerIdx,
                                              int64_t segStart, int64_t segLen,
                                              AT gradVal, AT outputVal) {
        int32_t counter = 0;
        for (int64_t j = 0; j < segLen; j++) {
            int64_t dataIdx = GetDataIndex(outerIdx, static_cast<uint32_t>(segStart + j), innerIdx);
            if (dataIdx < 0 || dataIdx >= static_cast<int64_t>(totalDataNum)) continue;
            
            T dataRaw = dataGm.GetValue(static_cast<uint32_t>(dataIdx));
            AT dataVal = ConvertTo<T, AT>(dataRaw);
            
                if (IsNaN(dataVal) || dataVal == outputVal) {
                T outVal = ConvertTo<AT, T>(gradVal);
                gradOutputGm.SetValue(static_cast<uint32_t>(dataIdx), outVal);
                            counter++;
                        }
                    }
                    
        if (counter >= 2) {
            AT avgGrad = gradVal / static_cast<AT>(counter);
            for (int64_t j = 0; j < segLen; j++) {
                int64_t dataIdx = GetDataIndex(outerIdx, static_cast<uint32_t>(segStart + j), innerIdx);
                if (dataIdx < 0 || dataIdx >= static_cast<int64_t>(totalDataNum)) continue;
                
                T dataRaw = dataGm.GetValue(static_cast<uint32_t>(dataIdx));
                AT dataVal = ConvertTo<T, AT>(dataRaw);
                
                if (IsNaN(dataVal) || dataVal == outputVal) {
                    T outVal = ConvertTo<AT, T>(avgGrad);
                    gradOutputGm.SetValue(static_cast<uint32_t>(dataIdx), outVal);
                }
            }
        }
    }
    
    __aicore__ inline void ComputeProdGrad(uint32_t outerIdx, uint32_t innerIdx,
                                           int64_t segStart, int64_t segLen,
                                           AT gradVal, AT outputVal) {
        AT gradTimesOutput = gradVal * outputVal;
        
        for (int64_t j = 0; j < segLen; j++) {
            int64_t dataIdx = GetDataIndex(outerIdx, static_cast<uint32_t>(segStart + j), innerIdx);
            if (dataIdx < 0 || dataIdx >= static_cast<int64_t>(totalDataNum)) continue;
            
            T dataRaw = dataGm.GetValue(static_cast<uint32_t>(dataIdx));
            AT dataVal = ConvertTo<T, AT>(dataRaw);
            
            AT gradResult;
                if (IsNaN(dataVal) || dataVal == static_cast<AT>(0)) {
                    AT exclusiveProd = hasInitial ? initialScalar : static_cast<AT>(1);
                for (int64_t k = 0; k < segLen; k++) {
                    if (k != j) {
                        int64_t idx = GetDataIndex(outerIdx, static_cast<uint32_t>(segStart + k), innerIdx);
                        if (idx >= 0 && idx < static_cast<int64_t>(totalDataNum)) {
                            T valRaw = dataGm.GetValue(static_cast<uint32_t>(idx));
                            AT val = ConvertTo<T, AT>(valRaw);
                            exclusiveProd = exclusiveProd * val;
                        }
                        }
                    }
                    gradResult = gradVal * exclusiveProd;
                } else {
                gradResult = gradTimesOutput / dataVal;
        }
        
        T outVal = ConvertTo<AT, T>(gradResult);
            gradOutputGm.SetValue(static_cast<uint32_t>(dataIdx), outVal);
        }
    }

private:
    TPipe* pipe;
    TBuf<QuePosition::VECCALC> lengthsCacheBuf;
    TBuf<QuePosition::VECOUT> fillBuf;
    TBuf<QuePosition::VECOUT> rowBuf;  // axis=0 快速路径的行缓冲区
    TBuf<QuePosition::VECIN> tileBuf;  // MAX/MIN/PROD 分块输入缓冲区
    TBuf<QuePosition::VECOUT> outBuf;  // MAX/MIN/PROD 分块输出缓冲区
    
    GlobalTensor<T> gradGm;
    GlobalTensor<T> outputGm;
    GlobalTensor<T> dataGm;
    GlobalTensor<int32_t> lengthsGm;
    GlobalTensor<int32_t> offsetsGm;
    GlobalTensor<T> initialGm;
    GlobalTensor<T> gradOutputGm;
    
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
    uint32_t totalDataNum;
    uint32_t maxSegmentLen;
    AT initialScalar;
    
    bool lengthsCacheValid;
    uint32_t cachedOuterIdx;
    uint32_t lengthsCacheCount;
    int32_t cachedTotalLen;
    
    bool canUseBatchWrite;
    uint32_t fillBufSize;
    
    bool useAxis0FastPath;
    bool useInner1FastPath;
    bool useInner1MaxMinFast;  // innerNum==1 MAX/MIN 快速路径
    bool useInner1ProdFast;    // innerNum==1 PROD 快速路径
    uint32_t rowBufLen;
    uint32_t tileBufSize;      // MAX/MIN/PROD 分块缓冲区大小
};

extern "C" __global__ __aicore__ void segment_reduce_grad(
    GM_ADDR grad, GM_ADDR output, GM_ADDR data,
    GM_ADDR lengths, GM_ADDR offsets, GM_ADDR initial,
    GM_ADDR grad_output, GM_ADDR workspace, GM_ADDR tiling) {
    
    GET_TILING_DATA(tiling_data, tiling);
    TPipe pipe;
    
    if (TILING_KEY_IS(1)) {
        KernelSegmentReduceGrad<DTYPE_GRAD> op;
        op.Init(grad, output, data, lengths, offsets, initial, grad_output, workspace,
                tiling_data.totalOutputNum, tiling_data.totalDataNum,
                tiling_data.segmentCount, tiling_data.axisSize, tiling_data.reduceType,
                tiling_data.outerNum, tiling_data.innerNum,
                tiling_data.bigNum, tiling_data.bigLength, tiling_data.smallLength,
                tiling_data.useLengths, tiling_data.lengthsStride, tiling_data.offsetsStride,
                tiling_data.hasInitial, tiling_data.maxSegmentLen, &pipe);
        op.Process();
    }
}
