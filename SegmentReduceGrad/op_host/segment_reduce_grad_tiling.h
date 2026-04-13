/**
 * SegmentReduceGrad 算子 Tiling 数据结构定义 - 优化版本
 * 
 * 功能：定义从 Host 端传递到 Device 端的 Tiling 参数
 * 优化：按 output 元素（segment）分配任务，而非按 data 元素
 */

#ifndef SEGMENT_REDUCE_GRAD_TILING_H
#define SEGMENT_REDUCE_GRAD_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {

// 定义 Reduce 类型枚举值
constexpr int32_t REDUCE_SUM = 0;
constexpr int32_t REDUCE_MEAN = 1;
constexpr int32_t REDUCE_MAX = 2;
constexpr int32_t REDUCE_MIN = 3;
constexpr int32_t REDUCE_PROD = 4;

// Tiling 数据定义
BEGIN_TILING_DATA_DEF(SegmentReduceGradTilingData)
    // 基本参数
    TILING_DATA_FIELD_DEF(uint32_t, totalOutputNum);    // 输出元素总数 (outerNum * segmentCount * innerNum)
    TILING_DATA_FIELD_DEF(uint32_t, totalDataNum);      // 输入数据总元素数量（data 的元素数）
    TILING_DATA_FIELD_DEF(uint32_t, segmentCount);      // 段的数量
    TILING_DATA_FIELD_DEF(uint32_t, axisSize);          // axis 维度的大小（data.shape[axis]）
    TILING_DATA_FIELD_DEF(int32_t, axis);               // 执行 reduce 的维度
    TILING_DATA_FIELD_DEF(int32_t, reduceType);         // reduce 类型: 0=sum, 1=mean, 2=max, 3=min, 4=prod
    
    // 形状相关参数
    TILING_DATA_FIELD_DEF(uint32_t, outerNum);          // axis 之前维度的乘积
    TILING_DATA_FIELD_DEF(uint32_t, innerNum);          // axis 之后维度的乘积
    
    // 多核分配参数（按 output 元素数量分配）
    TILING_DATA_FIELD_DEF(uint32_t, bigNum);            // 大块核心数
    TILING_DATA_FIELD_DEF(uint32_t, bigLength);         // 大块处理的元素数
    TILING_DATA_FIELD_DEF(uint32_t, smallLength);       // 小块处理的元素数
    
    // 标志位
    TILING_DATA_FIELD_DEF(bool, useLengths);            // 使用 lengths 还是 offsets
    TILING_DATA_FIELD_DEF(uint32_t, lengthsStride);     // lengths 每个 outer slice 的步长
    TILING_DATA_FIELD_DEF(uint32_t, offsetsStride);     // offsets 每个 outer slice 的步长
    TILING_DATA_FIELD_DEF(bool, hasInitial);            // 是否有初始值
    
    // 数据类型相关
    TILING_DATA_FIELD_DEF(uint32_t, dataTypeSize);      // 数据类型大小（字节）
    
    // 优化相关参数
    TILING_DATA_FIELD_DEF(uint32_t, maxSegmentLen);     // 最大 segment 长度（用于 UB 缓冲区分配）
    
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(SegmentReduceGrad, SegmentReduceGradTilingData)

}  // namespace optiling

#endif  // SEGMENT_REDUCE_GRAD_TILING_H
