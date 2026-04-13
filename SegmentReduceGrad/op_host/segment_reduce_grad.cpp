/**
 * SegmentReduceGrad 算子 Host 端实现 - 优化版本
 * 
 * 功能：实现 Tiling 函数、形状推断、数据类型推断和算子原型定义
 * 优化：按 output 元素（segment）分配多核任务
 */

#include "segment_reduce_grad_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include <string>
#include <cstring>

namespace optiling {

constexpr uint32_t BLOCK_SIZE = 32;
constexpr uint32_t MAX_BLOCK_DIM = 40;
constexpr uint32_t MAX_UB_SIZE = 192 * 1024;

/**
 * 解析 reduce 类型字符串为枚举值
 */
static int32_t ParseReduceType(const char* reduce) {
    if (reduce == nullptr) {
        return REDUCE_SUM;
    }
    if (strcmp(reduce, "sum") == 0) {
        return REDUCE_SUM;
    } else if (strcmp(reduce, "mean") == 0) {
        return REDUCE_MEAN;
    } else if (strcmp(reduce, "max") == 0) {
        return REDUCE_MAX;
    } else if (strcmp(reduce, "min") == 0) {
        return REDUCE_MIN;
    } else if (strcmp(reduce, "prod") == 0) {
        return REDUCE_PROD;
    }
    return REDUCE_SUM;
}

/**
 * Tiling 函数：计算 kernel 执行所需的参数
 * 
 * 优化策略：按 output 元素数量分配任务（而非 data 元素）
 * - 每个 output 元素对应一个 segment 的梯度计算
 * - 这样每个核只需处理少量 segments，避免重复查找
 */
static ge::graphStatus TilingFunc(gert::TilingContext* context) {
    SegmentReduceGradTilingData tiling;
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    
    // 获取 data 的形状（第三个输入）
    auto data_shape = context->GetInputShape(2)->GetStorageShape();
    uint32_t dimNum = data_shape.GetDimNum();
    
    // 获取数据类型大小
    uint32_t dataTypeSize = GetSizeByDataType(context->GetInputDesc(2)->GetDataType());
    
    // 获取属性
    const char* reduce = context->GetAttrs()->GetStr(0);
    int64_t axis = *context->GetAttrs()->GetInt(1);
    
    // 处理负数 axis
    if (axis < 0) {
        axis += dimNum;
    }
    
    // 边界检查
    if (axis < 0) axis = 0;
    if (static_cast<uint32_t>(axis) >= dimNum && dimNum > 0) {
        axis = dimNum - 1;
    }
    
    // 计算各维度参数
    uint32_t outerNum = 1;
    uint32_t axisSize = 1;
    uint32_t innerNum = 1;
    
    for (uint32_t i = 0; i < static_cast<uint32_t>(axis); i++) {
        outerNum *= data_shape.GetDim(i);
    }
    if (dimNum > 0) {
        axisSize = data_shape.GetDim(axis);
    }
    for (uint32_t i = static_cast<uint32_t>(axis) + 1; i < dimNum; i++) {
        innerNum *= data_shape.GetDim(i);
    }
    
    // 防止零值
    if (outerNum == 0) outerNum = 1;
    if (innerNum == 0) innerNum = 1;
    
    uint32_t totalDataNum = outerNum * axisSize * innerNum;
    
    // 获取 segment count（从 grad 或 output 的 axis 维度获取）
    uint32_t segmentCount = 0;
    auto grad_shape = context->GetInputShape(0)->GetStorageShape();
    if (grad_shape.GetDimNum() > 0 && static_cast<uint32_t>(axis) < grad_shape.GetDimNum()) {
        segmentCount = grad_shape.GetDim(axis);
    }
    
    // 计算 output 元素总数 = outerNum * segmentCount * innerNum
    uint32_t totalOutputNum = outerNum * segmentCount * innerNum;
    if (totalOutputNum == 0) {
        totalOutputNum = 1;
    }
    
    // 判断使用 lengths 还是 offsets
    bool useLengths = true;
    bool hasOffsets = false;
    
    auto offsets_shape_ptr = context->GetOptionalInputShape(4);
    if (offsets_shape_ptr != nullptr) {
        auto offsets_shape = offsets_shape_ptr->GetStorageShape();
        if (offsets_shape.GetDimNum() > 0) {
            hasOffsets = true;
            useLengths = false;
        }
    }
    
    // 计算 lengths/offsets 的 stride
    uint32_t lengthsStride = 0;
    uint32_t offsetsStride = 0;
    
    if (useLengths) {
        auto lengths_shape_ptr = context->GetOptionalInputShape(3);
        if (lengths_shape_ptr != nullptr) {
            auto lengths_shape = lengths_shape_ptr->GetStorageShape();
            uint64_t lengthsElems = 1;
            uint32_t ldim = lengths_shape.GetDimNum();
            if (ldim > 0) {
                for (uint32_t i = 0; i < ldim; i++) {
                    lengthsElems *= static_cast<uint64_t>(lengths_shape.GetDim(i));
                }
            }
            if (outerNum > 1 && lengthsElems == static_cast<uint64_t>(outerNum) * static_cast<uint64_t>(segmentCount)) {
                lengthsStride = segmentCount;
            }
        }
    } else {
        auto offsets_shape_ptr2 = context->GetOptionalInputShape(4);
        if (offsets_shape_ptr2 != nullptr) {
            auto offsets_shape = offsets_shape_ptr2->GetStorageShape();
            uint64_t offsetsElems = 1;
            uint32_t odim = offsets_shape.GetDimNum();
            if (odim > 0) {
                for (uint32_t i = 0; i < odim; i++) {
                    offsetsElems *= static_cast<uint64_t>(offsets_shape.GetDim(i));
                }
            }
            if (outerNum > 1 &&
                offsetsElems == static_cast<uint64_t>(outerNum) * static_cast<uint64_t>(segmentCount + 1)) {
                offsetsStride = segmentCount + 1;
            }
        }
    }
    
    // 判断是否有 initial
    bool hasInitial = false;
    auto initial_shape_ptr = context->GetOptionalInputShape(5);
    if (initial_shape_ptr != nullptr) {
        auto init_shape = initial_shape_ptr->GetStorageShape();
        uint32_t idim = init_shape.GetDimNum();
        if (idim > 0) {
            uint64_t initElems = 1;
            for (uint32_t i = 0; i < idim; i++) {
                initElems *= static_cast<uint64_t>(init_shape.GetDim(i));
            }
            hasInitial = (initElems > 0);
        } else {
            hasInitial = true;
        }
    }
    
    // 解析 reduce 类型（提前解析，用于判断快速路径）
    int32_t reduceType = ParseReduceType(reduce);
    
    // 判断是否走 axis=0 快速路径
    // 条件：axis=0（即 outerNum=1）&& innerNum>1 && (SUM || MEAN)
    bool useAxis0FastPath = (outerNum == 1 && innerNum > 1 && 
                              (reduceType == REDUCE_SUM || reduceType == REDUCE_MEAN));
    
    // 判断是否走 innerNum=1 快速路径
    // 条件：innerNum==1 && (SUM || MEAN)
    bool useInner1FastPath = (innerNum == 1 && 
                               (reduceType == REDUCE_SUM || reduceType == REDUCE_MEAN));
    
    // 判断是否走 innerNum=1 MAX/MIN/PROD 快速路径
    // 条件：innerNum==1 && (MAX || MIN || PROD)
    bool useInner1MaxMinProdPath = (innerNum == 1 && 
                                     (reduceType == REDUCE_MAX || reduceType == REDUCE_MIN || 
                                      reduceType == REDUCE_PROD));
    
    // 多核分配
    uint32_t taskCount;
    if (useAxis0FastPath) {
        // axis=0 快速路径：按 segment 分配任务
        taskCount = segmentCount;
    } else if (useInner1FastPath || useInner1MaxMinProdPath) {
        // innerNum=1 快速路径：按 (outer, segment) 分配任务
        taskCount = outerNum * segmentCount;
    } else {
        // 通用路径：按 output 元素分配
        taskCount = totalOutputNum;
    }
    
    uint32_t BLOCK_DIM = taskCount;
    if (BLOCK_DIM > MAX_BLOCK_DIM) {
        BLOCK_DIM = MAX_BLOCK_DIM;
    }
    if (BLOCK_DIM == 0) {
        BLOCK_DIM = 1;
    }
    
    uint32_t smallLength = taskCount / BLOCK_DIM;
    uint32_t bigNum = taskCount - smallLength * BLOCK_DIM;
    uint32_t bigLength = smallLength + (bigNum > 0 ? 1 : 0);
    
    // 计算最大 segment 长度（用于 UB 分配）
    // 保守估计：当没有 lengths/offsets 信息时，取 axisSize / segmentCount 的上界
    uint32_t maxSegmentLen = axisSize;
    if (segmentCount > 0) {
        // 平均长度作为预估（实际可能更长，但对于大多数场景足够）
        maxSegmentLen = (axisSize + segmentCount - 1) / segmentCount;
        // 增大限制以支持 32KB 缓冲区（约 16K 个 float16 或 8K 个 float32）
        if (maxSegmentLen > 16384) {
            maxSegmentLen = 16384;
        }
    }
    // 至少保证能处理 32 个元素（对齐需要）
    if (maxSegmentLen < 32) {
        maxSegmentLen = 32;
    }
    
    // 设置 Tiling 数据
    // 注意：对于快速路径，totalOutputNum 实际表示任务数量
    uint32_t effectiveOutputNum;
    if (useAxis0FastPath) {
        effectiveOutputNum = segmentCount;
    } else if (useInner1FastPath || useInner1MaxMinProdPath) {
        effectiveOutputNum = outerNum * segmentCount;
    } else {
        effectiveOutputNum = totalOutputNum;
    }
    tiling.set_totalOutputNum(effectiveOutputNum);
    tiling.set_totalDataNum(totalDataNum);
    tiling.set_segmentCount(segmentCount);
    tiling.set_axisSize(axisSize);
    tiling.set_axis(static_cast<int32_t>(axis));
    tiling.set_reduceType(reduceType);
    tiling.set_outerNum(outerNum);
    tiling.set_innerNum(innerNum);
    tiling.set_bigNum(bigNum);
    tiling.set_bigLength(bigLength);
    tiling.set_smallLength(smallLength);
    tiling.set_useLengths(useLengths);
    tiling.set_lengthsStride(lengthsStride);
    tiling.set_offsetsStride(offsetsStride);
    tiling.set_hasInitial(hasInitial);
    tiling.set_dataTypeSize(dataTypeSize);
    tiling.set_maxSegmentLen(maxSegmentLen);
    
    // 设置 tiling key
    context->SetTilingKey(1);
    
    context->SetBlockDim(BLOCK_DIM);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    
    // 设置 workspace
    size_t userWorkspaceSize = 0;
    size_t systemWorkspaceSize = static_cast<size_t>(ascendcPlatform.GetLibApiWorkSpaceSize());
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = userWorkspaceSize + systemWorkspaceSize;
    
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {

/**
 * 形状推断函数
 * grad_output 的形状与 data 一致
 */
static ge::graphStatus InferShape(gert::InferShapeContext* context) {
    const gert::Shape* data_shape = context->GetInputShape(2);
    gert::Shape* output_shape = context->GetOutputShape(0);
    
    if (data_shape == nullptr || output_shape == nullptr) {
        return GRAPH_FAILED;
    }
    
    uint32_t dimNum = data_shape->GetDimNum();
    output_shape->SetDimNum(dimNum);
    for (uint32_t i = 0; i < dimNum; i++) {
        output_shape->SetDim(i, data_shape->GetDim(i));
    }
    
    return GRAPH_SUCCESS;
}

/**
 * 数据类型推断函数
 */
static ge::graphStatus InferDataType(gert::InferDataTypeContext* context) {
    const auto inputDataType = context->GetInputDataType(2);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}

}  // namespace ge

namespace ops {

/**
 * SegmentReduceGrad 算子定义
 */
class SegmentReduceGrad : public OpDef {
public:
    explicit SegmentReduceGrad(const char* name) : OpDef(name) {
        // 输入定义
        this->Input("grad")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        
        this->Input("output")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        
        this->Input("data")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        
        this->Input("lengths")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT32, ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        
        this->Input("offsets")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT32, ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        
        this->Input("initial")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        
        // 输出定义
        this->Output("grad_output")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        
        // 属性定义
        this->Attr("reduce").AttrType(REQUIRED).String("sum");
        this->Attr("axis").AttrType(OPTIONAL).Int(0);
        
        // 设置推断函数
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        
        // 设置 Tiling 函数和平台
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(SegmentReduceGrad);

}  // namespace ops
