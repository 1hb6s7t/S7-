/**
 * SegmentReduce 算子 Host 端实现
 * 
 * 功能：实现 Tiling 函数、形状推断、数据类型推断
 * 参考：PyTorch segment_reduce 实现
 */

#include "segment_reduce_tiling.h"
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
        return REDUCE_SUM;  // 默认为 sum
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
    return REDUCE_SUM;  // 默认为 sum
}

/**
 * Tiling 函数：计算 kernel 执行所需的参数
 * 完全对齐 PyTorch segment_reduce 实现
 */
static ge::graphStatus TilingFunc(gert::TilingContext* context) {
    SegmentReduceTilingData tiling;
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    
    // 获取输入数据的形状
    auto data_shape = context->GetInputShape(0)->GetStorageShape();
    uint32_t dimNum = data_shape.GetDimNum();
    
    // 获取数据类型大小
    uint32_t dataTypeSize = GetSizeByDataType(context->GetInputDesc(0)->GetDataType());
    
    // 获取属性
    const char* reduce = context->GetAttrs()->GetStr(0);
    int64_t axis = *context->GetAttrs()->GetInt(1);
    
    // 处理负数 axis
    if (axis < 0) {
        axis += dimNum;
    }

    // 边界检查：确保 axis 在有效范围内
    if (axis < 0) axis = 0;
    if (static_cast<uint32_t>(axis) >= dimNum && dimNum > 0) {
        axis = dimNum - 1;
    }
    
    // ============ PyTorch 关键语义 ============
    // 根据 PyTorch 实现 (SegmentReduce.cpp line 140, 166):
    //   axis = lengths.dim() - 1;  或  axis = offsets.dim() - 1;
    // 这意味着 axis 由 lengths/offsets 的维度隐式决定，而非用户参数！
    // 先获取 lengths/offsets 的维度来覆盖 axis
    int64_t lengthsDim = 0;
    int64_t offsetsDim = 0;
    
    auto offsets_shape_ptr_early = context->GetOptionalInputShape(3);
    if (offsets_shape_ptr_early != nullptr) {
        offsetsDim = offsets_shape_ptr_early->GetStorageShape().GetDimNum();
    }
    auto lengths_shape_ptr_early = context->GetOptionalInputShape(1);
    if (lengths_shape_ptr_early != nullptr) {
        lengthsDim = lengths_shape_ptr_early->GetStorageShape().GetDimNum();
    }
    
    // 如果 offsets 存在，axis = offsets.dim() - 1
    // 否则如果 lengths 存在，axis = lengths.dim() - 1
    if (offsetsDim > 0) {
        axis = offsetsDim - 1;
    } else if (lengthsDim > 0) {
        axis = lengthsDim - 1;
    }
    // 若两者都不存在，保持用户传入的 axis（但这种情况 segment_reduce 没有意义）
    
    // 再次边界检查
    if (axis < 0) axis = 0;
    if (static_cast<uint32_t>(axis) >= dimNum && dimNum > 0) {
        axis = dimNum - 1;
    }
    
    // 计算各维度参数（对齐 PyTorch 的 outer_offset, inner_offset）
    uint32_t outerNum = 1;   // axis 之前的维度乘积
    uint32_t axisSize = 1;   // axis 维度的长度
    uint32_t innerNum = 1;   // axis 之后的维度乘积
    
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
    
    // 获取 lengths 或 offsets 来确定段数
    uint32_t segmentCount = 0;
    bool useLengths = true;

    // 规则：当 offsets 提供时必须优先使用 offsets（即使 lengths 非空）
    bool hasOffsets = false;
    auto offsets_shape_ptr = context->GetOptionalInputShape(3);
    if (offsets_shape_ptr != nullptr) {
        auto offsets_shape = offsets_shape_ptr->GetStorageShape();
        if (offsets_shape.GetDimNum() > 0) {
            hasOffsets = true;
            // offsets 的长度为 segment_count + 1
            uint32_t offsetsLen = offsets_shape.GetDim(offsets_shape.GetDimNum() - 1);
            // 边界保护：offsets 长度至少为 1，segmentCount = offsetsLen - 1 可能为 0
            if (offsetsLen > 0) {
                segmentCount = offsetsLen - 1;
            }
            useLengths = false;
        }
    }

    // 仅当 offsets 不存在时才使用 lengths
    if (!hasOffsets) {
        auto lengths_shape_ptr = context->GetOptionalInputShape(1);
        if (lengths_shape_ptr != nullptr) {
            auto lengths_shape = lengths_shape_ptr->GetStorageShape();
            if (lengths_shape.GetDimNum() > 0) {
                // 获取 lengths 的最后一维作为 segment count
                segmentCount = lengths_shape.GetDim(lengths_shape.GetDimNum() - 1);
                useLengths = true;
            }
        }
    }
    
    // segmentCount 允许为 0（例如 offsets=[0]）
    // 在这种情况下，outputNum=0，kernel 不执行任何有效操作
    
    uint32_t outputNum = outerNum * segmentCount * innerNum;  // 输出元素数量
    
    // 计算分块参数
    uint32_t BLOCK_DIM = outputNum;
    if (BLOCK_DIM > MAX_BLOCK_DIM) {
        BLOCK_DIM = MAX_BLOCK_DIM;
    }
    // BLOCK_DIM 必须至少为 1（即使 outputNum=0）
    if (BLOCK_DIM == 0) {
        BLOCK_DIM = 1;
    }
    
    // 正确计算分块参数
    uint32_t smallLength = outputNum / BLOCK_DIM;
    uint32_t bigNum = outputNum - smallLength * BLOCK_DIM;
    uint32_t bigLength = smallLength + (bigNum > 0 ? 1 : 0);
    
    // 解析 reduce 类型
    int32_t reduceType = ParseReduceType(reduce);

    // 判断 lengths/offsets 是否为 batched（是否包含 outer 维度）。
    // 参考 PyTorch 实现：lengths/offsets 的 last dim 是 segment 维，其它维度对应 outer 维（即 output 的 axis 之前的维度）。
    uint32_t lengthsStride = 0;
    uint32_t offsetsStride = 0;

    if (useLengths) {
        auto lengths_shape_ptr2 = context->GetOptionalInputShape(1);
        if (lengths_shape_ptr2 != nullptr) {
            auto lengths_shape2 = lengths_shape_ptr2->GetStorageShape();
            uint64_t lengthsElems = 1;
            uint32_t ldim = lengths_shape2.GetDimNum();
            if (ldim > 0) {
                for (uint32_t i = 0; i < ldim; i++) {
                    lengthsElems *= static_cast<uint64_t>(lengths_shape2.GetDim(i));
                }
            }
            // 若 lengthsElems == outerNum * segmentCount，则认为是 batched；否则按共享 1D 处理（stride=0）
            if (outerNum > 1 && lengthsElems == static_cast<uint64_t>(outerNum) * static_cast<uint64_t>(segmentCount)) {
                lengthsStride = segmentCount;
            }
        }
    } else {
        auto offsets_shape_ptr2 = context->GetOptionalInputShape(3);
        if (offsets_shape_ptr2 != nullptr) {
            auto offsets_shape2 = offsets_shape_ptr2->GetStorageShape();
            uint64_t offsetsElems = 1;
            uint32_t odim = offsets_shape2.GetDimNum();
            if (odim > 0) {
                for (uint32_t i = 0; i < odim; i++) {
                    offsetsElems *= static_cast<uint64_t>(offsets_shape2.GetDim(i));  // 修复：应该是 *= 而不是 +=
                }
            }
            // offsets 的 last dim = segmentCount+1
            if (outerNum > 1 &&
                offsetsElems == static_cast<uint64_t>(outerNum) * static_cast<uint64_t>(segmentCount + 1)) {
                offsetsStride = segmentCount + 1;
            }
        }
    }

    // 判断是否存在 initial
    bool hasInitial = false;
    auto initial_tensor = context->GetOptionalInputTensor(4);
    if (initial_tensor != nullptr) {
        // 检查 tensor 是否有效
        auto init_shape_ptr = context->GetOptionalInputShape(4);
        if (init_shape_ptr != nullptr) {
            hasInitial = true;
            auto init_shape = init_shape_ptr->GetStorageShape();
            uint32_t idim = init_shape.GetDimNum();
            if (idim > 0) {
                uint64_t initElems = 1;
                for (uint32_t i = 0; i < idim; i++) {
                    initElems *= static_cast<uint64_t>(init_shape.GetDim(i));
                }
                hasInitial = (initElems > 0);
            }
            // dimNum==0 表示标量，numel=1，有效
        }
    }
    
    // 设置 Tiling 数据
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
    tiling.set_initialValue(0.0f);  // 预留字段（值从 GM 读取）
    tiling.set_dataTypeSize(dataTypeSize);
    
    // 根据 lengths/offsets 的 dtype 选择 TilingKey
    // - key=1: int32（需求文档规定）
    // - key=2: int64（兼容 PyTorch 默认）
    // 参考 SegmentReduceGrad 实现：固定使用 TilingKey=1 符合需求文档
    // 如需支持 int64，检测实际数据类型
    bool indexIsInt64 = false;
    if (hasOffsets) {
        auto offsets_tensor = context->GetOptionalInputTensor(3);
        if (offsets_tensor != nullptr && offsets_tensor->GetDataType() == ge::DT_INT64) {
            indexIsInt64 = true;
        }
    } else {
        auto lengths_tensor = context->GetOptionalInputTensor(1);
        if (lengths_tensor != nullptr && lengths_tensor->GetDataType() == ge::DT_INT64) {
            indexIsInt64 = true;
        }
    }
    context->SetTilingKey(indexIsInt64 ? 2 : 1);
    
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
 * 对齐 PyTorch segment_reduce 的输出形状计算
 */
static ge::graphStatus InferShape(gert::InferShapeContext* context) {
    const gert::Shape* data_shape = context->GetInputShape(0);
    gert::Shape* output_shape = context->GetOutputShape(0);
    
    if (data_shape == nullptr || output_shape == nullptr) {
        return GRAPH_FAILED;
    }
    
    // 获取属性
    int64_t axis = *context->GetAttrs()->GetInt(1);
    
    uint32_t dimNum = data_shape->GetDimNum();
    if (dimNum == 0) {
        // 标量输入，输出也是标量
        output_shape->SetDimNum(0);
        return GRAPH_SUCCESS;
    }
    
    // 处理负数 axis
    if (axis < 0) {
        axis += dimNum;
    }
    
    // 边界检查
    if (axis < 0) axis = 0;
    if (static_cast<uint32_t>(axis) >= dimNum) {
        axis = dimNum - 1;
    }
    
    // ============ PyTorch 关键语义 ============
    // axis = lengths.dim() - 1 或 axis = offsets.dim() - 1
    const gert::Shape* offsets_shape_early = context->GetOptionalInputShape(3);
    const gert::Shape* lengths_shape_early = context->GetOptionalInputShape(1);
    
    if (offsets_shape_early != nullptr && offsets_shape_early->GetDimNum() > 0) {
        axis = offsets_shape_early->GetDimNum() - 1;
    } else if (lengths_shape_early != nullptr && lengths_shape_early->GetDimNum() > 0) {
        axis = lengths_shape_early->GetDimNum() - 1;
    }
    
    // 再次边界检查
    if (axis < 0) axis = 0;
    if (static_cast<uint32_t>(axis) >= dimNum) {
        axis = dimNum - 1;
    }
    
    // 获取 segment count（优先 offsets）
    uint32_t segmentCount = 0;
    bool hasOffsets = false;
    
    const gert::Shape* offsets_shape = context->GetOptionalInputShape(3);
    if (offsets_shape != nullptr && offsets_shape->GetDimNum() > 0) {
        hasOffsets = true;
        uint32_t offsetsLen = offsets_shape->GetDim(offsets_shape->GetDimNum() - 1);
        if (offsetsLen > 0) {
            segmentCount = offsetsLen - 1;
        }
    }

    if (!hasOffsets) {
        const gert::Shape* lengths_shape = context->GetOptionalInputShape(1);
        if (lengths_shape != nullptr && lengths_shape->GetDimNum() > 0) {
            segmentCount = lengths_shape->GetDim(lengths_shape->GetDimNum() - 1);
        }
    }
    
    // 构建输出形状：将 axis 维度替换为 segment_count
    output_shape->SetDimNum(dimNum);
    for (uint32_t i = 0; i < dimNum; i++) {
        if (static_cast<int64_t>(i) == axis) {
            output_shape->SetDim(i, segmentCount);
        } else {
            output_shape->SetDim(i, data_shape->GetDim(i));
        }
    }
    
    return GRAPH_SUCCESS;
}

/**
 * 数据类型推断函数
 */
static ge::graphStatus InferDataType(gert::InferDataTypeContext* context) {
    const auto inputDataType = context->GetInputDataType(0);
    // 输出保持与输入相同的数据类型
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}

}  // namespace ge

namespace ops {

/**
 * SegmentReduce 算子定义
 * 
 * 输入：
 *   - data: 输入数据张量
 *   - lengths: 每个段的长度（可选）
 *   - indices: 索引（保留，暂不支持）
 *   - offsets: 每个段的偏移量（可选）
 *   - initial: 初始值（可选）
 * 
 * 输出：
 *   - output: 归约后的结果
 * 
 * 属性：
 *   - reduce: 归约类型（"sum", "mean", "max", "min", "prod"）
 *   - axis: 执行归约的维度
 *   - unsafe: 是否跳过安全检查
 */
class SegmentReduce : public OpDef {
public:
    explicit SegmentReduce(const char* name) : OpDef(name) {
        // 输入定义
        // data: float32, float16, bfloat16（赛题规格）
        // lengths/indices/offsets: int32（赛题规格）+ int64（兼容 PyTorch 默认）
        // initial: float32
        // 组合列表：前3列对应 int32，后3列对应 int64
        this->Input("data")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        
        this->Input("lengths")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        
        this->Input("indices")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        
        this->Input("offsets")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        
        this->Input("initial")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        
        // 输出定义 - 与输入数据类型一致
        this->Output("output")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        
        // 属性定义
        this->Attr("reduce").AttrType(REQUIRED).String("sum");
        this->Attr("axis").AttrType(REQUIRED).Int(0);
        this->Attr("unsafe").AttrType(OPTIONAL).Bool(false);
        
        // 设置推断函数
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        
        // 设置 Tiling 函数和平台
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(SegmentReduce);

}  // namespace ops
