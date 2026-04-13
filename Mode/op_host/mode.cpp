#include "mode_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
constexpr uint32_t BLOCK_SIZE = 32;
constexpr uint32_t MAX_BLOCK_DIM = 40;
constexpr uint32_t MAX_UB_SIZE = 248 * 1024;

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    ModeTilingData tiling;
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    
    // 获取输入形状
    auto input_shape = context->GetInputShape(0)->GetStorageShape();
    uint32_t dimNum = input_shape.GetDimNum();
    
    // 获取属性: dim 和 keepdim
    int32_t dim = *context->GetAttrs()->GetInt(0);  // dim
    bool keepdim = *context->GetAttrs()->GetBool(1); // keepdim
    
    // 处理负数dim
    if (dim < 0) {
        dim += dimNum;
    }
    
    // 计算各维度参数
    uint32_t outerNum = 1;   // dim之前的维度乘积
    uint32_t reduceLen = 1;  // dim维度的长度
    uint32_t innerNum = 1;   // dim之后的维度乘积
    
    for (uint32_t i = 0; i < (uint32_t)dim; i++) {
        outerNum *= input_shape.GetDim(i);
    }
    reduceLen = input_shape.GetDim(dim);
    for (uint32_t i = dim + 1; i < dimNum; i++) {
        innerNum *= input_shape.GetDim(i);
    }
    
    uint32_t totalNum = outerNum * reduceLen * innerNum;
    uint32_t outputNum = outerNum * innerNum;  // 输出元素数量
    
    // 计算分块参数
    uint32_t inputBytes = GetSizeByDataType(context->GetInputDesc(0)->GetDataType());
    uint32_t ALIGN_NUM = BLOCK_SIZE / inputBytes;
    
    // 根据输出数量进行分块
    uint32_t BLOCK_DIM = outputNum;
    if (BLOCK_DIM > MAX_BLOCK_DIM) {
        BLOCK_DIM = MAX_BLOCK_DIM;
    }
    if (BLOCK_DIM == 0) {
        BLOCK_DIM = 1;
    }
    
    // 正确计算分块参数
    uint32_t smallLength = outputNum / BLOCK_DIM;
    uint32_t bigNum = outputNum - smallLength * BLOCK_DIM;  // 需要处理 bigLength 的核心数
    uint32_t bigLength = smallLength + (bigNum > 0 ? 1 : 0);
    
    // 计算对齐后的 reduceLen
    uint32_t reduceLenAligned = (reduceLen + ALIGN_NUM - 1) / ALIGN_NUM * ALIGN_NUM;
    
    // 设置Tiling数据
    tiling.set_totalNum(totalNum);
    tiling.set_reduceLen(reduceLen);
    tiling.set_outerNum(outerNum);
    tiling.set_innerNum(innerNum);
    tiling.set_bigNum(bigNum);
    tiling.set_bigLength(bigLength);
    tiling.set_smallLength(smallLength);
    tiling.set_dim(dim);
    tiling.set_keepdim(keepdim);
    
    // 根据innerNum选择不同的kernel实现
    if (innerNum == 1) {
        // 最后一维的情况，数据连续，使用优化的kernel
        context->SetTilingKey(1);
    } else {
        // 非最后一维，数据不连续
        context->SetTilingKey(2);
    }
    
    context->SetBlockDim(BLOCK_DIM);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), 
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    
    // 设置 workspace
    // 当 innerNum == 1 且 reduceLenAligned * inputBytes > MAX_UB_SIZE 时需要 workspace
    // 用于存储分块排序后的中间结果
    size_t userWorkspaceSize = 0;
    if (innerNum == 1) {
        uint32_t inputBufSize = reduceLenAligned * inputBytes;
        if (inputBufSize > MAX_UB_SIZE) {
            // 每个 block 需要 reduceLenAligned 个元素的 workspace
            userWorkspaceSize = static_cast<size_t>(reduceLenAligned) * BLOCK_DIM * inputBytes;
        }
    }
    size_t systemWorkspaceSize = static_cast<size_t>(ascendcPlatform.GetLibApiWorkSpaceSize());
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = userWorkspaceSize + systemWorkspaceSize;
    
    return ge::GRAPH_SUCCESS;
}
}

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const gert::Shape* input_shape = context->GetInputShape(0);
    gert::Shape* values_shape = context->GetOutputShape(0);
    gert::Shape* indices_shape = context->GetOutputShape(1);
    
    // 获取属性
    int32_t dim = *context->GetAttrs()->GetInt(0);
    bool keepdim = *context->GetAttrs()->GetBool(1);
    
    uint32_t dimNum = input_shape->GetDimNum();
    
    // 处理负数dim
    if (dim < 0) {
        dim += dimNum;
    }
    
    // 构建输出形状
    std::vector<int64_t> output_dims;
    for (uint32_t i = 0; i < dimNum; i++) {
        if ((int32_t)i == dim) {
            if (keepdim) {
                output_dims.push_back(1);
            }
            // 如果不keepdim，则跳过该维度
        } else {
            output_dims.push_back(input_shape->GetDim(i));
        }
    }
    
    // 设置输出形状
    // 注意：当 output_dims 为空时（1D输入且keepdim=false），输出是标量
    if (output_dims.empty()) {
        // 标量情况：设置为 0 维
        values_shape->SetDimNum(0);
        indices_shape->SetDimNum(0);
    } else {
        values_shape->SetDimNum(output_dims.size());
        indices_shape->SetDimNum(output_dims.size());
        for (size_t i = 0; i < output_dims.size(); i++) {
            values_shape->SetDim(i, output_dims[i]);
            indices_shape->SetDim(i, output_dims[i]);
        }
    }
    
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    const auto inputDataType = context->GetInputDataType(0);
    // values 保持与输入相同的数据类型
    context->SetOutputDataType(0, inputDataType);
    // indices 使用 int64
    context->SetOutputDataType(1, ge::DT_INT64);
    return ge::GRAPH_SUCCESS;
}
}

namespace ops {
class Mode : public OpDef {
public:
    explicit Mode(const char* name) : OpDef(name)
    {
        this->Input("input")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_INT8, ge::DT_INT16, ge::DT_INT32, ge::DT_INT64, ge::DT_UINT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        
        this->Output("values")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_INT8, ge::DT_INT16, ge::DT_INT32, ge::DT_INT64, ge::DT_UINT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        
        this->Output("indices")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        
        this->Attr("dim").AttrType(OPTIONAL).Int(-1);
        this->Attr("keepdim").AttrType(OPTIONAL).Bool(false);
        
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        
        this->AICore()
            .SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(Mode);
}
