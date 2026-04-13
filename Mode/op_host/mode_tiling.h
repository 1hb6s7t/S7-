#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(ModeTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, totalNum);      // 总元素数量
    TILING_DATA_FIELD_DEF(uint32_t, reduceLen);     // 沿dim维度的长度(需要计算众数的维度长度)
    TILING_DATA_FIELD_DEF(uint32_t, outerNum);      // 外层循环次数(dim之前的维度乘积)
    TILING_DATA_FIELD_DEF(uint32_t, innerNum);      // 内层元素数量(dim之后的维度乘积)
    TILING_DATA_FIELD_DEF(uint32_t, bigNum);        // 大块核心数
    TILING_DATA_FIELD_DEF(uint32_t, bigLength);     // 大块长度
    TILING_DATA_FIELD_DEF(uint32_t, smallLength);   // 小块长度
    TILING_DATA_FIELD_DEF(int32_t, dim);            // 计算维度
    TILING_DATA_FIELD_DEF(bool, keepdim);           // 是否保持维度
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(Mode, ModeTilingData)
}

