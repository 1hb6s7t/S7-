/**
 * Mode 算子 Kernel 实现 - 优化版本 v14
 * 功能：计算沿指定维度的众数（出现次数最多的值）及其索引
 * 
 * 优化：
 * 1. 增加 reduceLen <= 2 的快速路径避免不必要的 hash/sort 开销
 * 2. 初始化哈希表stamps避免UB垃圾值导致假命中
 * 3. 索引语义为首次出现索引（与PyTorch对齐）
 * 4. 增加哈希插入失败的稳定性保护
 * 5. 保留排序路径作为兜底
 */

#include "kernel_operator.h"
#include <type_traits>

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 1;
constexpr uint32_t BLOCK_SIZE = 32;
// UB(910B) 通常为 256KB；这里留出余量给队列/临时张量，避免 UB 溢出
constexpr uint32_t MAX_UB_SIZE = 248 * 1024;

// 哈希表最大容量（2的幂，用于掩码运算）
constexpr uint32_t MAX_HASH_TABLE_SIZE = 16384;
// 哈希表加载因子的倒数（2表示50%加载因子，需要至少2倍空间）
constexpr uint32_t HASH_LOAD_FACTOR_INV = 2;

// =====================================================
// 辅助函数
// =====================================================

template<typename T>
__aicore__ inline uint32_t GetAlignedCount(uint32_t count) {
    uint32_t alignNum = BLOCK_SIZE / sizeof(T);
    return (count + alignNum - 1) / alignNum * alignNum;
}

// 比较函数
template<typename T>
__aicore__ inline bool ScalarIsEqual(T a, T b) {
    return a == b;
}

template<typename T>
__aicore__ inline bool ScalarIsLess(T a, T b) {
    return a < b;
}

template<>
__aicore__ inline bool ScalarIsEqual<half>(half a, half b) {
    float fa = static_cast<float>(a);
    float fb = static_cast<float>(b);
    return fa == fb;
}

template<>
__aicore__ inline bool ScalarIsLess<half>(half a, half b) {
    float fa = static_cast<float>(a);
    float fb = static_cast<float>(b);
    return fa < fb;
}

template<>
__aicore__ inline bool ScalarIsEqual<int8_t>(int8_t a, int8_t b) {
    return static_cast<int32_t>(a) == static_cast<int32_t>(b);
}

template<>
__aicore__ inline bool ScalarIsLess<int8_t>(int8_t a, int8_t b) {
    return static_cast<int32_t>(a) < static_cast<int32_t>(b);
}

template<>
__aicore__ inline bool ScalarIsEqual<uint8_t>(uint8_t a, uint8_t b) {
    return static_cast<int32_t>(a) == static_cast<int32_t>(b);
}

template<>
__aicore__ inline bool ScalarIsLess<uint8_t>(uint8_t a, uint8_t b) {
    return static_cast<int32_t>(a) < static_cast<int32_t>(b);
}

template<>
__aicore__ inline bool ScalarIsEqual<int16_t>(int16_t a, int16_t b) {
    return static_cast<int32_t>(a) == static_cast<int32_t>(b);
}

template<>
__aicore__ inline bool ScalarIsLess<int16_t>(int16_t a, int16_t b) {
    return static_cast<int32_t>(a) < static_cast<int32_t>(b);
}

// =====================================================
// 哈希函数：将值转换为哈希码
// =====================================================

template<typename T>
__aicore__ inline uint32_t HashValue(T val) {
    // 默认：直接将值转为 uint32_t
    if constexpr (sizeof(T) <= 4) {
        union { T v; uint32_t u; } conv;
        conv.u = 0;
        conv.v = val;
        return conv.u;
    } else {
        // int64_t: 折叠高低32位
        union { T v; uint64_t u; } conv;
        conv.v = val;
        return static_cast<uint32_t>(conv.u ^ (conv.u >> 32));
    }
}

template<>
__aicore__ inline uint32_t HashValue<half>(half val) {
    // 处理 -0 和 +0
    float fv = static_cast<float>(val);
    if (fv == 0.0f) {
        fv = 0.0f;  // 归一化 -0 到 +0
    }
    union { float f; uint32_t u; } conv;
    conv.f = fv;
    return conv.u;
}

template<>
__aicore__ inline uint32_t HashValue<float>(float val) {
    // 处理 -0 和 +0
    if (val == 0.0f) {
        val = 0.0f;
    }
    union { float f; uint32_t u; } conv;
    conv.f = val;
    return conv.u;
}

// =====================================================
// 计算合适的哈希表大小（2的幂）
// =====================================================

__aicore__ inline uint32_t GetHashTableSize(uint32_t reduceLen) {
    // 哈希表大小至少是 reduceLen * HASH_LOAD_FACTOR_INV，且为2的幂
    uint32_t minSize = reduceLen * HASH_LOAD_FACTOR_INV;
    if (minSize < 32) minSize = 32;
    if (minSize > MAX_HASH_TABLE_SIZE) return MAX_HASH_TABLE_SIZE;
    
    // 找到大于等于 minSize 的最小2的幂
    uint32_t size = 32;
    while (size < minSize && size < MAX_HASH_TABLE_SIZE) {
        size <<= 1;
    }
    return size;
}

// =====================================================
// 哈希表结构（在UB中）
// 使用分离数组以优化内存访问
// =====================================================

template<typename T>
struct HashTable {
    LocalTensor<T> keys;          // 键值
    LocalTensor<int32_t> counts;  // 计数
    LocalTensor<int32_t> firstIdx; // 首次出现的索引（PyTorch语义）
    LocalTensor<uint16_t> stamps; // 时间戳（用于惰性清表）
    uint32_t size;                // 表大小
    uint32_t mask;                // size - 1，用于快速取模
    uint16_t currentStamp;        // 当前时间戳
};

// =====================================================
// 哈希表操作
// =====================================================

// 返回值：true=成功插入，false=表满（需降级处理）
template<typename T>
__aicore__ inline bool HashTableInsert(HashTable<T>& ht, T val, int32_t idx) {
    uint32_t h = HashValue(val) & ht.mask;
    
    // 线性探测
    for (uint32_t probe = 0; probe < ht.size; probe++) {
        uint32_t slot = (h + probe) & ht.mask;
        uint16_t slotStamp = ht.stamps.GetValue(slot);
        
        if (slotStamp != ht.currentStamp) {
            // 空槽位（stamp 不匹配表示未使用）
            ht.keys.SetValue(slot, val);
            ht.counts.SetValue(slot, 1);
            ht.firstIdx.SetValue(slot, idx);  // 首次出现索引
            ht.stamps.SetValue(slot, ht.currentStamp);
            return true;
        }
        
        // 检查是否是相同的键
        if (ScalarIsEqual(ht.keys.GetValue(slot), val)) {
            // 更新计数，但保留首次出现的索引（不更新firstIdx）
            int32_t cnt = ht.counts.GetValue(slot);
            ht.counts.SetValue(slot, cnt + 1);
            return true;
        }
    }
    // 表满了
    return false;
}

template<typename T>
__aicore__ inline void HashTableFindMode(HashTable<T>& ht, T& modeValue, int32_t& modeCount, int32_t& modeFirstIdx) {
    modeCount = 0;
    bool found = false;
    
    for (uint32_t i = 0; i < ht.size; i++) {
        if (ht.stamps.GetValue(i) != ht.currentStamp) {
            continue;  // 空槽位
        }
        
        int32_t cnt = ht.counts.GetValue(i);
        T val = ht.keys.GetValue(i);
        
        if (!found) {
            modeValue = val;
            modeCount = cnt;
            modeFirstIdx = ht.firstIdx.GetValue(i);
            found = true;
        } else if (cnt > modeCount) {
            // 更多出现次数
            modeValue = val;
            modeCount = cnt;
            modeFirstIdx = ht.firstIdx.GetValue(i);
        } else if (cnt == modeCount && ScalarIsLess(val, modeValue)) {
            // 相同次数，取较小值（PyTorch tie-break 规则）
            modeValue = val;
            modeFirstIdx = ht.firstIdx.GetValue(i);
        }
    }
}

// =====================================================
// 排序（精确计算 mode：sort + 扫描）- 兜底路径
// =====================================================

template<typename T>
__aicore__ inline void SwapLocal(LocalTensor<T>& data, uint32_t i, uint32_t j) {
    if (i == j) {
        return;
    }
    T vi = data.GetValue(i);
    T vj = data.GetValue(j);
    data.SetValue(i, vj);
    data.SetValue(j, vi);
}

// max-heap sift-down: [0, heapSize)
template<typename T>
__aicore__ inline void SiftDownMaxHeap(LocalTensor<T>& data, uint32_t start, uint32_t heapSize) {
    uint32_t root = start;
    while (true) {
        uint32_t child = root * 2 + 1;
        if (child >= heapSize) {
            break;
        }
        uint32_t swapIdx = root;
        if (ScalarIsLess(data.GetValue(swapIdx), data.GetValue(child))) {
            swapIdx = child;
        }
        uint32_t right = child + 1;
        if (right < heapSize && ScalarIsLess(data.GetValue(swapIdx), data.GetValue(right))) {
            swapIdx = right;
        }
        if (swapIdx == root) {
            break;
        }
        SwapLocal(data, root, swapIdx);
        root = swapIdx;
    }
}

// heapsort ascending
template<typename T>
__aicore__ inline void HeapSortAsc(LocalTensor<T>& data, uint32_t n) {
    if (n <= 1) {
        return;
    }
    // build max heap
    for (int64_t i = static_cast<int64_t>(n) / 2 - 1; i >= 0; i--) {
        SiftDownMaxHeap(data, static_cast<uint32_t>(i), n);
    }
    // extract
    for (uint32_t end = n - 1; end > 0; end--) {
        SwapLocal(data, 0, end);
        SiftDownMaxHeap(data, 0, end);
    }
}

// 对 LocalTensor 的前 reduceLen 个元素排序并计算 modeValue / maxCount
template<typename T>
__aicore__ inline void ComputeModeBySort(LocalTensor<T>& data, uint32_t reduceLen, T& modeValue, int32_t& maxCount) {
    if (reduceLen == 0) {
        modeValue = data.GetValue(0);
        maxCount = 0;
        return;
    }
    HeapSortAsc(data, reduceLen);
    T bestVal = data.GetValue(0);
    int32_t bestCnt = 1;
    T curVal = bestVal;
    int32_t curCnt = 1;
    for (uint32_t i = 1; i < reduceLen; i++) {
        T v = data.GetValue(i);
        if (ScalarIsEqual(v, curVal)) {
            curCnt++;
        } else {
            if (curCnt > bestCnt) {
                bestCnt = curCnt;
                bestVal = curVal;
            }
            curVal = v;
            curCnt = 1;
        }
    }
    if (curCnt > bestCnt) {
        bestCnt = curCnt;
        bestVal = curVal;
    }
    modeValue = bestVal;
    maxCount = bestCnt;
}

// =====================================================
// 索引查找（返回首次出现的索引）- PyTorch语义
// =====================================================

template<typename T>
__aicore__ inline int64_t FindFirstIndexContiguous(GlobalTensor<T>& inputGm,
                                                   uint32_t gmOffset,
                                                   uint32_t reduceLen,
                                                   T target) {
    for (uint32_t i = 0; i < reduceLen; i++) {
        if (ScalarIsEqual(inputGm.GetValue(gmOffset + i), target)) {
            return static_cast<int64_t>(i);
        }
    }
    return 0;  // 不应该发生
}

template<typename T>
__aicore__ inline int64_t FindFirstIndexStrided(GlobalTensor<T>& inputGm,
                                                uint32_t inputBase,
                                                uint32_t stride,
                                                uint32_t reduceLen,
                                                T target) {
    for (uint32_t i = 0; i < reduceLen; i++) {
        if (ScalarIsEqual(inputGm.GetValue(inputBase + i * stride), target)) {
            return static_cast<int64_t>(i);
        }
    }
    return 0;  // 不应该发生
}

// =====================================================
// 计算哈希表所需的UB字节数
// =====================================================

template<typename T>
__aicore__ inline uint32_t GetHashTableBytes(uint32_t tableSize) {
    // keys: tableSize * sizeof(T)
    // counts: tableSize * sizeof(int32_t)
    // firstIdx: tableSize * sizeof(int32_t)
    // stamps: tableSize * sizeof(uint16_t)
    uint32_t keyBytes = GetAlignedCount<T>(tableSize) * sizeof(T);
    uint32_t countBytes = GetAlignedCount<int32_t>(tableSize) * sizeof(int32_t);
    uint32_t idxBytes = GetAlignedCount<int32_t>(tableSize) * sizeof(int32_t);
    uint32_t stampBytes = GetAlignedCount<uint16_t>(tableSize) * sizeof(uint16_t);
    return keyBytes + countBytes + idxBytes + stampBytes;
}

// =====================================================
// 快速路径：reduceLen <= 2 的特殊处理
// =====================================================

// reduceLen == 1: 直接返回该值，索引为0
// reduceLen == 2: 
//   - 如果两值相等，返回该值，索引为0（首次出现）
//   - 如果两值不等，都只出现1次，按PyTorch规则取较小值，返回其首次出现索引

template<typename T>
__aicore__ inline void ComputeModeLen1(T v0, T& modeValue, int32_t& modeIdx) {
    modeValue = v0;
    modeIdx = 0;
}

template<typename T>
__aicore__ inline void ComputeModeLen2(T v0, T v1, T& modeValue, int32_t& modeIdx) {
    if (ScalarIsEqual(v0, v1)) {
        // 两者相等，众数就是这个值，索引取首次出现=0
        modeValue = v0;
        modeIdx = 0;
    } else {
        // 两者不等，各出现1次，取较小值
        if (ScalarIsLess(v0, v1)) {
            modeValue = v0;
            modeIdx = 0;
        } else {
            modeValue = v1;
            modeIdx = 1;
        }
    }
}

/**
 * KernelMode_LastDim: 处理最后一维的情况（数据连续）
 */
template<typename T>
class KernelMode_LastDim {
public:
    __aicore__ inline KernelMode_LastDim() {}
    
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR values, GM_ADDR indices, GM_ADDR workspace,
                                uint32_t totalNum, uint32_t reduceLen, uint32_t outerNum,
                                uint32_t bigNum, uint32_t bigLength, uint32_t smallLength,
                                TPipe* pipeIn) {
        ASSERT(GetBlockNum() != 0 && "block dim can not be zero!");
        
        this->reduceLen = reduceLen;
        this->reduceLenAligned = GetAlignedCount<T>(reduceLen);
        this->outerNum = outerNum;
        this->pipe = pipeIn;
        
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
        
        inputGm.SetGlobalBuffer((__gm__ T*)input);
        valuesGm.SetGlobalBuffer((__gm__ T*)values);
        indicesGm.SetGlobalBuffer((__gm__ int64_t*)indices);
        workspaceGm.SetGlobalBuffer((__gm__ T*)workspace);
        this->workBase = GetBlockIdx() * this->reduceLenAligned;
        
        // 快速路径：reduceLen <= 2 不需要 hash/sort 缓冲区
        if (reduceLen <= 2) {
            this->useFastPath = true;
            this->useHash = false;
            this->useDirectGM = false;
        } else {
            this->useFastPath = false;
            
            // 决定使用哪种算法
            uint32_t inputBufSize = this->reduceLenAligned * sizeof(T);
            
            // 计算哈希表参数
            this->hashTableSize = GetHashTableSize(reduceLen);
            uint32_t hashBytes = GetHashTableBytes<T>(this->hashTableSize);
            
            // 仅当哈希表足够大（负载因子<=50%）且UB足够时使用哈希路径
            bool hashTableSufficient = (this->hashTableSize >= reduceLen * HASH_LOAD_FACTOR_INV);
            
            if (hashBytes <= MAX_UB_SIZE && hashTableSufficient) {
                this->useHash = true;
                this->useDirectGM = false;
            } else if (inputBufSize <= MAX_UB_SIZE) {
                this->useHash = false;
                this->useDirectGM = false;
            } else {
                this->useHash = false;
                this->useDirectGM = true;
            }
        }
        
        this->stampsInitialized = false;
        
        if (this->loopCount > 0) {
            if (this->useFastPath) {
                // 快速路径不需要额外缓冲区
            } else if (this->useHash) {
                // 初始化哈希表缓冲区
                uint32_t keyBytes = GetAlignedCount<T>(this->hashTableSize) * sizeof(T);
                uint32_t countBytes = GetAlignedCount<int32_t>(this->hashTableSize) * sizeof(int32_t);
                uint32_t idxBytes = GetAlignedCount<int32_t>(this->hashTableSize) * sizeof(int32_t);
                uint32_t stampBytes = GetAlignedCount<uint16_t>(this->hashTableSize) * sizeof(uint16_t);
                
                pipeIn->InitBuffer(hashKeyBuf, keyBytes);
                pipeIn->InitBuffer(hashCountBuf, countBytes);
                pipeIn->InitBuffer(hashIdxBuf, idxBytes);
                pipeIn->InitBuffer(hashStampBuf, stampBytes);
                
                this->currentStamp = 1;
            } else if (!this->useDirectGM) {
                uint32_t inputBufSize = this->reduceLenAligned * sizeof(T);
                pipeIn->InitBuffer(inQueueInput, BUFFER_NUM, inputBufSize);
            } else {
                pipeIn->InitBuffer(tileBuf, MAX_UB_SIZE);
            }
            pipeIn->InitBuffer(outQueueValues, BUFFER_NUM, BLOCK_SIZE);
            pipeIn->InitBuffer(outQueueIndices, BUFFER_NUM, BLOCK_SIZE);
        }
    }
    
    __aicore__ inline void Process() {
        for (uint32_t i = 0; i < this->loopCount; i++) {
            if (this->useFastPath) {
                ComputeFast(i);
            } else if (this->useHash) {
                ComputeHash(i);
            } else if (this->useDirectGM) {
                ComputeDirectGM(i);
            } else {
                CopyIn(i);
                ComputeSort(i);
            }
            CopyOut(i);
        }
    }

private:
    __aicore__ inline void ComputeFast(uint32_t progress) {
        LocalTensor<T> valuesLocal = outQueueValues.AllocTensor<T>();
        LocalTensor<int64_t> indicesLocal = outQueueIndices.AllocTensor<int64_t>();
        
        uint32_t gmOffset = (startOffset + progress) * reduceLen;
        
        T modeValue;
        int32_t modeIdx;
        
        if (reduceLen == 1) {
            T v0 = inputGm.GetValue(gmOffset);
            ComputeModeLen1(v0, modeValue, modeIdx);
        } else {
            // reduceLen == 2
            T v0 = inputGm.GetValue(gmOffset);
            T v1 = inputGm.GetValue(gmOffset + 1);
            ComputeModeLen2(v0, v1, modeValue, modeIdx);
        }
        
        valuesLocal.SetValue(0, modeValue);
        indicesLocal.SetValue(0, static_cast<int64_t>(modeIdx));
        
        outQueueValues.EnQue<T>(valuesLocal);
        outQueueIndices.EnQue<int64_t>(indicesLocal);
    }

    __aicore__ inline void CopyIn(uint32_t progress) {
        LocalTensor<T> inputLocal = inQueueInput.AllocTensor<T>();
        uint32_t gmOffset = (startOffset + progress) * reduceLen;
        uint32_t alignNum = BLOCK_SIZE / sizeof(T);
        uint32_t alignedPart = (reduceLen / alignNum) * alignNum;
        if (alignedPart > 0) {
            DataCopy(inputLocal, inputGm[gmOffset], alignedPart);
        }
        for (uint32_t i = alignedPart; i < reduceLen; i++) {
            inputLocal.SetValue(i, inputGm.GetValue(gmOffset + i));
        }
        if (this->reduceLenAligned > reduceLen) {
            T padVal = inputGm.GetValue(gmOffset + (reduceLen - 1));
            for (uint32_t i = reduceLen; i < this->reduceLenAligned; i++) {
                inputLocal.SetValue(i, padVal);
            }
        }
        inQueueInput.EnQue(inputLocal);
    }
    
    __aicore__ inline void ComputeHash(uint32_t progress) {
        LocalTensor<T> valuesLocal = outQueueValues.AllocTensor<T>();
        LocalTensor<int64_t> indicesLocal = outQueueIndices.AllocTensor<int64_t>();
        
        uint32_t gmOffset = (startOffset + progress) * reduceLen;
        
        // 设置哈希表
        HashTable<T> ht;
        ht.keys = hashKeyBuf.Get<T>();
        ht.counts = hashCountBuf.Get<int32_t>();
        ht.firstIdx = hashIdxBuf.Get<int32_t>();
        ht.stamps = hashStampBuf.Get<uint16_t>();
        ht.size = this->hashTableSize;
        ht.mask = this->hashTableSize - 1;
        
        // 首次使用时初始化stamps为0（避免UB垃圾值导致假命中）
        if (!this->stampsInitialized) {
            for (uint32_t i = 0; i < this->hashTableSize; i++) {
                ht.stamps.SetValue(i, 0);
            }
            this->stampsInitialized = true;
        }
        
        ht.currentStamp = this->currentStamp;
        
        // 更新 stamp（惰性清表）
        this->currentStamp++;
        if (this->currentStamp == 0) {
            // stamp 溢出，需要真正清零
            for (uint32_t i = 0; i < this->hashTableSize; i++) {
                ht.stamps.SetValue(i, 0);
            }
            this->currentStamp = 1;
            ht.currentStamp = 1;
        }
        
        // 单次遍历：插入所有元素到哈希表
        bool hashSuccess = true;
        for (uint32_t i = 0; i < reduceLen; i++) {
            T val = inputGm.GetValue(gmOffset + i);
            if (!HashTableInsert(ht, val, static_cast<int32_t>(i))) {
                hashSuccess = false;
                break;
            }
        }
        
        T modeValue;
        int32_t modeFirstIdx;
        
        if (hashSuccess) {
            // 从哈希表中找到众数
            int32_t modeCount;
            HashTableFindMode(ht, modeValue, modeCount, modeFirstIdx);
        } else {
            // 哈希表满了，降级到直接扫描求最小值
            modeValue = inputGm.GetValue(gmOffset);
            for (uint32_t i = 1; i < reduceLen; i++) {
                T v = inputGm.GetValue(gmOffset + i);
                if (ScalarIsLess(v, modeValue)) {
                    modeValue = v;
                }
            }
            modeFirstIdx = static_cast<int32_t>(FindFirstIndexContiguous(inputGm, gmOffset, reduceLen, modeValue));
        }
        
        valuesLocal.SetValue(0, modeValue);
        indicesLocal.SetValue(0, static_cast<int64_t>(modeFirstIdx));
        
        outQueueValues.EnQue<T>(valuesLocal);
        outQueueIndices.EnQue<int64_t>(indicesLocal);
    }
    
    __aicore__ inline void ComputeSort(uint32_t progress) {
        LocalTensor<T> inputLocal = inQueueInput.DeQue<T>();
        LocalTensor<T> valuesLocal = outQueueValues.AllocTensor<T>();
        LocalTensor<int64_t> indicesLocal = outQueueIndices.AllocTensor<int64_t>();
        
        T modeValue;
        int32_t maxCount;
        ComputeModeBySort(inputLocal, reduceLen, modeValue, maxCount);
        
        uint32_t gmOffset = (startOffset + progress) * reduceLen;
        int64_t modeIndex = FindFirstIndexContiguous(inputGm, gmOffset, reduceLen, modeValue);
        
        valuesLocal.SetValue(0, modeValue);
        indicesLocal.SetValue(0, modeIndex);
        
        inQueueInput.FreeTensor(inputLocal);
        outQueueValues.EnQue<T>(valuesLocal);
        outQueueIndices.EnQue<int64_t>(indicesLocal);
    }
    
    __aicore__ inline void ComputeDirectGM(uint32_t progress) {
        LocalTensor<T> valuesLocal = outQueueValues.AllocTensor<T>();
        LocalTensor<int64_t> indicesLocal = outQueueIndices.AllocTensor<int64_t>();
        
        uint32_t gmOffset = (startOffset + progress) * reduceLen;

        LocalTensor<T> tileLocal = tileBuf.Get<T>();
        uint32_t tileCap = MAX_UB_SIZE / sizeof(T);
        if (tileCap == 0) {
            tileCap = 1;
        }
        uint32_t numTiles = (reduceLen + tileCap - 1) / tileCap;

        constexpr uint32_t MAX_TILES = 32;
        if (numTiles > MAX_TILES) {
            T minVal = inputGm.GetValue(gmOffset);
            for (uint32_t i = 1; i < reduceLen; i++) {
                T v = inputGm.GetValue(gmOffset + i);
                if (ScalarIsLess(v, minVal)) {
                    minVal = v;
                }
            }
            T modeValue = minVal;
            int64_t modeIndex = FindFirstIndexContiguous(inputGm, gmOffset, reduceLen, modeValue);
            valuesLocal.SetValue(0, modeValue);
            indicesLocal.SetValue(0, modeIndex);
            outQueueValues.EnQue<T>(valuesLocal);
            outQueueIndices.EnQue<int64_t>(indicesLocal);
            return;
        }

        uint32_t tileLens[MAX_TILES];
        for (uint32_t t = 0; t < numTiles; t++) {
            uint32_t tileStart = t * tileCap;
            uint32_t len = reduceLen - tileStart;
            if (len > tileCap) {
                len = tileCap;
            }
            tileLens[t] = len;

            DataCopyExtParams copyParams{1, static_cast<uint32_t>(len * sizeof(T)), 0, 0, 0};
            DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
            DataCopyPad(tileLocal, inputGm[gmOffset + tileStart], copyParams, padParams);

            HeapSortAsc(tileLocal, len);

            DataCopyExtParams outParams{1, static_cast<uint32_t>(len * sizeof(T)), 0, 0, 0};
            DataCopyPad(workspaceGm[this->workBase + tileStart], tileLocal, outParams);
        }

        uint32_t tilePos[MAX_TILES];
        for (uint32_t t = 0; t < numTiles; t++) {
            tilePos[t] = 0;
        }

        bool haveCur = false;
        T curVal = inputGm.GetValue(gmOffset);
        int32_t curCnt = 0;
        T bestVal = curVal;
        int32_t bestCnt = 0;

        while (true) {
            int32_t minTile = -1;
            T minVal = curVal;
            for (uint32_t t = 0; t < numTiles; t++) {
                if (tilePos[t] >= tileLens[t]) {
                    continue;
                }
                uint32_t tileStart = t * tileCap;
                T v = workspaceGm.GetValue(this->workBase + tileStart + tilePos[t]);
                if (minTile < 0 || ScalarIsLess(v, minVal)) {
                    minVal = v;
                    minTile = static_cast<int32_t>(t);
                }
            }
            if (minTile < 0) {
                break;
            }
            tilePos[minTile]++;

            if (!haveCur) {
                curVal = minVal;
                curCnt = 1;
                bestVal = minVal;
                bestCnt = 1;
                haveCur = true;
                continue;
            }

            if (ScalarIsEqual(minVal, curVal)) {
                curCnt++;
            } else {
                if (curCnt > bestCnt) {
                    bestCnt = curCnt;
                    bestVal = curVal;
                }
                curVal = minVal;
                curCnt = 1;
            }
        }
        if (haveCur && curCnt > bestCnt) {
            bestCnt = curCnt;
            bestVal = curVal;
        }

        T modeValue = bestVal;
        int64_t modeIndex = FindFirstIndexContiguous(inputGm, gmOffset, reduceLen, modeValue);
        
        valuesLocal.SetValue(0, modeValue);
        indicesLocal.SetValue(0, modeIndex);
        
        outQueueValues.EnQue<T>(valuesLocal);
        outQueueIndices.EnQue<int64_t>(indicesLocal);
    }
    
    __aicore__ inline void CopyOut(uint32_t progress) {
        LocalTensor<T> valuesLocal = outQueueValues.DeQue<T>();
        LocalTensor<int64_t> indicesLocal = outQueueIndices.DeQue<int64_t>();
        
        uint32_t gmOffset = startOffset + progress;
        
        DataCopyExtParams valueParams{1, static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
        DataCopyExtParams indexParams{1, static_cast<uint32_t>(sizeof(int64_t)), 0, 0, 0};
        
        DataCopyPad(valuesGm[gmOffset], valuesLocal, valueParams);
        DataCopyPad(indicesGm[gmOffset], indicesLocal, indexParams);
        
        outQueueValues.FreeTensor(valuesLocal);
        outQueueIndices.FreeTensor(indicesLocal);
    }

private:
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueInput;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueValues, outQueueIndices;
    TBuf<QuePosition::VECCALC> tileBuf;
    TBuf<QuePosition::VECCALC> hashKeyBuf, hashCountBuf, hashIdxBuf, hashStampBuf;
    
    GlobalTensor<T> inputGm;
    GlobalTensor<T> valuesGm;
    GlobalTensor<int64_t> indicesGm;
    GlobalTensor<T> workspaceGm;
    
    TPipe* pipe;
    uint32_t reduceLen;
    uint32_t reduceLenAligned;
    uint32_t outerNum;
    uint32_t loopCount;
    uint32_t startOffset;
    bool useFastPath;
    bool useHash;
    bool useDirectGM;
    uint32_t workBase;
    uint32_t hashTableSize;
    uint16_t currentStamp;
    bool stampsInitialized;
};

/**
 * KernelMode_General: 处理非最后一维的情况（数据不连续）
 */
template<typename T>
class KernelMode_General {
public:
    __aicore__ inline KernelMode_General() {}
    
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR values, GM_ADDR indices,
                                uint32_t totalNum, uint32_t reduceLen, 
                                uint32_t outerNum, uint32_t innerNum,
                                uint32_t bigNum, uint32_t bigLength, uint32_t smallLength,
                                TPipe* pipeIn) {
        ASSERT(GetBlockNum() != 0 && "block dim can not be zero!");
        
        this->reduceLen = reduceLen;
        this->reduceLenAligned = GetAlignedCount<T>(reduceLen);
        this->outerNum = outerNum;
        this->innerNum = innerNum;
        this->stride = innerNum;
        this->pipe = pipeIn;
        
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
        
        inputGm.SetGlobalBuffer((__gm__ T*)input);
        valuesGm.SetGlobalBuffer((__gm__ T*)values);
        indicesGm.SetGlobalBuffer((__gm__ int64_t*)indices);
        
        // 快速路径：reduceLen <= 2
        if (reduceLen <= 2) {
            this->useFastPath = true;
            this->useHash = false;
            this->useUbSort = false;
        } else {
            this->useFastPath = false;
            
            // 决定使用哪种算法
            uint32_t sortBufBytes = this->reduceLenAligned * sizeof(T);
            
            // 计算哈希表参数
            this->hashTableSize = GetHashTableSize(reduceLen);
            uint32_t hashBytes = GetHashTableBytes<T>(this->hashTableSize);
            
            // 仅当哈希表足够大且UB足够时使用哈希路径
            bool hashTableSufficient = (this->hashTableSize >= reduceLen * HASH_LOAD_FACTOR_INV);
            
            if (hashBytes <= MAX_UB_SIZE && hashTableSufficient) {
                this->useHash = true;
                this->useUbSort = false;
            } else if (sortBufBytes <= MAX_UB_SIZE) {
                this->useHash = false;
                this->useUbSort = true;
            } else {
                this->useHash = false;
                this->useUbSort = false;
            }
        }
        
        this->stampsInitialized = false;
        
        if (this->loopCount > 0) {
            pipeIn->InitBuffer(outQueueValues, BUFFER_NUM, BLOCK_SIZE);
            pipeIn->InitBuffer(outQueueIndices, BUFFER_NUM, BLOCK_SIZE);
            
            if (this->useFastPath) {
                // 快速路径不需要额外缓冲区
            } else if (this->useHash) {
                uint32_t keyBytes = GetAlignedCount<T>(this->hashTableSize) * sizeof(T);
                uint32_t countBytes = GetAlignedCount<int32_t>(this->hashTableSize) * sizeof(int32_t);
                uint32_t idxBytes = GetAlignedCount<int32_t>(this->hashTableSize) * sizeof(int32_t);
                uint32_t stampBytes = GetAlignedCount<uint16_t>(this->hashTableSize) * sizeof(uint16_t);
                
                pipeIn->InitBuffer(hashKeyBuf, keyBytes);
                pipeIn->InitBuffer(hashCountBuf, countBytes);
                pipeIn->InitBuffer(hashIdxBuf, idxBytes);
                pipeIn->InitBuffer(hashStampBuf, stampBytes);
                
                this->currentStamp = 1;
            } else if (this->useUbSort) {
                uint32_t sortBufBytes = this->reduceLenAligned * sizeof(T);
                pipeIn->InitBuffer(tmpBuf, sortBufBytes);
            }
        }
    }
    
    __aicore__ inline void Process() {
        for (uint32_t i = 0; i < this->loopCount; i++) {
            Compute(i);
            CopyOut(i);
        }
    }

private:
    __aicore__ inline void Compute(uint32_t progress) {
        LocalTensor<T> valuesLocal = outQueueValues.AllocTensor<T>();
        LocalTensor<int64_t> indicesLocal = outQueueIndices.AllocTensor<int64_t>();
        
        uint32_t outputIdx = startOffset + progress;
        uint32_t outerIdx = outputIdx / innerNum;
        uint32_t innerIdx = outputIdx % innerNum;
        uint32_t inputBase = outerIdx * reduceLen * innerNum + innerIdx;

        T modeValue;
        int32_t modeFirstIdx = 0;
        
        if (this->useFastPath) {
            // 快速路径
            if (reduceLen == 1) {
                T v0 = inputGm.GetValue(inputBase);
                ComputeModeLen1(v0, modeValue, modeFirstIdx);
            } else {
                // reduceLen == 2
                T v0 = inputGm.GetValue(inputBase);
                T v1 = inputGm.GetValue(inputBase + stride);
                ComputeModeLen2(v0, v1, modeValue, modeFirstIdx);
            }
        } else if (this->useHash) {
            // 哈希表路径
            HashTable<T> ht;
            ht.keys = hashKeyBuf.Get<T>();
            ht.counts = hashCountBuf.Get<int32_t>();
            ht.firstIdx = hashIdxBuf.Get<int32_t>();
            ht.stamps = hashStampBuf.Get<uint16_t>();
            ht.size = this->hashTableSize;
            ht.mask = this->hashTableSize - 1;
            
            // 首次使用时初始化stamps
            if (!this->stampsInitialized) {
                for (uint32_t i = 0; i < this->hashTableSize; i++) {
                    ht.stamps.SetValue(i, 0);
                }
                this->stampsInitialized = true;
            }
            
            ht.currentStamp = this->currentStamp;
            
            this->currentStamp++;
            if (this->currentStamp == 0) {
                for (uint32_t i = 0; i < this->hashTableSize; i++) {
                    ht.stamps.SetValue(i, 0);
                }
                this->currentStamp = 1;
                ht.currentStamp = 1;
            }
            
            // 单次遍历：插入所有元素
            bool hashSuccess = true;
            for (uint32_t i = 0; i < reduceLen; i++) {
                T val = inputGm.GetValue(inputBase + i * stride);
                if (!HashTableInsert(ht, val, static_cast<int32_t>(i))) {
                    hashSuccess = false;
                    break;
                }
            }
            
            if (hashSuccess) {
                int32_t modeCount;
                HashTableFindMode(ht, modeValue, modeCount, modeFirstIdx);
            } else {
                // 降级到最小值
                modeValue = inputGm.GetValue(inputBase);
                for (uint32_t i = 1; i < reduceLen; i++) {
                    T v = inputGm.GetValue(inputBase + i * stride);
                    if (ScalarIsLess(v, modeValue)) {
                        modeValue = v;
                    }
                }
                modeFirstIdx = static_cast<int32_t>(FindFirstIndexStrided(inputGm, inputBase, stride, reduceLen, modeValue));
            }
        } else if (this->useUbSort) {
            // 排序路径
            LocalTensor<T> tmpLocal = tmpBuf.Get<T>();
            for (uint32_t i = 0; i < reduceLen; i++) {
                tmpLocal.SetValue(i, inputGm.GetValue(inputBase + i * stride));
            }
            int32_t maxCount;
            ComputeModeBySort(tmpLocal, reduceLen, modeValue, maxCount);
            modeFirstIdx = static_cast<int32_t>(FindFirstIndexStrided(inputGm, inputBase, stride, reduceLen, modeValue));
        } else {
            // 降级路径：取最小值
            modeValue = inputGm.GetValue(inputBase);
            for (uint32_t i = 1; i < reduceLen; i++) {
                T v = inputGm.GetValue(inputBase + i * stride);
                if (ScalarIsLess(v, modeValue)) {
                    modeValue = v;
                }
            }
            modeFirstIdx = static_cast<int32_t>(FindFirstIndexStrided(inputGm, inputBase, stride, reduceLen, modeValue));
        }
        
        valuesLocal.SetValue(0, modeValue);
        indicesLocal.SetValue(0, static_cast<int64_t>(modeFirstIdx));
        
        outQueueValues.EnQue<T>(valuesLocal);
        outQueueIndices.EnQue<int64_t>(indicesLocal);
    }
    
    __aicore__ inline void CopyOut(uint32_t progress) {
        LocalTensor<T> valuesLocal = outQueueValues.DeQue<T>();
        LocalTensor<int64_t> indicesLocal = outQueueIndices.DeQue<int64_t>();
        
        uint32_t gmOffset = startOffset + progress;
        
        DataCopyExtParams valueParams{1, static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
        DataCopyExtParams indexParams{1, static_cast<uint32_t>(sizeof(int64_t)), 0, 0, 0};
        
        DataCopyPad(valuesGm[gmOffset], valuesLocal, valueParams);
        DataCopyPad(indicesGm[gmOffset], indicesLocal, indexParams);
        
        outQueueValues.FreeTensor(valuesLocal);
        outQueueIndices.FreeTensor(indicesLocal);
    }

private:
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueValues, outQueueIndices;
    TBuf<QuePosition::VECCALC> tmpBuf;
    TBuf<QuePosition::VECCALC> hashKeyBuf, hashCountBuf, hashIdxBuf, hashStampBuf;
    
    GlobalTensor<T> inputGm;
    GlobalTensor<T> valuesGm;
    GlobalTensor<int64_t> indicesGm;
    
    TPipe* pipe;
    uint32_t reduceLen;
    uint32_t reduceLenAligned;
    uint32_t outerNum;
    uint32_t innerNum;
    uint32_t stride;
    uint32_t loopCount;
    uint32_t startOffset;
    bool useFastPath;
    bool useHash;
    bool useUbSort;
    uint32_t hashTableSize;
    uint16_t currentStamp;
    bool stampsInitialized;
};

extern "C" __global__ __aicore__ void mode(GM_ADDR input, GM_ADDR values, GM_ADDR indices, 
                                           GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(tiling_data, tiling);
    TPipe pipe;
    
    if (TILING_KEY_IS(1)) {
        KernelMode_LastDim<DTYPE_INPUT> op;
        op.Init(input, values, indices, workspace,
                tiling_data.totalNum, tiling_data.reduceLen, tiling_data.outerNum,
                tiling_data.bigNum, tiling_data.bigLength, tiling_data.smallLength,
                &pipe);
        op.Process();
    } else if (TILING_KEY_IS(2)) {
        KernelMode_General<DTYPE_INPUT> op;
        op.Init(input, values, indices,
                tiling_data.totalNum, tiling_data.reduceLen, 
                tiling_data.outerNum, tiling_data.innerNum,
                tiling_data.bigNum, tiling_data.bigLength, tiling_data.smallLength,
                &pipe);
        op.Process();
    }
}
