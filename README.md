# 大模型推理优化：KV Cache 原理与实现

实现自回归解码中的 KV Cache 缓存机制，复用历史时刻键值对，大幅降低重复计算，将推理复杂度从 O(N²) 优化至 O(N)。

## 核心特性

- **KV缓存**: 键值对缓存存储与更新
- **增量计算**: 仅计算新 token 的注意力
- **复杂度优化**: O(N²) → O(N) 推理加速
- **内存管理**: 动态缓存分配与释放

## 适用场景

- 大模型推理加速
- 流式生成优化
- 长文本推理
- 服务化部署性能提升

## 快速开始

### 安装依赖

```bash
pip install -r requirements.txt
```

### 运行演示

```bash
python main.py
```

## 演示内容

本项目包含一个完整的可运行演示，用于对比带 KV Cache 和不带 KV Cache 的自回归解码：

### 1. 工作流程可视化
- 不带 KV Cache：每步对完整序列做注意力，复杂度随步数增加
- 带 KV Cache：只计算新 token 的 Q，复用历史 K、V

### 2. 正确性验证
- 两种方式在相同随机种子和权重下产生完全一致的结果
- logits 在浮点误差范围内完全匹配

### 3. 性能统计对比
- FLOPs 估计：清晰展示计算量差异
- 复杂度分析：不带 Cache O(N³) vs 带 Cache O(N²)

### 4. 计时对比
- 实际运行时间测量
- 加速比计算

## 代码模块结构

```
09-llm-kv-cache/
├── README.md           # 本文件
├── requirements.txt    # 依赖文件
├── main.py             # 入口脚本
├── model.py            # 模型定义（支持 KV Cache）
├── kv_cache.py         # KV Cache 状态结构
└── decoding.py         # 两种解码路径
```

### 模块说明

- **model.py**: 极小的 Decoder-Only 模型，使用 PyTorch 张量运算实现，不依赖高层封装
  - `CausalAttentionWithKVCache`: 支持 KV Cache 的因果自注意力
  - `DecoderLayer`: 包含注意力和 FFN 的 Decoder 层
  - `TinyDecoderModel`: 完整的小型模型

- **kv_cache.py**: KV Cache 状态管理
  - `KVCacheState`: 管理每层的 K、V 缓存
  - `DecodingStats`: 跟踪和对比计算开销
  - `visualize_kv_cache_workflow`: 可视化工作流程

- **decoding.py**: 解码实现
  - `decode_without_cache`: 不带 Cache 的朴素解码
  - `decode_with_cache`: 带 Cache 的优化解码
  - `verify_correctness`: 验证结果一致性

- **main.py**: 入口脚本
  - 运行完整的对比实验
  - 打印详细的结果和统计信息

## 与原有主题的关系

本演示是对原有 KV Cache 主题的补充，提供了：

1. **可运行的代码实现**：不依赖高层 `generate` 封装，用 PyTorch 张量运算手动实现 KV Cache 的维护和拼接
2. **正确性对比**：验证带 Cache 和不带 Cache 的结果在浮点误差范围内完全一致
3. **开销对比**：通过 FLOPs 估计和实际计时，直观展示 KV Cache 带来的计算量减少

这与之前的 `04-llm-causal-mask`（因果掩码）主题形成补充——因果掩码确保自回归生成的正确性，而 KV Cache 则在保持正确性的同时大幅提升推理效率。

## 模型参数

演示使用极小的模型规模，便于本地 CPU 运行：

- 词表大小: 32
- 嵌入维度: 16
- 注意力头数: 2
- Decoder 层数: 2
- 头维度: 8
- 模型参数量: 约 4K

## 预期输出

运行 `python main.py` 后，你将看到：

1. 工作流程可视化（带 Cache vs 不带 Cache）
2. 正确性验证结果（应显示一致）
3. FLOPs 统计对比（带 Cache 的计算量显著减少）
4. 实际计时对比
5. 详细的原理总结

## 扩展建议

可以尝试修改以下参数来观察效果：

- `MAX_NEW_TOKENS`: 增加生成步数，观察加速比变化
- `PROMPT_LEN`: 改变提示词长度
- 模型参数：增加层数、头数、嵌入维度等

当生成步数较多时，KV Cache 的优势会更加明显。
