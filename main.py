"""
KV Cache 演示入口脚本
运行带 KV Cache 和不带 KV Cache 的解码对比实验
"""

import torch
import time

from model import TinyDecoderModel
from kv_cache import DecodingStats, visualize_kv_cache_workflow
from decoding import verify_correctness, print_verification_result


def main():
    """
    主函数：运行 KV Cache 演示
    """
    print("=" * 70)
    print("KV Cache 演示：自回归解码中的键值缓存机制")
    print("=" * 70)
    
    SEED = 42
    torch.manual_seed(SEED)
    
    VOCAB_SIZE = 32
    EMBED_DIM = 16
    NUM_HEADS = 2
    NUM_LAYERS = 2
    MAX_SEQ_LEN = 128
    
    PROMPT_LEN = 4
    MAX_NEW_TOKENS = 8
    
    print(f"\n模型参数:")
    print(f"  - 词表大小: {VOCAB_SIZE}")
    print(f"  - 嵌入维度: {EMBED_DIM}")
    print(f"  - 注意力头数: {NUM_HEADS}")
    print(f"  - Decoder 层数: {NUM_LAYERS}")
    print(f"  - 头维度: {EMBED_DIM // NUM_HEADS}")
    
    print(f"\n实验参数:")
    print(f"  - 随机种子: {SEED}")
    print(f"  - 提示词长度: {PROMPT_LEN}")
    print(f"  - 生成步数: {MAX_NEW_TOKENS}")
    
    print("\n" + "=" * 70)
    print("一、工作流程可视化")
    print("=" * 70)
    print(visualize_kv_cache_workflow(prompt_len=PROMPT_LEN, gen_steps=MAX_NEW_TOKENS))
    
    print("\n" + "=" * 70)
    print("二、创建模型和输入")
    print("=" * 70)
    
    model = TinyDecoderModel(
        vocab_size=VOCAB_SIZE,
        embed_dim=EMBED_DIM,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        max_seq_len=MAX_SEQ_LEN
    )
    
    print(f"\n模型参数量: {sum(p.numel() for p in model.parameters()):,}")
    
    batch_size = 1
    input_ids = torch.randint(0, VOCAB_SIZE, (batch_size, PROMPT_LEN))
    
    print(f"\n输入 token IDs: {input_ids[0].tolist()}")
    
    print("\n" + "=" * 70)
    print("三、正确性验证")
    print("=" * 70)
    print("\n验证带 KV Cache 和不带 KV Cache 的结果是否一致...")
    
    result = verify_correctness(
        model=model,
        input_ids=input_ids,
        max_new_tokens=MAX_NEW_TOKENS,
        atol=1e-5
    )
    
    print_verification_result(result)
    
    print("\n" + "=" * 70)
    print("四、性能统计对比")
    print("=" * 70)
    
    stats = result["stats"]
    print(stats.get_summary())
    
    print("\n" + "=" * 70)
    print("五、计时对比")
    print("=" * 70)
    
    print("\n执行多次计时以获得更可靠的结果...")
    
    NUM_RUNS = 5
    
    from decoding import decode_without_cache, decode_with_cache
    
    times_without_cache = []
    for i in range(NUM_RUNS):
        torch.manual_seed(SEED)
        start_time = time.perf_counter()
        decode_without_cache(model, input_ids, MAX_NEW_TOKENS)
        elapsed = time.perf_counter() - start_time
        times_without_cache.append(elapsed)
    
    times_with_cache = []
    for i in range(NUM_RUNS):
        torch.manual_seed(SEED)
        start_time = time.perf_counter()
        decode_with_cache(model, input_ids, MAX_NEW_TOKENS)
        elapsed = time.perf_counter() - start_time
        times_with_cache.append(elapsed)
    
    avg_time_without = sum(times_without_cache) / NUM_RUNS
    avg_time_with = sum(times_with_cache) / NUM_RUNS
    
    print(f"\n计时结果（{NUM_RUNS} 次平均）:")
    print(f"  不带 KV Cache: {avg_time_without * 1000:.2f} ms")
    print(f"  带 KV Cache:   {avg_time_with * 1000:.2f} ms")
    
    if avg_time_with > 0:
        speedup = avg_time_without / avg_time_with
        print(f"\n  实际加速比: {speedup:.2f}x")
        print(f"  时间减少: {(1 - 1/speedup) * 100:.1f}%")
    
    print("\n" + "=" * 70)
    print("六、总结")
    print("=" * 70)
    
    print("""
KV Cache 核心原理:

1. 问题分析：
   - 不带 Cache：每生成一个 token，都要对完整序列重新计算注意力
   - 序列长度随生成步数增加，复杂度从 O(N²) 每步累积到 O(N³)
   - 历史 token 的 K、V 被重复计算，造成巨大浪费

2. KV Cache 解决方案：
   - 预处理阶段：对 prompt 计算一次完整的 K、V 并缓存
   - 生成阶段：只计算新 token 的 Q、K、V
   - 历史 K、V 直接从缓存读取，无需重新计算
   - 注意力只需计算新 token 对所有历史的关注

3. 复杂度对比：
   - 不带 Cache：总复杂度 O(N³)，每步 O(N²)
   - 带 Cache：总复杂度 O(N²)，每步 O(N)
   - 当 N 很大时（如长文本生成），差距非常显著

4. 本演示验证：
   - 两种方式在相同随机种子下产生完全一致的结果
   - logits 在浮点误差范围内完全匹配
   - FLOPs 统计清晰展示了计算量的差异
""")
    
    print("=" * 70)
    print("演示完成！")
    print("=" * 70)


if __name__ == "__main__":
    main()
