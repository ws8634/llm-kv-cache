import torch
import time
import argparse

from model import MiniGPT, MiniGPTConfig
from decoding import decode_naive, decode_with_kv_cache


def print_comparison(
    tokens_naive: list,
    tokens_kv: list,
    metrics_naive: list,
    metrics_kv: list,
    prompt_len: int
):
    print("\n" + "=" * 80)
    print("KV Cache 演示 - 对比结果")
    print("=" * 80)
    
    print(f"\n初始 Prompt 长度: {prompt_len}")
    print(f"生成的新 token 数量: {len(tokens_naive) - prompt_len}")
    
    print("\n" + "-" * 40 + " 正确性验证 " + "-" * 40)
    
    tokens_match = tokens_naive == tokens_kv
    print(f"两种方法生成的 token 序列是否一致: {'✅ 是' if tokens_match else '❌ 否'}")
    
    if not tokens_match:
        print(f"  朴素方法: {tokens_naive}")
        print(f"  KV Cache: {tokens_kv}")
    
    total_flops_naive = sum(m['flops_estimate'] for m in metrics_naive)
    total_flops_kv = sum(m['flops_estimate'] for m in metrics_kv)
    flops_ratio = total_flops_naive / total_flops_kv if total_flops_kv > 0 else 1
    
    print("\n" + "-" * 40 + " 计算量对比 " + "-" * 40)
    print(f"朴素方法总 FLOPs: {total_flops_naive:,.0f}")
    print(f"KV Cache 总 FLOPs:  {total_flops_kv:,.0f}")
    print(f"KV Cache 节省计算量: {flops_ratio:.2f}x")
    
    print("\n" + "-" * 40 + " 每步详细对比 " + "-" * 40)
    print(f"{'Step':<6} {'SeqLen(Naive)':<15} {'SeqLen(KV)':<15} {'FLOPs(Naive)':<20} {'FLOPs(KV)':<20} {'Ratio':<10}")
    print("-" * 90)
    
    for m_n, m_k in zip(metrics_naive, metrics_kv):
        ratio = m_n['flops_estimate'] / m_k['flops_estimate'] if m_k['flops_estimate'] > 0 else 1
        print(f"{m_n['step']:<6} {m_n['seq_len_used']:<15} {m_k['seq_len_used']:<15} "
              f"{m_n['flops_estimate']:<20,.0f} {m_k['flops_estimate']:<20,.0f} {ratio:.2f}x")
    
    print("\n" + "=" * 80)
    print("说明:")
    print("- 朴素方法: 每步对完整序列重新计算注意力，复杂度 O(n²)")
    print("- KV Cache: 缓存历史 Key/Value，每步只处理新 token，复杂度 O(n)")
    print("- 随着生成步数增加，KV Cache 的优势会越来越明显")
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(description='KV Cache 演示 - 对比朴素解码与 KV Cache 解码')
    parser.add_argument('--seed', type=int, default=42, help='随机种子 (默认: 42)')
    parser.add_argument('--prompt-len', type=int, default=4, help='初始 Prompt 长度 (默认: 4)')
    parser.add_argument('--max-new-tokens', type=int, default=8, help='生成的新 token 数量 (默认: 8)')
    parser.add_argument('--temperature', type=float, default=1.0, help='采样温度 (默认: 1.0)')
    parser.add_argument('--top-k', type=int, default=None, help='Top-K 采样 (默认: None，即贪心采样)')
    parser.add_argument('--do-sample', action='store_true', help='是否使用随机采样 (默认: False，贪心)')
    parser.add_argument('--device', type=str, default='cpu', help='计算设备 (默认: cpu)')
    
    args = parser.parse_args()
    
    print(f"设置随机种子: {args.seed}")
    torch.manual_seed(args.seed)
    
    print(f"使用设备: {args.device}")
    device = torch.device(args.device)
    
    print("\n初始化小型 Transformer 模型...")
    config = MiniGPTConfig()
    model = MiniGPT(config)
    model.to(device)
    model.eval()
    
    print(f"模型配置:")
    print(f"  - 层数: {config.num_layers}")
    print(f"  - 注意力头数: {config.num_heads}")
    print(f"  - 每个头的维度: {config.head_dim}")
    print(f"  - 词表大小: {config.vocab_size}")
    print(f"  - 隐藏层维度: {config.hidden_dim}")
    
    print(f"\n生成随机 Prompt (长度: {args.prompt_len})...")
    input_ids = torch.randint(
        low=0,
        high=config.vocab_size,
        size=(1, args.prompt_len),
        device=device
    )
    print(f"Prompt Token IDs: {input_ids[0].tolist()}")
    
    print("\n" + "-" * 40 + " 运行朴素解码 " + "-" * 40)
    start_time = time.time()
    tokens_naive, metrics_naive = decode_naive(
        model=model,
        input_ids=input_ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        do_sample=args.do_sample
    )
    naive_time = time.time() - start_time
    print(f"朴素解码完成，耗时: {naive_time:.4f} 秒")
    print(f"生成的完整序列: {tokens_naive}")
    
    print("\n" + "-" * 40 + " 运行 KV Cache 解码 " + "-" * 40)
    start_time = time.time()
    tokens_kv, metrics_kv = decode_with_kv_cache(
        model=model,
        input_ids=input_ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        do_sample=args.do_sample
    )
    kv_time = time.time() - start_time
    print(f"KV Cache 解码完成，耗时: {kv_time:.4f} 秒")
    print(f"生成的完整序列: {tokens_kv}")
    
    print_comparison(
        tokens_naive=tokens_naive,
        tokens_kv=tokens_kv,
        metrics_naive=metrics_naive,
        metrics_kv=metrics_kv,
        prompt_len=args.prompt_len
    )


if __name__ == "__main__":
    main()
