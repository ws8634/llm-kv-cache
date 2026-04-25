"""
解码模块
包含带 KV Cache 和不带 KV Cache 的两种自回归解码路径
"""

from typing import List, Tuple, Optional
import torch
import torch.nn.functional as F

from model import TinyDecoderModel
from kv_cache import KVCacheState, DecodingStats


def decode_without_cache(
    model: TinyDecoderModel,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    stats: Optional[DecodingStats] = None,
    return_logits: bool = False
) -> Tuple[torch.Tensor, Optional[List[torch.Tensor]]]:
    """
    不带 KV Cache 的自回归解码（朴素做法）
    
    每一步都对当前完整序列做注意力计算，复杂度随步数上升。
    
    Args:
        model: Decoder-Only 模型
        input_ids: 输入 token IDs，形状为 (batch_size, seq_len)
        max_new_tokens: 最大生成 token 数
        stats: 统计信息对象（可选）
        return_logits: 是否返回每步的 logits
        
    Returns:
        generated: 生成的 token IDs，形状为 (batch_size, seq_len + max_new_tokens)
        all_logits: 每步的 logits 列表（如果 return_logits=True）
    """
    model.eval()
    
    generated = input_ids.clone()
    batch_size = input_ids.shape[0]
    prompt_len = input_ids.shape[1]
    
    all_logits = [] if return_logits else None
    
    if stats is not None:
        stats.prompt_len = prompt_len
    
    with torch.no_grad():
        for step in range(max_new_tokens):
            current_seq_len = generated.shape[1]
            
            logits, _ = model(generated, use_cache=False)
            
            next_token_logits = logits[:, -1, :]
            
            if return_logits:
                all_logits.append(next_token_logits.clone())
            
            next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            
            generated = torch.cat([generated, next_token], dim=-1)
            
            if stats is not None:
                flops = stats.estimate_attention_flops(
                    seq_len=current_seq_len,
                    embed_dim=model.embed_dim,
                    num_heads=model.num_heads,
                    num_layers=model.num_layers,
                    is_new_token_only=False
                )
                stats.record_without_cache_step(attn_seq_len=current_seq_len, flops=flops)
    
    return generated, all_logits


def decode_with_cache(
    model: TinyDecoderModel,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    stats: Optional[DecodingStats] = None,
    return_logits: bool = False
) -> Tuple[torch.Tensor, Optional[List[torch.Tensor]]]:
    """
    带 KV Cache 的自回归解码（优化做法）
    
    维护每层的 K、V 张量并完成拼接，每步只计算新 token 的 Q，
    复用历史的 K、V，复杂度为线性。
    
    Args:
        model: Decoder-Only 模型
        input_ids: 输入 token IDs，形状为 (batch_size, seq_len)
        max_new_tokens: 最大生成 token 数
        stats: 统计信息对象（可选）
        return_logits: 是否返回每步的 logits
        
    Returns:
        generated: 生成的 token IDs，形状为 (batch_size, seq_len + max_new_tokens)
        all_logits: 每步的 logits 列表（如果 return_logits=True）
    """
    model.eval()
    
    generated = input_ids.clone()
    batch_size = input_ids.shape[0]
    prompt_len = input_ids.shape[1]
    
    all_logits = [] if return_logits else None
    
    if stats is not None:
        stats.prompt_len = prompt_len
    
    head_dim = model.embed_dim // model.num_heads
    kv_cache = KVCacheState(
        num_layers=model.num_layers,
        num_heads=model.num_heads,
        head_dim=head_dim
    )
    
    with torch.no_grad():
        logits, past_key_values = model(input_ids, use_cache=True)
        
        if past_key_values is not None:
            kv_cache.update_from_key_values(past_key_values)
        
        next_token_logits = logits[:, -1, :]
        if return_logits:
            all_logits.append(next_token_logits.clone())
        
        next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
        generated = torch.cat([generated, next_token], dim=-1)
        
        if stats is not None:
            flops = stats.estimate_attention_flops(
                seq_len=prompt_len,
                embed_dim=model.embed_dim,
                num_heads=model.num_heads,
                num_layers=model.num_layers,
                is_new_token_only=False
            )
            stats.record_with_cache_step(attn_seq_len=prompt_len, flops=flops)
        
        current_input = next_token
        
        for step in range(1, max_new_tokens):
            current_seq_len = kv_cache.get_cache_seq_len() + 1
            
            past_kv = kv_cache.get_past_key_values() if kv_cache.get_cache_seq_len() > 0 else None
            
            logits, new_key_values = model(
                current_input,
                past_key_values=past_kv,
                use_cache=True
            )
            
            if new_key_values is not None:
                kv_cache.update_from_key_values(new_key_values)
            
            next_token_logits = logits[:, -1, :]
            if return_logits:
                all_logits.append(next_token_logits.clone())
            
            next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            generated = torch.cat([generated, next_token], dim=-1)
            
            current_input = next_token
            
            if stats is not None:
                flops = stats.estimate_attention_flops(
                    seq_len=current_seq_len,
                    embed_dim=model.embed_dim,
                    num_heads=model.num_heads,
                    num_layers=model.num_layers,
                    is_new_token_only=True
                )
                stats.record_with_cache_step(attn_seq_len=current_seq_len, flops=flops)
    
    return generated, all_logits


def compare_logits(
    logits_without_cache: List[torch.Tensor],
    logits_with_cache: List[torch.Tensor],
    atol: float = 1e-5
) -> Tuple[bool, List[float]]:
    """
    比较两组 logits 是否在浮点误差允许范围内一致
    
    Args:
        logits_without_cache: 不带 Cache 的 logits 列表
        logits_with_cache: 带 Cache 的 logits 列表
        atol: 绝对容差
        
    Returns:
        all_close: 是否所有 logits 都接近
        max_diffs: 每步的最大差异
    """
    if len(logits_without_cache) != len(logits_with_cache):
        return False, [float('inf')]
    
    max_diffs = []
    all_close = True
    
    for i, (logits_wo, logits_w) in enumerate(zip(logits_without_cache, logits_with_cache)):
        diff = torch.abs(logits_wo - logits_w)
        max_diff = diff.max().item()
        max_diffs.append(max_diff)
        
        if not torch.allclose(logits_wo, logits_w, atol=atol):
            all_close = False
    
    return all_close, max_diffs


def verify_correctness(
    model: TinyDecoderModel,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    atol: float = 1e-5
) -> dict:
    """
    验证带 Cache 和不带 Cache 的解码结果是否一致
    
    Args:
        model: Decoder-Only 模型
        input_ids: 输入 token IDs
        max_new_tokens: 最大生成 token 数
        atol: 绝对容差
        
    Returns:
        包含验证结果的字典
    """
    stats = DecodingStats()
    
    generated_wo, logits_wo = decode_without_cache(
        model, input_ids, max_new_tokens, stats=stats, return_logits=True
    )
    
    generated_w, logits_w = decode_with_cache(
        model, input_ids, max_new_tokens, stats=stats, return_logits=True
    )
    
    tokens_match = torch.equal(generated_wo, generated_w)
    
    logits_close, max_diffs = compare_logits(logits_wo, logits_w, atol)
    
    result = {
        "tokens_match": tokens_match,
        "logits_close": logits_close,
        "max_diffs": max_diffs,
        "atol": atol,
        "generated_without_cache": generated_wo,
        "generated_with_cache": generated_w,
        "stats": stats,
    }
    
    return result


def print_verification_result(result: dict) -> None:
    """
    打印验证结果
    
    Args:
        result: verify_correctness 返回的结果字典
    """
    print("\n" + "=" * 70)
    print("正确性验证结果")
    print("=" * 70)
    
    print(f"\n生成的 token 序列是否一致: {result['tokens_match']}")
    print(f"Logits 是否在容差范围内一致: {result['logits_close']}")
    print(f"容差 (atol): {result['atol']}")
    
    if result['max_diffs']:
        print(f"\n每步最大差异:")
        for i, diff in enumerate(result['max_diffs']):
            status = "✓" if diff <= result['atol'] else "✗"
            print(f"  步骤 {i+1}: {diff:.2e} {status}")
    
    print(f"\n不带 Cache 生成的序列: {result['generated_without_cache'][0].tolist()}")
    print(f"带 Cache 生成的序列:   {result['generated_with_cache'][0].tolist()}")
    
    if result['tokens_match'] and result['logits_close']:
        print("\n" + "✓" * 70)
        print("✓ 验证通过：带 KV Cache 和不带 KV Cache 的结果完全一致！")
        print("✓" * 70)
    else:
        print("\n" + "✗" * 70)
        print("✗ 验证失败：结果不一致，请检查实现！")
        print("✗" * 70)
    
    print("")
