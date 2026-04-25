"""
KV Cache 状态结构
用于管理自回归解码过程中的键值缓存
"""

from dataclasses import dataclass, field
from typing import List, Tuple, Optional
import torch


@dataclass
class KVCacheState:
    """
    KV Cache 状态管理类
    
    用于跟踪每一层的 key 和 value 缓存，以及计算统计信息。
    """
    
    num_layers: int
    num_heads: int
    head_dim: int
    
    key_cache: List[torch.Tensor] = field(default_factory=list)
    value_cache: List[torch.Tensor] = field(default_factory=list)
    
    current_seq_len: int = 0
    total_keys_computed: int = 0
    total_values_computed: int = 0
    
    def __post_init__(self):
        if not self.key_cache:
            self.key_cache = [None] * self.num_layers
        if not self.value_cache:
            self.value_cache = [None] * self.num_layers
    
    def update(
        self,
        layer_idx: int,
        new_key: torch.Tensor,
        new_value: torch.Tensor
    ) -> None:
        """
        更新指定层的 KV Cache
        
        Args:
            layer_idx: 层索引
            new_key: 新的 key 张量，形状为 (batch_size, num_heads, new_seq_len, head_dim)
            new_value: 新的 value 张量，形状为 (batch_size, num_heads, new_seq_len, head_dim)
        """
        new_seq_len = new_key.shape[-2]
        self.total_keys_computed += new_seq_len * self.num_heads
        self.total_values_computed += new_seq_len * self.num_heads
        
        if self.key_cache[layer_idx] is None:
            self.key_cache[layer_idx] = new_key
            self.value_cache[layer_idx] = new_value
        else:
            self.key_cache[layer_idx] = torch.cat(
                [self.key_cache[layer_idx], new_key], dim=-2
            )
            self.value_cache[layer_idx] = torch.cat(
                [self.value_cache[layer_idx], new_value], dim=-2
            )
    
    def update_from_key_values(
        self,
        key_values: List[Tuple[torch.Tensor, torch.Tensor]]
    ) -> None:
        """
        从模型返回的 key_values 列表更新缓存
        
        Args:
            key_values: 每层的 (key, value) 元组列表
        """
        for layer_idx, (k, v) in enumerate(key_values):
            self.update(layer_idx, k, v)
        
        if key_values and len(key_values) > 0:
            self.current_seq_len = key_values[0][0].shape[-2]
    
    def get_past_key_values(self) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """
        获取过去的 KV 对列表，用于模型的 next forward
        
        Returns:
            每层的 (key, value) 元组列表，如果缓存为空则返回空列表
        """
        result = []
        for k, v in zip(self.key_cache, self.value_cache):
            if k is not None and v is not None:
                result.append((k, v))
        return result
    
    def get_cache_seq_len(self) -> int:
        """
        获取当前缓存的序列长度
        
        Returns:
            缓存中的序列长度，如果缓存为空则返回 0
        """
        if self.key_cache and self.key_cache[0] is not None:
            return self.key_cache[0].shape[-2]
        return 0
    
    def get_stats(self) -> dict:
        """
        获取缓存统计信息
        
        Returns:
            包含统计信息的字典
        """
        return {
            "current_seq_len": self.current_seq_len,
            "cache_seq_len": self.get_cache_seq_len(),
            "total_keys_computed": self.total_keys_computed,
            "total_values_computed": self.total_values_computed,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "head_dim": self.head_dim,
        }
    
    def reset(self) -> None:
        """
        重置缓存状态
        """
        self.key_cache = [None] * self.num_layers
        self.value_cache = [None] * self.num_layers
        self.current_seq_len = 0
        self.total_keys_computed = 0
        self.total_values_computed = 0


@dataclass
class DecodingStats:
    """
    解码统计信息
    
    用于跟踪和比较两种解码方式的计算开销。
    """
    
    num_steps: int = 0
    prompt_len: int = 0
    
    with_cache: dict = field(default_factory=lambda: {
        "attn_seq_lengths": [],
        "total_attn_flops": 0,
        "total_tokens_generated": 0,
    })
    
    without_cache: dict = field(default_factory=lambda: {
        "attn_seq_lengths": [],
        "total_attn_flops": 0,
        "total_tokens_generated": 0,
    })
    
    def record_with_cache_step(self, attn_seq_len: int, flops: int) -> None:
        """
        记录带 Cache 的一步解码
        
        Args:
            attn_seq_len: 注意力计算的序列长度
            flops: 该步的 FLOPs 估计
        """
        self.with_cache["attn_seq_lengths"].append(attn_seq_len)
        self.with_cache["total_attn_flops"] += flops
        self.with_cache["total_tokens_generated"] += 1
        self.num_steps += 1
    
    def record_without_cache_step(self, attn_seq_len: int, flops: int) -> None:
        """
        记录不带 Cache 的一步解码
        
        Args:
            attn_seq_len: 注意力计算的序列长度
            flops: 该步的 FLOPs 估计
        """
        self.without_cache["attn_seq_lengths"].append(attn_seq_len)
        self.without_cache["total_attn_flops"] += flops
        self.without_cache["total_tokens_generated"] += 1
    
    def estimate_attention_flops(
        self,
        seq_len: int,
        embed_dim: int,
        num_heads: int,
        num_layers: int,
        is_new_token_only: bool = False
    ) -> int:
        """
        估计注意力计算的 FLOPs
        
        Args:
            seq_len: 序列长度
            embed_dim: 嵌入维度
            num_heads: 注意力头数
            num_layers: 层数
            is_new_token_only: 是否只计算新 token（KV Cache 模式）
            
        Returns:
            估计的 FLOPs 数量
        """
        head_dim = embed_dim // num_heads
        
        if is_new_token_only:
            q_seq_len = 1
            kv_seq_len = seq_len
        else:
            q_seq_len = seq_len
            kv_seq_len = seq_len
        
        qkv_proj_flops = 3 * q_seq_len * embed_dim * embed_dim
        attn_scores_flops = q_seq_len * num_heads * kv_seq_len * head_dim
        attn_output_flops = q_seq_len * num_heads * kv_seq_len * head_dim
        out_proj_flops = q_seq_len * embed_dim * embed_dim
        
        per_layer_flops = qkv_proj_flops + attn_scores_flops + attn_output_flops + out_proj_flops
        
        ffn_flops = q_seq_len * (embed_dim * embed_dim * 4 + embed_dim * 4 * embed_dim)
        per_layer_flops += ffn_flops
        
        total_flops = per_layer_flops * num_layers
        
        return total_flops
    
    def get_summary(self) -> str:
        """
        获取统计摘要
        
        Returns:
            格式化的统计摘要字符串
        """
        lines = []
        lines.append("=" * 70)
        lines.append("解码统计信息对比")
        lines.append("=" * 70)
        lines.append(f"提示词长度: {self.prompt_len}")
        lines.append(f"生成步数: {self.num_steps}")
        lines.append("")
        
        lines.append("-" * 70)
        lines.append("【不带 KV Cache - 朴素做法】")
        lines.append("-" * 70)
        if self.without_cache["attn_seq_lengths"]:
            lines.append(f"  每步注意力序列长度: {self.without_cache['attn_seq_lengths']}")
            lines.append(f"  总注意力 FLOPs: {self.without_cache['total_attn_flops']:,}")
            avg_flops = self.without_cache['total_attn_flops'] / len(self.without_cache['attn_seq_lengths'])
            lines.append(f"  平均每步 FLOPs: {avg_flops:,.0f}")
        lines.append("")
        
        lines.append("-" * 70)
        lines.append("【带 KV Cache - 优化做法】")
        lines.append("-" * 70)
        if self.with_cache["attn_seq_lengths"]:
            lines.append(f"  每步注意力序列长度: {self.with_cache['attn_seq_lengths']}")
            lines.append(f"  总注意力 FLOPs: {self.with_cache['total_attn_flops']:,}")
            avg_flops = self.with_cache['total_attn_flops'] / len(self.with_cache['attn_seq_lengths'])
            lines.append(f"  平均每步 FLOPs: {avg_flops:,.0f}")
        lines.append("")
        
        lines.append("-" * 70)
        lines.append("【对比分析】")
        lines.append("-" * 70)
        if (self.without_cache['total_attn_flops'] > 0 and 
            self.with_cache['total_attn_flops'] > 0):
            speedup = self.without_cache['total_attn_flops'] / self.with_cache['total_attn_flops']
            lines.append(f"  FLOPs 减少倍数: {speedup:.2f}x")
            lines.append(f"  FLOPs 减少比例: {(1 - 1/speedup) * 100:.1f}%")
            
            lines.append("")
            lines.append("  复杂度分析:")
            lines.append(f"    不带 Cache: O(N²) 每步，总 O(N³)")
            lines.append(f"    带 Cache:   O(N) 每步，总 O(N²)")
            lines.append("")
            lines.append("  说明:")
            lines.append("    - 不带 Cache：每步对完整序列做注意力，序列长度随步数增加")
            lines.append("    - 带 Cache：只计算新 token 的 Q，复用历史 K、V")
        
        lines.append("=" * 70)
        
        return "\n".join(lines)


def visualize_kv_cache_workflow(prompt_len: int = 3, gen_steps: int = 3):
    """
    可视化 KV Cache 工作流程
    
    Args:
        prompt_len: 提示词长度
        gen_steps: 生成步数
    """
    lines = []
    lines.append("\n" + "=" * 70)
    lines.append("KV Cache 工作流程可视化")
    lines.append("=" * 70)
    
    lines.append(f"""
场景:
  - 提示词长度: {prompt_len} tokens
  - 生成步数: {gen_steps} tokens
  - 总序列长度: {prompt_len + gen_steps} tokens
""")
    
    lines.append("-" * 70)
    lines.append("【不带 KV Cache - 朴素做法】")
    lines.append("-" * 70)
    lines.append("")
    
    current_len = prompt_len
    for step in range(gen_steps + 1):
        if step == 0:
            lines.append(f"  预处理阶段 (Prompt):")
            lines.append(f"    输入: [t0, t1, ..., t{prompt_len-1}]")
            lines.append(f"    计算完整注意力: 序列长度 = {prompt_len}")
            lines.append(f"    复杂度: O({prompt_len}²) = {prompt_len * prompt_len}")
        else:
            current_len = prompt_len + step
            lines.append(f"")
            lines.append(f"  生成步骤 {step}:")
            lines.append(f"    输入: [t0, t1, ..., t{current_len-2}] (长度 = {current_len-1})")
            lines.append(f"    重新计算完整注意力: 序列长度 = {current_len-1}")
            lines.append(f"    复杂度: O({current_len-1}²) = {(current_len-1) ** 2}")
            lines.append(f"    预测: t{current_len-1}")
    
    total_wo_cache = sum((prompt_len + i) ** 2 for i in range(gen_steps)) + prompt_len * prompt_len
    lines.append(f"")
    lines.append(f"  总复杂度（近似）: O({total_wo_cache})")
    
    lines.append("")
    lines.append("-" * 70)
    lines.append("【带 KV Cache - 优化做法】")
    lines.append("-" * 70)
    lines.append("")
    
    for step in range(gen_steps + 1):
        if step == 0:
            lines.append(f"  预处理阶段 (Prompt):")
            lines.append(f"    输入: [t0, t1, ..., t{prompt_len-1}]")
            lines.append(f"    计算完整注意力并缓存 K, V")
            lines.append(f"    Cache: K[0..{prompt_len-1}], V[0..{prompt_len-1}]")
            lines.append(f"    复杂度: O({prompt_len}²) = {prompt_len * prompt_len}")
        else:
            current_len = prompt_len + step
            lines.append(f"")
            lines.append(f"  生成步骤 {step}:")
            lines.append(f"    输入: [t{current_len-2}] (仅新 token，长度 = 1)")
            lines.append(f"    计算新 Q: q{current_len-1} = W_q @ x{current_len-2}")
            lines.append(f"    复用缓存 K, V: K[0..{current_len-2}], V[0..{current_len-2}]")
            lines.append(f"    注意力: attn = softmax(q{current_len-1} @ K^T) @ V")
            lines.append(f"    更新 Cache: 添加 k{current_len-1}, v{current_len-1}")
            lines.append(f"    复杂度: O({current_len-1}) = {current_len-1}")
            lines.append(f"    预测: t{current_len-1}")
    
    total_w_cache = prompt_len * prompt_len + sum(prompt_len + i for i in range(gen_steps))
    lines.append(f"")
    lines.append(f"  总复杂度（近似）: O({total_w_cache})")
    
    lines.append("")
    lines.append("-" * 70)
    lines.append("【关键差异】")
    lines.append("-" * 70)
    lines.append("""
  不带 Cache:
    - 每步都要对完整序列计算 Q, K, V
    - 注意力矩阵大小随序列长度增长
    - 大量重复计算历史 token 的 K, V
    
  带 Cache:
    - 预处理阶段计算一次完整的 K, V 并缓存
    - 生成阶段只计算新 token 的 Q, K, V
    - 历史 K, V 直接从缓存读取，无需重新计算
    - 注意力只需计算新 token 对所有历史的关注
""")
    
    if gen_steps > 0:
        speedup = total_wo_cache / total_w_cache
        lines.append(f"  本例中加速比: {speedup:.2f}x")
    
    lines.append("=" * 70)
    
    return "\n".join(lines)
