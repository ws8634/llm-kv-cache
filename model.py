"""
小型 Decoder-Only 模型定义
支持 KV Cache 的因果注意力机制
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List


class CausalAttentionWithKVCache(nn.Module):
    """
    支持 KV Cache 的因果自注意力机制
    
    这是标准的 Transformer 自注意力机制，但添加了 KV Cache 支持，
    允许在推理时复用历史的键值对，避免重复计算。
    """
    
    def __init__(self, embed_dim: int, num_heads: int):
        """
        Args:
            embed_dim: 嵌入维度，必须能被 num_heads 整除
            num_heads: 注意力头的数量
        """
        super().__init__()
        
        assert embed_dim % num_heads == 0, "embed_dim 必须能被 num_heads 整除"
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        
        self.out_proj = nn.Linear(embed_dim, embed_dim)
    
    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        将最后一维拆分为多头
        
        Args:
            x: 形状为 (batch_size, seq_len, embed_dim)
            
        Returns:
            形状为 (batch_size, num_heads, seq_len, head_dim)
        """
        batch_size, seq_len, _ = x.shape
        return x.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
    
    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        合并多头
        
        Args:
            x: 形状为 (batch_size, num_heads, seq_len, head_dim)
            
        Returns:
            形状为 (batch_size, seq_len, embed_dim)
        """
        batch_size, _, seq_len, _ = x.shape
        return x.transpose(1, 2).contiguous().view(batch_size, seq_len, self.embed_dim)
    
    def forward(
        self,
        x: torch.Tensor,
        past_key: Optional[torch.Tensor] = None,
        past_value: Optional[torch.Tensor] = None,
        use_cache: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        前向传播
        
        Args:
            x: 输入张量，形状为 (batch_size, seq_len, embed_dim)
               - 不带 Cache 时：seq_len 是完整序列长度
               - 带 Cache 时：seq_len 通常是 1（只处理新 token）
            past_key: 缓存的 key 张量，形状为 (batch_size, num_heads, past_seq_len, head_dim)
            past_value: 缓存的 value 张量，形状为 (batch_size, num_heads, past_seq_len, head_dim)
            use_cache: 是否返回新的 key 和 value 用于缓存
            
        Returns:
            output: 输出张量，形状为 (batch_size, seq_len, embed_dim)
            new_key: 完整的 key 张量（如果 use_cache=True）
            new_value: 完整的 value 张量（如果 use_cache=True）
        """
        batch_size, seq_len, _ = x.shape
        
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        
        q = self._split_heads(q)
        k = self._split_heads(k)
        v = self._split_heads(v)
        
        k_new = k
        v_new = v
        
        if past_key is not None and past_value is not None:
            k = torch.cat([past_key, k], dim=-2)
            v = torch.cat([past_value, v], dim=-2)
        
        full_seq_len = k.shape[-2]
        
        if seq_len > 1 or past_key is None:
            mask = torch.ones(
                (1, 1, seq_len, full_seq_len),
                dtype=torch.bool,
                device=x.device
            )
            if seq_len == full_seq_len:
                causal_mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device))
                mask = causal_mask.view(1, 1, seq_len, seq_len)
            else:
                mask = torch.ones((1, 1, seq_len, full_seq_len), dtype=torch.bool, device=x.device)
        else:
            mask = None
        
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        
        if mask is not None:
            attn_scores = attn_scores.masked_fill(~mask, float('-inf'))
        
        attn_weights = F.softmax(attn_scores, dim=-1)
        
        out = torch.matmul(attn_weights, v)
        out = self._merge_heads(out)
        out = self.out_proj(out)
        
        if use_cache:
            if past_key is None:
                return out, k, v
            else:
                return out, k_new, v_new
        else:
            return out, None, None


class DecoderLayer(nn.Module):
    """
    Decoder 层，包含带 KV Cache 支持的多头注意力和前馈神经网络
    """
    
    def __init__(self, embed_dim: int, num_heads: int, ff_dim: int):
        """
        Args:
            embed_dim: 嵌入维度
            num_heads: 注意力头的数量
            ff_dim: 前馈神经网络的隐藏层维度
        """
        super().__init__()
        
        self.self_attn = CausalAttentionWithKVCache(embed_dim, num_heads)
        self.norm1 = nn.LayerNorm(embed_dim)
        
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.GELU(),
            nn.Linear(ff_dim, embed_dim)
        )
        self.norm2 = nn.LayerNorm(embed_dim)
    
    def forward(
        self,
        x: torch.Tensor,
        past_key: Optional[torch.Tensor] = None,
        past_value: Optional[torch.Tensor] = None,
        use_cache: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Args:
            x: 输入张量，形状为 (batch_size, seq_len, embed_dim)
            past_key: 缓存的 key 张量
            past_value: 缓存的 value 张量
            use_cache: 是否返回新的 key 和 value
            
        Returns:
            output: 输出张量
            new_key: 新的 key 张量（如果 use_cache=True）
            new_value: 新的 value 张量（如果 use_cache=True）
        """
        attn_out, new_key, new_value = self.self_attn(
            self.norm1(x), past_key, past_value, use_cache
        )
        x = x + attn_out
        
        ffn_out = self.ffn(self.norm2(x))
        x = x + ffn_out
        
        return x, new_key, new_value


class TinyDecoderModel(nn.Module):
    """
    极小的 Decoder-Only 模型，用于 KV Cache 演示
    
    模型规模极小，便于本地 CPU 跑通：
    - num_layers: 2
    - num_heads: 2
    - head_dim: 8
    - embed_dim: 16
    - vocab_size: 32
    """
    
    def __init__(
        self,
        vocab_size: int = 32,
        embed_dim: int = 16,
        num_heads: int = 2,
        num_layers: int = 2,
        max_seq_len: int = 128
    ):
        """
        Args:
            vocab_size: 词表大小
            embed_dim: 嵌入维度
            num_heads: 注意力头的数量
            num_layers: Decoder 层的数量
            max_seq_len: 最大序列长度
        """
        super().__init__()
        
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len
        
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        self.position_embedding = nn.Embedding(max_seq_len, embed_dim)
        
        ff_dim = embed_dim * 4
        self.layers = nn.ModuleList([
            DecoderLayer(embed_dim, num_heads, ff_dim)
            for _ in range(num_layers)
        ])
        
        self.ln_f = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, vocab_size, bias=False)
        
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        """
        初始化权重（参考 GPT 的权重初始化方式）
        """
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False,
        position_ids: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[List[Tuple[torch.Tensor, torch.Tensor]]]]:
        """
        前向传播
        
        Args:
            input_ids: 输入 token IDs，形状为 (batch_size, seq_len)
            past_key_values: 缓存的 KV 对列表，每层一个 (key, value) 元组
                             形状: [(batch, num_heads, past_len, head_dim), ...]
            use_cache: 是否返回新的 key_values 用于缓存
            position_ids: 位置编码的 IDs（可选，用于 KV Cache 时指定新位置）
            
        Returns:
            logits: 输出 logits，形状为 (batch_size, seq_len, vocab_size)
            new_key_values: 新的 KV 缓存列表（如果 use_cache=True）
        """
        batch_size, seq_len = input_ids.shape
        
        if past_key_values is not None and len(past_key_values) > 0:
            past_seq_len = past_key_values[0][0].shape[-2]
        else:
            past_seq_len = 0
        
        if position_ids is None:
            position_ids = torch.arange(
                past_seq_len, past_seq_len + seq_len,
                dtype=torch.long, device=input_ids.device
            )
            position_ids = position_ids.unsqueeze(0).expand(batch_size, -1)
        
        token_embeds = self.token_embedding(input_ids)
        position_embeds = self.position_embedding(position_ids)
        
        x = token_embeds + position_embeds
        
        new_key_values = [] if use_cache else None
        
        for i, layer in enumerate(self.layers):
            past_k = past_key_values[i][0] if (past_key_values and i < len(past_key_values)) else None
            past_v = past_key_values[i][1] if (past_key_values and i < len(past_key_values)) else None
            
            x, new_k, new_v = layer(x, past_k, past_v, use_cache)
            
            if use_cache and new_k is not None and new_v is not None:
                new_key_values.append((new_k, new_v))
        
        x = self.ln_f(x)
        logits = self.head(x)
        
        return logits, new_key_values
