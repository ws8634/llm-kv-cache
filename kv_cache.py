from typing import List, Tuple
import torch


class KVCache:
    def __init__(self, num_layers: int):
        self.num_layers = num_layers
        self.key_caches: List[torch.Tensor] = [None] * num_layers
        self.value_caches: List[torch.Tensor] = [None] * num_layers
    
    def update(self, layer_idx: int, keys: torch.Tensor, values: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.key_caches[layer_idx] is None:
            self.key_caches[layer_idx] = keys
            self.value_caches[layer_idx] = values
        else:
            self.key_caches[layer_idx] = torch.cat([self.key_caches[layer_idx], keys], dim=2)
            self.value_caches[layer_idx] = torch.cat([self.value_caches[layer_idx], values], dim=2)
        
        return self.key_caches[layer_idx], self.value_caches[layer_idx]
    
    def get(self, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.key_caches[layer_idx], self.value_caches[layer_idx]
    
    def get_past_kvs(self) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        return [
            (self.key_caches[i], self.value_caches[i])
            if self.key_caches[i] is not None else None
            for i in range(self.num_layers)
        ]
    
    def get_current_length(self) -> int:
        for i in range(self.num_layers):
            if self.key_caches[i] is not None:
                return self.key_caches[i].shape[2]
        return 0
    
    def reset(self):
        self.key_caches = [None] * self.num_layers
        self.value_caches = [None] * self.num_layers


def estimate_flops(
    seq_len: int,
    num_layers: int,
    num_heads: int,
    head_dim: int,
    hidden_dim: int,
    vocab_size: int,
    is_new_token: bool = False
) -> float:
    embed_dim = num_heads * head_dim
    
    if is_new_token:
        qkv_proj_flops = 3 * embed_dim * embed_dim
        attn_flops = 2 * num_heads * seq_len * head_dim
        out_proj_flops = embed_dim * embed_dim
        attn_total = qkv_proj_flops + attn_flops + out_proj_flops
    else:
        qkv_proj_flops = 3 * seq_len * embed_dim * embed_dim
        attn_flops = 2 * num_heads * seq_len * seq_len * head_dim
        out_proj_flops = seq_len * embed_dim * embed_dim
        attn_total = qkv_proj_flops + attn_flops + out_proj_flops
    
    ffn_flops = 2 * seq_len * embed_dim * hidden_dim
    
    lm_head_flops = seq_len * embed_dim * vocab_size
    
    total_flops = num_layers * (attn_total + ffn_flops) + lm_head_flops
    
    return total_flops
