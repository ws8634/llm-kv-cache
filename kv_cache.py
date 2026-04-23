from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import torch


@dataclass
class KVCache:
    past_keys: List[torch.Tensor] = field(default_factory=list)
    past_values: List[torch.Tensor] = field(default_factory=list)
    num_layers: int = 0
    seq_len: int = 0
    
    def __init__(self, num_layers: int = 0):
        self.past_keys = []
        self.past_values = []
        self.num_layers = num_layers
        self.seq_len = 0
    
    def get_past_kv(self, layer_idx: int) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        if layer_idx < len(self.past_keys) and self.past_keys[layer_idx] is not None:
            return (self.past_keys[layer_idx], self.past_values[layer_idx])
        return None
    
    def update(self, present_kvs: List[Tuple[torch.Tensor, torch.Tensor]]):
        if len(self.past_keys) == 0:
            self.past_keys = [kv[0] for kv in present_kvs]
            self.past_values = [kv[1] for kv in present_kvs]
        else:
            for i, (k, v) in enumerate(present_kvs):
                if i < len(self.past_keys):
                    past_k = self.past_keys[i]
                    past_v = self.past_values[i]
                    if past_k is not None:
                        self.past_keys[i] = k
                        self.past_values[i] = v
                    else:
                        self.past_keys[i] = k
                        self.past_values[i] = v
                else:
                    self.past_keys.append(k)
                    self.past_values.append(v)
        
        if present_kvs and len(present_kvs) > 0:
            self.seq_len = present_kvs[0][0].shape[2]
    
    def get_seq_len(self) -> int:
        return self.seq_len
    
    def to_list(self) -> List[Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        result = []
        for i in range(self.num_layers):
            if i < len(self.past_keys):
                result.append((self.past_keys[i], self.past_values[i]))
            else:
                result.append(None)
        return result


def estimate_attention_flops(
    seq_len: int,
    num_heads: int,
    head_dim: int,
    batch_size: int = 1
) -> int:
    q_k_projection = 2 * batch_size * seq_len * num_heads * head_dim * head_dim
    qk_dot = batch_size * num_heads * seq_len * seq_len * head_dim
    softmax = batch_size * num_heads * seq_len * seq_len
    v_weight = batch_size * num_heads * seq_len * seq_len * head_dim
    out_projection = batch_size * seq_len * num_heads * head_dim * head_dim
    
    total = q_k_projection + qk_dot + softmax + v_weight + out_projection
    return total


def estimate_kv_cache_attention_flops(
    current_seq_len: int,
    full_seq_len: int,
    num_heads: int,
    head_dim