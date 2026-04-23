import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass


@dataclass
class MiniGPTConfig:
    vocab_size: int = 128
    num_layers: int = 2
    num_heads: int = 2
    head_dim: int = 32
    hidden_dim: int = 128
    max_seq_len: int = 64


class CausalSelfAttention(nn.Module):
    def __init__(self, config: MiniGPTConfig):
        super().__init__()
        self.num_heads = config.num_heads
        self.head_dim = config.head_dim
        self.embed_dim = config.num_heads * config.head_dim
        
        self.q_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        self.k_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        self.v_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(config.max_seq_len, config.max_seq_len))
            .view(1, 1, config.max_seq_len, config.max_seq_len)
        )
    
    def forward(self, x, use_cache: bool = False, past_kv=None):
        batch_size, seq_len, embed_dim = x.shape
        
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        if use_cache and past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)
        
        present_kv = (k, v) if use_cache else None
        
        full_seq_len = k.shape[2]
        
        attn_weights = torch.matmul(q, k.transpose(-1, -2)) / (self.head_dim ** 0.5)
        
        if seq_len == full_seq_len:
            mask = self.causal_mask[:, :, :seq_len, :seq_len]
            attn_weights = attn_weights.masked_fill(mask == 0, float('-inf'))
        else:
            pass
        
        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_output = torch.matmul(attn_weights, v)
        
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, embed_dim)
        attn_output = self.out_proj(attn_output)
        
        return attn_output, present_kv, full_seq_len


class FeedForward(nn.Module):
    def __init__(self, config: MiniGPTConfig):
        super().__init__()
        self.fc1 = nn.Linear(config.num_heads * config.head_dim, config.hidden_dim)
        self.fc2 = nn.Linear(config.hidden_dim, config.num_heads * config.head_dim)
        self.gelu = nn.GELU()
    
    def forward(self, x):
        x = self.gelu(self.fc1(x))
        x = self.fc2(x)
        return x


class TransformerBlock(nn.Module):
    def __init__(self, config: MiniGPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.num_heads * config.head_dim)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.num_heads * config.head_dim)
        self.ffn = FeedForward(config)
    
    def forward(self, x, use_cache: bool = False, past_kv=None):
        attn_out, present_kv, seq_len = self.attn(self.ln1(x), use_cache, past_kv)
        x = x + attn_out
        x = x + self.ffn(self.ln2(x))
        return x, present_kv, seq_len


class MiniGPT(nn.Module):
    def __init__(self, config: MiniGPTConfig = None):
        super().__init__()
        if config is None:
            config = MiniGPTConfig()
        self.config = config
        
        self.token_embedding = nn.Embedding(config.vocab_size, config.num_heads * config.head_dim)
        self.position_embedding = nn.Embedding(config.max_seq_len, config.num_heads * config.head_dim)
        
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.num_layers)])
        
        self.ln_final = nn.LayerNorm(config.num_heads * config.head_dim)
        self.lm_head = nn.Linear(config.num_heads * config.head_dim, config.vocab_size, bias=False)
    
    def forward(self, input_ids, use_cache: bool = False, past_kvs=None, positions=None):
        batch_size, seq_len = input_ids.shape
        
        if positions is None:
            positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(batch_size, -1)
        
        token_emb = self.token_embedding(input_ids)
        pos_emb = self.position_embedding(positions)
        x = token_emb + pos_emb
        
        present_kvs = []
        seq_lengths = []
        
        for i, block in enumerate(self.blocks):
            past_kv = past_kvs[i] if (past_kvs is not None and i < len(past_kvs)) else None
            x, present_kv, seq_len_attn = block(x, use_cache, past_kv)
            present_kvs.append(present_kv)
            seq_lengths.append(seq_len_attn)
        
        x = self.ln_final(x)
        logits = self.lm_head(x)
        
        return logits, present_kvs, seq_lengths[-1]
