from typing import List, Tuple
import torch
import torch.nn.functional as F

from model import MiniGPT
from kv_cache import KVCache, estimate_flops


def decode_naive(
    model: MiniGPT,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int = None,
    do_sample: bool = False
) -> Tuple[List[int], List[dict]]:
    model.eval()
    
    generated_tokens = input_ids[0].tolist()
    metrics = []
    
    config = model.config
    
    with torch.no_grad():
        current_input_ids = input_ids.clone()
        prompt_len = input_ids.shape[1]
        
        for step in range(max_new_tokens):
            current_seq_len = current_input_ids.shape[1]
            
            logits, _, _ = model(current_input_ids, use_cache=False)
            next_token_logits = logits[:, -1, :] / temperature
            
            if top_k is not None:
                indices_to_remove = next_token_logits < torch.topk(next_token_logits, top_k)[0][..., -1, None]
                next_token_logits[indices_to_remove] = float('-inf')
            
            probs = F.softmax(next_token_logits, dim=-1)
            
            if do_sample:
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = torch.argmax(probs, dim=-1, keepdim=True)
            
            generated_tokens.append(next_token[0, 0].item())
            
            current_input_ids = torch.cat([current_input_ids, next_token], dim=1)
            
            flops = estimate_flops(
                seq_len=current_seq_len,
                num_layers=config.num_layers,
                num_heads=config.num_heads,
                head_dim=config.head_dim,
                hidden_dim=config.hidden_dim,
                vocab_size=config.vocab_size,
                is_new_token=False
            )
            
            metrics.append({
                'step': step + 1,
                'seq_len_used': current_seq_len,
                'flops_estimate': flops,
                'next_token_id': next_token[0, 0].item(),
                'next_token_prob': probs[0, next_token[0, 0].item()].item()
            })
    
    return generated_tokens, metrics


def decode_with_kv_cache(
    model: MiniGPT,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int = None,
    do_sample: bool = False
) -> Tuple[List[int], List[dict]]:
    model.eval()
    
    generated_tokens = input_ids[0].tolist()
    metrics = []
    
    config = model.config
    kv_cache = KVCache(config.num_layers)
    
    with torch.no_grad():
        prompt_len = input_ids.shape[1]
        
        logits, present_kvs, seq_len = model(input_ids, use_cache=True)
        
        for i in range(config.num_layers):
            if present_kvs[i] is not None:
                kv_cache.key_caches[i] = present_kvs[i][0]
                kv_cache.value_caches[i] = present_kvs[i][1]
        
        next_token_logits = logits[:, -1, :] / temperature
        
        if top_k is not None:
            indices_to_remove = next_token_logits < torch.topk(next_token_logits, top_k)[0][..., -1, None]
            next_token_logits[indices_to_remove] = float('-inf')
        
        probs = F.softmax(next_token_logits, dim=-1)
        
        if do_sample:
            next_token = torch.multinomial(probs, num_samples=1)
        else:
            next_token = torch.argmax(probs, dim=-1, keepdim=True)
        
        generated_tokens.append(next_token[0, 0].item())
        
        prompt_flops = estimate_flops(
            seq_len=prompt_len,
            num_layers=config.num_layers,
            num_heads=config.num_heads,
            head_dim=config.head_dim,
            hidden_dim=config.hidden_dim,
            vocab_size=config.vocab_size,
            is_new_token=False
        )
        
        metrics.append({
            'step': 1,
            'seq_len_used': prompt_len,
            'flops_estimate': prompt_flops,
            'next_token_id': next_token[0, 0].item(),
            'next_token_prob': probs[0, next_token[0, 0].item()].item()
        })
        
        current_token = next_token
        
        for step in range(1, max_new_tokens):
            current_seq_len = kv_cache.get_current_length() + 1
            positions = torch.tensor([[current_seq_len - 1]], device=input_ids.device)
            
            logits, present_kvs, _ = model(
                current_token,
                use_cache=True,
                past_kvs=kv_cache.get_past_kvs(),
                positions=positions
            )
            
            for i in range(config.num_layers):
                if present_kvs[i] is not None:
                    kv_cache.key_caches[i] = present_kvs[i][0]
                    kv_cache.value_caches[i] = present_kvs[i][1]
            
            next_token_logits = logits[:, -1, :] / temperature
            
            if top_k is not None:
                indices_to_remove = next_token_logits < torch.topk(next_token_logits, top_k)[0][..., -1, None]
                next_token_logits[indices_to_remove] = float('-inf')
            
            probs = F.softmax(next_token_logits, dim=-1)
            
            if do_sample:
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = torch.argmax(probs, dim=-1, keepdim=True)
            
            generated_tokens.append(next_token[0, 0].item())
            
            step_flops = estimate_flops(
                seq_len=current_seq_len,
                num_layers=config.num_layers,
                num_heads=config.num_heads,
                head_dim=config.head_dim,
                hidden_dim=config.hidden_dim,
                vocab_size=config.vocab_size,
                is_new_token=True
            )
            
            metrics.append({
                'step': step + 1,
                'seq_len_used': current_seq_len,
                'flops_estimate': step_flops,
                'next_token_id': next_token[0, 0].item(),
                'next_token_prob': probs[0, next_token[0, 0].item()].item()
            })
            
            current_token = next_token
    
    return generated_tokens, metrics
