import math

import torch


def sdpa(q, k, v, causal=False, key_padding_mask=None):
    """Scaled dot-product attention. A fully masked query returns zeros."""
    accumulation_dtype = torch.float32 if q.dtype in (torch.float16, torch.bfloat16) else q.dtype
    scores = q.to(accumulation_dtype) @ k.to(accumulation_dtype).transpose(-2, -1)
    scores = scores / math.sqrt(q.shape[-1])
    blocked = None
    if causal:
        blocked = torch.ones(scores.shape[-2:], dtype=torch.bool, device=q.device).triu(1)
    if key_padding_mask is not None:
        padding = key_padding_mask.to(device=q.device)[:, None, None, :]
        blocked = padding if blocked is None else blocked | padding
    if blocked is not None:
        fully_blocked = blocked.all(dim=-1, keepdim=True)
        scores = scores.masked_fill(blocked, -torch.inf).masked_fill(fully_blocked, 0)
    weights = scores.softmax(dim=-1)
    if blocked is not None:
        weights = weights.masked_fill(blocked, 0)
    return (weights @ v.to(accumulation_dtype)).to(v.dtype)
