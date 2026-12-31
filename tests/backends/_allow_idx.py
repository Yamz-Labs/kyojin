"""dense allow -> key-id oracle of the sparse GQA tests"""
import torch


def allow_to_idx(allow, K):
    """[T, N] bool allow (<= K True per row) -> (idx [T, K] long ascending key ids, valid [T, K] bool); padding points at key 0, valid False."""
    T, N = allow.shape
    ar = torch.arange(N, device=allow.device)[None, :].expand(T, -1)
    key = torch.where(allow, ar, torch.full_like(ar, N))
    idx = torch.sort(key, dim=-1).values[:, :K]
    valid = idx < N
    return torch.where(valid, idx, torch.zeros_like(idx)), valid
