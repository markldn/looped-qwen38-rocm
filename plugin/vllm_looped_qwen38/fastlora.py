"""Fast low-rank `src + (x @ A) @ B` for decode-sized batches on ROCm (RDNA4).

hipBLASLt picks large-matrix tiles for the skinny shapes of the Looped adapter
(rank-16 LoRAs, rank-128 cross-pass mixers / workspace entries): measured 27-68 us
per bf16 LoRA call and 110-440 us per fp32 rank-128 call on gfx1201, about 43 ms
of every T=4 decode step. This split-K Triton pair does the same work in ~7 us /
~11 us (CUDA-graph timing, M=1).

Registered as the custom op ``looped_qwen38::lowrank_add`` so torch.compile and
CUDA graphs see one opaque, out-of-place op. Disable with VLLM_LOOPED_FASTLORA=0.
Accumulates in fp32; output dtype follows ``src`` (or fp32 when ``src`` is None).
"""

import os
from typing import Optional

import torch

ENABLED = os.environ.get("VLLM_LOOPED_FASTLORA", "1") not in ("0", "false", "False", "")
_BLOCK_K = 256
_BLOCK_N = 128
_MAX_M = 64  # beyond this (prefill) the GEMM path is fine and the split-K partials grow

try:
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - CPU-only environments
    triton = None
    ENABLED = False


if triton is not None:

    @triton.jit
    def _xa_partial_kernel(x_ptr, a_ptr, tp_ptr, K, sx_m, sa_k, sa_r,
                           R: tl.constexpr, BLOCK_K: tl.constexpr, KSPLIT: tl.constexpr):
        # tp[m, s, :] = x[m, chunk s] @ A[chunk s, :]
        m = tl.program_id(0)
        s = tl.program_id(1)
        r = tl.arange(0, R)
        k = s * BLOCK_K + tl.arange(0, BLOCK_K)
        km = k < K
        xv = tl.load(x_ptr + m * sx_m + k, mask=km, other=0.0).to(tl.float32)
        a = tl.load(a_ptr + k[None, :] * sa_k + r[:, None] * sa_r, mask=km[None, :], other=0.0).to(tl.float32)
        tl.store(tp_ptr + (m * KSPLIT + s) * R + r, tl.sum(a * xv[None, :], axis=1))

    @triton.jit
    def _tb_add_kernel(tp_ptr, b_ptr, src_ptr, out_ptr, N, sb_r, sb_n, ss_m, so_m,
                       HAS_SRC: tl.constexpr, R: tl.constexpr, KSPLIT: tl.constexpr,
                       KS_P2: tl.constexpr, BLOCK_N: tl.constexpr):
        # out[m, n] = src[m, n] + (sum_s tp[m, s, :]) @ B[:, n]
        m = tl.program_id(0)
        nb = tl.program_id(1)
        n = nb * BLOCK_N + tl.arange(0, BLOCK_N)
        nm = n < N
        r = tl.arange(0, R)
        sidx = tl.arange(0, KS_P2)
        t = tl.sum(
            tl.load(tp_ptr + (m * KSPLIT + sidx[:, None]) * R + r[None, :],
                    mask=(sidx < KSPLIT)[:, None], other=0.0),
            axis=0,
        )
        b = tl.load(b_ptr + r[:, None] * sb_r + n[None, :] * sb_n, mask=nm[None, :], other=0.0).to(tl.float32)
        d = tl.sum(b * t[:, None], axis=0)
        if HAS_SRC:
            d += tl.load(src_ptr + m * ss_m + n, mask=nm, other=0.0).to(tl.float32)
        tl.store(out_ptr + m * so_m + n, d.to(out_ptr.dtype.element_ty), mask=nm)


def _reference(src: Optional[torch.Tensor], x: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if src is None:
        return (x.float() @ a.float()) @ b.float()
    return src + ((x @ a.to(x.dtype)) @ b.to(x.dtype)).to(src.dtype)


def _usable(x: torch.Tensor, a: torch.Tensor, src: Optional[torch.Tensor]) -> bool:
    R = a.shape[1]
    return (
        ENABLED
        and x.is_cuda
        and x.dim() == 2
        and 0 < x.shape[0] <= _MAX_M
        and R > 0 and (R & (R - 1)) == 0 and R <= 256
        and x.stride(1) == 1
        and (src is None or src.stride(-1) == 1)
    )


@torch.library.custom_op("looped_qwen38::lowrank_add", mutates_args=())
def lowrank_add(src: Optional[torch.Tensor], x: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Return ``src + (x @ a) @ b`` (``(x @ a) @ b`` in fp32 when src is None).

    x [M, K]; a [K, R] (any strides); b [R, N] (any strides); src [M, N] or None.
    """
    if not _usable(x, a, src):
        return _reference(src, x, a, b)
    M, K = x.shape
    R, N = b.shape
    ks = triton.cdiv(K, _BLOCK_K)
    tp = torch.empty(M, ks, R, device=x.device, dtype=torch.float32)
    _xa_partial_kernel[(M, ks)](x, a, tp, K, x.stride(0), a.stride(0), a.stride(1),
                                R=R, BLOCK_K=_BLOCK_K, KSPLIT=ks, num_warps=4)
    out_dtype = torch.float32 if src is None else src.dtype
    out = torch.empty(M, N, device=x.device, dtype=out_dtype)
    s = src if src is not None else out
    _tb_add_kernel[(M, triton.cdiv(N, _BLOCK_N))](
        tp, b, s, out, N, b.stride(0), b.stride(1), s.stride(0), out.stride(0),
        HAS_SRC=src is not None, R=R, KSPLIT=ks, KS_P2=triton.next_power_of_2(ks),
        BLOCK_N=_BLOCK_N, num_warps=4)
    return out


@lowrank_add.register_fake
def _(src, x, a, b):
    M, N = x.shape[0], b.shape[1]
    dtype = torch.float32 if src is None else src.dtype
    return x.new_empty((M, N), dtype=dtype)


def lowrank(x: torch.Tensor, a: torch.Tensor, b: torch.Tensor, src: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Shape-flexible front end: flattens leading dims of x / src, restores them on output."""
    lead = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1])
    s2 = None if src is None else src.reshape(-1, src.shape[-1])
    out = torch.ops.looped_qwen38.lowrank_add(s2, x2, a, b)
    return out.reshape(*lead, b.shape[1])
