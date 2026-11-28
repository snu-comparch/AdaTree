"""
Fused Attention
===============

This is a Triton implementation of the Flash Attention v2 algorithm from Tri Dao (https://tridao.me/publications/flash2/flash2.pdf)

Credits: OpenAI kernel team

Extra Credits:

* Original flash attention paper (https://arxiv.org/abs/2205.14135)
* Rabe and Staats (https://arxiv.org/pdf/2112.05682v2.pdf)

"""

import torch
import math

import triton
import triton.language as tl

DEVICE = "cuda:0"


@triton.jit
def _attn_fwd_inner_v1(
    acc,  # [BLOCK_M, HEAD_DIM]
    l_i,
    m_i,  # [BLOCK_M]
    q,  # [BLOCK_M, HEAD_DIM]; loaded to shared mem.
    k_blk_ptr,
    v_blk_ptr,  # tl.block_ptr
    mask_ptr,
    s_ptr,  # pointer
    q_blk_idx,
    qk_scale,
    offs_m,
    offs_n,
    N_CTX,
    TREE_SIZE,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    STAGE: tl.constexpr,
    debug: tl.constexpr,
):
    # Determine the range of KV blocks to iterate
    if STAGE == 1:
        lo, hi = 0, N_CTX
    else:
        lo, hi = N_CTX, N_CTX + TREE_SIZE

    k_blk_ptr = tl.advance(k_blk_ptr, (lo, 0))
    v_blk_ptr = tl.advance(v_blk_ptr, (lo, 0))

    mask_m = offs_m < TREE_SIZE

    # loop over k, v and update accumulator
    for start_n in tl.range(lo, hi, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        if STAGE == 1:
            mask_n = (start_n + offs_n) < N_CTX
        else:
            mask_n = (start_n + offs_n) < (N_CTX + TREE_SIZE)
        mask_mn = mask_m[:, None] & mask_n[None, :]
        #################################
        # 1) Compute Q*k^T
        #################################
        k = tl.load(
            k_blk_ptr, boundary_check=(0,)
        ).T  # [BLOCK_N, HEAD_DIM] -> [HEAD_DIM, BLOCK_N]

        mask = tl.load(
            mask_ptr
            + offs_m[:, None] * (N_CTX + TREE_SIZE)
            + (offs_n[None, :] + start_n),
            mask=mask_mn,
            other=0,
        )
        qk = tl.dot(q, k)
        qk = qk * qk_scale + tl.where(mask, 0, -float("inf"))  # Tree mask
        qk = tl.where(mask_n[None, :], qk, -float("inf"))  # Out-of-bound

        if debug:
            s_indices = offs_m[:, None] * (N_CTX + TREE_SIZE) + (
                offs_n[None, :] + start_n
            )
            tl.store(s_ptr + s_indices, qk, mask=mask_mn)

        #################################
        # 2) Softmax
        #################################
        m_ij = tl.maximum(m_i, tl.max(qk, 1))  # Updated "row_max"
        qk -= m_ij[:, None]
        p = tl.math.exp(qk)

        l_ij = tl.sum(p, 1)  # "row_exp_sum" of j-th tile
        alpha = tl.math.exp(m_i - m_ij)  # correction factor

        acc = acc * alpha[:, None]

        #################################
        # 3) Compute S*V
        #################################
        v = tl.load(v_blk_ptr, boundary_check=(0,))
        p = p.to(tl.float16)
        acc = tl.dot(p, v, acc)

        # Update m_i and l_i
        l_i = l_i * alpha + l_ij
        m_i = m_ij

        # Move on to next KV tile
        k_blk_ptr = tl.advance(k_blk_ptr, (BLOCK_N, 0))
        v_blk_ptr = tl.advance(v_blk_ptr, (BLOCK_N, 0))

    return acc, l_i, m_i


@triton.jit
def _attn_fwd_inner_v2(
    q,  # [BLOCK_M, HEAD_DIM]; loaded to shared mem.
    acc,  # [BLOCK_M, HEAD_DIM]
    l_i,
    m_i,  # [BLOCK_M]
    k_blk_ptr,
    v_blk_ptr,  # tl.block_ptr; [N_CTX_MAX, HEAD_DIM]
    mask_ptr,  # pointer; points to the 1st query
    s_ptr,  # pointer; points to the 1st query
    qk_scale,
    q_blk_idx,
    offs_m,
    offs_n,
    N_CTX_MAX,
    N_CTX,
    TREE_SIZE,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    STAGE: tl.constexpr,
    debug: tl.constexpr,
):
    # Determine the range of KV blocks to iterate
    if STAGE == 1:
        lo, hi = 0, N_CTX
    else:
        lo, hi = N_CTX, N_CTX + TREE_SIZE

    k_blk_ptr = tl.advance(k_blk_ptr, (lo, 0))
    v_blk_ptr = tl.advance(v_blk_ptr, (lo, 0))

    mask_m = offs_m < TREE_SIZE

    # loop over k, v and update accumulator
    for start_n in tl.range(lo, hi, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        if STAGE == 1:
            mask_n = (start_n + offs_n) < N_CTX
        else:
            mask_n = (start_n + offs_n) < (N_CTX + TREE_SIZE)
        mask_mn = (
            mask_m[:, None] & mask_n[None, :]
        )  # 1 for valid (q_i, k_j), 0 for invalid (q_i, k_j)

        #################################
        # 1) Compute Q*k^T
        #################################
        k = tl.load(
            k_blk_ptr, boundary_check=(0,)
        ).T  # [BLOCK_N, HEAD_DIM] -> [HEAD_DIM, BLOCK_N]
        if STAGE == 1:
            qk = tl.dot(q, k)
            qk = qk * qk_scale
            qk = tl.where(
                mask_n[None, :], qk, -float("inf")
            )  # Replace with "-inf" for out-of-bound indices

        else:
            # Load "tree mask"
            # [BLOCK_M, BLOCK_N]; 1 valid, 0 invalid
            mask = tl.load(
                mask_ptr
                + offs_m[:, None] * TREE_SIZE
                + (start_n - lo + offs_n[None, :]),
                mask=mask_mn,
                other=0,
            )

            qk = tl.dot(q, k)
            qk = qk * qk_scale + tl.where(mask, 0, -float("inf"))  # Tree mask
            qk = tl.where(
                mask_n[None, :], qk, -float("inf")
            )  # Replace with "-inf" for out-of-bound indices

        if debug:
            s_indices = offs_m[:, None] * (N_CTX_MAX + TREE_SIZE) + (
                offs_n[None, :] + start_n
            )
            tl.store(s_ptr + s_indices, qk, mask=mask_mn)

        #################################
        # 2) Softmax
        #################################
        m_ij = tl.maximum(m_i, tl.max(qk, 1))  # Updated "row_max"
        qk -= m_ij[:, None]
        p = tl.math.exp(qk)

        l_ij = tl.sum(p, 1)  # "row_exp_sum" of j-th tile
        alpha = tl.math.exp(m_i - m_ij)  # correction factor

        acc = acc * alpha[:, None]

        #################################
        # 3) Compute S*V
        #################################
        v = tl.load(v_blk_ptr, boundary_check=(0,))
        p = p.to(tl.float16)
        acc = tl.dot(p, v, acc)

        # Update m_i and l_i
        l_i = l_i * alpha + l_ij
        m_i = m_ij

        # Move on to next KV tile
        k_blk_ptr = tl.advance(k_blk_ptr, (BLOCK_N, 0))
        v_blk_ptr = tl.advance(v_blk_ptr, (BLOCK_N, 0))

    return acc, l_i, m_i


@triton.jit
def _attn_fwd_v1(
    q,
    k,
    v,
    attn_mask,
    o,
    M,
    S,
    B,
    H,
    N_CTX,
    TREE_SIZE,
    qk_scale,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    debug: tl.constexpr,
):
    dtype = tl.float16
    tl.static_assert(BLOCK_N <= HEAD_DIM)

    # Index of "program instance", which corresponds to "CTA" in CUDA
    q_blk_idx = tl.program_id(0)  # block id of query dim.
    bh_idx = tl.program_id(1)
    b_idx = bh_idx // H  # batch idx
    h_idx = bh_idx % H  # head idx

    # Make block_ptr for Q, K, V, and O
    q_block_ptr = tl.make_block_ptr(
        base=q
        + (b_idx * H * TREE_SIZE * HEAD_DIM)
        + (h_idx * TREE_SIZE * HEAD_DIM),  # points to 1st query, 1st elem
        shape=(TREE_SIZE, HEAD_DIM),
        strides=(HEAD_DIM, 1),
        offsets=(
            q_blk_idx * BLOCK_M,
            0,
        ),  # points to 1st query of the "q_blk_idx"-th block, 1st elem
        block_shape=(BLOCK_M, HEAD_DIM),
        order=(0, 1),
    )

    k_block_ptr = tl.make_block_ptr(
        base=k
        + (b_idx * H * (N_CTX + TREE_SIZE) * HEAD_DIM)
        + (
            h_idx * (N_CTX + TREE_SIZE) * HEAD_DIM
        ),  # points to 1st context token, 1st elem
        shape=(N_CTX + TREE_SIZE, HEAD_DIM),
        strides=(HEAD_DIM, 1),
        offsets=(0, 0),
        block_shape=(BLOCK_N, HEAD_DIM),
        order=(0, 1),
    )
    v_block_ptr = tl.make_block_ptr(
        base=v
        + (b_idx * H * (N_CTX + TREE_SIZE) * HEAD_DIM)
        + (
            h_idx * (N_CTX + TREE_SIZE) * HEAD_DIM
        ),  # points to 1st context token, 1st elem
        shape=(N_CTX + TREE_SIZE, HEAD_DIM),
        strides=(HEAD_DIM, 1),
        offsets=(0, 0),
        block_shape=(BLOCK_N, HEAD_DIM),
        order=(0, 1),
    )
    o_block_ptr = tl.make_block_ptr(
        base=o
        + (b_idx * H * TREE_SIZE * HEAD_DIM)
        + (h_idx * TREE_SIZE * HEAD_DIM),  # points to 1st query, 1st elem
        shape=(TREE_SIZE, HEAD_DIM),
        strides=(HEAD_DIM, 1),
        offsets=(
            q_blk_idx * BLOCK_M,
            0,
        ),  # points to 1st query of the "q_blk_idx"-th block, 1st elem
        block_shape=(BLOCK_M, HEAD_DIM),
        order=(0, 1),
    )
    s_ptr = (
        S
        + (b_idx * H * TREE_SIZE * (N_CTX + TREE_SIZE))
        + (h_idx * TREE_SIZE * (N_CTX + TREE_SIZE))
    )  # points to 1st query, 1st elem
    mask_ptr = attn_mask + (
        b_idx * TREE_SIZE * (N_CTX + TREE_SIZE)
    )  # points to 1st query, 1st elem

    # initialize offsets
    offs_m = q_blk_idx * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)

    # initialize pointer to m and l
    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float(
        "inf"
    )  # row max. q*k^T for each query
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)  # row sum. of e^S for each query
    o_block = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    # Load "q_blk_idx"-th tile into SRAM
    q_block = tl.load(q_block_ptr, boundary_check=(0,))

    o_block, l_i, m_i = _attn_fwd_inner_v1(
        o_block,
        l_i,
        m_i,
        q_block,
        k_block_ptr,
        v_block_ptr,
        mask_ptr,
        s_ptr,
        q_blk_idx,
        qk_scale,
        offs_m,
        offs_n,
        N_CTX,
        TREE_SIZE,
        BLOCK_M,
        BLOCK_N,
        HEAD_DIM,
        1,
        debug,
    )

    o_block, l_i, m_i = _attn_fwd_inner_v1(
        o_block,
        l_i,
        m_i,
        q_block,
        k_block_ptr,
        v_block_ptr,
        mask_ptr,
        s_ptr,
        q_blk_idx,
        qk_scale,
        offs_m,
        offs_n,
        N_CTX,
        TREE_SIZE,
        BLOCK_M,
        BLOCK_N,
        HEAD_DIM,
        2,
        debug,
    )

    # epilogue
    o_block = o_block / l_i[:, None]
    m_ptrs = M + bh_idx * TREE_SIZE + offs_m

    mask_m = offs_m < TREE_SIZE
    tl.store(m_ptrs, m_i, mask=mask_m)
    tl.store(o_block_ptr, o_block.to(tl.float16), boundary_check=(0,))


@triton.jit
def _attn_fwd_v2(
    q,
    k,
    v,
    attn_mask,
    kv_length,
    o,
    M,
    S,
    B,
    H,
    N_CTX_MAX,
    TREE_SIZE,
    qk_scale,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    debug: tl.constexpr,
):
    dtype = tl.float16

    # Index of "program instance", which corresponds to "CTA" in CUDA
    q_blk_idx = tl.program_id(0)  # block id of query dim.
    bh_idx = tl.program_id(1)
    b_idx, h_idx = bh_idx // H, bh_idx % H  # batch idx, head_idx

    N_CTX = tl.load(kv_length + b_idx).to(
        tl.int32
    )  # context length for "b_idx"-th request

    # Make block_ptr for Q, K, V, and O
    q_block_ptr = tl.make_block_ptr(
        base=q
        + b_idx * (H * TREE_SIZE * HEAD_DIM)
        + h_idx * (TREE_SIZE * HEAD_DIM),  # points to 1st query, 1st elem
        shape=(TREE_SIZE, HEAD_DIM),
        strides=(HEAD_DIM, 1),
        offsets=(
            q_blk_idx * BLOCK_M,
            0,
        ),  # points to 1st query of the "q_blk_idx"-th block, 1st elem
        block_shape=(BLOCK_M, HEAD_DIM),
        order=(0, 1),
    )
    k_block_ptr = tl.make_block_ptr(
        base=k
        + b_idx * (H * (N_CTX_MAX + TREE_SIZE) * HEAD_DIM)
        + h_idx * ((N_CTX_MAX + TREE_SIZE) * HEAD_DIM),  # points to 1st key, 1st elem
        shape=(N_CTX_MAX + TREE_SIZE, HEAD_DIM),
        strides=(HEAD_DIM, 1),
        offsets=(0, 0),
        block_shape=(BLOCK_N, HEAD_DIM),
        order=(0, 1),
    )
    v_block_ptr = tl.make_block_ptr(
        base=v
        + b_idx * (H * (N_CTX_MAX + TREE_SIZE) * HEAD_DIM)
        + h_idx * ((N_CTX_MAX + TREE_SIZE) * HEAD_DIM),  # points to 1st value, 1st elem
        shape=(N_CTX_MAX + TREE_SIZE, HEAD_DIM),
        strides=(HEAD_DIM, 1),
        offsets=(0, 0),
        block_shape=(BLOCK_N, HEAD_DIM),
        order=(0, 1),
    )
    o_block_ptr = tl.make_block_ptr(
        base=o
        + b_idx * (H * TREE_SIZE * HEAD_DIM)
        + h_idx * (TREE_SIZE * HEAD_DIM),  # points to 1st query, 1st elem
        shape=(TREE_SIZE, HEAD_DIM),
        strides=(HEAD_DIM, 1),
        offsets=(
            q_blk_idx * BLOCK_M,
            0,
        ),  # points to 1st query of the "q_blk_idx"-th block, 1st elem
        block_shape=(BLOCK_M, HEAD_DIM),
        order=(0, 1),
    )
    s_ptr = (
        S
        + b_idx * (H * TREE_SIZE * (N_CTX_MAX + TREE_SIZE))
        + h_idx * (TREE_SIZE * (N_CTX_MAX + TREE_SIZE))
    )  # points to 1st query, 1st elem
    mask_ptr = attn_mask + (
        b_idx * TREE_SIZE * TREE_SIZE
    )  # points to 1st query, 1st elem

    # initialize offsets
    offs_m = q_blk_idx * BLOCK_M + tl.arange(0, BLOCK_M)  # current "BLOCK_M" queries
    offs_n = tl.arange(0, BLOCK_N)  # first "BLOCK_N" key & values

    # initialize block tensors for intermediate / output
    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float(
        "inf"
    )  # row max. q*k^T for each query
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)  # row sum. of e^S for each query
    o_block = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    # Load "q_blk_idx"-th tile into SRAM
    q_block = tl.load(q_block_ptr, boundary_check=(0,))

    # Stage 1; Dense attention (skip mask operation)
    o_block, l_i, m_i = _attn_fwd_inner_v2(
        q_block,
        o_block,
        l_i,
        m_i,
        k_block_ptr,
        v_block_ptr,
        mask_ptr,
        s_ptr,
        qk_scale,
        q_blk_idx,
        offs_m,
        offs_n,
        N_CTX_MAX,
        N_CTX,
        TREE_SIZE,
        BLOCK_M,
        BLOCK_N,
        HEAD_DIM,
        1,
        debug,
    )

    # Stage 2; Masked attention
    o_block, l_i, m_i = _attn_fwd_inner_v2(
        q_block,
        o_block,
        l_i,
        m_i,
        k_block_ptr,
        v_block_ptr,
        mask_ptr,
        s_ptr,
        qk_scale,
        q_blk_idx,
        offs_m,
        offs_n,
        N_CTX_MAX,
        N_CTX,
        TREE_SIZE,
        BLOCK_M,
        BLOCK_N,
        HEAD_DIM,
        2,
        debug,
    )

    # epilogue
    o_block = o_block / l_i[:, None]

    if debug:
        m_ptrs = M + bh_idx * TREE_SIZE + offs_m
        mask_m = offs_m < TREE_SIZE
        tl.store(m_ptrs, m_i, mask=mask_m)

    tl.store(o_block_ptr, o_block.to(tl.float16), boundary_check=(0,))


def triton_flash_attn_tree_v1(q, k, v, attn_mask, debug=False):
    ############################################
    # q: [BSZ, H, TREE_SIZE, HEAD_DIM]
    # k, v: [BSZ, H, N_CTX + TREE_SIZE, HEAD_DIM]
    # attn_mask: [bsz, 1, tree_size, N_CTX]
    ############################################

    # Shape constraints
    BSZ, H, TREE_SIZE, HEAD_DIM = q.shape
    N_CTX = k.shape[2] - TREE_SIZE

    # Output tensor
    o = torch.empty_like(q)
    # M is stored unconditionally by _attn_fwd_v1, so it is always allocated.
    M = torch.empty((BSZ, H, TREE_SIZE), device=DEVICE, dtype=torch.float32)
    # S holds the pre-softmax scores and is only written when debug=True.
    if debug:
        S = torch.empty(
            (BSZ, H, TREE_SIZE, N_CTX + TREE_SIZE), device=DEVICE, dtype=torch.float32
        )
    else:
        S = torch.empty(1, device=DEVICE, dtype=torch.float32)

    def grid(META):
        return (triton.cdiv(TREE_SIZE, META["BLOCK_M"]), BSZ * H, 1)

    qk_scale = 1 / math.sqrt(HEAD_DIM)
    _attn_fwd_v1[grid](
        q,
        k,
        v,
        attn_mask,
        o,
        M,
        S,
        BSZ,
        H,
        N_CTX,
        TREE_SIZE,
        qk_scale,
        HEAD_DIM=HEAD_DIM,
        debug=debug,
        BLOCK_M=64,
        BLOCK_N=64,
    )

    return o, S, M


def triton_flash_attn_tree_v2(q, k, v, attn_mask, kv_length=None, debug=False):
    ############################################
    # q: [BSZ, H, TREE_SIZE, HEAD_DIM]; float16
    # k, v: [BSZ, H, N_CTX_MAX + TREE_SIZE, HEAD_DIM]; float16
    # attn_mask: [BSZ, TREE_SIZE, TREE_SIZE]; uint8
    # kv_length: [BSZ]; int32
    ############################################

    # Shape constraints
    BSZ, H, TREE_SIZE, HEAD_DIM = q.shape
    N_CTX_MAX = k.shape[2] - TREE_SIZE

    # Output tensor
    # M (row max) and S (pre-softmax scores) are only written when debug=True.
    # S in particular is O(BSZ * H * TREE_SIZE * N_CTX_MAX) -- several hundred MB
    # at serving batch sizes -- so neither is allocated on the normal path.
    o = torch.empty_like(q)
    if debug:
        M = torch.empty((BSZ, H, TREE_SIZE), device=DEVICE, dtype=torch.float32)
        S = torch.empty(
            (BSZ, H, TREE_SIZE, N_CTX_MAX + TREE_SIZE),
            device=DEVICE,
            dtype=torch.float32,
        )
    else:
        M = torch.empty(1, device=DEVICE, dtype=torch.float32)
        S = torch.empty(1, device=DEVICE, dtype=torch.float32)

    def grid(META):
        return (triton.cdiv(TREE_SIZE, META["BLOCK_M"]), BSZ * H, 1)

    qk_scale = 1 / math.sqrt(HEAD_DIM)
    _attn_fwd_v2[grid](
        q,
        k,
        v,
        attn_mask,
        kv_length,
        o,
        M,
        S,
        BSZ,
        H,
        N_CTX_MAX,
        TREE_SIZE,
        qk_scale,
        HEAD_DIM=HEAD_DIM,
        debug=debug,
        BLOCK_M=64,
        BLOCK_N=64,
    )

    return o, S, M
