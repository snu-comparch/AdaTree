import torch
import numpy as np
import math
import flash_attn
from triton_kernel import triton_flash_attn_tree_v1, triton_flash_attn_tree_v2
import argparse
import time

DEVICE = "cuda:0"
DTYPE = torch.float16
H = 32
DIM = 128


def pytorch_attn_tree(query, key, value, attn_full_mask, debug):
    p = torch.matmul(query, key.transpose(2, 3)) * (1.0 / math.sqrt(DIM))
    s_torch = p + attn_full_mask
    p = torch.softmax(s_torch.float(), dim=-1).to(DTYPE)
    ref_out_torch = torch.matmul(p, value)

    if debug:
        return ref_out_torch, s_torch.float()
    else:
        return ref_out_torch, None


def generate_random_tree(bsz, tree_size):
    import numpy as np

    np.random.seed(1234)

    mask = np.zeros((bsz, 1, tree_size, tree_size), dtype=int)

    mask[:, :, 0, 0] = 1

    for b in range(bsz):
        parent = [-1] * tree_size

        for i in range(1, tree_size):
            p = np.random.randint(0, i)
            parent[i] = p
            mask[b, :, i] = mask[b, :, p].copy()
            mask[b, :, i, i] = 1

    mask = torch.tensor(mask).to(DEVICE)
    return mask


def get_full_mask(BSZ, N_CTX_MAX, kv_length, TREE_SIZE, tree_mask):
    # full_mask: [BSZ, 1, TREE_SIZE, N_CTX + TREE_SIZE]
    # tree_mask: [BSZ, 1, TREE_SIZE, TREE_SIZE]
    attn_full_mask = (
        torch.zeros(BSZ, 1, TREE_SIZE, N_CTX_MAX + TREE_SIZE)
        .to(tree_mask.dtype)
        .to(tree_mask.device)
    )
    for b in range(BSZ):
        attn_full_mask[b, :, :, : kv_length[b]] = 1
        attn_full_mask[b, 0, :, kv_length[b] : kv_length[b] + TREE_SIZE] = tree_mask[
            b, 0, :, :
        ]
    return attn_full_mask


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--bsz",
        type=int,
        default=16,
        help="Batch size",
    )
    parser.add_argument(
        "--n_context",
        type=int,
        default=16,
        help="Context length",
    )
    parser.add_argument(
        "--tree_size",
        type=int,
        default=16,
        help="Tree size",
    )
    parser.add_argument(
        "--gpu",
        type=str,
        default="A6000",
        help="GPU to run on",
    )

    args = parser.parse_args()

    BSZ, N_CTX_MAX, TREE_SIZE = args.bsz, args.n_context, args.tree_size

    kv_length = torch.tensor([N_CTX_MAX] * BSZ, dtype=torch.int32).to(DEVICE)

    torch.manual_seed(1234)

    query = torch.rand((BSZ, H, TREE_SIZE, DIM), dtype=DTYPE, device=DEVICE)
    key = torch.rand((BSZ, H, N_CTX_MAX + TREE_SIZE, DIM), dtype=DTYPE, device=DEVICE)
    value = torch.rand((BSZ, H, N_CTX_MAX + TREE_SIZE, DIM), dtype=DTYPE, device=DEVICE)

    tree_mask = generate_random_tree(BSZ, TREE_SIZE)  # [BSZ, 1, TREE_SIZE, TREE_SIZE]

    attn_full_mask = get_full_mask(
        BSZ, N_CTX_MAX, kv_length, TREE_SIZE, tree_mask
    )  # [BSZ, 1, TREE_SIZE, N_CTX_MAX + TREE_SIZE]; 1 (valid), 0 (invalid)
    attn_full_mask_1byte = attn_full_mask.to(torch.uint8)
    attn_full_mask_torch = torch.where(
        attn_full_mask == 0, -float("inf"), 0
    )  # [BSZ, 1, TREE_SIZE, N_CTX_MAX + TREE_SIZE]; 0 (valid), -inf (invalid)
    tree_mask_1byte = (
        tree_mask.to(torch.uint8).to(DEVICE).squeeze(1)
    )  # [BSZ, TREE_SIZE, TREE_SIZE]

    ################################
    #   Functionality evaluation
    ################################
    # 1) Torch
    ref_out_torch, s_torch = pytorch_attn_tree(
        query, key, value, attn_full_mask_torch, debug=True
    )

    # 2) Triton v1
    out_triton, s_triton, m_triton = triton_flash_attn_tree_v1(
        query, key, value, attn_full_mask_1byte, debug=True
    )
    s_torch = torch.where(s_torch < -1e6, 0, s_torch)
    s_triton = torch.where(s_triton < -1e6, 0, s_triton)

    func_check = torch.allclose(s_torch, s_triton, rtol=0, atol=1e-2)
    print("========== Triton V1 ==========")
    if func_check:
        print(f"> Triton functionality for S correct!")
    else:
        print(f"> Triton functionality for S wrong...")
        print(torch.topk(abs(s_torch.reshape(-1) - s_triton.reshape(-1)), k=20, dim=0))
        exit()

    func_check = torch.allclose(ref_out_torch, out_triton, rtol=0, atol=1e-2)
    if func_check:
        print(f"> Triton functionality correct!")
    else:
        print(f"> Triton functionality wrong...")
        print(
            torch.topk(
                abs(ref_out_torch.reshape(-1) - out_triton.reshape(-1)), k=20, dim=0
            )
        )
        exit()
    print()

    # 3) Triton v2
    out_triton_v2, s_triton_v2, m_triton_v2 = triton_flash_attn_tree_v2(
        query, key, value, tree_mask_1byte, kv_length, debug=True
    )
    s_torch = torch.where(s_torch < -1e6, 0, s_torch)
    s_triton_v2 = torch.where(s_triton_v2 < -1e6, 0, s_triton_v2)

    func_check = torch.allclose(s_torch, s_triton_v2, rtol=0, atol=1e-2)
    print("========== Triton V2 ==========")
    if func_check:
        print(f"> Triton functionality for S correct!")
    else:
        print(f"> Triton functionality for S wrong...")
        print(
            torch.topk(abs(s_torch.reshape(-1) - s_triton_v2.reshape(-1)), k=20, dim=0)
        )
        exit()

    func_check = torch.allclose(ref_out_torch, out_triton_v2, rtol=0, atol=1e-2)
    if func_check:
        print(f"> Triton functionality correct!")
    else:
        print(f"> Triton functionality wrong...")
        print(
            torch.topk(
                abs(ref_out_torch.reshape(-1) - out_triton_v2.reshape(-1)), k=20, dim=0
            )
        )
        exit()
    print()

    ################################
    #   Performance evaluation
    ################################
    NUM_WARMUPS, NUM_ITERS = 3, 10
    latency_ms_torch, latency_ms_fa2, latency_ms_triton_v1, latency_ms_triton_v2 = (
        [],
        [],
        [],
        [],
    )

    for i in range(NUM_WARMUPS + NUM_ITERS):
        torch.cuda.synchronize()
        s = time.time()

        torch.cuda.nvtx.range_push("Pytorch")
        ref_out_torch, _ = pytorch_attn_tree(
            query, key, value, attn_full_mask_torch, debug=False
        )
        torch.cuda.nvtx.range_pop()

        torch.cuda.synchronize()
        e = time.time()

        if i >= NUM_WARMUPS:
            latency_ms_torch.append((e - s) * 1000)

    # FA-2; Not correct functionality, but for performance comparison
    for i in range(NUM_WARMUPS + NUM_ITERS):
        torch.cuda.synchronize()
        s = time.time()

        torch.cuda.nvtx.range_push("FA-2")
        out_fa2 = flash_attn.flash_attn_func(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            causal=True,
        ).transpose(1, 2)
        torch.cuda.nvtx.range_pop()

        torch.cuda.synchronize()
        e = time.time()

        if i >= NUM_WARMUPS:
            latency_ms_fa2.append((e - s) * 1000)

    for i in range(NUM_WARMUPS + NUM_ITERS):
        torch.cuda.synchronize()
        s = time.time()

        torch.cuda.nvtx.range_push("Triton-v1")
        out_triton, _, _ = triton_flash_attn_tree_v1(
            query, key, value, attn_full_mask_1byte, debug=False
        )
        torch.cuda.nvtx.range_pop()

        torch.cuda.synchronize()
        e = time.time()

        if i >= NUM_WARMUPS:
            latency_ms_triton_v1.append((e - s) * 1000)

    for i in range(NUM_WARMUPS + NUM_ITERS):
        torch.cuda.synchronize()
        s = time.time()

        torch.cuda.nvtx.range_push("Triton-v2")
        out_triton_v2, _, _ = triton_flash_attn_tree_v2(
            query, key, value, tree_mask_1byte, kv_length, debug=False
        )
        torch.cuda.nvtx.range_pop()

        torch.cuda.synchronize()
        e = time.time()

        if i >= NUM_WARMUPS:
            latency_ms_triton_v2.append((e - s) * 1000)

    latency_ms_torch = np.array(latency_ms_torch)
    latency_ms_fa2 = np.array(latency_ms_fa2)
    latency_ms_triton_v1 = (np.array(latency_ms_triton_v1),)
    latency_ms_triton_v2 = np.array(latency_ms_triton_v2)

    print("===================================")
    total_gbs = (BSZ * H * (N_CTX_MAX + TREE_SIZE) * DIM * 2 * 2) / (2**30)
    if args.gpu == "A6000":
        bw = 768
    elif args.gpu == "3090" or args.gpu == "4090":
        bw = 1008

    print(f"> Theoretical \t {(1000*total_gbs) / bw: .2f} ms \t {bw} GB/s")
    print()

    print("> Avg.")
    print(
        f"\t Torch \t \t {np.mean(latency_ms_torch): .2f} ms \t {(1000*total_gbs) / np.mean(latency_ms_torch): .2f} GB/s"
    )
    print(
        f"\t FA-2 \t \t {np.mean(latency_ms_fa2): .2f} ms \t {(1000*total_gbs) / np.mean(latency_ms_fa2): .2f} GB/s"
    )
    print(
        f"\t Triton-v1 \t {np.mean(latency_ms_triton_v1): .2f} ms \t {(1000*total_gbs) / np.mean(latency_ms_triton_v1): .2f} GB/s"
    )
    print(
        f"\t Triton-v2 \t {np.mean(latency_ms_triton_v2): .2f} ms \t {(1000*total_gbs) / np.mean(latency_ms_triton_v2): .2f} GB/s"
    )
    print()

    print("> Med.")
    print(
        f"\t Torch \t \t {np.median(latency_ms_torch): .2f} ms \t {(1000*total_gbs) / np.median(latency_ms_torch): .2f} GB/s"
    )
    print(
        f"\t FA-2 \t \t {np.median(latency_ms_fa2): .2f} ms \t {(1000*total_gbs) / np.median(latency_ms_fa2): .2f} GB/s"
    )
    print(
        f"\t Triton-v1 \t {np.median(latency_ms_triton_v1): .2f} ms \t {(1000*total_gbs) / np.median(latency_ms_triton_v1): .2f} GB/s"
    )
    print(
        f"\t Triton-v2 \t {np.median(latency_ms_triton_v2): .2f} ms \t {(1000*total_gbs) / np.median(latency_ms_triton_v2): .2f} GB/s"
    )
