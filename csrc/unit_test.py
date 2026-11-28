import torch
import custom_kernel
import time
import numpy as np
import argparse


def unit_test_exp_and_cum_sum(bsz):
    budget_list = torch.arange(5, 105, 5, dtype=torch.int32, device="cuda:0")  # [20,]
    a = torch.rand(
        (
            bsz,
            budget_list[-1],
        ),
        dtype=torch.float16,
        device="cuda:0",
    )  # [bsz, 100]
    a = torch.sort(a, descending=True, dim=-1).values

    # Torch ver
    a_exp = torch.exp(a)
    a_cumsum = torch.cumsum(a_exp, dim=1)
    result_torch = a_cumsum[:, budget_list - 1]  # [bsz, 20]

    result_csrc = custom_kernel.exp_and_cumsum_batch(
        a, budget_list, a.shape[0], 100, budget_list.shape[0], 128
    )

    comp = torch.allclose(result_torch, result_csrc, rtol=1e-2)
    if comp:
        print(f"> Functionality passed")
    else:
        print(f"> Functionality wrong")
        print(result_torch)
        print(result_csrc)
        exit()

    latency_torch = []
    for i in range(3 + 10):
        torch.cuda.synchronize()
        torch.cuda.nvtx.range_push("Torch_exp_and_cumsum")
        s = time.time()

        a_exp = torch.exp(a)
        a_cumsum = torch.cumsum(a_exp, dim=1)
        result_torch = a_cumsum[:, budget_list - 1]  # [bsz, 20]

        torch.cuda.synchronize()
        e = time.time()
        torch.cuda.nvtx.range_pop()

        if i >= 3:
            latency_torch.append((e - s) * (10**6))

    latency_custom = []
    for i in range(10):
        torch.cuda.synchronize()
        torch.cuda.nvtx.range_push("Ours_exp_and_cumsum")
        s = time.time()

        result_csrc = custom_kernel.exp_and_cumsum_batch(
            a, budget_list, a.shape[0], 100, budget_list.shape[0], 128
        )

        torch.cuda.synchronize()
        e = time.time()
        torch.cuda.nvtx.range_pop()

        if i >= 3:
            latency_custom.append((e - s) * (10**6))

    latency_torch, latency_custom = np.array(latency_torch), np.array(latency_custom)
    print(f"> Performance")
    print(
        f"\t Torch \t Avg = {np.mean(latency_torch): .3f} us \t Med = {np.median(latency_torch): .3f} us"
    )
    print(
        f"\t Custom \t Avg = {np.mean(latency_custom): .3f} us \t Med = {np.median(latency_custom): .3f} us"
    )


def unit_test_get_min_cost():
    estimation_length = torch.rand((20,), dtype=torch.float16, device="cuda:0")
    t_base = torch.rand((20,), dtype=torch.float16, device="cuda:0")
    budget_list = torch.arange(5, 105, 5, dtype=torch.int32, device="cuda:0")
    num_budgets = 20
    tree_depth = 4
    t_draft = 1.4

    # Torch ver
    n_iter = 1 / (estimation_length + 1)
    cost = n_iter * (t_base + tree_depth * 1.0 * t_draft)
    min_cost_torch, min_index_torch = torch.min(cost, dim=0)
    min_budget_torch = budget_list[min_index_torch]

    min_cost, min_index, min_budget = custom_kernel.get_min_cost(
        estimation_length,
        t_base,
        budget_list,
        num_budgets,
        tree_depth,
        1.0,
        t_draft,
        32,
    )

    if (
        torch.allclose(min_cost_torch, min_cost, rtol=1e-2)
        and min_index_torch == min_index
        and min_budget_torch == min_budget
    ):
        print(f"> Functionality passed")
    else:
        print(f"> Functionality wrong")
        print(min_cost_torch, min_index_torch, min_budget_torch)
        print(min_cost, min_index, min_budget)
        exit()

    latency_torch = []
    for i in range(3 + 10):
        torch.cuda.synchronize()
        torch.cuda.nvtx.range_push("Torch_get_min_cost")
        s = time.time()

        n_iter = 1 / (estimation_length + 1)
        cost = n_iter * (t_base + tree_depth * 1.0 * t_draft)
        min_cost_torch, min_index_torch = torch.min(cost, dim=0)
        min_budget_torch = budget_list[min_index]

        torch.cuda.synchronize()
        e = time.time()
        torch.cuda.nvtx.range_pop()

        if i >= 3:
            latency_torch.append((e - s) * (10**6))

    latency_custom = []
    for i in range(10):
        torch.cuda.synchronize()
        torch.cuda.nvtx.range_push("Ours_get_min_cost")
        s = time.time()

        min_cost, min_index, min_budget = custom_kernel.get_min_cost(
            estimation_length,
            t_base,
            budget_list,
            num_budgets,
            tree_depth,
            1.0,
            t_draft,
            32,
        )

        torch.cuda.synchronize()
        e = time.time()
        torch.cuda.nvtx.range_pop()

        if i >= 3:
            latency_custom.append((e - s) * (10**6))

    latency_torch, latency_custom = np.array(latency_torch), np.array(latency_custom)
    print(f"> Performance")
    print(
        f"\t Torch \t Avg = {np.mean(latency_torch): .3f} us \t Med = {np.median(latency_torch): .3f} us"
    )
    print(
        f"\t Custom \t Avg = {np.mean(latency_custom): .3f} us \t Med = {np.median(latency_custom): .3f} us"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--bsz",
        type=int,
        default=16,
        help="Batch size",
    )
    args = parser.parse_args()

    torch.manual_seed(1234)

    print(f"=== Run unit test for exp_and_cum_sum() \t bsz={args.bsz}")
    unit_test_exp_and_cum_sum(args.bsz)

    print(f"=== Run unit test for get_min_cost() \t bsz={args.bsz}")
    unit_test_get_min_cost()
