#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <tuple>
#define MAX_LENGTH_X 128
#define MAX_NUM_BUDGETS 32

//////////////////////////////////////////////////
//      exp_and_cumsum()
//  - x: torch.Tensor, float16, device='cuda:0', shape=[max_budget(=100)],
//      description="log accumulated probability for each node"
//  - budget_list: torch.Tensor, int32, device='cuda:0', shape=[num_budgets(=4)],
//      description="Grid of searching budget"
//  - len_x: int, max_budget
//  - num_budgets: int, num. of grid of searching budget
//  - num_threads_arg: 128 (recommended)
//
//  Return
//  - torch.Tensor, float16, device='cuda:0', shape=[num_budgets(=4)],
//      description="estimated acceptance length for each budget, which is sum of {top-budget} nodes"
//////////////////////////////////////////////////

__global__ void exp_and_cumsum_kernel(const __half* x, int* budget_list,
                                      int len_x, int num_budgets,
                                      __half* output) {
    int b_id = blockIdx.x;
    int t_id = threadIdx.x;
    // Bound check
    if (b_id >= num_budgets) {
        return;
    }

    int budget = budget_list[b_id];  // e.g., 100
    int log2_budget = 1 << (31 - __clz(budget));
    // Bound check
    if (t_id >= budget) {
        return;
    }

    __shared__ float sum[MAX_LENGTH_X];

    // 1) exp
    sum[t_id] = __expf(__half2float(x[t_id]));
    __syncthreads();

    // 2) reduce within a thread block
    for (int stride = log2_budget; stride > 0; stride /= 2) {
        if ((t_id < stride) && (t_id + stride < budget)) {
            sum[t_id] += sum[t_id + stride];
        }
        __syncthreads();
    }

    // 3) Write result to global memory
    if (t_id == 0) {
        output[b_id] = __float2half(sum[0]);
    }
}

torch::Tensor exp_and_cumsum(torch::Tensor x,            // [len_x]
                             torch::Tensor budget_list,  // [10, 20, ... , 100]
                             int len_x,        // ex) 100; max. of budget
                             int num_budgets,  // ex) 4
                             int num_threads_arg) {
    assert(len_x < MAX_LENGTH_X && "length of x must be less than 128");
    assert(num_budgets < 32 && "too large number of budgets");

    torch::Tensor output = torch::empty(
        {num_budgets},
        torch::dtype(torch::kFloat16).device(budget_list.device()));
    const int num_blocks = num_budgets;
    const int num_threads = num_threads_arg;
    exp_and_cumsum_kernel<<<num_blocks, num_threads>>>(
        reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
        budget_list.data_ptr<int>(), len_x, num_budgets,
        reinterpret_cast<__half*>(output.data_ptr<at::Half>()));
    return output;
}

__global__ void exp_and_cumsum_batch_kernel(
    const __half* x,   // [bsz, max_budget]
    int* budget_list,  // [num_budget_grid,]
    int bsz, int max_budget, int num_budget_grid,
    __half* output  // [bsz, num_budget_grid]
) {
    int b_id = blockIdx.x;
    int budget_grid_id = blockIdx.y;
    int t_id = threadIdx.x;

    // Bound check
    if ((b_id >= bsz) || (budget_grid_id >= num_budget_grid)) return;

    int budget = budget_list[budget_grid_id];  // e.g., 50
    int log2_budget = 1 << (31 - __clz(budget));

    // Bound check
    if (t_id >= budget) return;

    __shared__ float sum[MAX_LENGTH_X];

    // 1) exp
    sum[t_id] = __expf(__half2float(x[b_id * max_budget + t_id]));
    __syncthreads();

    // 2) reduce within a thread block
    for (int stride = log2_budget; stride > 0; stride /= 2) {
        if ((t_id < stride) && (t_id + stride < budget)) {
            sum[t_id] += sum[t_id + stride];
        }
        __syncthreads();
    }

    // 3) Write result to global memory
    if (t_id == 0) {
        output[b_id * num_budget_grid + budget_grid_id] = __float2half(sum[0]);
    }
}

torch::Tensor exp_and_cumsum_batch(
    torch::Tensor x,            // [bsz, max_budget]
    torch::Tensor budget_list,  // [5, 10, 15, ... , 100]
    int bsz,
    int max_budget,       // ex) 100
    int num_budget_grid,  // ex) 20
    int num_threads_arg   // recommended = 128
) {
    assert(max_budget < MAX_LENGTH_X && "length of x must be less than 128");

    torch::Tensor output = torch::empty(
        {bsz, num_budget_grid},
        torch::dtype(torch::kFloat16).device(budget_list.device()));
    dim3 dimGrid(bsz, num_budget_grid, 1);
    dim3 dimBlock(num_threads_arg, 1, 1);

    exp_and_cumsum_batch_kernel<<<dimGrid, dimBlock>>>(
        reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
        budget_list.data_ptr<int>(), bsz, max_budget, num_budget_grid,
        reinterpret_cast<__half*>(output.data_ptr<at::Half>()));
    return output;
}

//////////////////////////////////////////////////
//      get_min_cost()
//  - estimated_length: torch.Tensor, float16, device='cuda:0', shape=[num_budgets(=20)],
//      description="estimated acceptance length for each budget"
//  - t_base: torch.Tensor, float16, device='cuda:0', shape=[num_budgets(=20)],
//      description="profiled base latency for each budget"
//  - budgets_list: torch.Tensor, int32, device='cuda:0', shape=[num_budgets(=20)],
//      description="searching grids for each budget"
//  - num_budgets: int32
//  - num_threads_arg: 32 (recommended)
//
//  Return
//  - output_min_cost: torch.Tensor, float16, device='cuda:0', shape=[1],
//      description="minimum cost among the budgets"
//  - output_min_cost_index, budget: torch.Tensor, int32, device='cuda:0', shape=[1],
//      description="minimum cost index & budget among the budgets"

//////////////////////////////////////////////////
__global__ void get_min_cost_kernel(const __half* estimated_length,
                                    const __half* t_base,
                                    const int* budget_list, int num_budgets,
                                    int tree_depth, const float correction_term,
                                    const float t_draft,

                                    __half* output_min_cost,
                                    int* output_min_cost_index,
                                    int* output_min_cost_budget) {
    int b_id = blockIdx.x;
    int t_id = threadIdx.x;
    if (t_id >= num_budgets) {
        return;
    }

    // 1) get cost
    __shared__ float cost[MAX_NUM_BUDGETS];

    float n_iter = 1 / (__half2float(estimated_length[t_id]) + 1);
    cost[t_id] = n_iter * (__half2float(t_base[t_id]) +
                           float(tree_depth) * correction_term * t_draft);
    __syncthreads();

    // 2) find min
    if (t_id == 0) {
        int min_index = -1;
        float min_cost = __FLT_MAX__;

        for (int i = 0; i < num_budgets; i++) {
            if (cost[i] < min_cost) {
                min_index = i;
                min_cost = cost[i];
            }
        }
        output_min_cost[0] = __float2half(min_cost);
        output_min_cost_index[0] = min_index;
        output_min_cost_budget[0] = budget_list[min_index];
    }
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> get_min_cost(
    torch::Tensor estimated_length,  // [num_budgets]
    torch::Tensor t_base,            // [num_budgets]
    torch::Tensor budget_list,       // [num_budgets]
    int num_budgets,                 // ex) 4
    int tree_depth, const float correction_term, const float t_draft,

    int num_threads_arg  // ex) 128
) {
    assert(num_budgets < 32 && "too large number of budgets");

    torch::Tensor output_min_cost = torch::empty(
        {1}, torch::dtype(torch::kFloat16).device(budget_list.device()));
    torch::Tensor output_min_cost_index = torch::empty(
        {1}, torch::dtype(torch::kInt32).device(budget_list.device()));
    torch::Tensor output_min_cost_budget = torch::empty(
        {1}, torch::dtype(torch::kInt32).device(budget_list.device()));

    const int num_blocks = 1;  // No parallelism..
    const int num_threads = num_threads_arg;
    get_min_cost_kernel<<<num_blocks, num_threads>>>(
        reinterpret_cast<const __half*>(estimated_length.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(t_base.data_ptr<at::Half>()),
        reinterpret_cast<const int*>(budget_list.data_ptr<int>()), num_budgets,
        tree_depth, correction_term, t_draft,

        reinterpret_cast<__half*>(output_min_cost.data_ptr<at::Half>()),
        output_min_cost_index.data_ptr<int>(),
        output_min_cost_budget.data_ptr<int>());
    return std::make_tuple(output_min_cost, output_min_cost_index,
                           output_min_cost_budget);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("exp_and_cumsum", &exp_and_cumsum);
    m.def("exp_and_cumsum_batch", &exp_and_cumsum_batch);
    m.def("get_min_cost", &get_min_cost);
}
