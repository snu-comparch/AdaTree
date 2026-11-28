import torch
import argparse
from tqdm import tqdm
import sys
import os

import time

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--gpu",
        type=str,
        default="blackwell",
        help="GPU to profile",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="llama-3.1-8b-instruct",
        help="Target model name (Supported: llama-3.1-8b-instruct)",
    )
    parser.add_argument(
        "--target_model_path",
        type=str,
        required=True,
        help="Target model path",
    )
    parser.add_argument(
        "--draft_model_path",
        type=str,
        required=True,
        help="EAGLE-3 draft model path",
    )

    parser.add_argument(
        "--max_kv_length",
        type=int,
        default=2048,
        help="Max length of kv cache",
    )

    parser.add_argument(
        "--fused_attn",
        action="store_true",
        help="Run model with fused attention",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        help="Directory for storing profile data",
    )

    args = parser.parse_args()

    if args.output_dir is not None:
        os.makedirs(args.output_dir, exist_ok=True)

    torch.manual_seed(1234)

    sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    from model.ea_model import EaModel
    from model.kv_cache import initialize_past_key_values

    model = EaModel.from_pretrained(
        model_name=args.model_name,
        base_model_path=args.target_model_path,
        ea_model_path=args.draft_model_path,
        depth=0,
        top_k=10,
        total_token=11,
        torch_dtype=torch.float16,
        device_map="cuda:0",
        max_kv_length=args.max_kv_length,
        fused_attn=args.fused_attn,
    )

    model.eval()
    tokenizer = model.get_tokenizer()

    n_vocab = 2**14

    if args.gpu == "blackwell" and args.model_name == "llama-3.1-8b-instruct":
        N_b_grid = [1, 2, 4, 8, 12, 16, 24, 32, 40, 48, 56, 64]
    else:
        print(
            f"> Batch size grid is not defined for gpu={args.gpu}, model={args.model_name}..."
        )
        exit()

    N_token_grid = [1]
    N_token_grid.extend(list(range(5, 105, 5)))  # 1 + 20
    N_c_grid = list(range(200, 2000, 200))  # 9

    num_warmup = 1
    num_iter = 3

    data = []

    filename = f"{args.output_dir}/profile_data.txt"
    if not os.path.isfile(filename):
        with open(filename, "w") as f:
            f.write("")

    # Init. tree mask
    model.base_model.model.tree_mask = None
    model.base_model.model.tree_mode = None

    for n_b in tqdm(N_b_grid):
        try:
            past_key_values, past_key_values_data, current_length_data = (
                initialize_past_key_values(
                    model.base_model, batch_size=n_b, max_kv_length=args.max_kv_length
                )
            )
        except torch.cuda.OutOfMemoryError:
            print(
                f"OOM while allocating KV cache at bsz={n_b}, skipping...", flush=True
            )
            torch.cuda.empty_cache()
            continue
        for n_c in N_c_grid:
            if n_c > args.max_kv_length:
                break
            try:
                for n in N_token_grid:
                    latency = 0
                    random_context = torch.randint(
                        1, n_vocab, (n_b, n_c), device="cuda"
                    )
                    random_input = torch.randint(1, n_vocab, (n_b, n), device="cuda")

                    # Init
                    current_length_data.zero_()

                    # Run prefill
                    with torch.inference_mode():
                        outputs = model.base_model.model(
                            input_ids=random_context,
                            past_key_values=past_key_values,
                            is_prefill=True,
                        )
                        outputs = model.base_model.lm_head(outputs[0])
                    torch.cuda.synchronize()

                    for i in range(num_warmup + num_iter):
                        # Profile start
                        s = time.time()
                        with torch.inference_mode():
                            outputs = model.base_model.model(
                                input_ids=random_input,
                                past_key_values=past_key_values,
                                is_prefill=True,
                            )
                            outputs = model.base_model.lm_head(
                                outputs[0]
                            )  # [1, budget, 4k] -> [1, budget, n_vocab]

                        torch.cuda.synchronize()
                        l = time.time() - s

                        # Add stat
                        if i >= num_warmup:
                            latency += l * 1000

                        current_length_data[:] -= n
                        del outputs
                    del random_input
                    data.append([n_b, n_c, n, latency / num_iter])
            except:
                print(f"OOM at bsz={n_b}, n_context={n_c}", flush=True)
                break
            print(f"{n_c}", end=" ", flush=True)
        print()

        with open(f"{args.output_dir}/profile_data.txt", "a") as f:
            for d in data:
                f.write(f"{d[0]} {d[1]} {d[2]} {d[3]} \n")
        data = []

        # Deallocate KV cache for prev. batch sizes
        del past_key_values
        del past_key_values_data
        del current_length_data
        torch.cuda.empty_cache()
