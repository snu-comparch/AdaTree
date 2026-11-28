import torch
import argparse
from tqdm import tqdm
import sys
import os

import time

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--tree_topk",
        type=int,
        default=10,
        help="Top-k of token tree",
    )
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
    )

    model.eval()
    tokenizer = model.get_tokenizer()

    n_vocab = model.base_model.lm_head.weight.data.shape[0]

    if args.gpu == "blackwell" and args.model_name == "llama-3.1-8b-instruct":
        N_b_grid = [1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64]  # 11
    else:
        print(
            f"> Batch size grid is not defined for gpu={args.gpu}, model={args.model_name}..."
        )
        exit()

    N_c_grid = list(range(200, 2000, 200))  # 9

    num_warmup = 1
    num_iter = 3

    data = []

    filename = f"{args.output_dir}/profile_data.txt"
    if not os.path.isfile(filename):
        with open(filename, "w") as f:
            f.write("")

    for n_b in tqdm(N_b_grid):
        for n_c in N_c_grid:
            if n_c > args.max_kv_length:
                break

            try:
                latency = 0

                len_posi = torch.tensor([n_c] * n_b)
                model.ea_layer.reset()  # Reset tree mask
                model.ea_layer.reset_kv()  # Reset KV cache
                random_context = torch.randint(
                    1, n_vocab, (n_b, len_posi[0]), device="cuda:0"
                )
                random_hidden_states = torch.rand(
                    (n_b, len_posi[0], 3 * model.hidden_size),
                    dtype=torch.float16,
                    device="cuda:0",
                )

                # Run prefill
                out_hidden, past_key_values = model.ea_layer(
                    random_hidden_states, input_ids=random_context, use_cache=True
                )
                model.ea_layer.stable_kv = past_key_values

                # Profile starts
                for i in range(num_warmup + num_iter):
                    # Ready for running draft model
                    random_input = torch.randint(
                        1, n_vocab, (n_b, args.tree_topk), device="cuda:0"
                    )
                    random_hidden_states = torch.rand(
                        (n_b, args.tree_topk, model.hidden_size),
                        dtype=torch.float16,
                        device="cuda:0",
                    )
                    torch.cuda.synchronize()

                    # Run decoding
                    with torch.inference_mode():
                        s = time.time()

                        position_ids = len_posi[:, None].repeat(1, args.tree_topk)
                        out_hidden, past_key_values = model.ea_layer(
                            random_hidden_states,
                            input_ids=random_input,
                            past_key_values=model.ea_layer.stable_kv,
                            position_ids=position_ids,
                            use_cache=True,
                        )
                        last_headout = model.ea_layer.lm_head(
                            model.ea_layer.norm(out_hidden)
                        )
                        last_p = model.ea_layer.logsoftmax(last_headout)

                        torch.cuda.synchronize()
                        l = time.time() - s
                    del out_hidden

                    if i >= num_warmup:
                        latency += l * 1000

                data.append([n_b, n_c, latency / num_iter])
            except:
                print(f"OOM at bsz={n_b}, n_context={n_c}", flush=True)
                break
        with open(f"{args.output_dir}/profile_data.txt", "a") as f:
            for d in data:
                f.write(f"{d[0]} {d[1]} {d[2]} \n")
        data = []

        del random_context
        del random_input
        del random_hidden_states
        torch.cuda.empty_cache()
