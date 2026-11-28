import torch
import argparse
import numpy as np

from fastchat.llm_judge.common import load_questions

import asyncio

# ---------------------------------------------------------------------------
#   Azure LLM Inference 2023 (conv) trace  ->  exact-length continuation prompts
# ---------------------------------------------------------------------------
# The trace provides only (offset, input_len, output_len) per request; there is
# no prompt content (stripped for GDPR). We synthesize a length-exact prompt by
# slicing a contiguous window of real PG-19 text and wrapping it in a fixed chat
# template + system prompt + continuation instruction. See preprocess_azure.
AZURE_SYS_PROMPT = "You are a helpful assistant."
AZURE_FRAMING = (
    "Continue the following text, writing what most plausibly comes next:\n\n"
)
AZURE_MIN_CONTENT = 50  # buffer: require >= this many real content tokens
AZURE_POOL_TOKENS = 500_000  # size of the PG-19 slicing pool (tokens)


def _build_azure_pool(tokenizer, target_tokens=AZURE_POOL_TOKENS):
    """Load PG-19 into memory (non-streaming) and tokenize a flat token pool from it."""
    from datasets import load_dataset

    try:
        ds = load_dataset("deepmind/pg19", split="train", streaming=False)
    except Exception:
        ds = load_dataset("pg19", split="train", streaming=False)
    buf, approx_tokens = [], 0
    for row in ds:
        text = row["text"]
        buf.append(text)
        approx_tokens += len(text) // 4  # ~4 chars/token heuristic
        if approx_tokens >= int(target_tokens * 1.3):
            break
    pool = tokenizer("\n\n".join(buf), add_special_tokens=False).input_ids
    return pool


def _azure_template_fixed(tokenizer):
    """Split the chat template into fixed prefix/suffix token ids around user content.

    The user content is (framing + <content>); everything else is constant, so the
    final length is exactly len(prefix) + len(content) + len(suffix). We adopt the
    prefix/suffix tokenizations as-is and build the input at the token-id level,
    which makes the length exact by construction (no decode/re-encode drift).
    """
    marker = "AZURE_CONTENT"
    templated = tokenizer.apply_chat_template(
        [
            {"role": "system", "content": AZURE_SYS_PROMPT},
            {"role": "user", "content": AZURE_FRAMING + marker},
        ],
        tokenize=False,
        add_generation_prompt=True,
    )
    prefix_str, suffix_str = templated.split(marker)
    prefix_ids = tokenizer(prefix_str, add_special_tokens=False).input_ids
    suffix_ids = tokenizer(suffix_str, add_special_tokens=False).input_ids
    return prefix_ids, suffix_ids


def preprocess_azure(questions, tokenizer):
    """Build exact-length continuation prompts for Azure-trace requests.

    Returns (prompt_list, meta_list) aligned 1:1. Requests whose input_len is below
    FIXED + AZURE_MIN_CONTENT are skipped (no real content would fit) and logged.
    """
    prefix_ids, suffix_ids = _azure_template_fixed(tokenizer)
    FIXED = len(prefix_ids) + len(suffix_ids)
    floor = FIXED + AZURE_MIN_CONTENT
    pool = _build_azure_pool(tokenizer)
    pool_len = len(pool)

    prompt_list, meta_list = [], []
    n_skipped = 0
    for q in questions:
        n = q["input_len"] - FIXED
        if n < AZURE_MIN_CONTENT:  # input_len < FIXED + 50 -> skip
            n_skipped += 1
            continue
        rng = np.random.default_rng(
            q["question_id"]
        )  # per-request, reproducible offset
        start = int(rng.integers(0, pool_len - n))
        window = pool[start : start + n]
        ids = prefix_ids + window + suffix_ids  # length == input_len, exactly
        tokenized_prompt = torch.tensor(ids, dtype=torch.long).unsqueeze(
            0
        )  # [1, input_len]
        prompt_list.append(tokenized_prompt)
        meta_list.append(
            {
                "question_id": q["question_id"],
                "offset": q["offset"],
                "output_len": q["output_len"],
            }
        )

    print(f"> [azure] FIXED template overhead = {FIXED} tokens; skip floor = {floor}")
    print(
        f"> [azure] kept {len(prompt_list):,} / {len(questions):,} requests "
        f"(skipped {n_skipped:,} below floor)"
    )
    return prompt_list, meta_list


def preprocess_data(
    questions, tokenizer, model_name, num_samples, max_seq_len, max_samples
):
    # Azure trace requests carry (input_len, output_len, offset) instead of text.
    if len(questions) > 0 and "input_len" in questions[0]:
        return preprocess_azure(questions, tokenizer)

    prompt_list = []
    meta_list = []
    for i, question in enumerate(questions):
        # Input preprocessing
        if "llama-3" in model_name:
            messages = [
                {
                    "role": "system",
                    "content": "You are a helpful, respectful and honest assistant. Always answer as helpfully as possible, while being safe.  Your answers should not include any harmful, unethical, racist, sexist, toxic, dangerous, or illegal content. Please ensure that your responses are socially unbiased and positive in nature.\n\nIf a question does not make any sense, or is not factually coherent, explain why instead of answering something not correct. If you don't know the answer to a question, please don't share false information.",
                },
            ]
            qs = question["turns"][0]
            messages.append({"role": "user", "content": qs})
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            print(f"> {model_name} not supported now...")
            exit()

        # Tokenize
        tokenized_prompt = tokenizer(
            [prompt], return_tensors="pt", add_special_tokens=False, padding=True
        ).input_ids
        if tokenized_prompt.shape[1] < max_seq_len:
            prompt_list.append(tokenized_prompt)
            meta_list.append(
                {
                    "question_id": question.get("question_id", i),
                    "offset": None,
                    "output_len": None,
                }
            )

    # The dataset holds at most `max_samples` distinct prompts. To serve more
    # requests than that, cycle through the distinct prompts we actually kept.
    num_distinct = len(prompt_list)
    if num_samples > max_samples:
        for i in range(num_samples - max_samples):
            prompt_list.append(prompt_list[i % num_distinct])
            meta_list.append(meta_list[i % num_distinct])

    return prompt_list, meta_list


async def run_simulation(model, input_prompts, args, warmup=False):
    is_llama3 = True if "llama-3" in args.model_name else False
    num_samples = len(input_prompts) if (not warmup) else 1
    max_new_tokens = args.max_new_tokens if (not warmup) else 128
    model.init_req_pool()

    # -- Trace-replay mode (e.g. Azure) -----------------
    # If aligned per-request metadata with arrival offsets is present, replay the
    # trace: real arrival times + per-request output_len (see generate_trace_requests).
    input_meta = getattr(model, "input_meta", None)
    is_trace = (
        (not warmup)
        and input_meta is not None
        and len(input_meta) > 0
        and input_meta[0].get("offset") is not None
    )
    if is_trace:
        producer = model.generate_trace_requests(input_prompts, input_meta)
        if args.autoregressive:
            await asyncio.gather(
                producer,
                model.naivegenerate_serve(
                    num_samples,
                    temperature=0.0,
                    max_new_tokens=max_new_tokens,
                    is_llama3=is_llama3,
                    max_bsz=args.bsz,
                ),
            )
        else:
            await asyncio.gather(
                producer,
                model.eagenerate_serve(
                    num_samples,
                    temperature=0.0,
                    max_new_tokens=max_new_tokens,
                    is_llama3=is_llama3,
                    max_bsz=args.bsz,
                ),
            )
        return

    # -- Request rate mode ------------------------------
    # Generate incoming requests & run serving
    if args.autoregressive:
        await asyncio.gather(
            model.generate_poisson_requests(input_prompts, args.request_rate),
            model.naivegenerate_serve(
                num_samples,
                temperature=0.0,
                max_new_tokens=max_new_tokens,
                is_llama3=is_llama3,
                max_bsz=args.bsz,
            ),
        )
    else:
        await asyncio.gather(
            model.generate_poisson_requests(input_prompts, args.request_rate),
            model.eagenerate_serve(
                num_samples,
                temperature=0.0,
                max_new_tokens=max_new_tokens,
                is_llama3=is_llama3,
                max_bsz=args.bsz,
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # Request-related
    parser.add_argument(
        "--bench_name",
        type=str,
        default="gsm8k",
        help="The name of the dataset (mt_bench, wmt, cnn, nqa, gsm8k, rag, humaneval, sharegpt, azure_llm_2023)",
    )
    parser.add_argument(
        "--question_begin",
        type=int,
        default=0,
        help="The begin index of questions.",
    )
    parser.add_argument(
        "--question_end",
        type=int,
        default=80,
        help="The end index of questions.",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Number of distinct prompts to draw from the dataset. Requests beyond this "
        "count are served by cycling through those prompts. Defaults to the dataset size "
        "(80 for the standard benchmarks, 1000 for sharegpt, all rows for azure traces).",
    )
    parser.add_argument(
        "--request_rate",
        type=float,
        default=1.0,
        help="Request rate (reqs. per second)",
    )

    # GPU / Model-related
    parser.add_argument(
        "--bsz",
        type=int,
        default=64,
        help="Maximum batch size",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=512,
        help="Maximum numb. of tokens to generate",
    )
    parser.add_argument(
        "--gpu",
        type=str,
        default="blackwell",
        help="GPU name; selects the cost model in cost_model/params/",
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
        default=None,
        help="Target model path",
    )
    parser.add_argument(
        "--draft_model_path",
        type=str,
        default=None,
        help="EAGLE-3 draft model path",
    )
    parser.add_argument(
        "--max_kv_length",
        type=int,
        default=2048,
        help="Length of KV cache",
    )

    # Tree-related
    parser.add_argument(
        "--tree_depth",
        type=int,
        default=5,
        help="Depth of token tree; draft model runs (depth+1) iterations",
    )
    parser.add_argument(
        "--tree_topk",
        type=int,
        default=10,
        help="Expansion width of token tree",
    )
    parser.add_argument(
        "--tree_budget",
        type=int,
        default=0,
        help="Total budget of token tree; It includes the initial root token",
    )

    # AdaTree-related
    parser.add_argument(
        "--dynamic",
        action="store_true",
        help="Adjust the tree dynamically with AdaTree; requires --xgboost or --lin_regr",
    )
    parser.add_argument(
        "--xgboost",
        action="store_true",
        help="Use the XGBoost cost model",
    )
    parser.add_argument(
        "--lin_regr",
        action="store_true",
        help="Use the linear regression cost model",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Temperature scaling params",
    )

    # Decode-mode
    parser.add_argument(
        "--autoregressive",
        action="store_true",
        help="If autoregressive=True, we don't run SD",
    )

    # Code optimization
    parser.add_argument(
        "--fused_attn",
        action="store_true",
        help="Run model with fused attention",
    )

    args = parser.parse_args()

    if args.target_model_path is None or args.draft_model_path is None:
        print("> --target_model_path and --draft_model_path are both required...")
        exit()

    # Fix random seed
    torch.manual_seed(1234)

    # Load model
    from model.ea_model import EaModel

    model = EaModel.from_pretrained(
        model_name=args.model_name,
        base_model_path=args.target_model_path,
        ea_model_path=args.draft_model_path,
        depth=args.tree_depth,
        top_k=args.tree_topk,
        total_token=args.tree_budget,
        torch_dtype=torch.float16,
        device_map="cuda:0",
        gpu=args.gpu,
        dynamic=args.dynamic,
        temperature=args.temperature,
        max_kv_length=args.max_kv_length,
        xgboost=args.xgboost,
        lin_regr=args.lin_regr,
        fused_attn=args.fused_attn,
        autoregressive=args.autoregressive,
    )
    if args.dynamic and args.xgboost:
        model.ea_layer.init_cost_model_xgboost()
    elif args.dynamic and args.lin_regr:
        model.ea_layer.init_cost_model_lin_regr()

    is_llama3 = True if "llama-3" in args.model_name else False

    model.eval()
    tokenizer = model.get_tokenizer()

    #   Load dataset
    question_file = f"dataset/{args.bench_name}/question.jsonl"
    if args.max_samples is not None:
        MAX_SAMPLES = args.max_samples
    elif args.bench_name == "sharegpt":
        MAX_SAMPLES = 1000
    elif args.bench_name.startswith("azure"):
        MAX_SAMPLES = sum(1 for _ in open(question_file))
    else:
        MAX_SAMPLES = 80
    questions = load_questions(
        question_file, args.question_begin, min(args.question_end, MAX_SAMPLES)
    )  # <List>

    # <List> of torch.Tensor; shape: [1, seq_len]  (+ aligned per-request metadata)
    input_prompts, input_meta = preprocess_data(
        questions,
        tokenizer,
        args.model_name,
        num_samples=args.question_end - args.question_begin,
        max_seq_len=2048,
        max_samples=MAX_SAMPLES,
    )
    model.input_meta = (
        input_meta  # aligned (offset, output_len, question_id) for trace replay
    )
    print(f"#. total samples: {len(input_prompts)}")

    #   Warmup
    torch.cuda.nvtx.range_push("Warmup")
    asyncio.run(run_simulation(model, input_prompts[:1], args, warmup=True))
    print("========================================")
    print("Warmup done...")
    print("========================================\n")
    torch.cuda.nvtx.range_pop()

    # Initialize stats after warmup
    stats_input_length = []
    stats_output_length = []
    stats_latency_e2e = []
    stats_latency_exec = []
    stats_acceptance_length = []

    model.stats_bsz_history = []
    model.stats_num_processed_tokens = []
    model.stats_avg_tree_size = []
    model.ea_layer.stats_num_draft_runs = []
    model.ea_layer.bsz_prev = None

    # Run benchmark !
    torch.cuda.synchronize()

    asyncio.run(run_simulation(model, input_prompts, args))

    # Process Stats
    for i, req in enumerate(model.done_req_pool):
        input_ids = req.input_prompt  # [1, input_length]
        out_ids = req.output_ids  # [output_length]

        latency_e2e = (req.terminated_time - req.incoming_time) * 1000
        latency_exec = (req.terminated_time - req.scheduled_time) * 1000

        stats_input_length.append(input_ids.shape[1])
        stats_output_length.append(out_ids.shape[0])
        stats_latency_e2e.append(latency_e2e)
        stats_latency_exec.append(latency_exec)
        if not args.autoregressive:
            stats_acceptance_length.extend(req.acceptance_length)

    # Process statistics
    stats_input_length, stats_output_length = np.array(stats_input_length), np.array(
        stats_output_length
    )
    stats_latency_e2e, stats_latency_exec = np.array(stats_latency_e2e), np.array(
        stats_latency_exec
    )

    stats_bsz_history = np.array(model.stats_bsz_history)
    stats_bsz_history_dict = {}
    for b in stats_bsz_history:
        if not (b in stats_bsz_history_dict.keys()):
            stats_bsz_history_dict[b] = 0
        stats_bsz_history_dict[b] += 1

    stats_num_processed_tokens = np.array(model.stats_num_processed_tokens)
    stats_avg_tree_size = np.array(model.stats_avg_tree_size)

    # Print statistics
    print("========================================")
    print("Evaluation results")
    print("========================================\n")

    print(f"========== Workload-related ==========")
    print(
        f"> Dataset = {args.bench_name} \t #. samples = {args.question_end - args.question_begin} \t Req. rate = {args.request_rate} req/sec"
    )
    print(
        f"> Input length median = {np.median(stats_input_length): .1f} \t Output length median = {np.median(stats_output_length): .1f}"
    )
    print(
        f"> Input length avg = {np.mean(stats_input_length): .1f} \t Output length avg = {np.mean(stats_output_length): .1f}"
    )
    print(
        f"> Input length std = {np.std(stats_input_length): .1f} \t Output length std = {np.std(stats_output_length): .1f}"
    )
    print(
        f"> Input length max = {np.max(stats_input_length): .1f} \t Output length max = {np.max(stats_output_length): .1f}"
    )
    print(
        f"> Input length min = {np.min(stats_input_length): .1f} \t Output length min = {np.min(stats_output_length): .1f}"
    )

    print(f"> Batch size")
    for b in sorted(stats_bsz_history_dict.keys()):
        print(f"{b}: {stats_bsz_history_dict[b]}", end="  ")
    print()
    print(
        f"\t Avg = {np.mean(stats_bsz_history): .1f} \t Q1={np.quantile(stats_bsz_history, 0.25): .1f} Q2={np.quantile(stats_bsz_history, 0.5): .1f} Q3={np.quantile(stats_bsz_history, 0.75): .1f}"
    )
    print()

    print(f"========== Experiment-related ==========")
    if args.autoregressive:
        print(f"Autoregressive")
    elif args.dynamic and args.xgboost:
        print(f"Ours (XGBoost) \t T={args.temperature}")
    elif args.dynamic and args.lin_regr:
        print(f"Ours (Lin regr.) \t T={args.temperature}")
    elif args.tree_topk == 1:
        print(f"SpS")
    else:
        print(f"EAGLE-3")
    print()

    print(f"========== Performance evaluation ==========")
    print(f"> Per-request latency")
    print(
        f"\t (End-to-end) \t Median = {np.median(stats_latency_e2e) / 1000: .3f} s \t Avg = {np.mean(stats_latency_e2e) / 1000: .3f} s"
    )
    print(
        f"\t (Execution) \t Median = {np.median(stats_latency_exec) / 1000: .3f} s \t Avg = {np.mean(stats_latency_exec) / 1000: .3f} s"
    )
    print()

    print(f"========== Key Statistics ==========")
    if args.autoregressive:
        print(
            f"> Avg. #. of processed tokens for verification = {np.mean(stats_num_processed_tokens): .1f}"
        )

    if not args.autoregressive:
        stats_num_draft_runs = np.array(model.ea_layer.stats_num_draft_runs)
        stats_acceptance_length = np.array(stats_acceptance_length)

        print(
            f"> Avg. #. of processed tokens for verification = {np.mean(stats_num_processed_tokens): .1f}"
        )
        print(
            f"> Avg. tree size for verification = {np.mean(stats_avg_tree_size): .1f}"
        )
        print(f"> Avg. #. of draft runs = {np.mean(stats_num_draft_runs): .1f}")
        print(f"> Avg. acceptance length = {np.mean(stats_acceptance_length): .2f}")
