# AdaTree: Serving-Aware Adaptive Tree Construction for Speculative Decoding (NeurIPS'26)
[[paper](https://openreview.net/forum?id=NnEEkVzU8t)]

![adatree](figures/adatree.png)

## TL;DR

We propose AdaTree, a plug-in component for an LLM serving system that dynamically selects the optimal tree for speculative decoding under fluctuating request rates and characteristics. We extend the single-request codebase of [EAGLE](https://github.com/SafeAILab/EAGLE) to batched serving under Poisson request arrivals.

## Abstract

Speculative decoding accelerates generative inference of large language models (LLMs) by using a small draft model to propose multiple candidate tokens, which are then verified in parallel with the target model in a single decoding iteration. While the state-of-the-art method of tree-based speculative decoding helps improve generation throughput over non-speculative inference, deploying it in LLM serving systems often yields suboptimal performance due to dynamically changing serving conditions. In particular, our analysis shows that the optimal tree configuration—the one that maximizes performance—varies with two key serving conditions: request rate and per-request characteristics. Based on the analysis, we present AdaTree, a plug-in component for LLM serving systems that dynamically adapts tree configurations to varying serving conditions. AdaTree predicts model execution time and acceptance length across different tree configurations and selects the one that maximizes speculative decoding efficiency. To capture the non-linear relationship between tree configuration and model execution time, AdaTree employs decision trees as its core modeling primitive. Our evaluation shows that AdaTree consistently outperforms both chain-based and static tree-based speculative decoding across diverse serving conditions.

## 0. Getting Started (~10 mins)
Requires conda and a CUDA 12.8 toolkit.

### Clone the repository
```
git clone https://github.com/snu-comparch/AdaTree.git
cd AdaTree
```

### Create the conda environment
```
conda create -y -n AdaTree python=3.10
conda activate AdaTree
```

### Install the dependencies
```
pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu128
pip install tqdm psutil transformers==4.51.0 accelerate==0.26.0 fschat==0.2.36 sentencepiece==0.1.99 scikit-learn==1.7.2 xgboost==3.0.0 numpy==2.2.6 openai anthropic
pip install flash-attn==2.8.3 --no-build-isolation --no-cache-dir
pip install triton==3.6.0 --no-deps
```

### Build the CUDA and Triton kernels
`CUDA_HOME` must point to a CUDA 12.8 installation, to match the CUDA version PyTorch was built with.
```
export CUDA_HOME=/usr/local/cuda-12.8
pip install -e ./csrc --no-build-isolation
pip install -e ./triton_src
```

### Download the models
```
TARGET_MODEL_PATH="your/path/to/target/model"
DRAFT_MODEL_PATH="your/path/to/draft/model"
hf download meta-llama/Llama-3.1-8B-Instruct --local-dir ${TARGET_MODEL_PATH}
hf download yuhuili/EAGLE3-LLaMA3.1-Instruct-8B --local-dir ${DRAFT_MODEL_PATH}
```

## 1. Training the Cost Model
- The repository already includes trained cost models in `cost_model/params/lin_regr` and `cost_model/params/xgboost` for the following serving condition: `Llama-3.1-8B-Instruct` with an `EAGLE-3` draft model on a `Blackwell Pro 6000 GPU`.
- To use a different serving condition (e.g., GPU, target model), train your own cost model as follows.

### 1-1. Profile Execution Time (~1 hr)
The time above is measured on a Blackwell Pro 6000 GPU.
```
cd cost_model
GPU=blackwell
MODEL=llama-3.1-8b-instruct
TARGET_MODEL_PATH="your/path/to/target/model"
DRAFT_MODEL_PATH="your/path/to/draft/model"
rm -f profile_data/${GPU}/${MODEL}/profile_data.txt
rm -f profile_data/${GPU}/${MODEL}_eagle3/profile_data.txt
python profile_target.py --gpu ${GPU} --model_name ${MODEL} --target_model_path ${TARGET_MODEL_PATH} --draft_model_path ${DRAFT_MODEL_PATH} --output_dir profile_data/${GPU}/${MODEL} --fused_attn
python profile_draft.py --gpu ${GPU} --model_name ${MODEL} --target_model_path ${TARGET_MODEL_PATH} --draft_model_path ${DRAFT_MODEL_PATH} --output_dir profile_data/${GPU}/${MODEL}_eagle3
```

This creates the following files with the **profiled execution time**. Each line is `batch_size context_length num_tokens latency_ms`.
- `profile_data/blackwell/llama-3.1-8b-instruct/profile_data.txt` (target model)
- `profile_data/blackwell/llama-3.1-8b-instruct_eagle3/profile_data.txt` (draft model)

### 1-2. Training Linear Regressor or XGBoost (Few seconds)
```
cd cost_model
GPU=blackwell
MODEL=llama-3.1-8b-instruct
python train_target.py --input_dir profile_data/${GPU}/${MODEL} --output_dir params/lin_regr/${GPU}/${MODEL} --option 1      # Linear regression for target
python train_target.py --input_dir profile_data/${GPU}/${MODEL} --output_dir params/xgboost/${GPU}/${MODEL} --option 4      # XGBoost for target
python train_draft.py --input_dir profile_data/${GPU}/${MODEL}_eagle3 --output_dir params/lin_regr/${GPU}/${MODEL}_eagle3 --option 1      # Linear regression for draft
python train_draft.py --input_dir profile_data/${GPU}/${MODEL}_eagle3 --output_dir params/xgboost/${GPU}/${MODEL}_eagle3 --option 3      # XGBoost for draft
```

This creates the following cost model files, which are loaded at inference time (see [2. Evaluation](#2-evaluation-each-5-mins)).
- `params/lin_regr/blackwell/llama-3.1-8b-instruct/lin_regr_param.txt`
- `params/xgboost/blackwell/llama-3.1-8b-instruct/xgboost.json`
- `params/lin_regr/blackwell/llama-3.1-8b-instruct_eagle3/lin_regr_param.txt`
- `params/xgboost/blackwell/llama-3.1-8b-instruct_eagle3/xgboost.json`

## 2. Evaluation (Each ~5 mins)
We compare the following decoding strategies:
- AD (autoregressive decoding)
- SpS (speculative decoding with a static chain)
- EAGLE-3 (speculative decoding with a static tree)
- AdaTree (**Ours**, speculative decoding with an adaptive tree)

Run the commands below from the repository root. Requests arrive as a Poisson process at `R_RATE` requests/sec.

```
GPU=blackwell
MODEL=llama-3.1-8b-instruct
TARGET_MODEL_PATH="your/path/to/target/model"
DRAFT_MODEL_PATH="your/path/to/draft/model"
MAX_NEW_TOKENS=512
MAX_BSZ=64
DATASET=gsm8k
NUM_SAMPLES=80
MAX_SAMPLES=80
R_RATE=1.0
COMMON="--bench_name ${DATASET} --question_begin 0 --question_end ${NUM_SAMPLES} --max_samples ${MAX_SAMPLES} --model_name ${MODEL} --target_model_path ${TARGET_MODEL_PATH} --draft_model_path ${DRAFT_MODEL_PATH} --bsz ${MAX_BSZ} --max_new_tokens ${MAX_NEW_TOKENS} --gpu ${GPU} --request_rate ${R_RATE} --fused_attn"

python run_eagle_serving.py ${COMMON} --autoregressive                                                       # AD
python run_eagle_serving.py ${COMMON} --tree_topk 1 --tree_depth 7 --tree_budget 9                           # SpS
python run_eagle_serving.py ${COMMON} --tree_topk 10 --tree_depth 7 --tree_budget 60                         # EAGLE-3
python run_eagle_serving.py ${COMMON} --tree_topk 10 --tree_depth 15 --dynamic --temperature 1.2 --lin_regr   # AdaTree (linear regression)
python run_eagle_serving.py ${COMMON} --tree_topk 10 --tree_depth 15 --dynamic --temperature 1.2 --xgboost    # AdaTree (Ours, XGBoost)
```

Supported `--bench_name`: `mt_bench`, `wmt`, `cnn`, `nqa`, `gsm8k`, `rag`, `humaneval`, `sharegpt`.

`--max_samples` is the number of distinct prompts the dataset provides (80 for the benchmarks above, except `sharegpt`). Setting `--question_end` higher than that serves more requests by cycling through those prompts, which is how higher request rates are driven.

## Citation

```bibtex
@inproceedings{cha-neurips26,
  title = {{A}da{T}ree: Serving-Aware Adaptive Tree Construction for Speculative Decoding},
  author = {Cha, Soohyun and Lee, Jungi and Sim, Jaewoong},
  booktitle = {The Fortieth Annual Conference on Neural Information Processing Systems (NeurIPS)},
  year = {2026}
}
```
