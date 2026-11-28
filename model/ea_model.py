import time

import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer
import os
from transformers import AutoConfig


from .modeling_llama_kv import LlamaForCausalLM as KVLlamaForCausalLM
from .utils import *
from .kv_cache import initialize_past_key_values
from .cnets import Model
from .configs import EConfig

import asyncio
import numpy as np
import tqdm


class Request:
    def __init__(
        self,
        req_id,
        input_prompt,
    ):
        self.req_id = req_id
        self.input_prompt = input_prompt
        self.input_ids = input_prompt
        self.incoming_time = None
        self.scheduled_time = None
        self.terminated_time = None
        self.output_ids = None
        self.hidden_states = None  # Used for only SD
        self.acceptance_length = []
        self.output_len = None  # per-request generation length (trace replay); None -> use serve default
        self.ignore_eos = (
            False  # trace replay: emit exactly output_len tokens, do not stop on EOS
        )


class EaModel(nn.Module):
    def __init__(
        self,
        base_model,
        base_model_name_or_path,
        ea_model_path,
        total_token,
        depth,
        top_k,
        ea_layer_state_dict,
        model_name="llama-3.1-8b-instruct",
        gpu="blackwell",
        dynamic=False,
        temperature=1.0,
        max_kv_length=2048,
        xgboost=False,
        lin_regr=False,
        fused_attn=False,
    ):

        super().__init__()
        self.base_model = base_model
        self.config = base_model.config
        self.hidden_size = base_model.lm_head.weight.shape[-1]
        self.vocab_size = base_model.lm_head.weight.shape[0]
        self.base_model_name_or_path = base_model_name_or_path
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.base_model_name_or_path, use_fast=False
        )
        config = EConfig.from_pretrained(ea_model_path)
        self.max_kv_length = max_kv_length

        # Pad token
        if "llama-3" in model_name:
            self.tokenizer.pad_token_id = self.tokenizer.convert_tokens_to_ids(
                "<|reserved_special_token_3|>"
            )
            self.padding_idx = self.tokenizer.pad_token_id
            config.pad_token_id = self.tokenizer.pad_token_id
            self.base_model.model.padding_idx = self.tokenizer.pad_token_id
        else:
            self.padding_idx = self.tokenizer.pad_token_id

        self.ea_layer = Model(
            config,
            total_tokens=total_token,
            depth=depth,
            top_k=top_k,
            model_name=model_name,
            gpu=gpu,
            dynamic=dynamic,
            temperature=temperature,
            max_kv_length=max_kv_length,
            path=base_model_name_or_path,
            xgboost=xgboost,
            lin_regr=lin_regr,
            fused_attn=fused_attn,
        )

        device = base_model.model.layers[-1].self_attn.q_proj.weight.device

        if config.vocab_size == config.draft_vocab_size:
            del self.ea_layer.d2t, self.ea_layer.t2d

        self.ea_layer.load_state_dict(ea_layer_state_dict, strict=False)
        self.ea_layer.to(self.base_model.dtype).to(device)
        self.ea_layer.init_tree()

        self.top_k = top_k
        self.tree_depth = depth

        self.gpu = gpu
        self.dynamic = dynamic
        self.xgboost = xgboost
        self.lin_regr = lin_regr

        self.stats_bsz_history = []
        self.stats_num_processed_tokens = []
        self.stats_avg_tree_size = []

    def get_tokenizer(self):
        """Get the tokenizer of the base model.

        Returns:
            Tokenizer: The tokenizer of the base model.
        """
        return self.tokenizer

    def init_req_pool(self):
        self.lock = asyncio.Lock()
        self.req_pool = []
        self.run_req_pool = []
        self.done_req_pool = []

    async def generate_poisson_requests(self, input_prompts, request_rate):
        """
        - Input
            - input_prompts: List[torch.Tensor]
            - request_rate: reqs. per second; inter-arrival times follow a Poisson process
        """
        np.random.seed(1234)
        input_requests = iter(input_prompts)

        for rid, request in enumerate(input_requests):
            theta = 1.0 / request_rate

            req = Request(rid, request)
            req.incoming_time = time.time()
            async with self.lock:
                self.req_pool.append(req)
            interval = np.random.gamma(shape=1.0, scale=theta)
            await asyncio.sleep(interval)

    async def generate_trace_requests(self, input_prompts, meta):
        """
        Trace-replay producer (e.g. Azure LLM Inference 2023).
            - Each request is released at its recorded arrival offset (seconds since the
              first request).
            - Per-request output length and ignore-eos are stamped from the trace so the
              serve loop generates exactly `output_len` tokens regardless of EOS.
        `meta` is aligned 1:1 with `input_prompts` (see preprocess_azure).
        """
        t0 = time.time()
        for rid, request in enumerate(input_prompts):
            m = meta[rid]
            # absolute target time (anchored once) avoids inter-arrival drift accumulation
            target = t0 + m["offset"]
            delay = target - time.time()
            if delay > 0:
                await asyncio.sleep(delay)

            req = Request(rid, request)
            req.incoming_time = time.time()
            req.output_len = max(1, int(m["output_len"]))
            req.ignore_eos = True
            async with self.lock:
                self.req_pool.append(req)

    @classmethod
    def from_pretrained(
        cls,
        model_name="llama-3.1-8b-instruct",
        base_model_path=None,
        ea_model_path=None,
        total_token=59,
        depth=5,
        top_k=10,
        gpu="blackwell",
        dynamic=False,
        temperature=1.0,
        max_kv_length=2048,
        xgboost=False,
        lin_regr=False,
        fused_attn=False,
        autoregressive=True,
        **kwargs,
    ):
        # 1) Load base model
        Type = AutoConfig.from_pretrained(base_model_path).architectures[0]
        if Type == "LlamaForCausalLM":
            config = AutoConfig.from_pretrained(base_model_path)
            config.fused_attn = fused_attn
            config.autoregressive = autoregressive
            base_model = KVLlamaForCausalLM.from_pretrained(
                base_model_path, config=config, **kwargs
            )
        else:
            print("Not supported...")
            exit()

        # 2) Load draft model
        configpath = os.path.join(ea_model_path, "config.json")
        if not os.path.exists(configpath):
            configpath = hf_hub_download(ea_model_path, "config.json")

        try:
            load_model_path = os.path.join(ea_model_path, "pytorch_model.bin")
            if not os.path.exists(load_model_path):
                load_model_path = hf_hub_download(ea_model_path, "pytorch_model.bin")
            ea_layer_state_dict = torch.load(
                load_model_path, map_location=base_model.device
            )
        except:
            from safetensors.torch import load_file

            load_model_path = os.path.join(ea_model_path, "model.safetensors")
            if not os.path.exists(load_model_path):
                load_model_path = hf_hub_download(ea_model_path, "model.safetensors")
            ea_layer_state_dict = load_file(load_model_path)

        model = cls(
            base_model,
            base_model_path,
            configpath,
            total_token,
            depth,
            top_k,
            ea_layer_state_dict,  # pretrained parameter in here
            model_name=model_name,
            dynamic=dynamic,
            gpu=gpu,
            temperature=temperature,
            max_kv_length=max_kv_length,
            xgboost=xgboost,
            lin_regr=lin_regr,
            fused_attn=fused_attn,
        )
        return model

    def pad_input(self, input_ids):
        max_input_len = 0
        for i in range(len(input_ids)):
            max_input_len = max(max_input_len, input_ids[i].shape[1])
        input_ids_pad = (
            torch.ones(
                (len(input_ids), max_input_len),
                dtype=input_ids[0].dtype,
                device=input_ids[0].device,
            )
            * self.padding_idx
        )
        for i in range(len(input_ids)):
            input_ids_pad[i, : input_ids[i].shape[1]] = input_ids[i][0, :]
        return input_ids_pad

    def pad_hidden_states(self, hidden_states):  # [bsz][n, 4k]
        bsz, hidden_dim = len(hidden_states), hidden_states[0].shape[1]
        max_seq_len = 0
        for i in range(bsz):
            max_seq_len = max(max_seq_len, hidden_states[i].shape[0])
        hidden_states_pad = (
            torch.ones(
                (bsz, max_seq_len, hidden_dim),
                dtype=hidden_states[0].dtype,
                device=hidden_states[0].device,
            )
            * self.padding_idx
        )
        for i in range(bsz):
            hidden_states_pad[i, : hidden_states[i].shape[0], :] = hidden_states[i]
        return hidden_states_pad

    async def naivegenerate_serve(
        self,
        num_samples=10,
        temperature=0.0,
        max_new_tokens=512,
        max_length=2048,
        is_llama3=False,
        max_bsz=8,
    ):
        if is_llama3:
            stop_token_id = self.tokenizer.convert_tokens_to_ids("<|eot_id|>")

        #############################################
        # Initialize the past key and value states
        past_key_values, past_key_values_data, current_length_data = (
            initialize_past_key_values(
                self.base_model,
                batch_size=max_bsz,
                max_kv_length=self.max_kv_length,
                serve=True,
            )
        )
        self.past_key_values = past_key_values
        self.past_key_values_data = past_key_values_data
        self.current_length_data = current_length_data

        reset_tree_mode(self)

        pbar = tqdm.tqdm(total=num_samples)
        while len(self.done_req_pool) < num_samples:
            #####################################
            #       Request Scheduling
            #####################################
            # Case 1. Execution queue is empty => Scheduling a new set of requests
            if len(self.run_req_pool) == 0:
                while 1:
                    await asyncio.sleep(0.001)
                    async with self.lock:
                        if len(self.req_pool) > 0:
                            break
                num_scheduled_reqs = min(len(self.req_pool), max_bsz)

                input_ids = []
                for i in range(num_scheduled_reqs):
                    async with self.lock:
                        req = self.req_pool.pop(0)

                    req.scheduled_time = time.time()
                    self.run_req_pool.append(req)
                    input_ids.append(req.input_ids)

                input_ids = self.pad_input(input_ids)
                scheduled_req_ids = torch.arange(num_scheduled_reqs)

            # Case 2. Execution queue is already full;
            elif len(self.run_req_pool) == max_bsz:
                input_ids = []
                for i, req in enumerate(self.run_req_pool):
                    input_ids.append(req.input_ids)
                input_ids = self.pad_input(input_ids)

            # Case 3. Available request slots for execution queue => Check if scheduling new requests is possible
            elif len(self.run_req_pool) < max_bsz:
                await asyncio.sleep(0.001)
                async with self.lock:
                    num_pending_reqs = len(self.req_pool)
                # 3-1) Continue with current "run_req_pool"
                if num_pending_reqs == 0:
                    input_ids = []
                    for i, req in enumerate(self.run_req_pool):
                        input_ids.append(req.input_ids)
                    input_ids = self.pad_input(input_ids)
                    scheduled_req_ids = torch.arange(len(self.run_req_pool))
                # 3-2) Schedule new requests
                else:
                    prev_num_slots = len(self.run_req_pool)
                    num_slots = min(max_bsz - len(self.run_req_pool), num_pending_reqs)
                    input_ids = []
                    for i in range(num_slots):
                        async with self.lock:
                            req = self.req_pool.pop(0)

                        req.scheduled_time = time.time()
                        self.run_req_pool.append(req)
                        input_ids.append(req.input_ids)

                    input_ids = self.pad_input(input_ids)
                    scheduled_req_ids = torch.arange(
                        prev_num_slots, len(self.run_req_pool)
                    )

                    # Run prefill phase for newly scheduled requests
                    bsz, seq_length = input_ids.shape[0], torch.sum(
                        input_ids != self.padding_idx, dim=-1
                    )
                    input_ids = input_ids.to("cuda:0")
                    with torch.inference_mode():
                        outputs = self.base_model.model(
                            input_ids=input_ids,
                            past_key_values=past_key_values,
                            seq_length=seq_length,
                            req_ids=scheduled_req_ids,
                            is_prefill=True,
                        )  # [bsz, n, 4k]
                        logits = self.base_model.lm_head(outputs[0])
                    tokens = logits[torch.arange(bsz), seq_length - 1].argmax(
                        dim=-1, keepdim=True
                    )  # [bsz, 1]

                    for i in range(num_slots):
                        req = self.run_req_pool[prev_num_slots + i]
                        req.input_ids = tokens[i].unsqueeze(0)  # [1, 1]
                        if req.output_ids is None:
                            req.output_ids = tokens[i]
                        else:
                            req.output_ids = torch.cat(
                                (req.output_ids, tokens[i]), dim=0
                            )

                    # Re-schedule all requests in "run_req_pool"
                    input_ids = []
                    for i, req in enumerate(self.run_req_pool):
                        input_ids.append(req.input_ids)
                    input_ids = self.pad_input(input_ids)
                    scheduled_req_ids = torch.arange(len(self.run_req_pool))

            else:
                print(
                    f"> {len(self.run_req_pool)} exceed maximum batch size {max_bsz}..."
                )
                exit()

            #####################################
            #       Run model forward()
            #####################################
            bsz, seq_length = input_ids.shape[0], torch.sum(
                input_ids != self.padding_idx, dim=-1
            )

            input_ids = input_ids.to("cuda:0")
            is_prefill = input_ids.shape[1] > 1
            if not is_prefill:
                self.stats_bsz_history.append(input_ids.shape[0])
                self.stats_num_processed_tokens.append(torch.sum(seq_length).item())

            torch.cuda.nvtx.range_push("Base")
            with torch.inference_mode():
                outputs = self.base_model.model(
                    input_ids=input_ids,
                    past_key_values=past_key_values,
                    seq_length=seq_length,
                    req_ids=scheduled_req_ids,
                    is_prefill=is_prefill,
                )  # [bsz, n, 4k]
                logits = self.base_model.lm_head(outputs[0])
            tokens = logits[torch.arange(bsz), seq_length - 1].argmax(
                dim=-1, keepdim=True
            )  # [bsz, 1]
            torch.cuda.nvtx.range_pop()

            #####################################
            #       Post-processing
            #####################################
            continue_qids = list(range(len(self.run_req_pool)))
            terminated_qids = []  # request id within "run_req_pool"
            terminated_rids = []  # request id
            for i, req in enumerate(self.run_req_pool):
                req.input_ids = tokens[i].unsqueeze(0)  # [1, 1]
                if req.output_ids is None:
                    req.output_ids = tokens[i]
                else:
                    req.output_ids = torch.cat((req.output_ids, tokens[i]), dim=0)

                # Check terminated-requests
                eff_max = (
                    req.output_len if req.output_len is not None else max_new_tokens
                )
                eos_hit = (
                    is_llama3 and (stop_token_id in req.output_ids.tolist())
                ) or (self.tokenizer.eos_token_id in req.output_ids.tolist())
                if (
                    ((not req.ignore_eos) and eos_hit)
                    or (req.output_ids.shape[0] >= eff_max)
                    or (
                        req.input_prompt.shape[1] + req.output_ids.shape[0]
                        >= self.max_kv_length
                    )
                ):
                    continue_qids.remove(i)
                    terminated_qids.append(i)
                    terminated_rids.append(req.req_id)

            if len(terminated_qids) > 0:
                for i in range(len(terminated_qids) - 1, -1, -1):
                    qid, rid = terminated_qids[i], terminated_rids[i]
                    # Update request queue
                    req = self.run_req_pool.pop(qid)
                    req.terminated_time = time.time()
                    self.done_req_pool.append(req)
                    pbar.update(1)

                # Update KV cache
                for new_qid in range(len(continue_qids)):
                    old_qid = continue_qids[new_qid]
                    past_key_values_data[0][:, new_qid, :, :, :].copy_(
                        past_key_values_data[0][:, old_qid, :, :, :]
                    )
                    current_length_data[:, new_qid].copy_(
                        current_length_data[:, old_qid]
                    )
                # Clear KV cache
                current_length_data[:, len(continue_qids) :].fill_(0)

        pbar.close()

        # Clear KV cache
        del self.past_key_values_data
        del self.past_key_values
        del self.current_length_data

    async def eagenerate_serve(
        self,
        num_samples=10,
        temperature=0.0,
        max_new_tokens=512,
        max_length=2048,
        is_llama3=False,
        max_bsz=8,
    ):
        if is_llama3:
            stop_token_id = self.tokenizer.convert_tokens_to_ids("<|eot_id|>")
        draft_padding = torch.zeros(1, dtype=torch.long) - 1

        #############################################
        # Initialize KV cache of target model
        past_key_values, past_key_values_data, current_length_data = (
            initialize_past_key_values(
                self.base_model,
                batch_size=max_bsz,
                max_kv_length=self.max_kv_length,
                serve=True,
            )
        )
        self.past_key_values = past_key_values
        self.past_key_values_data = past_key_values_data
        self.current_length_data = current_length_data

        reset_tree_mode(self)
        self.ea_layer.reset_kv()  # Clear KV cache of draft model

        pbar = tqdm.tqdm(total=num_samples)
        while len(self.done_req_pool) < num_samples:
            #####################################
            #       Request Scheduling
            #####################################
            # Case 1. Execution queue is empty => Scheduling a new set of requests
            if len(self.run_req_pool) == 0:
                while 1:
                    await asyncio.sleep(0.001)
                    async with self.lock:
                        if len(self.req_pool) > 0:
                            break
                num_scheduled_reqs = min(len(self.req_pool), max_bsz)

                input_ids = []
                for i in range(num_scheduled_reqs):
                    async with self.lock:
                        req = self.req_pool.pop(0)
                    req.scheduled_time = time.time()
                    self.run_req_pool.append(req)
                    input_ids.append(req.input_ids)

                input_ids = self.pad_input(input_ids)
                scheduled_req_ids = torch.arange(num_scheduled_reqs)

                # Prefill phase
                #   hidden_states: [bsz, n, 4k]; input_ids: [bsz, n+1]; sample_tokens: [bsz, 1]
                reset_tree_mode(self)
                hidden_states, input_ids, tokens = run_base_prefill(
                    input_ids, self, past_key_values, req_ids=scheduled_req_ids
                )

                # Post-processing for prefill phase
                out_len_min = max_new_tokens
                for i, req in enumerate(self.run_req_pool):
                    req.input_ids = torch.cat(
                        (req.input_ids.to(tokens.device), tokens[i].unsqueeze(0)), dim=1
                    )
                    req.output_ids = tokens[i]
                    out_len_min = min(
                        out_len_min,
                        max(
                            1,
                            (
                                req.output_len
                                if req.output_len is not None
                                else max_new_tokens
                            )
                            - req.output_ids.shape[0],
                        ),
                    )

            # Case 2. Execution queue is already full;
            elif len(self.run_req_pool) == max_bsz:
                input_ids = []
                hidden_states = []
                out_len_min = max_new_tokens
                for i, req in enumerate(self.run_req_pool):
                    input_ids.append(req.input_ids)
                    hidden_states.append(req.hidden_states)
                    out_len_min = min(
                        out_len_min,
                        max(
                            1,
                            (
                                req.output_len
                                if req.output_len is not None
                                else max_new_tokens
                            )
                            - req.output_ids.shape[0],
                        ),
                    )
                input_ids = self.pad_input(input_ids)
                hidden_states = self.pad_hidden_states(hidden_states)

            # Case 3. Available request slots for execution queue => Check if scheduling new requests is possible
            elif len(self.run_req_pool) < max_bsz:
                await asyncio.sleep(0.001)
                async with self.lock:
                    num_pending_reqs = len(self.req_pool)

                # 3-1) Continue with current "run_req_pool"
                if num_pending_reqs == 0:
                    input_ids = []
                    hidden_states = []
                    out_len_min = max_new_tokens

                    for i, req in enumerate(self.run_req_pool):
                        input_ids.append(req.input_ids)
                        hidden_states.append(req.hidden_states)
                        out_len_min = min(
                            out_len_min,
                            max(
                                1,
                                (
                                    req.output_len
                                    if req.output_len is not None
                                    else max_new_tokens
                                )
                                - req.output_ids.shape[0],
                            ),
                        )
                    input_ids = self.pad_input(input_ids)
                    hidden_states = self.pad_hidden_states(hidden_states)
                    scheduled_req_ids = torch.arange(len(self.run_req_pool))

                # 3-2) Schedule new requests
                else:
                    prev_num_slots = len(self.run_req_pool)
                    num_slots = min(max_bsz - len(self.run_req_pool), num_pending_reqs)
                    input_ids = []
                    for i in range(num_slots):
                        async with self.lock:
                            req = self.req_pool.pop(0)
                        req.scheduled_time = time.time()
                        self.run_req_pool.append(req)
                        input_ids.append(req.input_ids)
                    input_ids = self.pad_input(input_ids)
                    scheduled_req_ids = torch.arange(
                        prev_num_slots, len(self.run_req_pool)
                    )

                    # Run prefill phase for newly scheduled requests
                    reset_tree_mode(self)
                    hidden_states, input_ids, tokens = run_base_prefill(
                        input_ids, self, past_key_values, req_ids=scheduled_req_ids
                    )

                    out_len_min = max_new_tokens
                    for i in range(num_slots):
                        req = self.run_req_pool[prev_num_slots + i]
                        req.input_ids = torch.cat(
                            (req.input_ids.to(tokens.device), tokens[i].unsqueeze(0)),
                            dim=1,
                        )
                        req.output_ids = tokens[i]
                        out_len_min = min(
                            out_len_min,
                            max(
                                1,
                                (
                                    req.output_len
                                    if req.output_len is not None
                                    else max_new_tokens
                                )
                                - req.output_ids.shape[0],
                            ),
                        )

                    # Update cost model
                    if self.dynamic and self.xgboost:
                        self.ea_layer.update_cost_model_xgboost(
                            bsz=input_ids.shape[0], n_context=0, update_xgboost=False
                        )

                    # Run initial draft
                    draft_tokens, retrieve_indices, tree_mask, tree_position_ids, _ = (
                        self.ea_layer.topK_genrate(
                            hidden_states,
                            input_ids=input_ids,
                            max_depth=out_len_min,
                            req_ids=scheduled_req_ids,
                        )
                    )
                    # Run initial verification
                    self.base_model.model.tree_mask = tree_mask

                    self.stats_bsz_history.append(draft_tokens.shape[0])
                    self.stats_num_processed_tokens.append(
                        draft_tokens.shape[0] * draft_tokens.shape[1]
                    )
                    self.stats_avg_tree_size.append(draft_tokens.shape[1])

                    logits, hidden_states = tree_decoding_serve(
                        self,
                        draft_tokens,
                        past_key_values,
                        current_length_data,
                        tree_position_ids,
                        input_ids,
                        retrieve_indices,
                        req_ids=scheduled_req_ids,
                    )

                    candidates = []
                    for b in range(scheduled_req_ids.shape[0]):
                        draft_tokens_b = torch.cat(
                            (draft_tokens[b], draft_padding.to(draft_tokens[b].device)),
                            dim=0,
                        )  # [total_tokens + 2]; To handle index "-1" as a dummy index
                        candidates.append(
                            draft_tokens_b[retrieve_indices[b]]
                        )  # [#. leaf, max_depth]

                    best_candidate, accept_length, logits_bonus = evaluate_posterior(
                        logits, candidates
                    )

                    new_tokens, hidden_states = update_kv_and_input(
                        input_ids,
                        candidates,
                        best_candidate,
                        accept_length,
                        retrieve_indices,
                        past_key_values_data,
                        current_length_data,
                        self,
                        hidden_states,
                        logits_bonus,
                        req_ids=scheduled_req_ids,
                    )

                    # Post-processing
                    for i in range(num_slots):
                        req = self.run_req_pool[prev_num_slots + i]
                        req.input_ids = torch.cat(
                            (req.input_ids, new_tokens[i].unsqueeze(0)), dim=1
                        )
                        req.hidden_states = hidden_states[i]
                        req.acceptance_length.append(accept_length[i].item() + 1)
                        for j in range(new_tokens[i].shape[0]):
                            if req.output_ids is None:
                                req.output_ids = new_tokens[i][j].unsqueeze(0)
                            else:
                                req.output_ids = torch.cat(
                                    (req.output_ids, new_tokens[i][j].unsqueeze(0)),
                                    dim=0,
                                )

                    # Re-schedule all requests in "run_req_pool"
                    input_ids = []
                    hidden_states = []
                    out_len_min = max_new_tokens
                    for i, req in enumerate(self.run_req_pool):
                        input_ids.append(req.input_ids)
                        hidden_states.append(req.hidden_states)
                        out_len_min = min(
                            out_len_min,
                            max(
                                1,
                                (
                                    req.output_len
                                    if req.output_len is not None
                                    else max_new_tokens
                                )
                                - req.output_ids.shape[0],
                            ),
                        )
                    input_ids = self.pad_input(input_ids)
                    hidden_states = self.pad_hidden_states(hidden_states)
                    scheduled_req_ids = torch.arange(len(self.run_req_pool))

            else:
                print(
                    f"> {len(self.run_req_pool)} exceed maximum batch size {max_bsz}..."
                )
                exit()

            #####################################
            #       Run iteration: Drafting -> Verification
            #####################################
            torch.cuda.nvtx.range_push(f"Iteration")
            # Update cost model
            if self.dynamic and self.xgboost:
                self.ea_layer.update_cost_model_xgboost(
                    bsz=input_ids.shape[0], n_context=0, update_xgboost=False
                )

            # 1) Drafting
            #       draft_tokens: [bsz, tree_size]
            #       retrieve_indices: list of [#. leaf, max_depth]
            #       tree_mask: [bsz, 1, tree_size, tree_size]; tree_position_ids: [bsz, tree_size]

            draft_tokens, retrieve_indices, tree_mask, tree_position_ids, _ = (
                self.ea_layer.topK_genrate(
                    hidden_states, input_ids=input_ids, max_depth=out_len_min
                )
            )

            # 2) Verification
            #       hidden_states: [bsz, tree_size, 4k]
            #       logits: [bsz][#. leaf, #. depth + 1, n_vocab]
            # 2-1) Run base model
            self.base_model.model.tree_mask = tree_mask
            self.stats_bsz_history.append(draft_tokens.shape[0])
            self.stats_num_processed_tokens.append(
                draft_tokens.shape[0] * draft_tokens.shape[1]
            )
            self.stats_avg_tree_size.append(draft_tokens.shape[1])

            torch.cuda.nvtx.range_push("Base")
            logits, hidden_states = tree_decoding_serve(
                self,
                draft_tokens,
                past_key_values,
                current_length_data,
                tree_position_ids,
                input_ids,
                retrieve_indices,
                req_ids=scheduled_req_ids,
            )
            torch.cuda.nvtx.range_pop()

            # 2-2) Verify logits
            candidates = []
            for b in range(scheduled_req_ids.shape[0]):
                draft_tokens_b = torch.cat(
                    (draft_tokens[b], draft_padding.to(draft_tokens[b].device)), dim=0
                )  # [total_tokens + 2]; To handle index "-1" as a dummy index
                candidates.append(
                    draft_tokens_b[retrieve_indices[b]]
                )  # [#. leaf, max_depth]

            best_candidate, accept_length, logits_bonus = evaluate_posterior(
                logits, candidates
            )

            # 2-3) Update KV cache, generated_tokens, and hidden_states
            #   new_tokens: List [bsz][accpt_length+1]
            #   hidden_states: List [bsz][accpt_length + 1]
            new_tokens, hidden_states = update_kv_and_input(
                input_ids,
                candidates,
                best_candidate,
                accept_length,
                retrieve_indices,
                past_key_values_data,
                current_length_data,
                self,
                hidden_states,
                logits_bonus,
                req_ids=scheduled_req_ids,
            )

            #####################################
            #       Post-processing
            #####################################
            continue_qids = list(range(len(self.run_req_pool)))
            terminated_qids = []  # request id within "run_req_pool"
            terminated_rids = []  # request id

            for i, req in enumerate(self.run_req_pool):
                req.input_ids = torch.cat(
                    (req.input_ids, new_tokens[i].unsqueeze(0)), dim=1
                )
                req.hidden_states = hidden_states[i]
                req.acceptance_length.append(accept_length[i].item() + 1)
                for j in range(new_tokens[i].shape[0]):
                    if req.output_ids is None:
                        req.output_ids = new_tokens[i][j].unsqueeze(0)
                    else:
                        req.output_ids = torch.cat(
                            (req.output_ids, new_tokens[i][j].unsqueeze(0)), dim=0
                        )

                    # Check terminated-requests
                    eff_max = (
                        req.output_len if req.output_len is not None else max_new_tokens
                    )
                    eos_hit = (
                        is_llama3 and (stop_token_id in req.output_ids.tolist())
                    ) or (self.tokenizer.eos_token_id in req.output_ids.tolist())
                    if (
                        ((not req.ignore_eos) and eos_hit)
                        or (req.output_ids.shape[0] >= eff_max)
                        or (req.input_ids.shape[1] >= self.max_kv_length)
                    ):
                        continue_qids.remove(i)
                        terminated_qids.append(i)
                        terminated_rids.append(req.req_id)
                        break

            # Terminated requests occur
            if len(terminated_qids) > 0:
                for i in range(len(terminated_qids) - 1, -1, -1):
                    qid, rid = terminated_qids[i], terminated_rids[i]

                    # Update request queue
                    req = self.run_req_pool.pop(qid)
                    if req.hidden_states is not None:
                        del req.hidden_states
                    del req.input_ids
                    req.terminated_time = time.time()
                    self.done_req_pool.append(req)
                    pbar.update(1)

                # Update KV cache
                for new_qid in range(len(continue_qids)):
                    old_qid = continue_qids[new_qid]
                    past_key_values_data[0][:, new_qid, :, :, :].copy_(
                        past_key_values_data[0][:, old_qid, :, :, :]
                    )
                    current_length_data[:, new_qid].copy_(
                        current_length_data[:, old_qid]
                    )

                # Clear KV cache
                current_length_data[:, len(continue_qids) :].fill_(0)

                if len(continue_qids) > 0:
                    for l in range(len(self.ea_layer.stable_kv)):
                        self.ea_layer.stable_kv[l][0] = self.ea_layer.stable_kv[l][0][
                            continue_qids
                        ]  # K cache
                        self.ea_layer.stable_kv[l][1] = self.ea_layer.stable_kv[l][1][
                            continue_qids
                        ]  # V cache
                        self.ea_layer.stable_kv[l][2] = self.ea_layer.stable_kv[l][2][
                            continue_qids
                        ]  # length
                else:
                    self.ea_layer.reset_kv()
            torch.cuda.nvtx.range_pop()

        pbar.close()

        # Clear KV cache
        del self.past_key_values_data
        del self.past_key_values
        del self.current_length_data
