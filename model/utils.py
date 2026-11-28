import torch


def run_base_prefill(input_ids, model, past_key_values, req_ids=None):
    bsz = input_ids.shape[0]
    b_idx = torch.arange(bsz, device=input_ids.device)
    seq_length = torch.sum(input_ids != model.padding_idx, dim=-1)  # [bsz]

    ##########################################
    # Initial run of base model
    #       outputs["hidden_states"]: contains hidden_states from 3 layers for eagle-3
    #       orig: [bsz, n_max, n_vocab]
    #       hidden_states: [bsz, n_max, 4k]
    input_ids = input_ids.to("cuda:0")
    with torch.inference_mode():
        outputs = model.base_model.model(
            input_ids=input_ids,
            past_key_values=past_key_values,
            seq_length=seq_length,
            req_ids=req_ids,
            is_prefill=True,
        )
        hidden_states = outputs[0]
        orig = model.base_model.lm_head(hidden_states)

    # Sample first token from base model
    orig_last = orig[b_idx, seq_length - 1]  # [bsz, n_vocab]
    token = torch.argmax(orig_last, dim=-1)  # [bsz,]

    input_ids = torch.cat(
        (
            input_ids,
            torch.ones((bsz, 1), dtype=input_ids.dtype, device=input_ids.device)
            * model.padding_idx,
        ),
        dim=1,
    )  # [bsz, n_max] -> [bsz, n_max+1]
    input_ids[b_idx, seq_length] = token

    # EAGLE-3 takes the hidden states of 3 target layers, concatenated
    ea_device = model.ea_layer.lm_head.weight.device
    if outputs["hidden_states"][0].device != ea_device:
        outputs["hidden_states"] = [x.to(ea_device) for x in outputs["hidden_states"]]
    hidden_states = torch.cat(outputs["hidden_states"], dim=-1)

    return hidden_states, input_ids, token.unsqueeze(1)


def reset_tree_mode(
    model,
):
    model.base_model.model.tree_mask = None
    model.base_model.model.tree_mode = None


def tree_decoding_serve(
    model,
    tree_candidates,  # [bsz, total_tokens + 1]
    past_key_values,
    current_length_data,  # [32*2, bsz]
    tree_position_ids,  # [bsz, total_tokens + 1]
    input_ids,  # [bsz, n_max]
    retrieve_indices,  # [list] len of {bsz}; each element: [tensor] of shape [#. leaf, max_depth],
    draft_seq_length=None,  # [bsz,]; seq. length of draft for each req.
    req_ids=None,  # [bsz,]
):
    # Get {position_ids}
    position_ids = tree_position_ids + current_length_data[0][req_ids].unsqueeze(1).to(
        tree_position_ids.device
    )

    # Run base model
    with torch.inference_mode():
        outputs = model.base_model.model(
            input_ids=tree_candidates,
            past_key_values=past_key_values,
            position_ids=position_ids,
            req_ids=req_ids,
        )
        hidden_states = outputs[0]
        tree_logits = model.base_model.lm_head(outputs[0])

    ea_device = model.ea_layer.lm_head.weight.device
    if outputs["hidden_states"][0].device != ea_device:
        outputs["hidden_states"] = [x.to(ea_device) for x in outputs["hidden_states"]]
    hidden_states = torch.cat(outputs["hidden_states"], dim=-1)

    logits = []  # [bsz][#. leaf, max_depth]
    for b in range(input_ids.shape[0]):
        logits.append(tree_logits[b, retrieve_indices[b]])
    return logits, hidden_states


def evaluate_posterior(
    logits: torch.Tensor,  # [bsz][#. leaf, max_depth, n_vocab]
    candidates: torch.Tensor,  # [bsz][#. leaf, max_depth]
):
    """
    Greedily verify the candidate branches of each request and choose the longest accepted one.

    Returns:
    - best_candidate (torch.Tensor): [bsz]; index of the chosen branch for each request.
    - accept_length (torch.Tensor): [bsz]; number of accepted draft tokens.
    - logits_for_bonus_token (torch.Tensor): [bsz, n_vocab]; target logits right after the accepted tokens.
    """
    bsz = len(logits)
    best_candidate_list = torch.empty(
        (bsz,), dtype=candidates[0].dtype, device=candidates[0].device
    )
    accept_length_list = torch.empty(
        (bsz,), dtype=torch.int32, device=candidates[0].device
    )
    logits_for_bonus_token = torch.empty(
        (bsz, logits[0].shape[-1]), dtype=logits[0].dtype, device=logits[0].device
    )
    for b in range(bsz):
        # Find the tokens that match the maximum logits for each position in the sequence
        # 1) posterior_mask: [#. leaf, max_depth - 1]
        posterior_mask = (
            candidates[b][:, 1:].to(logits[b].device)
            == torch.argmax(logits[b][:, :-1], dim=-1)
        ).int()
        # 2) candidates_accept_length: [#. leaf]
        candidates_accept_length = (torch.cumprod(posterior_mask, dim=1)).sum(dim=1)
        accept_length = candidates_accept_length.max()
        accept_length_list[b] = accept_length

        # 3) best_candidate
        # Choose the best candidate
        if accept_length == 0:
            # Default to the first candidate if none are accepted
            best_candidate = torch.tensor(
                0, dtype=torch.long, device=candidates[0].device
            )
        else:
            best_candidate = torch.argmax(candidates_accept_length).to(torch.long)
        best_candidate_list[b] = best_candidate
        logits_for_bonus_token[b] = logits[b][best_candidate, accept_length]

    return best_candidate_list, accept_length_list, logits_for_bonus_token


@torch.no_grad()
def update_kv_and_input(
    input_ids,  # [bsz, context_len_max]
    candidates,  # [bsz][#. leaf, max_depth]; Candidate tree branches; each element corresponds to "token id"
    best_candidate,  # [bsz,]; best candidate branch index among the candidates
    accept_length,  # [bsz,]; acceptance length for best candidate
    retrieve_indices,  # [bsz][#. leaf, max_depth]; Candidate tree branches; each element corresponds to "tree node index"
    past_key_values_data_list,  # [0][#. layers * 2, bsz, h, n_max (=2k), d]
    current_length_data,  # [#. layers * 2, bsz]
    model,
    hidden_states,  # [bsz, total_tokens + 1, 4k]
    logits,  # [bsz, n_vocab]; logits for last bonus token
    req_ids=None,  # [bsz,]
):

    # Input length
    bsz = req_ids.shape[0]
    prev_context_length = (
        torch.sum(input_ids != model.padding_idx, dim=-1).to("cpu") - 1
    )  # [bsz,]

    prev_context_length = prev_context_length.to("cpu")
    accept_length_cpu = accept_length.to("cpu")
    best_candidate = best_candidate.to("cpu")

    new_tokens = []
    accept_hidden_states = []
    bonus_token = torch.argmax(logits, dim=-1, keepdim=True)  # [bsz, 1]

    for b, rid in enumerate(req_ids):
        # Map the best candidate indices to the original indices in the sequence
        # select_indices: [accept_length + 1]; position id of accepted tokens in current KV cache
        select_indices = (
            retrieve_indices[b][best_candidate[b], : accept_length[b] + 1]
            + prev_context_length[b]
        )

        # Accepted tokens except for the root token
        new_token = candidates[b][best_candidate[b], 1 : accept_length_cpu[b] + 1].to(
            input_ids.device
        )
        new_token = torch.cat((new_token, bonus_token[b]), dim=0)
        new_tokens.append(new_token)

        # Update KV cache based on the accepted tokens
        tgt = past_key_values_data_list[0][:, rid, :, select_indices, :]
        dst = past_key_values_data_list[0][
            :,
            rid,
            :,
            prev_context_length[b] : prev_context_length[b] + accept_length_cpu[b] + 1,
            :,
        ]
        dst.copy_(tgt, non_blocking=True)
        current_length_data[:, rid].fill_(
            prev_context_length[b] + accept_length_cpu[b] + 1
        )

        retrieve_hidden_states = hidden_states[
            b, retrieve_indices[b]
        ]  # [#. leaf, max_depth, 4k]
        accept_hidden_states.append(
            retrieve_hidden_states[best_candidate[b], : accept_length_cpu[b] + 1]
        )  # [accpt_length + 1, 4k]

    return new_tokens, accept_hidden_states
