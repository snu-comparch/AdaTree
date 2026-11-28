import torch


class KVCache:
    """
    A key-value cache for the model.

    This class provides a mechanism to maintain a growing cache of keys and values,
    particularly useful for models that benefit from caching previous states,
    like transformers during autoregressive decoding.

    Attributes:
        data (torch.Tensor): The tensor storing keys and values.
        current_length (int): Current length of the data being stored.
    """

    def __init__(self, data, current_length):
        """
        Initialize the KVCache.

        Args:
            data (torch.Tensor): Initial tensor to store the keys and values.
            current_length (int): Initial length of the data.
        """
        self.data = data  # [bsz, h, n, d]
        self.current_length = current_length  # [bsz]
        self.bsz = data.shape[0]

    @property
    def shape(self):
        """Return the shape of the data tensor with updated length."""
        return (
            self.data.shape[0],
            self.data.shape[1],
            torch.max(self.current_length).item(),
            self.data.shape[3],
        )

    def cat(
        self,
        tensor: torch.Tensor,
        dim: int = 2,
        seq_length: torch.Tensor = None,
        req_ids=None,
    ):
        """
        Concatenate the given tensor with the current data.

        Args:
            tensor (torch.Tensor): The tensor to be concatenated.       # [bsz, h, q_len_max, d]
            dim (int, optional): The dimension along which concatenation should be done. Default is 2.

        Returns:
            torch.Tensor: The data tensor after concatenation up to the current length.
        """
        for b in range(self.bsz):
            dst = self.data[
                b, :, self.current_length[b] : self.current_length[b] + seq_length[b], :
            ]
            dst.copy_(tensor[b, :, : seq_length[b], :])
        self.current_length[: self.bsz] += seq_length.to(self.current_length.device)

        return self.data[: self.bsz, :, : self.current_length.max(), :]


class KVCache_v2:
    def __init__(self, data, current_length):
        """
        Initialize the KVCache for serving.

        Args:
            data (torch.Tensor): Initial tensor to store the keys and values.
            current_length (int): Initial length of the data.
        """
        self.data = data  # [bsz, h, n, d]
        self.current_length = current_length  # [bsz]

    @property
    def shape(self):
        """Return the shape of the data tensor with updated length."""
        return (
            self.data.shape[0],
            self.data.shape[1],
            torch.max(self.current_length).item(),
            self.data.shape[3],
        )

    def cat(
        self,
        tensor: torch.Tensor,
        dim: int = 2,
        seq_length: torch.Tensor = None,
        req_ids: torch.Tensor = None,
    ):
        """
        Concatenate the given tensor with the current data.

        Args:
            tensor (torch.Tensor): The tensor to be concatenated.       # [bsz, h, q_len_max, d]
            dim (int, optional): The dimension along which concatenation should be done. Default is 2.
            seq_length (torch.Tensor): sequence length for each request     # [bsz]; cpu
            req_id (torch.Tensor): request index for accessing KV cache     # [bsz]; cpu

        Returns:
            torch.Tensor: The data tensor after concatenation up to the current length.
        """
        for b in range(len(seq_length)):
            req_id = req_ids[b]
            dst = self.data[
                req_id,
                :,
                self.current_length[req_id] : self.current_length[req_id]
                + seq_length[b],
                :,
            ]
            dst.copy_(tensor[b, :, : seq_length[b], :])
        self.current_length[req_ids] += seq_length.to(self.current_length.device)

        return self.data[req_ids, :, : self.current_length[req_ids].max(), :]


def initialize_past_key_values(
    model, batch_size: int = 1, max_kv_length: int = 2048, serve: bool = False
):
    """
    Initialize past key and value states for a given transformer model.

    This function prepares key-value cache structures for the model, allowing it to store and reuse
    past key and value states during autoregressive decoding, which can improve efficiency.

    Args:
        model (nn.Module): The transformer model for which past key-value states need to be initialized.
        batch_size : batch size of the model
        max_kv_length : max. length of KV cache (default is 2k)

    Returns:
        tuple:
            - past_key_values (list): A list of KVCache objects for each layer in the model.
            - past_key_values_data (torch.Tensor): The tensor that will store all keys and values.
            - current_length_data (torch.Tensor): A tensor tracking the current length of keys/values in the cache.
    """
    # Extracting configuration from the model
    config = model.config

    # Initializing a tensor to store past keys and values for all layers
    device = model.model.layers[0].self_attn.q_proj.weight.device
    past_key_values_data_list = []
    # past_key_values_data: Tensor; torch.float16; [#. layers * 2, bsz, h, n, d]
    past_key_values_data = torch.zeros(
        config.num_hidden_layers * 2,
        batch_size,
        config.num_key_value_heads,
        min(config.max_position_embeddings, max_kv_length),
        getattr(config, "head_dim", config.hidden_size // config.num_attention_heads),
        device=device,
        dtype=model.dtype,
    )
    past_key_values_data_list.append(past_key_values_data)

    # Initialize tensor to store the current length of the cached data for all layers.
    # [IMPORTANT] It needs to be kept on CPU for quick access and updates.
    # [#. layers * 2, bsz]
    current_length_data = torch.zeros(
        config.num_hidden_layers * 2, batch_size, dtype=torch.long, device="cpu"
    )
    # Creating a KVCache for each pair of key and value in all layers
    past_key_values = [] * config.num_hidden_layers
    for i in range(config.num_hidden_layers):
        if serve:
            past_key_values.append(
                [
                    KVCache_v2(
                        past_key_values_data_list[0][i * 2 + j],
                        current_length_data[i * 2 + j],
                    )
                    for j in range(2)
                ]
            )

        else:
            past_key_values.append(
                [
                    KVCache(
                        past_key_values_data_list[0][i * 2 + j],
                        current_length_data[i * 2 + j],
                    )
                    for j in range(2)
                ]
            )
    return past_key_values, past_key_values_data_list, current_length_data
