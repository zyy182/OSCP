"""Target-only LM-head projection for text Qwen2 OSCP auxiliary updates.

All attended prefix tokens still traverse the transformer. Only the final LM-head
rows for supervised target tokens are projected through the standard model forward,
preserving the same loss weighting, denominator, and optimizer step schedule as
dense masked cross-entropy.
"""
import torch


def _require(ok, message):
    if not ok:
        raise ValueError('oscp target-only logits: ' + message)


def validate_mode(actor_module, *, use_remove_padding, sequence_parallel_size, use_fused_kernels):
    """Read configuration only; never unwrap FSDP or call a body/head directly."""
    _require(use_remove_padding is True, 'requires remove-padding')
    _require(sequence_parallel_size == 1, 'requires sequence parallel size 1')
    _require(use_fused_kernels is False, 'fused forward is unsupported')
    config = getattr(actor_module, 'config', None)
    _require(getattr(config, 'model_type', None) == 'qwen2', 'requires text Qwen2')


def target_only_log_probs(actor_module, micro_batch, *, logprobs_fn,
                          unpad_input_fn=None, index_first_axis_fn=None):
    """Return B x R logprobs (zeros outside positive auxiliary loss mask).

    Runtime injects the exact existing flash-attn packing functions and existing
    logprobs_from_logits. Pure-Torch defaults permit isolated CPU verification.
    Caller must validate_mode and retain its existing autocast context.
    """
    _require('multi_modal_inputs' not in micro_batch, 'multimodal inputs unsupported')
    ids = micro_batch['input_ids']
    attention = micro_batch['attention_mask']
    positions = micro_batch['position_ids']
    responses = micro_batch['responses']
    mask = micro_batch['aux_loss_mask']
    _require(ids.ndim == 2 and ids.dtype == torch.long, 'input_ids must be int64 B x L')
    b, length = ids.shape
    _require(b > 0 and length > 0, 'empty batch/sequence unsupported')
    _require(attention.shape == ids.shape and positions.shape == ids.shape,
             'attention/position IDs must match text B x L')
    _require(positions.dtype == torch.long, 'position_ids must be int64')
    _require(responses.ndim == 2 and responses.shape[0] == b and responses.dtype == torch.long,
             'responses must be int64 B x R')
    r = responses.shape[1]
    _require(0 < r < length and mask.shape == responses.shape, 'invalid response/mask shape or no prefix')
    _require(all(x.device == ids.device for x in (attention, positions, responses, mask)), 'device mismatch')
    _require(bool(torch.all((attention == 0) | (attention == 1))), 'attention must be binary')
    _require(bool(torch.all(torch.isfinite(mask) & (mask >= 0))), 'loss mask must be finite nonnegative')
    _require(bool(torch.all(positions >= 0)), 'negative position ID')
    vocab = getattr(getattr(actor_module, 'config', None), 'vocab_size', None)
    _require(isinstance(vocab, int) and vocab > 0, 'missing vocabulary size')
    _require(bool(torch.all((ids >= 0) & (ids < vocab))) and
             bool(torch.all((responses >= 0) & (responses < vocab))), 'token outside vocabulary')

    selected = (mask > 0).nonzero(as_tuple=False)
    expected_indices = attention.reshape(-1).nonzero(as_tuple=False).squeeze(1)
    if unpad_input_fn is None:
        indices = expected_indices
        packed = ids.reshape(-1).index_select(0, indices).unsqueeze(0)
    else:
        packed, indices, *_ = unpad_input_fn(ids.unsqueeze(-1), attention)
        packed = packed.transpose(0, 1)
        _require(torch.equal(indices, expected_indices), 'packing differs from row-major unpadding')
    index_fn = index_first_axis_fn or (lambda tensor, ix: tensor.index_select(0, ix))
    packed_positions = index_fn(positions.reshape(-1, 1), indices).transpose(0, 1)
    _require(packed.shape == (1, indices.numel()) and packed_positions.shape == packed.shape,
             'invalid packed input/position shape')

    if selected.numel():
        rows, columns = selected.unbind(1)
        label_positions = length - r + columns
        predecessor = label_positions - 1
        _require(bool(torch.all(attention[rows, label_positions] == 1)) and
                 bool(torch.all(attention[rows, predecessor] == 1)), 'supervised label/predictor is padding')
        _require(torch.equal(ids[rows, label_positions], responses[rows, columns]),
                 'supervised response disagrees with input token')
        padded_to_packed = torch.full((b * length,), -1, device=ids.device, dtype=torch.long)
        padded_to_packed[indices] = torch.arange(indices.numel(), device=ids.device)
        keep = padded_to_packed[rows * length + predecessor]
        _require(bool(torch.all(keep >= 0)), 'predecessor missing from packed input')
        labels = responses[rows, columns]
        destinations = rows * r + columns
    else:
        # Zero-supervision micro-batches must still participate in FSDP forward /
        # backward. Preserve the entire real prefix if there is one; only a truly
        # empty attended stream needs a dummy token to make model forward valid.
        if packed.numel() == 0:
            packed = ids[:1, :1]
            packed_positions = torch.zeros_like(packed)
        keep = torch.zeros(1, dtype=torch.long, device=ids.device)
        labels = packed[0, :1]
        destinations = None

    output = actor_module(input_ids=packed, attention_mask=None,
                          position_ids=packed_positions, use_cache=False,
                          logits_to_keep=keep, return_dict=True)
    logits = getattr(output, 'logits', None)
    _require(isinstance(logits, torch.Tensor) and logits.shape == (1, keep.numel(), vocab),
             'native forward did not return exactly the selected LM-head rows')
    # Same function/dtype behavior as the dense path; auxiliary temperature is 1.
    selected_log_probs = logprobs_fn(logits=logits.squeeze(0), labels=labels, inplace_backward=True)
    _require(selected_log_probs.shape == labels.shape, 'invalid selected logprob shape')
    result = selected_log_probs.new_zeros(b * r)
    if destinations is None:
        # Graph-connected zero traverses the actual wrapper/model graph, producing
        # zero (not absent) gradients for every parameter used by dense Qwen2.
        return (result + selected_log_probs.sum() * 0.0).view(b, r)
    return result.scatter(0, destinations, selected_log_probs).view(b, r)
