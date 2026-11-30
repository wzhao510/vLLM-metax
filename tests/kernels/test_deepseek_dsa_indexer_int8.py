# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.

import pytest
import torch

from vllm import _custom_ops as ops
from vllm.forward_context import ForwardContext, override_forward_context
from vllm_metax.registry.custom_ops.layers.sparse_attn_indexer.int8 import (
    sparse_attn_indexer_int8,
)
from vllm_metax.v1.attention.backends.mla.indexer import DeepseekV32IndexerMetadata


@pytest.mark.requires_maca
def test_deepseek_dsa_int8_writes_strided_pages(device):
    head_dim = 128
    page_size = 64
    page_bytes = page_size * (head_dim + 4)
    backing = torch.full((2, page_bytes + 256), 0xA5, dtype=torch.uint8, device=device)
    cache = backing[:, :page_bytes].view(2, page_size, head_dim + 4)

    key = torch.empty((4, 2, head_dim), dtype=torch.bfloat16, device=device)[:, 0]
    signed_values = torch.arange(-127, 1, dtype=torch.int8, device=device)
    key[0] = signed_values
    key[1] = 100  # The negative slot must be ignored.
    key[2] = -2 * signed_values.float()
    key[3] = 200  # CUDA graph padding beyond the slot mapping.
    slots = torch.tensor([page_size, -1, 0], dtype=torch.int64, device=device)
    query = torch.zeros((4, 32, head_dim), dtype=torch.int8, device=device)
    weights = torch.ones((4, 32), dtype=torch.float32, device=device)
    topk = torch.empty((4, 2048), dtype=torch.int32, device=device)
    prefix = "indexer.k_cache"
    metadata = DeepseekV32IndexerMetadata(
        seq_lens=torch.empty(0, dtype=torch.int32, device=device),
        max_seq_len=0,
        slot_mapping=slots,
        num_decodes=0,
        num_decode_tokens=0,
        num_prefills=0,
        num_prefill_tokens=0,
    )
    context = ForwardContext(
        no_compile_layers={}, attn_metadata={prefix: metadata}, slot_mapping={}
    )
    with override_forward_context(context):
        sparse_attn_indexer_int8(
            key,
            prefix,
            cache,
            query,
            None,
            key,
            weights,
            head_dim,
            "int8",
            topk.shape[-1],
            head_dim,
            page_size,
            2,
            topk,
            skip_k_cache_insert=False,
            use_pcp=False,
            pcp_shard_decode_requests=False,
            dense_mha_metadata_layer_name="",
        )

    gathered = torch.empty((2, head_dim), dtype=torch.int8, device=device)
    scales = torch.empty((2, 4), dtype=torch.uint8, device=device)
    ops.cp_gather_indexer_k_quant_cache(
        cache,
        gathered,
        scales,
        torch.tensor([[0], [1]], dtype=torch.int32, device=device),
        torch.tensor([0, 1, 2], dtype=torch.int32, device=device),
    )
    torch.testing.assert_close(gathered, torch.stack((-signed_values, signed_values)))
    torch.testing.assert_close(
        scales.view(torch.float32).squeeze(1),
        torch.tensor([2.0, 1.0], device=device),
    )
    assert torch.all(backing[:, page_bytes:] == 0xA5)
    assert torch.all(backing[:, head_dim : page_size * head_dim] == 0xA5)
    assert torch.all(backing[:, page_size * head_dim + 4 : page_bytes] == 0xA5)
